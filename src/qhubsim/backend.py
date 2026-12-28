# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select NumPy on the CPU or CuPy on one CUDA or ROCm GPU.

``get_backend("auto")`` uses CuPy if it imports, finds a device and passes a
small computation probe; otherwise it uses NumPy. ``"gpu"`` requires a usable
CuPy backend and raises ``EngineError`` if the probe fails. ``"cpu"`` selects
NumPy without importing CuPy.

Use ``Backend.xp`` for array operations and ``Backend.to_host`` to retrieve a
NumPy array.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import numpy as np

from .errors import EngineError, UsageError

_log = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "gpu")
"""Accepted device choices, ``"auto"``, ``"cpu"`` and ``"gpu"``."""

_INSTALL_HINT = (
    "install the CuPy wheel for your GPU stack: cupy-cuda12x or cupy-cuda13x (NVIDIA), or "
    "amd-cupy from https://pypi.amd.com/rocm-<version>/simple (AMD); or use the CPU backend")
_NO_DEVICE_HINT = (
    "check CUDA_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES and the job's GPU "
    "allocation; or use the CPU backend")
_RUNTIME_HINT = (
    "the CUDA (or ROCm) runtime and NVRTC (hipRTC) libraries must match the CuPy wheel and be "
    "on the library path (CUDA_PATH / LD_LIBRARY_PATH, or ROCM_HOME); or use the CPU backend")
_BUSY_HINT = (
    "another process may hold the GPU: in the compute mode Exclusive_Process it accepts one at a "
    "time (nvidia-smi -q -d COMPUTE); wait for that process, or use the CPU backend")

_CUPY_LIBRARY_ERRORS = frozenset({"CUDARuntimeError", "CUDADriverError", "CUBLASError",
                                  "CUSOLVERError", "CURANDError", "CUFFTError"})
"""CuPy exception class names checked for allocation failures.

``Backend.is_out_of_memory`` also checks the class's module and error message.
"""

_OUT_OF_MEMORY_MARKERS = ("out of memory", "ALLOC_FAILED", "ALLOCATION_FAILED",
                          "MemoryAllocation", "OutOfMemory")
"""Message fragments that identify CuPy allocation failures.

Matched case-sensitively by ``Backend.is_out_of_memory``.
"""


@dataclass(frozen=True)
class Backend:
    """An array module and its execution device.

    Use ``get_backend`` to select a backend and check that it is usable.

    Attributes:
        xp: Array module, ``numpy`` or ``cupy``.
        name: Backend name, ``"numpy"`` or ``"cupy"``.
        device: ``"cpu"``, ``"cuda:<id> <name>"`` or ``"hip:<id> <name>"``.
    """

    xp: ModuleType = field(repr=False)
    name: str
    device: str

    @property
    def pools_memory(self) -> bool:
        """Report whether the backend is CuPy, whose allocator caches freed memory.

        Returns:
            ``True`` when ``name`` is ``"cupy"``; ``False`` otherwise.
        """
        return self.name == "cupy"

    def to_host(self, a: Any) -> np.ndarray:
        """Convert an array to a NumPy array in host memory.

        Args:
            a: Array on this backend. On NumPy, any input accepted by ``numpy.asarray``.

        Returns:
            A NumPy array. CuPy arrays are copied to the host. On NumPy, ``numpy.asarray``
                reuses the input array when possible and allocates when conversion requires it.
        """
        if self.name == "cupy":
            host: np.ndarray = self.xp.asnumpy(a)
            return host
        return np.asarray(a)

    def synchronize(self) -> None:
        """Wait for queued work on the current GPU to finish.

        Does nothing on NumPy.
        """
        if self.name == "cupy":
            self.xp.cuda.runtime.deviceSynchronize()

    def free_memory(self) -> int:
        """Estimate the bytes available for new arrays.

        For NumPy, use available host memory capped by the process's memory cgroup.
        For CuPy, add free device memory to the reusable bytes in its default pool.

        Returns:
            Available bytes. On NumPy, 0 means the memory allowance is exhausted or
                memory information could not be read.
        """
        if self.name == "cupy":
            free, _total = self.xp.cuda.runtime.memGetInfo()
            return int(free) + int(self.xp.get_default_memory_pool().free_bytes())
        return host_available_bytes()

    def is_out_of_memory(self, exc: BaseException) -> bool:
        """Check whether an exception indicates an allocation failure.

        All ``MemoryError`` instances qualify. On CuPy, an exception also qualifies if
        its class hierarchy contains a recognized CuPy library error and its message
        contains an allocation-failure marker.

        Args:
            exc: Exception to classify.

        Returns:
            ``True`` for a recognized allocation failure; ``False`` otherwise.
        """
        if isinstance(exc, MemoryError):
            return True
        if self.name != "cupy":
            return False
        names = {c.__name__ for c in type(exc).__mro__
                 if c.__module__.split(".", 1)[0] in ("cupy", "cupy_backends")}
        if not names & _CUPY_LIBRARY_ERRORS:
            return False
        text = str(exc)
        return any(marker in text for marker in _OUT_OF_MEMORY_MARKERS)

    def is_host_out_of_memory(self, exc: BaseException) -> bool:
        """Identify a host allocation failure during GPU execution.

        Args:
            exc: Exception to classify.

        Returns:
            ``True`` on CuPy for a ``MemoryError`` whose class hierarchy contains no
                CuPy classes. Always ``False`` on NumPy.
        """
        if self.name != "cupy" or not isinstance(exc, MemoryError):
            return False
        return not any(c.__module__.split(".", 1)[0] in ("cupy", "cupy_backends")
                       for c in type(exc).__mro__)


def get_backend(device: str = "auto") -> Backend:
    """Select and initialize an array backend.

    Args:
        device: ``"auto"`` (default) uses a GPU if available, otherwise the CPU.
            ``"cpu"`` selects NumPy; ``"gpu"`` requires CuPy. Case and surrounding
            whitespace are ignored.

    Returns:
        A ``Backend`` for the selected device.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` if ``device`` is not one of ``DEVICES``.
        EngineError: ``ENGINE_NOT_BUILT`` if ``device="gpu"`` and CuPy cannot import,
            find a device or complete the computation probe correctly.
    """
    choice = check_device(device)
    if choice == "cpu":
        return _numpy_backend()
    if choice == "gpu":
        return _cupy_backend()
    try:
        return _cupy_backend()
    except EngineError as exc:
        _log.info("device='auto': using NumPy on the CPU, because %s", exc.reason)
        return _numpy_backend()


def check_device(device: str) -> str:
    """Validate and normalize a device choice without initializing a backend.

    Args:
        device: ``"auto"``, ``"cpu"`` or ``"gpu"``. Case and surrounding whitespace
            are ignored.

    Returns:
        The normalized device string.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` if ``device`` is not one of ``DEVICES``.
    """
    choice = device.strip().lower() if isinstance(device, str) else device
    if choice not in DEVICES:
        raise UsageError("USAGE_BAD_VALUE",
                         f"device {device!r} is not one of {', '.join(DEVICES)}",
                         hint="the device auto takes the GPU when CuPy can use one, else the "
                              "CPU")
    return choice


def _numpy_backend() -> Backend:
    """Create a CPU backend using NumPy.

    Returns:
        A ``Backend`` with ``xp=numpy``, ``name="numpy"`` and ``device="cpu"``.
    """
    return Backend(xp=np, name="numpy", device="cpu")


def _cupy_backend() -> Backend:
    """Initialize CuPy and check the current GPU with a computation probe.

    The probe performs elementwise arithmetic, a reduction and a transfer to the host.

    Returns:
        A ``Backend`` with ``xp=cupy``, ``name="cupy"`` and a device label of
            ``"cuda:<id> <name>"`` or ``"hip:<id> <name>"``.

    Raises:
        EngineError: ``ENGINE_NOT_BUILT`` if CuPy cannot import, find a device or
            complete the computation probe correctly.
    """
    try:
        import cupy  # the one cupy import in QhubSim-lite
    except Exception as exc:  # ImportError, or OSError from a missing CUDA / ROCm library
        raise EngineError("ENGINE_NOT_BUILT",
                          f"the GPU backend needs CuPy, which cannot be imported "
                          f"({_describe(exc)})", hint=_INSTALL_HINT) from exc
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:  # CUDARuntimeError: no driver, no device, driver too old
        raise EngineError("ENGINE_NOT_BUILT",
                          f"CuPy {cupy.__version__} sees no usable GPU ({_describe(exc)})",
                          hint=_NO_DEVICE_HINT) from exc
    if count < 1:
        raise EngineError("ENGINE_NOT_BUILT", f"CuPy {cupy.__version__} sees no GPU",
                          hint=_NO_DEVICE_HINT)
    try:
        dev_id = cupy.cuda.Device().id
        props = cupy.cuda.runtime.getDeviceProperties(dev_id)
        kind = "hip" if getattr(cupy.cuda.runtime, "is_hip", False) else "cuda"
        label = _text(props.get("name")) or _text(props.get("gcnArchName")) or "GPU"
        # One elementwise kernel, one reduction and a copy back: a CuPy whose runtime or
        # kernel compiler does not load fails here, not in the middle of a simulation.
        probe = float((cupy.arange(4, dtype=cupy.float32) * 2).sum())
    except Exception as exc:
        hint = _BUSY_HINT if "cudaErrorDevicesUnavailable" in str(exc) else _RUNTIME_HINT
        raise EngineError("ENGINE_NOT_BUILT",
                          f"CuPy {cupy.__version__} found a GPU but cannot run a kernel on "
                          f"it ({_describe(exc)})", hint=hint) from exc
    if probe != 12.0:
        raise EngineError("ENGINE_NOT_BUILT",
                          f"CuPy {cupy.__version__} computed 2*(0+1+2+3) = {probe} on the GPU",
                          hint=_RUNTIME_HINT)
    return Backend(xp=cupy, name="cupy", device=f"{kind}:{dev_id} {label}")


def _text(value: Any) -> str:
    """Decode a device property and strip NUL padding and spaces.

    Args:
        value: Device property, usually bytes, a string or ``None``.

    Returns:
        Stripped text, or ``""`` for ``None``. Bytes are decoded as UTF-8 with
            invalid sequences replaced.
    """
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return str(value).strip("\x00 ") if value is not None else ""


def _describe(exc: BaseException) -> str:
    """Extract a short description from an exception.

    Args:
        exc: Exception to describe.

    Returns:
        Text after ``Original error:`` if such a line exists. Otherwise, the
            exception type and first nonempty line that is not a separator made
            of ``=`` or ``-``. If no such line exists, just the exception type.
    """
    lines = [s.strip() for s in str(exc).splitlines()]
    lines = [s for s in lines if s and set(s) - set("=-")]
    for s in lines:
        if s.startswith("Original error:"):
            return s[len("Original error:"):].strip()
    return f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__


# ---------------------------------------------------------------- host memory

def host_available_bytes() -> int:
    """Estimate available host memory within the process's memory limit.

    Read Linux ``MemAvailable``, falling back to POSIX ``sysconf`` or Windows
    ``GlobalMemoryStatusEx``. If a memory cgroup limit is readable, cap the result
    by its remaining allowance, including limits inherited from parent cgroups.

    Returns:
        Available bytes. Returns 0 if the allowance is exhausted or no memory
            information is readable. If only the cgroup allowance is known,
            returns that allowance.
    """
    avail = _meminfo_available() or _sysconf_available() or _windows_available()
    room = _cgroup_headroom()
    if room is not None:
        avail = min(avail, room) if avail else room
    return int(avail or 0)


def _meminfo_available() -> int | None:
    """Read available memory from Linux ``/proc/meminfo``.

    Returns:
        ``MemAvailable`` in bytes, or ``None`` if the file or value cannot be read.
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _sysconf_available() -> int | None:
    """Read physical memory information through POSIX ``sysconf``.

    Returns:
        Free physical pages times page size, falling back to total physical
            memory. Returns ``None`` if neither value is available.
    """
    # SC_AVPHYS_PAGES is free pages (Linux, BSD); macOS has only the total, SC_PHYS_PAGES.
    for name in ("SC_AVPHYS_PAGES", "SC_PHYS_PAGES"):
        try:
            pages = os.sysconf(name)
            if pages > 0:
                return pages * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            continue
    return None


def _windows_available() -> int | None:
    """Read available physical memory on Windows.

    Returns:
        ``GlobalMemoryStatusEx``'s ``ullAvailPhys`` in bytes, or ``None`` on other
            platforms or when the call fails.
    """
    if sys.platform != "win32":
        return None
    import ctypes

    class _MemoryStatusEx(ctypes.Structure):
        """Fields passed to Windows ``GlobalMemoryStatusEx``.

        Matches the ``MEMORYSTATUSEX`` structure.
        """

        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def _read_int(path: str) -> int | None:
    """Read a nonnegative decimal integer from a cgroup file.

    Args:
        path: File to read, such as ``memory.max`` or ``memory.usage_in_bytes``.

    Returns:
        The integer, or ``None`` if the file cannot be read or contains a value
            such as ``max`` instead of digits.
    """
    try:
        with open(path, encoding="ascii") as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None  # cgroup v2 writes "max" for no limit


def _read_stat(path: str, key: str) -> int:
    """Read an integer field from a cgroup memory-statistics file.

    Args:
        path: Path to ``memory.stat``.
        key: Field name, such as ``inactive_file``.

    Returns:
        The field value, or 0 if the file, key or integer cannot be read.
    """
    try:
        with open(path, encoding="ascii") as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_headroom() -> int | None:
    """Find the smallest remaining memory allowance in the cgroup hierarchy.

    Subtract usage from each readable limit, treating inactive file cache as
    reclaimable. Supports cgroup v1 and v2.

    Returns:
        Remaining bytes, clamped to 0, or ``None`` if no usable limit is found.
    """
    try:
        with open("/proc/self/cgroup", encoding="ascii") as f:
            entries = f.read().splitlines()
    except OSError:
        return None
    best: int | None = None
    for entry in entries:
        parts = entry.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":  # cgroup v2 (unified)
            root, limit_f, usage_f = "/sys/fs/cgroup", "memory.max", "memory.current"
            stat_f, cache_key = "memory.stat", "inactive_file"
        elif "memory" in controllers.split(","):  # cgroup v1
            root, limit_f, usage_f = ("/sys/fs/cgroup/memory", "memory.limit_in_bytes",
                                      "memory.usage_in_bytes")
            stat_f, cache_key = "memory.stat", "total_inactive_file"
        else:
            continue
        rel = path.strip("/")
        while True:
            d = os.path.join(root, rel) if rel else root
            limit = _read_int(os.path.join(d, limit_f))
            usage = _read_int(os.path.join(d, usage_f))
            if limit is not None and usage is not None and limit < (1 << 60):
                used = max(usage - _read_stat(os.path.join(d, stat_f), cache_key), 0)
                room = max(limit - used, 0)
                best = room if best is None else min(best, room)
            if not rel:
                break
            rel = os.path.dirname(rel)
    return best


__all__ = ["DEVICES", "Backend", "check_device", "get_backend", "host_available_bytes"]
