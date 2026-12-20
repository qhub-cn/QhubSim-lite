# SPDX-License-Identifier: AGPL-3.0-or-later
"""Backend selection (NumPy / CuPy) and the typed error families."""

from __future__ import annotations

import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from qhubsim.backend import Backend, get_backend
from qhubsim.engine import RunOptions, run
from qhubsim.errors import (
    CODES,
    FAMILY_EXIT,
    CircuitError,
    EngineError,
    InternalError,
    QhubSimError,
    ResourceError,
    UsageError,
)
from qhubsim.qasm3 import parse
from qhubsim.state import StateBatch


def test_cpu_backend() -> None:
    b = get_backend("cpu")
    assert b.name == "numpy"
    assert b.xp is np
    assert b.device == "cpu"
    assert b.free_memory() > 0
    b.synchronize()  # a no-op on NumPy; must not raise


def test_roundtrip(backend: Backend) -> None:
    host = backend.to_host(backend.xp.arange(4))
    assert isinstance(host, np.ndarray)
    np.testing.assert_array_equal(host, np.arange(4))


def test_device_report(backend: Backend) -> None:
    if backend.name == "numpy":
        assert backend.device == "cpu"
    else:
        assert backend.name == "cupy"
        assert backend.device.split(":", 1)[0] in ("cuda", "hip")
    backend.synchronize()
    assert backend.free_memory() > 0


def test_gpu_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # A None entry in sys.modules makes `import cupy` raise ImportError, whether or not
    # CuPy is installed or was imported earlier in this session.
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(EngineError) as info:
        get_backend("gpu")
    assert info.value.code == "ENGINE_NOT_BUILT"
    assert info.value.exit_code == 5
    assert get_backend("auto").name == "numpy"


def test_bad_device_is_usage_error() -> None:
    with pytest.raises(UsageError) as info:
        get_backend("tpu")
    assert info.value.code == "USAGE_BAD_VALUE"
    assert "tpu" in info.value.reason


@pytest.mark.parametrize(
    ("cls", "code", "exit_code"),
    [
        (UsageError, "USAGE_BAD_VALUE", 2),
        (EngineError, "ENGINE_NOT_BUILT", 5),
        (InternalError, "INTERNAL_INVARIANT", 6),
        (CircuitError, "CIRCUIT_SYNTAX", 7),
        (ResourceError, "RESOURCE_MEMORY_INFEASIBLE", 8),
        (InternalError, "INTERNAL_UNCAUGHT", 1),
    ],
)
def test_error_exit_codes(cls: type[QhubSimError], code: str, exit_code: int) -> None:
    err = cls(code, "the reason", loc="x.qasm:3:5")
    assert isinstance(err, QhubSimError)
    assert err.exit_code == exit_code
    assert err.code == code
    assert err.code_str == "E_" + code
    assert err.reason == "the reason"
    assert err.loc == "x.qasm:3:5"
    assert str(err) == "the reason (at x.qasm:3:5)"
    # no hint at the throw site -> the table's default; an explicit hint wins
    assert cls(code, "r").hint == CODES[code].hint
    assert cls(code, "r", hint="do this").hint == "do this"


def test_require_gpu_fails_instead_of_skipping(pytester: pytest.Pytester,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    # The GPU lanes rely on this: with QHUBSIM_REQUIRE_GPU=1 an unusable CuPy must be an
    # error, never a skip that leaves the lane green with no GPU case executed. The real
    # conftest runs in a subprocess whose test module makes `import cupy` fail.
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(test_inner="""
        import sys
        sys.modules["cupy"] = None

        def test_uses_backend(backend):
            assert backend.name in ("numpy", "cupy")
    """)
    monkeypatch.setenv("QHUBSIM_REQUIRE_GPU", "0")
    pytester.runpytest_subprocess().assert_outcomes(passed=2, skipped=2)
    monkeypatch.setenv("QHUBSIM_REQUIRE_GPU", "1")
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=2, errors=2)
    result.stdout.fnmatch_lines(["*QHUBSIM_REQUIRE_GPU=1 but the cupy backend is unusable*"])


def test_error_code_must_match_family() -> None:
    with pytest.raises(InternalError):
        CircuitError("ENGINE_NOT_BUILT", "a code of another family")
    with pytest.raises(InternalError):
        UsageError("USAGE_NO_SUCH_CODE", "a code that is not in the table")


# ---------------------------------------------------------------- allocation failures

@dataclass(frozen=True)
class _FakeGpu(Backend):
    """NumPy arrays under the backend name ``cupy``: what ``is_out_of_memory`` and the
    engine see of a GPU, with no GPU."""

    def free_memory(self) -> int:
        return 1 << 34

    def synchronize(self) -> None:
        pass

    def to_host(self, a: Any) -> np.ndarray:
        return np.asarray(a)


def _cupy_error(name: str, module: str, message: str) -> Exception:
    """An exception of a class named and placed as CuPy's own (``cupy_backends...``)."""
    return type(name, (RuntimeError,), {"__module__": module})(message)


_BLAS = "cupy_backends.cuda.libs.cublas"
_RUNTIME = "cupy_backends.cuda.api.runtime"


def test_out_of_memory_predicate() -> None:
    cpu, gpu = get_backend("cpu"), _FakeGpu(xp=np, name="cupy", device="fake:0")
    oom = [_cupy_error("CUBLASError", _BLAS, "CUBLAS_STATUS_ALLOC_FAILED"),
           _cupy_error("CUDARuntimeError", _RUNTIME, "cudaErrorMemoryAllocation: out of memory"),
           _cupy_error("CUDARuntimeError", _RUNTIME, "hipErrorOutOfMemory: out of memory"),
           _cupy_error("CURANDError", "cupy_backends.cuda.libs.curand",
                       "CURAND_STATUS_ALLOCATION_FAILED")]
    assert cpu.is_out_of_memory(MemoryError()) and gpu.is_out_of_memory(MemoryError())
    assert all(gpu.is_out_of_memory(e) for e in oom)
    assert not any(cpu.is_out_of_memory(e) for e in oom)          # NumPy raises none of them
    assert not gpu.is_out_of_memory(_cupy_error("CUBLASError", _BLAS,
                                                "CUBLAS_STATUS_EXECUTION_FAILED"))
    assert not gpu.is_out_of_memory(_cupy_error("CUBLASError", "mylib", "ALLOC_FAILED"))
    assert not gpu.is_out_of_memory(ValueError("out of memory"))


def test_an_allocation_failure_in_a_kernel_is_a_resource_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel raising CuPy's BLAS allocation failure: run() reports RESOURCE_ALLOC_FAILED,
    and the traceback it keeps as the cause no longer holds the failed frames' arrays. Any
    other library error passes through unchanged."""
    gpu = _FakeGpu(xp=np, name="cupy", device="fake:0")
    circuit = parse('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[3] c;\n'
                    "h q;\nccx q[0], q[1], q[2];\nc = measure q;\n")
    held: list[weakref.ref] = []

    def failing(self, u, qubits, upcoming=()):
        big = np.zeros(1 << 12)               # a local of the failed frame
        held.append(weakref.ref(big))
        raise _cupy_error("CUBLASError", _BLAS, "CUBLAS_STATUS_ALLOC_FAILED")

    monkeypatch.setattr(StateBatch, "apply_dense", failing)
    with pytest.raises(ResourceError) as info:
        run(circuit, RunOptions(shots=10, fusion=3), gpu)
    assert info.value.code == "RESOURCE_ALLOC_FAILED" and info.value.exit_code == 8
    assert "CUBLAS_STATUS_ALLOC_FAILED" in info.value.reason
    assert type(info.value.__cause__).__name__ == "CUBLASError"
    assert len(held) == 1 and held[0]() is None    # the frames were cleared

    def broken(self, u, qubits, upcoming=()):
        raise _cupy_error("CUBLASError", _BLAS, "CUBLAS_STATUS_EXECUTION_FAILED")

    monkeypatch.setattr(StateBatch, "apply_dense", broken)
    with pytest.raises(RuntimeError, match="EXECUTION_FAILED") as passed:
        run(circuit, RunOptions(shots=10, fusion=3), gpu)
    assert type(passed.value).__name__ == "CUBLASError"      # the library's own, unchanged


# ---------------------------------------------------------------- real CuPy

def test_real_cupy_errors_are_classified(gpu_backend: Backend) -> None:
    """CuPy's own exception classes, not look-alikes: the pool's OutOfMemoryError, the
    runtime's allocation failure (cudaErrorMemoryAllocation / hipErrorOutOfMemory, status
    2 on both) and the BLAS status whose name says ALLOC_FAILED are allocation failures of
    the device; an invalid value and EXECUTION_FAILED are not."""
    cupy = gpu_backend.xp
    runtime = cupy.cuda.runtime                   # cupy_backends.cuda.api.runtime
    cublas = cupy.cuda.cublas                     # cupy_backends.cuda.libs.cublas

    oom = cupy.cuda.memory.OutOfMemoryError(1 << 40, 0)
    assert gpu_backend.is_out_of_memory(oom) and not gpu_backend.is_host_out_of_memory(oom)
    alloc = runtime.CUDARuntimeError(2)
    assert "out of memory" in str(alloc) and gpu_backend.is_out_of_memory(alloc), str(alloc)
    assert not gpu_backend.is_out_of_memory(runtime.CUDARuntimeError(1)), \
        str(runtime.CUDARuntimeError(1))
    blas = {}
    for status in range(32):           # the statuses the library defines; others are no key
        try:
            e = cublas.CUBLASError(status)
        except KeyError:
            continue
        blas[str(e)] = e
    failed = [e for text, e in blas.items() if "ALLOC_FAILED" in text]
    assert len(failed) == 1, sorted(blas)
    assert gpu_backend.is_out_of_memory(failed[0])
    assert not any(gpu_backend.is_out_of_memory(e) for text, e in blas.items()
                   if "EXECUTION_FAILED" in text or "INVALID_VALUE" in text)


def test_a_real_device_out_of_memory_is_resource_alloc_failed(
        gpu_backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard bypassed (free_memory reports 64 GiB) and CuPy's pool capped at 16 MiB,
    below a 24-qubit state's 128 MiB: the allocation fails for real in CuPy, and the run
    reports RESOURCE_ALLOC_FAILED with CuPy's OutOfMemoryError as the cause."""
    from qhubsim import simulate

    cupy = gpu_backend.xp
    pool = cupy.get_default_memory_pool()
    monkeypatch.setattr(Backend, "free_memory", lambda self: 64 << 30)
    gpu_backend.synchronize()
    pool.free_all_blocks()
    pool.set_limit(size=int(pool.used_bytes()) + (16 << 20))
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[24] q;\nbit[24] c;\n'
            "h q;\nc = measure q;\n")
    try:
        with pytest.raises(ResourceError) as info:
            simulate(text, device="gpu", method="statevector", shots=10)
    finally:
        pool.set_limit(size=0)
        pool.free_all_blocks()
    assert info.value.code == "RESOURCE_ALLOC_FAILED" and info.value.exit_code == 8
    cause = info.value.__cause__
    assert type(cause).__name__ == "OutOfMemoryError", repr(cause)
    assert type(cause).__module__.startswith("cupy"), type(cause).__module__
    res = simulate(text, device="gpu", method="statevector", shots=10)   # the pool is back
    assert sum(res.counts.values()) == 10


def test_free_memory_counts_the_pool_blocks(gpu_backend: Backend) -> None:
    """free_memory on CuPy is the device's free memory plus what the pool holds free: a
    64 MiB block freed into the pool stays counted as free."""
    cupy = gpu_backend.xp
    pool = cupy.get_default_memory_pool()
    gpu_backend.synchronize()
    pool.free_all_blocks()
    a = cupy.zeros(8 << 20, dtype=cupy.float64)                 # 64 MiB
    del a
    gpu_backend.synchronize()
    assert pool.free_bytes() >= 64 << 20
    device_free, _ = cupy.cuda.runtime.memGetInfo()
    assert gpu_backend.free_memory() >= device_free + (64 << 20)
    pool.free_all_blocks()


def test_a_host_allocation_failure_on_the_gpu_backend_names_the_host(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain MemoryError on the CuPy backend is the host's (the state copied back, a
    host-side table): RESOURCE_ALLOC_FAILED says the host ran out; CuPy's own
    OutOfMemoryError, a MemoryError too, says the GPU did. NumPy's device is the host."""
    gpu = _FakeGpu(xp=np, name="cupy", device="fake:0")
    cupy_oom = type("OutOfMemoryError", (MemoryError,), {"__module__": "cupy.cuda.memory"})
    assert gpu.is_host_out_of_memory(MemoryError()) and not gpu.is_host_out_of_memory(cupy_oom())
    assert not get_backend("cpu").is_host_out_of_memory(MemoryError())
    circuit = parse('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[3] c;\n'
                    "h q;\nccx q[0], q[1], q[2];\nc = measure q;\n")
    for error, says in ((MemoryError("host"), "the host ran out of memory during the "
                         "state_vector route on the cupy backend on fake:0"),
                        (cupy_oom("device"), "the cupy backend on fake:0 ran out of memory "
                         "during the state_vector route")):
        def failing(self, u, qubits, upcoming=(), error=error):
            raise error

        monkeypatch.setattr(StateBatch, "apply_dense", failing)
        with pytest.raises(ResourceError) as info:
            run(circuit, RunOptions(shots=10, fusion=3, method="statevector"), gpu)
        assert info.value.code == "RESOURCE_ALLOC_FAILED"
        assert info.value.reason.startswith(says), info.value.reason


def test_hints_are_worded_for_both_the_api_and_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hints name settings in words ("single precision", "the CPU backend"), not as Python
    keyword arguments, since the CLI prints them too."""
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(EngineError) as no_gpu:
        get_backend("gpu")
    with pytest.raises(UsageError) as bad_device:
        get_backend("tpu")
    gpu = _FakeGpu(xp=np, name="cupy", device="fake:0", )
    monkeypatch.setattr(_FakeGpu, "free_memory", lambda self: 100)
    with pytest.raises(ResourceError) as too_big:
        run(parse("OPENQASM 3.0;\nqubit[4] q;\nbit[4] c;\nc = measure q;\n"),
            RunOptions(precision="double", method="statevector"), gpu)
    with pytest.raises(UsageError) as bad_precision:
        StateBatch(get_backend("cpu"), 2, precision="half")
    hints = [no_gpu.value.hint, bad_device.value.hint, too_big.value.hint,
             bad_precision.value.hint, CODES["RESOURCE_MEMORY_INFEASIBLE"].hint]
    assert all("=" not in h for h in hints), hints
    assert "the CPU backend" in no_gpu.value.hint
    assert "single precision" in too_big.value.hint and "the CPU backend" in too_big.value.hint
    assert "the CPU backend" in CODES["RESOURCE_MEMORY_INFEASIBLE"].hint
    # the method refusals name the method in words too
    import qhubsim.density as density
    from qhubsim.noise import Channel

    head = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\n'
    feedback = head + "h q[0];\nc[0] = measure q[0];\nif (c[0]) x q[1];\nc[1] = measure q[1];\n"
    method_hints = []
    for text, opts in ((feedback, RunOptions(method="density_matrix")),
                       (feedback.replace("x q[1];", "t q[1];"),
                        RunOptions(method="density_matrix")),
                       (head + "t q[0];\nc = measure q;\n", RunOptions(method="stabilizer")),
                       (head + "h q[0];\n", RunOptions(method="density_matrix",
                                                        return_statevector=True)),
                       (head + "h q[0];\n", RunOptions(method="stabilizer",
                                                        return_statevector=True))):
        with pytest.raises(EngineError) as exc:
            run(parse(text), opts, "cpu")
        method_hints.append(exc.value.hint)
    with pytest.raises(ResourceError) as dm_too_big:
        run(parse(head + "h q[0];\nc = measure q;\n"), RunOptions(method="density_matrix"), gpu)
    with pytest.raises(EngineError) as wide:
        density.lower_channel(Channel("kraus", 4, "kraus", None, [np.eye(16)]), (0, 1, 2, 3), 5)
    method_hints += [dm_too_big.value.hint, wide.value.hint]
    assert all("=" not in h for h in method_hints), method_hints
    assert all("the statevector method" in h for h in method_hints), method_hints
    assert "the auto method" in method_hints[0]


def test_every_code_belongs_to_a_family_with_a_class() -> None:
    families = {cls._FAMILY: cls for cls in (UsageError, EngineError, InternalError,
                                             CircuitError, ResourceError)}
    assert set(FAMILY_EXIT) == set(families)
    for code, info in CODES.items():
        assert families[info.family](code, "r").code == code
