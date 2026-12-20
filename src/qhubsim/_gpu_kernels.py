# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device kernels of the CuPy backend that the array operations do not express in one pass.

``StateBatch`` applies a gate with the array operations NumPy and CuPy share: a
transpose-copy and a matrix product, or slice arithmetic. On a GPU each of those is a full
pass over the state, and the product of a narrow gate runs far below the device's memory
bandwidth. The kernels here do the same arithmetic in one pass:

* ``apply_in_place``: a dense ``2^k x 2^k`` matrix on any k index bits, optionally under
  control bits and optionally one matrix per row, in place. A thread owns the 2^k amplitudes
  of one group, reads them, multiplies and writes them back, so there is no temporary and no
  change of layout.
* ``squared_norms``: per-row ``Σ |ψ|²`` accumulated in float64 with no temporary.

They are compiled by CuPy on first use (``cupy.RawKernel``, ``cupy.ReductionKernel``; NVRTC
on CUDA, hipRTC on ROCm) and kept in CuPy's kernel cache. ``usable`` compiles and checks
the narrowest kernel once per process; where that fails ``StateBatch`` keeps to the array
operations.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)

RAW_MAX_TARGETS = 5
"""Widest matrix (in qubits) ``apply_in_place`` is used for; a wider one goes by the matrix
product, which is faster from 6 qubits on (a thread's 2^k amplitudes no longer fit its
registers). Read at call time, so a test can set 0 to exercise the array operations on a
GPU."""

HIP_MAX_TARGETS = 4
"""The cap on ROCm devices: on an MI250X the kernel for 5 qubits is slower than the matrix
product (measured), which is the faster one there from 5 qubits on. Read at call time."""

MAX_FIXED_BITS = 10
"""Most control plus target bits of one ``apply_in_place`` call: their positions are packed
6 bits each into one 64-bit kernel argument."""

_BLOCK = 128
"""Threads per block of ``apply_in_place``."""

NORMS_MIN_ROWS = 64
"""``squared_norms`` is used from this many rows; below it the array expression (a temporary
and a sum) was the faster one in our measurements on a GH200: a shot-branching run of about
50 rows of 2^22 amplitudes took 0.21 s with the expression and 0.26 s with the reduction, one
of 897 rows of 2^20 amplitudes 0.92 s and 0.77 s."""

_SOURCE = r"""
extern "C" __global__
void qhubsim_apply(REAL* psi, const REAL* u, long long ngroups,
                   unsigned long long sorted_bits, unsigned long long target_bits,
                   int nfixed, long long cmask, int row_shift) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    // the group's first amplitude: g with a zero inserted at every fixed bit, lowest first
    long long base = g;
    for (int i = 0; i < nfixed; ++i) {
        int b = (int)((sorted_bits >> (6 * i)) & 63ULL);
        base = ((base >> b) << (b + 1)) | (base & ((1LL << b) - 1));
    }
    base |= cmask;
    long long off[D];
    off[0] = 0;
    for (int j = 1; j < D; ++j) {
        int i = 0;
        while (!((j >> i) & 1)) ++i;
        off[j] = off[j & (j - 1)] + (1LL << (int)((target_bits >> (6 * i)) & 63ULL));
    }
    const REAL* m = u;
    if (row_shift >= 0) m += (g >> row_shift) * (2LL * D * D);
    REAL vr[D], vi[D];
    for (int j = 0; j < D; ++j) {
        long long p = 2 * (base + off[j]);
        vr[j] = psi[p];
        vi[j] = psi[p + 1];
    }
    for (int i = 0; i < D; ++i) {
        REAL sr = 0, si = 0;
        const REAL* row = m + 2 * D * i;
        for (int j = 0; j < D; ++j) {
            REAL ur = row[2 * j], ui = row[2 * j + 1];
            sr += ur * vr[j] - ui * vi[j];
            si += ur * vi[j] + ui * vr[j];
        }
        long long p = 2 * (base + off[i]);
        psi[p] = sr;
        psi[p + 1] = si;
    }
}
"""

_kernels: dict[tuple[int, str], Any] = {}
_reductions: dict[int, Any] = {}
_usable: dict[int, bool] = {}


def _kernel(xp: Any, k: int, dtype: np.dtype[Any]) -> Any:
    """The compiled ``qhubsim_apply`` for k target bits and one amplitude dtype.

    Args:
        xp: The ``cupy`` module.
        k: The number of target bits, 1 to ``RAW_MAX_TARGETS``.
        dtype: The amplitude dtype, complex64 or complex128.

    Returns:
        The ``cupy.RawKernel``, compiled on its first launch.
    """
    real = "float" if dtype == np.complex64 else "double"
    key = (k, real)
    kern = _kernels.get(key)
    if kern is None:
        kern = xp.RawKernel(_SOURCE, "qhubsim_apply",
                            options=(f"-DD={1 << k}", f"-DREAL={real}"))
        _kernels[key] = kern
    return kern


def apply_in_place(xp: Any, data: Any, num_qubits: int, matrix: Any,
                   target_bits: Sequence[int], control_bits: Sequence[int] = (),
                   ctrl_state: int = 0, per_row: bool = False) -> None:
    """Multiply the amplitudes of every group of ``target_bits`` by ``matrix``, in place.

    Args:
        xp: The ``cupy`` module.
        data: The C-contiguous device array ``(rows, 2^num_qubits)`` of amplitudes.
        num_qubits: N, the index bits of a row.
        matrix: Device array in ``data``'s dtype, C-contiguous: ``(2^k, 2^k)``, or
            ``(rows, 2^k, 2^k)`` with ``per_row``; index bit i is ``target_bits[i]``.
        target_bits: k distinct index bits, k >= 1 (``max_targets`` says up to which k the
            kernel is the faster choice).
        control_bits: Distinct index bits, disjoint from the targets; the matrix is applied
            only where control i reads bit i of ``ctrl_state``.
        ctrl_state: The value the controls must read.
        per_row: Whether ``matrix`` holds one matrix per row.
    """
    k = len(target_bits)
    fixed = sorted([*control_bits, *target_bits])
    groups = int(data.size) >> len(fixed)
    packed_sorted = sum(b << (6 * i) for i, b in enumerate(fixed))
    packed_targets = sum(b << (6 * i) for i, b in enumerate(target_bits))
    cmask = sum(1 << b for i, b in enumerate(control_bits) if (ctrl_state >> i) & 1)
    row_shift = num_qubits - len(fixed) if per_row else -1
    _kernel(xp, k, data.dtype)(
        (-(-groups // _BLOCK),), (_BLOCK,),
        (data, matrix, np.int64(groups), np.uint64(packed_sorted), np.uint64(packed_targets),
         np.int32(len(fixed)), np.int64(cmask), np.int32(row_shift)))


def max_targets(xp: Any) -> int:
    """The widest matrix, in qubits, that goes by ``apply_in_place`` on the current device.

    Args:
        xp: The ``cupy`` module.

    Returns:
        ``RAW_MAX_TARGETS``, on a ROCm device capped at ``HIP_MAX_TARGETS``; 0 when
        ``RAW_MAX_TARGETS`` is 0 (the kernels switched off).
    """
    if getattr(xp.cuda.runtime, "is_hip", False):
        return min(RAW_MAX_TARGETS, HIP_MAX_TARGETS)
    return RAW_MAX_TARGETS


def squared_norms(xp: Any, a: Any) -> Any:
    """Per-row ``Σ |a|²`` accumulated in float64, without a temporary.

    Args:
        xp: The ``cupy`` module.
        a: A device array of complex amplitudes whose axis 0 is the row; any strides.

    Returns:
        A device float64 array of shape ``(a.shape[0],)``.
    """
    dev = int(xp.cuda.Device().id)
    red = _reductions.get(dev)
    if red is None:
        red = xp.ReductionKernel(
            "T x", "float64 y",
            "(double)x.real() * (double)x.real() + (double)x.imag() * (double)x.imag()",
            "a + b", "y = a", "0", "qhubsim_sqnorm")
        _reductions[dev] = red
    if a.ndim == 1:
        return red(a.reshape(a.shape[0], 1), axis=1)
    return red(a, axis=tuple(range(1, a.ndim)))


def usable(xp: Any) -> bool:
    """Whether the kernels compile and compute correctly on the current device.

    Checked once per process and device: a Hadamard on one qubit of a 3-qubit state and its
    squared norm. A failure (no kernel compiler, an unsupported device) is logged once and
    ``StateBatch`` then keeps to the array operations.

    Args:
        xp: The ``cupy`` module.

    Returns:
        ``True`` when the kernels can be used.
    """
    dev = int(xp.cuda.Device().id)
    ok = _usable.get(dev)
    if ok is None:
        try:
            psi = xp.zeros((1, 8), dtype=np.complex64)
            psi[0, 0] = 1
            h = (np.array([[1, 1], [1, -1]]) / np.sqrt(2)).astype(np.complex64)
            apply_in_place(xp, psi, 3, xp.asarray(h), [1])
            got = xp.asnumpy(psi[0])
            want = np.zeros(8, dtype=np.complex64)
            want[0] = want[2] = 1 / np.sqrt(2)
            norm = float(squared_norms(xp, psi)[0])
            ok = bool(np.allclose(got, want, atol=1e-6) and abs(norm - 1) < 1e-6)
            if not ok:
                _log.warning("the device kernels computed a wrong result; using array "
                             "operations instead")
        except Exception as exc:  # a compiler or runtime CuPy cannot use here
            _log.warning("the device kernels are unavailable (%s: %s); using array "
                         "operations instead", type(exc).__name__, str(exc).splitlines()[0]
                         if str(exc) else "")
            ok = False
        _usable[dev] = ok
    return ok


__all__ = ["HIP_MAX_TARGETS", "MAX_FIXED_BITS", "NORMS_MIN_ROWS", "RAW_MAX_TARGETS",
           "apply_in_place", "max_targets", "squared_norms", "usable"]
