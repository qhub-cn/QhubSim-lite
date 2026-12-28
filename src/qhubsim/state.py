# SPDX-License-Identifier: AGPL-3.0-or-later
"""StateBatch: a batch of state vectors and the kernels that apply gates to it.

This is the one array code path of QhubSim-lite. Every method takes its array module from
``backend.xp`` (NumPy or CuPy) and is written with operations both provide; host matrices
(NumPy complex128) are cast to the state dtype and moved with ``xp.asarray``. Each backend
then runs the passes over the state its own way:

* **NumPy** cuts every single-core pass (a transpose-copy, slice arithmetic, a broadcast
  multiply, the squared norms) into disjoint pieces for the thread pool of
  ``qhubsim._threads``; matrix products stay with the BLAS's threads. A dense apply writes
  its transpose-copy and its product into a spare array of the state's size that the batch
  keeps between applies (``_spare``), so a run of gates allocates nothing.
* **CuPy** applies a matrix of up to ``_gpu_kernels.max_targets`` qubits (5 on CUDA, 4 on
  ROCm) by one in-place device kernel on the bits the qubits are on (``_gpu_kernels``): no
  transpose-copy, no temporary, no change of layout. Wider matrices, and every matrix
  where the kernels cannot be compiled, go by the array operations described below.

Layout
------
A batch holds ``rows`` state vectors of ``N`` qubits as one C-ordered array, conceptually
``(rows,) + (2,)*N`` with axis 0 the row. A physical bit of a row's flat index need not hold
the logical qubit of the same number: the *axis map* records, for every logical qubit, the
bit (equivalently the axis) that holds it, so a dense gate can leave its target axes where
its GEMM put them instead of transposing back. Every method takes logical qubit numbers;
the map is resolved only where amplitudes are read in logical order
(``StateBatch.probabilities``, ``StateBatch.statevector``), with one transpose.

The array is held flat, shape ``(rows, 2^N)``: the same memory as the rank-(N+1) tensor, but
each kernel reshapes it to a view that splits out only the axes it touches (rank at most
2k + 2 for k qubits). NumPy 1.26 and CuPy 13 cap an array's rank at 32, so a literal
rank-(N+1) array would cap N at 31.

Kernels and their memory
------------------------

.. list-table::
   :widths: 25 75

   * - ``apply_diagonal``
     - in-place broadcast multiply by the diagonal laid onto the target axes.
   * - ``apply_controlled``
     - slice views fix the control axes; a 1-2 qubit target unitary is applied by combining the
       target slices in place, skipping zero entries (an X or SWAP is a copy, a phase a scale); a
       wider one by a GEMM on the controlled sub-block only. No full-state copy.
   * - ``apply_dense``
     - move the target axes to the bottom (one transpose-copy, skipped when they are there
       already in matrix order), one GEMM with ``u.T``, keep the new layout in the axis map.
   * - ``apply_per_row``
     - as ``apply_dense``, with a batched GEMM: row r gets ``us[r]``; a few rows at a time, each
       pass copying its rows in the new layout and writing the product back over them, so on four
       rows or more no state-sized array is requested (a pass is one row below that).
   * - ``scale_rows``
     - a per-row diagonal on the rows given, in place (a full in-place pass when they are many,
       else gathered, scaled and scattered back).
   * - ``permute_rows``
     - a per-row operator with one non-zero per row and column (a Pauli, a permutation, a Kraus
       jump) on the rows given: slice copies and per-row factors, no GEMM; gathered a few rows at
       a time, in place on all rows.
   * - ``measure``
     - one shot per row: each qubit's two half-state weights, then the row scaled onto the value
       it drew, in place.
   * - ``collapse``, ``reset``
     - project each row onto the outcome given for it, in place; ``reset`` then moves the kept
       half into the qubit's 0 half.
   * - ``split_rows``, ``extend``
     - move rows out into a batch of their own / append other batches' rows (brought to this
       batch's layout first): one gather / concatenation.
   * - ``apply_pair_trace_mix``
     - for a vectorised density matrix: the slices where k qubits read what their k partners
       read, summed into one temporary of a slice's size, the state scaled in place and the sum
       added back (depolarizing noise).
   * - ``diagonal_probabilities``
     - a density matrix's diagonal, read through a view of its row.

Each holds at most one state-sized temporary at a time (on NumPy the spare array is that
temporary: a kernel that needs another releases it first). The three row-subset kernels above
(``apply_per_row``, ``scale_rows``, ``permute_rows``) hold less: a pass takes at most a quarter
of the rows (one row when there are fewer than four), so in a batch of four rows or more their
temporaries come to at most half the state.

Probabilities are accumulated in float64 (``prob_one``, ``collapse``, ``measure``,
``norms_after``), so a single-precision state does not lose small probabilities in the sum.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import pairwise
from types import MappingProxyType
from typing import Any

import numpy as np

from . import _gpu_kernels as _gk
from . import _threads
from .backend import Backend
from .errors import UsageError, invariant

PRECISIONS: Mapping[str, type] = MappingProxyType({"single": np.complex64,
                                                   "double": np.complex128})
"""The amplitude dtype of each precision name, read-only.

``"single"`` is ``numpy.complex64`` and ``"double"`` is ``numpy.complex128``.
"""

_MAX_RANK = 32
"""Largest array rank NumPy 1.26 (``NPY_MAXDIMS``) and CuPy 13 (``MAX_NDIM``) accept; NumPy 2
and CuPy 14 allow 64."""

_SLICE_MAX_TARGETS = 2
"""``apply_controlled`` combines target slices for up to this many targets, beyond by GEMM."""

_MAX_GEMM_ROWS = 1 << 30
"""Most rows (the dimension before the target one) of one matrix product: cuBLAS and hipBLAS
take 32-bit dimensions, and a 1-qubit product at N = 32 has 2^31 rows. A taller product is
split by ``_matmul`` into products of at most this many rows. Read at call time, so a
test can lower it."""


def _index(value: Any, what: str) -> int:
    """Convert an integer argument, refusing anything that is not an integer.

    Args:
        value: The argument a kernel was given.
        what: The kernel and argument, for the error message.

    Returns:
        ``operator.index(value)``.

    Raises:
        InternalError: ``value`` is not an integer (``INTERNAL_INVARIANT``).
    """
    try:
        return operator.index(value)
    except TypeError as exc:
        raise invariant(f"{what} {value!r} is not an integer") from exc


def _matmul(xp: Any, x: Any, u: Any, out: Any = None) -> Any:
    """``x @ u``, as products of at most ``_MAX_GEMM_ROWS`` rows each.

    Up to ``_MAX_GEMM_ROWS`` rows ``m`` it is one (batched) product. A taller one is split
    along ``m`` into products of at most that many rows, batch entry by batch entry, each
    written straight into its contiguous slice of the one output array: no temporary beyond
    the output.

    Args:
        xp: The array module, ``numpy`` or ``cupy``.
        x: The left operand, C-contiguous, shape ``(m, d)`` or ``(rows, m, d)``.
        u: The right operand, shape ``(d, d')`` or ``(rows, d, d')``.
        out: A C-contiguous array of the result's shape that does not overlap ``x``, to
            write the product into; None for a new array.

    Returns:
        The product, of shape ``x.shape[:-1] + (d',)``: ``out`` when given.
    """
    m = x.shape[-2]
    if m <= _MAX_GEMM_ROWS:
        return xp.matmul(x, u) if out is None else xp.matmul(x, u, out=out)
    if out is None:
        out = xp.empty((*x.shape[:-1], u.shape[-1]), dtype=x.dtype)
    for lead in np.ndindex(*x.shape[:-2]):          # () once for a 2-D x
        ul = u[lead] if u.ndim > 2 else u
        for a in range(0, m, _MAX_GEMM_ROWS):
            b = min(m, a + _MAX_GEMM_ROWS)
            xp.matmul(x[lead][a:b], ul, out=out[lead][a:b])
    return out


_GATHER_SHARE = 4
"""The row-subset kernels (``apply_per_row``, ``scale_rows``, ``permute_rows``) work on at most
``rows // _GATHER_SHARE`` rows per pass (at least one): a pass's copies of its rows (two for
``permute_rows``: the rows gathered and their new values) are then at most half the state."""

_FULL_PASS_SHARE = 3
"""``scale_rows`` given at least a ``1/_FULL_PASS_SHARE`` share of the rows multiplies every
row in one in-place pass, the others by 1 (which changes no amplitude): a pass reads and
writes the state once, while gathering, scaling and scattering a third of the rows moves
about as much."""


def _matmul_into(xp: Any, x: Any, u: Any, out: Any) -> None:
    """``out[...] = x @ u`` for batched operands, ``out`` not overlapping ``x``.

    Up to ``_MAX_GEMM_ROWS`` rows ``m`` it is one batched product; a taller one goes batch
    entry by batch entry in products of at most that many rows, as ``_matmul``.

    Args:
        xp: The array module, ``numpy`` or ``cupy``.
        x: The left operand, C-contiguous, shape ``(rows, m, d)``.
        u: The per-row right operands, shape ``(rows, d, d')``.
        out: The C-contiguous destination, shape ``(rows, m, d')``; overwritten.
    """
    m = x.shape[-2]
    if m <= _MAX_GEMM_ROWS:
        xp.matmul(x, u, out=out)
        return
    for r in range(x.shape[0]):
        for a in range(0, m, _MAX_GEMM_ROWS):
            b = min(m, a + _MAX_GEMM_ROWS)
            xp.matmul(x[r][a:b], u[r], out=out[r][a:b])


def _split_shape(rows: int, num_qubits: int, bits: Sequence[int]
                 ) -> tuple[tuple[int, ...], dict[int, int]]:
    """The shape ``StateBatch._split`` views a ``(rows, 2^N)`` array as, and each bit's axis.

    Each of ``bits`` becomes an axis of length 2, and the bits between them are merged into
    one axis per gap, so the rank is at most ``2 len(bits) + 2``.

    Args:
        rows: The length of axis 0.
        num_qubits: N, the number of index bits.
        bits: Distinct physical bits in ``[0, N)``, any order.

    Returns:
        ``(shape, axis)``: the view's shape, rows first and then the most significant bits;
        and ``axis[b]``, the axis that holds bit ``b``.
    """
    shape = [rows]
    axis: dict[int, int] = {}
    above = num_qubits
    for b in sorted(bits, reverse=True):
        if above - b - 1 > 0:
            shape.append(1 << (above - b - 1))
        axis[b] = len(shape)
        shape.append(2)
        above = b
    if above > 0:
        shape.append(1 << above)
    return tuple(shape), axis


def _bottom_layout(n: int, targets: Sequence[int]) -> tuple[int, ...]:
    """The layout a dense apply moves to: ``targets[i]`` at physical bit i, the others above.

    ``targets[i]`` goes to physical bit i (the GEMM's matrix index bit i) and every other
    qubit above them in ascending logical order.

    Putting the other qubits back in logical order, rather than keeping their previous
    order, costs nothing extra (it is the same one transpose) and bounds every later
    transpose: from one such layout to another, or to the logical order, the rank is at
    most 2(k + k') + 1 for blocks of k and k' qubits, whatever N is.

    Args:
        n: The number of qubits.
        targets: Distinct logical qubits in ``[0, n)``.

    Returns:
        ``pos``, with ``pos[q]`` the physical bit of logical qubit q.
    """
    pos = [-1] * n
    for i, q in enumerate(targets):
        pos[q] = i
    nxt = len(targets)
    for q in range(n):
        if pos[q] < 0:
            pos[q] = nxt
            nxt += 1
    return tuple(pos)


def _paired_layout(n: int, bottom: Sequence[int], top: Sequence[int]) -> tuple[int, ...]:
    """A layout with one block's qubits at the bottom and the next block's at the top.

    ``bottom[i]`` goes to physical bit i and ``top[i]`` to bit ``n - len(top) + i``; every
    other qubit lies between them in ascending logical order. One transpose-copy then
    serves two matrix products: ``x @ u.T`` on the bottom bits and ``u @ x`` on the top ones.

    Args:
        n: The number of qubits.
        bottom: Distinct logical qubits.
        top: Distinct logical qubits, none of them in ``bottom``.

    Returns:
        ``pos``, with ``pos[q]`` the physical bit of logical qubit q.
    """
    pos = [-1] * n
    for i, q in enumerate(bottom):
        pos[q] = i
    for i, q in enumerate(top):
        pos[q] = n - len(top) + i
    nxt = len(bottom)
    for q in range(n):
        if pos[q] < 0:
            pos[q] = nxt
            nxt += 1
    return tuple(pos)


def _reordered(m: np.ndarray, offsets: Sequence[int]) -> np.ndarray:
    """A matrix with its index bits moved: bit i of ``m`` becomes bit ``offsets[i]``.

    Args:
        m: A ``(2^k, 2^k)`` matrix.
        offsets: A permutation of ``range(k)``.

    Returns:
        The reordered matrix (``m`` itself when ``offsets`` is the identity).
    """
    k = len(offsets)
    if all(o == i for i, o in enumerate(offsets)):
        return m
    perm = [0] * k
    for i, o in enumerate(offsets):
        perm[k - 1 - o] = k - 1 - i       # axis a of a (2,)*k index holds bit k - 1 - a
    t = m.reshape((2,) * (2 * k)).transpose(perm + [k + p for p in perm])
    return np.ascontiguousarray(t).reshape(1 << k, 1 << k)


def _transpose_plan(src: Sequence[int], dst: Sequence[int]
                    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """How to turn a flat 2^n index in layout ``src`` into layout ``dst`` with one transpose.

    ``src[q]`` / ``dst[q]`` is the physical bit of logical qubit q. Bits that stay adjacent
    and in order are merged into one axis, so the rank is the number of such runs.

    Args:
        src: The layout the data is in.
        dst: The layout wanted, over the same qubits.

    Returns:
        ``(shape, perm)``: view the source as ``shape`` (most significant axis first) and
        transpose it by ``perm`` to read the destination in C order; ``None`` when the two
        layouts are the same.
    """
    n = len(src)
    if tuple(src) == tuple(dst):
        return None
    qubit_at = [0] * n
    for q, b in enumerate(dst):
        qubit_at[b] = q
    from_bit = [src[qubit_at[j]] for j in range(n)]   # destination bit j <- source bit
    runs: list[tuple[int, int]] = []                  # (lowest source bit, length), from the top
    j = n - 1
    while j >= 0:
        top = from_bit[j]
        length = 1
        while j - length >= 0 and from_bit[j - length] == top - length:
            length += 1
        runs.append((top - length + 1, length))
        j -= length
    by_source = sorted(range(len(runs)), key=lambda r: -runs[r][0])
    shape = tuple(1 << runs[r][1] for r in by_source)
    axis_of = {r: i for i, r in enumerate(by_source)}
    return shape, tuple(axis_of[r] for r in range(len(runs)))


def _layout_steps(src: Sequence[int], dst: Sequence[int]
                  ) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The ``(shape, perm)`` transposes that take layout ``src`` to ``dst``, in order.

    No step when the layouts agree; one when its rank (plus the row axis) is within
    ``_MAX_RANK``; otherwise two, through the logical order, each of rank at most
    2k + 2 for the k-qubit bottom block on its side (two blocks of 8+ qubits in a row).
    The caller applies them one at a time, releasing each source before the next copy.

    Args:
        src: The layout the data is in (``src[q]`` the physical bit of qubit q).
        dst: The layout wanted.

    Returns:
        Zero, one or two ``(shape, perm)`` steps of ``_transpose_plan``.

    Raises:
        InternalError: A step through the logical order still exceeds ``_MAX_RANK``
            (``INTERNAL_INVARIANT``).
    """
    plan = _transpose_plan(src, dst)
    if plan is None:
        return []
    if len(plan[0]) + 1 <= _MAX_RANK:
        return [plan]
    ident = tuple(range(len(src)))
    steps = [p for p in (_transpose_plan(src, ident), _transpose_plan(ident, dst))
             if p is not None]
    for shape, _ in steps:
        if len(shape) + 1 > _MAX_RANK:
            raise invariant(f"a layout change needs a rank-{len(shape) + 1} transpose")
    return steps


class StateBatch:
    """``rows`` state vectors of ``num_qubits`` qubits on one backend, every row ``|0…0⟩``.

    Args:
        backend: The array backend (``qhubsim.backend.get_backend``).
        num_qubits: N >= 1.
        rows: The number of state vectors, >= 1.
        precision: ``"single"`` (complex64) or ``"double"`` (complex128).

    Raises:
        UsageError: ``precision`` is not a key of ``PRECISIONS`` (``USAGE_BAD_VALUE``).
        InternalError: ``num_qubits`` or ``rows`` below 1 (``INTERNAL_INVARIANT``).

    Attributes:
        backend: The ``qhubsim.backend.Backend``.
        xp: Its array module.
        num_qubits: The number of qubits, N.
        precision: The precision name.
        dtype: The amplitude dtype.
        real_dtype: The real dtype of the same precision (float32 or float64).
    """

    def __init__(self, backend: Backend, num_qubits: int, rows: int = 1,
                 precision: str = "single") -> None:
        if precision not in PRECISIONS:
            raise UsageError("USAGE_BAD_VALUE",
                             f"precision {precision!r} is not one of {', '.join(PRECISIONS)}",
                             hint="single (complex64) or double (complex128) precision")
        n = _index(num_qubits, "StateBatch: num_qubits")
        r = _index(rows, "StateBatch: rows")
        if n < 1 or r < 1:
            raise invariant(f"StateBatch needs num_qubits >= 1 and rows >= 1, not {n} and {r}")
        data = backend.xp.zeros((r, 1 << n), dtype=PRECISIONS[precision])
        data[:, 0] = 1
        self._setup(backend, n, precision, tuple(range(n)), data)

    def _setup(self, backend: Backend, num_qubits: int, precision: str, pos: tuple[int, ...],
               data: Any) -> None:
        """Set every attribute: the one constructor path of ``__init__`` and ``_like``.

        Args:
            backend: The array backend.
            num_qubits: N.
            precision: A key of ``PRECISIONS``.
            pos: The layout, ``pos[q]`` the physical bit of logical qubit q.
            data: The amplitudes, a C-contiguous ``xp`` array of shape ``(rows, 2^N)``.
        """
        self.backend = backend
        self.xp = backend.xp
        self.num_qubits = num_qubits
        self.precision = precision
        self.dtype: np.dtype[Any] = np.dtype(PRECISIONS[precision])
        self.real_dtype = np.finfo(self.dtype).dtype
        self._pos: tuple[int, ...] = pos                 # logical qubit -> physical bit
        self._data = data
        # NumPy only: the array the last transpose-copy or product left behind, kept as
        # the destination of the next one (``_spare``); None on CuPy, whose pool does this
        self._scratch: Any = None

    # ------------------------------------------------------------ properties

    @property
    def rows(self) -> int:
        """The number of state vectors.

        It changes with ``take_rows``, ``split_rows`` and ``extend``.
        """
        return int(self._data.shape[0])

    @property
    def axis_map(self) -> tuple[int, ...]:
        """For each logical qubit q, the axis of the ``(rows,) + (2,)*N`` storage holding it.

        Axis 0 is the row. Qubit q starts on axis ``1 + (N-1-q)``; a kernel that moves axes
        (``apply_dense``, ``apply_per_row``, ``apply_pair_trace_mix``,
        ``diagonal_probabilities``, ``extend`` on the batches it appends) changes the map.
        """
        n = self.num_qubits
        return tuple(1 + (n - 1 - b) for b in self._pos)

    # ------------------------------------------------------------ apply

    def apply_diagonal(self, diag: np.ndarray, qubits: Sequence[int]) -> None:
        """Multiply every row by the diagonal gate ``diag`` on ``qubits``, in place.

        Args:
            diag: Shape ``(2^k,)``; index bit i is ``qubits[i]``. With no qubits, ``(1,)``
                is a global phase.
            qubits: k distinct logical qubits, any order.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch, or ``diag`` does
                not have 2^k entries (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "apply_diagonal")
        k = len(qs)
        d = np.asarray(diag, dtype=np.complex128).reshape(-1)
        if d.size != 1 << k:
            raise invariant(f"apply_diagonal: {d.size} diagonal entries for {k} qubits")
        bits = [self._pos[q] for q in qs]
        view, axis = self._split(bits)
        # one diagonal for every row: a leading axis of 1 broadcasts over the rows
        factor = self.xp.asarray(self._row_diagonal(d.reshape(1, -1), bits, axis, view.ndim))
        self._for_pieces([view, factor], self._scale)

    def apply_controlled(self, u: np.ndarray, controls: Sequence[int], ctrl_state: int,
                         targets: Sequence[int]) -> None:
        """Apply ``u`` to ``targets`` where control i reads bit i of ``ctrl_state``, in place.

        It is the identity on the rest of each row. Up to two targets the target slices are
        combined in place (no copy for a diagonal ``u``, one slice copy for X); more targets
        go by one GEMM on the controlled sub-block, or, with no controls, by
        ``apply_dense``. On CuPy a non-diagonal ``u`` within the device kernel's limits
        (module docstring; at most 10 controls and targets together) goes by that kernel.

        Args:
            u: The target unitary, ``(2^t, 2^t)``; index bit i is ``targets[i]``.
            controls: c distinct logical qubits (may be empty).
            ctrl_state: An integer in ``[0, 2^c)``; bit i is the value ``controls[i]`` must
                read (a 0 bit is a negative control; ``2^c - 1`` is all positive).
            targets: t >= 1 distinct logical qubits, disjoint from ``controls``.

        Raises:
            InternalError: The controls or targets are not distinct qubits of the batch, no
                target is given, they overlap, ``ctrl_state`` does not fit c bits, or ``u``
                is not ``(2^t, 2^t)`` (``INTERNAL_INVARIANT``).
        """
        cs = self._qubits(controls, "apply_controlled (controls)")
        ts = self._qubits(targets, "apply_controlled (targets)", nonempty=True)
        if set(cs) & set(ts):
            raise invariant(f"apply_controlled: controls {cs} and targets {ts} overlap")
        c, t = len(cs), len(ts)
        state = _index(ctrl_state, "apply_controlled: ctrl_state")
        if not 0 <= state < 1 << c:
            raise invariant(f"apply_controlled: ctrl_state {state} does not fit {c} controls")
        m = self._matrix(u, t, "apply_controlled")
        if self._device_kernel(t, c + t) and np.count_nonzero(m - np.diag(np.diag(m))):
            # one in-place pass over the controlled share; a diagonal one stays with the
            # slices below, which scale only the slices whose factor is not 1
            _gk.apply_in_place(self.xp, self._data, self.num_qubits, self._device_matrix(m),
                               [self._pos[q] for q in ts], [self._pos[q] for q in cs], state)
            return
        if c == 0 and t > _SLICE_MAX_TARGETS:
            self.apply_dense(m, ts)
            return
        cbits = [self._pos[q] for q in cs]
        tbits = [self._pos[q] for q in ts]
        view, axis = self._split(cbits + tbits)
        base: list[Any] = [slice(None)] * view.ndim
        for i, b in enumerate(cbits):
            base[axis[b]] = (state >> i) & 1
        if t <= _SLICE_MAX_TARGETS:
            spare = self._spare_view(view)
            self._combine_in_place(self._parts(view, axis, base, tbits), m,
                                   None if spare is None
                                   else self._parts(spare, axis, base, tbits))
            return
        # Wide target: GEMM on the controlled sub-block (a 2^-c share of the state).
        self._scratch = None
        sub = view[tuple(base)]
        fixed = [axis[b] for b in cbits]

        def sub_axis(b: int) -> int:
            """The axis of physical bit ``b`` in ``sub``, once the control axes are indexed away.

            Args:
                b: A target's physical bit.

            Returns:
                ``axis[b]`` less the number of control axes before it.
            """
            return axis[b] - sum(1 for f in fixed if f < axis[b])

        src = [sub_axis(tbits[i]) for i in reversed(range(t))]   # last axis = matrix bit 0
        moved = self.xp.moveaxis(sub, src, list(range(sub.ndim - t, sub.ndim)))
        dim = 1 << t
        if self.backend.name == "numpy":
            x = np.empty(moved.shape, dtype=self.dtype)
            self._copy(x, moved)
            y = _matmul(np, x.reshape(moved.size // dim, dim), self._device_matrix(m.T))
            del x
            self._copy(moved, y.reshape(moved.shape))
            return
        x = self.xp.ascontiguousarray(moved).reshape(moved.size // dim, dim)
        moved[...] = _matmul(self.xp, x, self._device_matrix(m.T)).reshape(moved.shape)

    def apply_dense(self, u: np.ndarray, qubits: Sequence[int],
                    upcoming: Sequence[int] = ()) -> None:
        """Apply the dense ``u`` on ``qubits`` to every row: one GEMM.

        The target axes are moved to the bottom in matrix order (one transpose-copy, skipped
        when they are there already) and stay there: the axis map records it. On CuPy a
        matrix within the device kernel's limits (module docstring) is applied in place by
        that kernel instead, with no GEMM and no change of layout.

        On NumPy the copy is also skipped when the targets are the k bottom bits or the k
        top bits in any order: the matrix's index bits are reordered instead, and the top
        bits take the product ``u @ x``. When a copy is made and ``upcoming`` names the
        qubits of the next dense apply, those go to the top bits in the same copy, so that
        apply needs none.

        Args:
            u: Shape ``(2^k, 2^k)``; index bit i is ``qubits[i]``.
            qubits: k >= 1 distinct logical qubits, any order.
            upcoming: The qubits of the dense apply that follows, when the caller knows
                them: a hint, used on NumPy when they share no qubit with ``qubits``.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch or are empty, or
                ``u`` is not ``(2^k, 2^k)`` (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "apply_dense", nonempty=True)
        k = len(qs)
        m = self._matrix(u, k, "apply_dense")
        if self._device_kernel(k, k):
            _gk.apply_in_place(self.xp, self._data, self.num_qubits, self._device_matrix(m),
                               [self._pos[q] for q in qs])
            return
        if self.backend.name == "numpy":
            self._dense_numpy(m, qs, upcoming)
            return
        self._to_bottom(qs)
        x = self._data.reshape(self.rows << (self.num_qubits - k), 1 << k)
        self._data = _matmul(self.xp, x, self._device_matrix(m.T)).reshape(
            self.rows, 1 << self.num_qubits)

    def apply_per_row(self, us: np.ndarray, qubits: Sequence[int]) -> None:
        """Apply ``us[r]`` on ``qubits`` to row r, for every row: batched GEMMs.

        The rows go a quarter of the batch at a time (one row at a time below four rows):
        each pass copies its rows into the layout with the targets at the bottom in matrix
        order, and its batched product writes over those rows of the state. The temporaries
        are one pass's rows, so a batch of four rows or more never requests a state-sized
        array. The axis map changes once every row is in the new layout; an allocation that
        fails part way leaves the rows in two layouts, and the batch must be discarded.

        On CuPy, matrices within the device kernel's limits (module docstring) are applied in
        place by that kernel instead, with no copy and no change of layout.

        Args:
            us: Shape ``(rows, 2^k, 2^k)``; index bit i of each matrix is ``qubits[i]``.
            qubits: k >= 1 distinct logical qubits, any order.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch or are empty, or
                ``us`` is not ``(rows, 2^k, 2^k)`` (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "apply_per_row", nonempty=True)
        k = len(qs)
        dim = 1 << k
        m = np.asarray(us, dtype=np.complex128)
        rows = self.rows
        if m.shape != (rows, dim, dim):
            raise invariant(f"apply_per_row: operators of shape {m.shape}, expected "
                            f"{(rows, dim, dim)}")
        if self._device_kernel(k, k):
            _gk.apply_in_place(self.xp, self._data, self.num_qubits, self._device_matrix(m),
                               [self._pos[q] for q in qs], per_row=True)
            return
        self._scratch = None
        new = None
        steps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        if not all(self._pos[q] == i for i, q in enumerate(qs)):
            new = _bottom_layout(self.num_qubits, qs)
            steps = _layout_steps(self._pos, new)
        ut = self._device_matrix(np.swapaxes(m, 1, 2))
        size = 1 << (self.num_qubits - k)
        step = max(1, rows // _GATHER_SHARE)
        for a in range(0, rows, step):
            b = min(rows, a + step)
            x = self._data[a:b]
            if steps:
                for shape, perm in steps:     # each step's source released before the next
                    x = self._transposed(x, shape, perm)
            else:
                x = x.copy()
            _matmul_into(self.xp, x.reshape(b - a, size, dim), ut[a:b],
                         self._data[a:b].reshape(b - a, size, dim))
            del x
        if new is not None:
            self._pos = tuple(new)

    def scale_rows(self, factors: np.ndarray, qubits: Sequence[int],
                   rows: np.ndarray) -> None:
        """Multiply row ``rows[i]`` by the diagonal ``factors[i]`` on ``qubits``, in place.

        The other rows are left as they are.

        Given at least a third of the rows, one in-place multiply of the whole state by a
        per-row factor (1 on the other rows, which changes no amplitude); otherwise the rows
        are gathered a quarter of the batch at a time, scaled and scattered back.

        Args:
            factors: Host ``(len(rows), 2^k)``; entry j multiplies the amplitudes where
                ``qubits[l]`` reads bit l of j.
            qubits: k >= 1 distinct logical qubits, any order.
            rows: Host 1-D distinct row numbers in ``[0, rows)``, any order.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch or are empty,
                ``rows`` are not distinct rows, or ``factors`` is not
                ``(len(rows), 2^k)`` (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "scale_rows", nonempty=True)
        dim = 1 << len(qs)
        idx = self._row_index(rows, "scale_rows")
        f = np.asarray(factors, dtype=np.complex128)
        if f.shape != (idx.size, dim):
            raise invariant(f"scale_rows: factors of shape {f.shape}, expected "
                            f"{(idx.size, dim)}")
        if idx.size == 0:
            return
        xp = self.xp
        bits = [self._pos[q] for q in qs]
        if idx.size * _FULL_PASS_SHARE >= self.rows:
            full = np.ones((self.rows, dim), dtype=np.complex128)
            full[idx] = f
            view, axis = self._split(bits)
            factor = xp.asarray(self._row_diagonal(full, bits, axis, view.ndim))
            self._for_pieces([view, factor], self._scale)
            return
        self._scratch = None
        step = max(1, self.rows // _GATHER_SHARE)
        for a in range(0, idx.size, step):
            part = xp.asarray(idx[a:a + step])
            sub = xp.take(self._data, part, axis=0)
            shape, axis = _split_shape(int(part.size), self.num_qubits, bits)
            sub_view = sub.reshape(shape)
            sub_view *= xp.asarray(self._row_diagonal(f[a:a + step], bits, axis, len(shape)))
            self._data[part] = sub
            del sub, sub_view

    def permute_rows(self, sources: Sequence[int], factors: np.ndarray, qubits: Sequence[int],
                     rows: np.ndarray) -> None:
        """Apply to row ``rows[i]`` the operator with entry ``(j, sources[j])`` = ``factors[i, j]``.

        Every other entry of the operator is 0; it acts on ``qubits``, and the other rows are
        left as they are.

        Where ``qubits`` read j, the row's new amplitude is ``factors[i, j]`` times its old one
        where they read ``sources[j]``: a Pauli, a permutation, a Kraus jump such as
        ``√γ |0⟩⟨1|`` (sources ``(1, 0)``, factors ``(√γ, 0)``), times a per-row factor.

        No GEMM: each output slice is a copy (factor 1 on every row given), a zero fill
        (factor 0), or one multiply by the factor (a scalar when the rows given share it, else
        one per row). Given every row, it works in place on the state, a quarter of the rows
        at a time, with one slice of them copied aside per cycle of ``sources``. Otherwise the
        rows are gathered a quarter of the batch at a time, their new values built in a second
        array and scattered back: two copies of a pass's rows, at most half the state in a
        batch of four rows or more (a pass is one row below that).

        Args:
            sources: A permutation of ``range(2^k)``.
            factors: Host ``(len(rows), 2^k)``; index bit l of j is ``qubits[l]``.
            qubits: k >= 1 distinct logical qubits, any order.
            rows: Host 1-D distinct row numbers in ``[0, rows)``, any order.

        Raises:
            InternalError: ``sources`` is not a permutation of ``range(2^k)``, ``qubits``
                are not distinct qubits of the batch or are empty, ``rows`` are not distinct
                row numbers, or ``factors`` is not ``(len(rows), 2^k)``
                (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "permute_rows", nonempty=True)
        dim = 1 << len(qs)
        src = [_index(s, "permute_rows: a source") for s in sources]
        if sorted(src) != list(range(dim)):
            raise invariant(f"permute_rows: sources {src} are not a permutation of "
                            f"range({dim})")
        idx = self._row_index(rows, "permute_rows")
        f = np.asarray(factors, dtype=np.complex128)
        if f.shape != (idx.size, dim):
            raise invariant(f"permute_rows: factors of shape {f.shape}, expected "
                            f"{(idx.size, dim)}")
        if idx.size == 0:
            return
        xp = self.xp
        self._scratch = None
        bits = [self._pos[q] for q in qs]
        step = max(1, self.rows // _GATHER_SHARE)
        if idx.size == self.rows:
            order = np.empty_like(idx)
            order[idx] = np.arange(idx.size)
            f = f[order]                                # in row order
            view, axis = self._split(bits)
            parts = self._parts(view, axis, [slice(None)] * view.ndim, bits)
            for a in range(0, self.rows, step):
                fa = f[a:a + step]
                self._for_pieces([p[a:a + step] for p in parts],
                                 partial(self._permute_in_place, src=src, f=fa),
                                 rows=False)
            return
        for a in range(0, idx.size, step):
            part = xp.asarray(idx[a:a + step])
            sub = xp.take(self._data, part, axis=0)
            new = xp.empty_like(sub)
            shape, axis = _split_shape(int(part.size), self.num_qubits, bits)
            base: list[Any] = [slice(None)] * len(shape)
            old_parts = self._parts(sub.reshape(shape), axis, base, bits)
            new_parts = self._parts(new.reshape(shape), axis, base, bits)
            del sub
            for j in range(dim):
                self._slot_write(new_parts[j], old_parts[src[j]], f[a:a + step, j])
            del old_parts
            self._data[part] = new
            del new, new_parts

    def apply_pair_trace_mix(self, qubits: Sequence[int], partners: Sequence[int], keep: float,
                             spread: float) -> None:
        """``x <- keep x + spread t`` on the paired amplitudes, ``x <- keep x`` on the others.

        In place. The *paired* amplitudes are those where every ``qubits[i]`` reads what
        ``partners[i]`` reads; t is, per row and per value of the other qubits, the sum of x
        over the 2^k paired values.

        On a vectorised density matrix (``qubits`` the ket qubits Q, ``partners`` their bra
        copies, as ``diagonal_probabilities`` reads them) t is the partial trace over Q,
        and this is ``rho <- keep rho + spread (I_Q (x) Tr_Q rho)``: the k-qubit depolarizing
        channel of parameter p for ``keep = 1 - p``, ``spread = p / 2^k``
        (``qhubsim.density``), an affine mix of the two terms (convex for p <= 1;
        ``keep`` is negative for the p above 1 the channel accepts, up to 4^k / (4^k - 1)).

        The paired amplitudes are 2^k slices of a split view of the state: their sum goes to
        one temporary of a slice's size (a 4^-k share of the state; a slice of the spare
        array while NumPy holds one), the state is scaled in place and the sum added onto
        each slice in place. When that view would exceed the array rank limit of 32 (2k
        qubits with gaps between them, only in a state of 32 qubits or more) the 2k qubits
        are first moved to the bottom, one transpose-copy, as ``apply_dense`` moves its
        targets.

        Args:
            qubits: k >= 1 distinct logical qubits.
            partners: k distinct logical qubits, none of them in ``qubits``; ``partners[i]``
                pairs with ``qubits[i]``.
            keep: The factor on every amplitude.
            spread: The factor on the sum added to the paired amplitudes.

        Raises:
            InternalError: ``qubits`` or ``partners`` are not distinct qubits of the batch or
                are empty, differ in length, or overlap (``INTERNAL_INVARIANT``).
        """
        qa = self._qubits(qubits, "apply_pair_trace_mix", nonempty=True)
        qb = self._qubits(partners, "apply_pair_trace_mix (partners)", nonempty=True)
        if len(qa) != len(qb) or set(qa) & set(qb):
            raise invariant(f"apply_pair_trace_mix: qubits {qa} and partners {qb} must be "
                            "disjoint and of one length")
        k = len(qa)
        bits = [self._pos[q] for q in qa + qb]
        if len(_split_shape(self.rows, self.num_qubits, bits)[0]) > _MAX_RANK:
            self._to_bottom(qa + qb)
            bits = [self._pos[q] for q in qa + qb]
        view, axis = self._split(bits)
        parts = []
        spare = self._spare_view(view)
        t = None
        for c in range(1 << k):
            idx: list[Any] = [slice(None)] * view.ndim
            for i in range(k):
                idx[axis[bits[i]]] = idx[axis[bits[k + i]]] = (c >> i) & 1
            parts.append(view[tuple(idx)])
            if c == 0 and spare is not None:
                t = spare[tuple(idx)]       # the spare's first slice holds the sum
        s = self.real_dtype.type(spread)
        # NumPy: a factor in the state's dtype, so the in-place multiply needs no cast buffer
        kp = (self.dtype if self.backend.name == "numpy" else self.real_dtype).type(keep)
        if t is None:
            t = self.xp.empty_like(parts[0])

        def total(v: list[Any]) -> None:
            """``t <- spread * Σ parts`` on one piece.

            Args:
                v: The piece of ``t``, then of every part.
            """
            v[0][...] = v[1]
            for part in v[2:]:
                v[0] += part
            v[0] *= s

        def spread_back(v: list[Any]) -> None:
            """``part += t`` for every part, on one piece.

            Args:
                v: The piece of ``t``, then of every part.
            """
            for part in v[1:]:
                part += v[0]

        self._for_pieces([t, *parts], total)
        if keep != 1:
            self._for_pieces([view], lambda v: self.xp.multiply(v[0], kp, out=v[0]))
        self._for_pieces([t, *parts], spread_back)
        del t, parts

    # ------------------------------------------------------------ measure side

    def prob_one(self, qubit: int) -> Any:
        """``Σ |ψ_r[i]|²`` over the indices i where ``qubit`` reads 1: p(1) of a normalised row.

        Args:
            qubit: A logical qubit.

        Returns:
            An ``xp`` float64 array of shape ``(rows,)``, accumulated in float64.

        Raises:
            InternalError: ``qubit`` is not a qubit of the batch (``INTERNAL_INVARIANT``).
        """
        q = self._qubits([qubit], "prob_one")[0]
        b = self._pos[q]
        view, axis = self._split([b])
        idx: list[Any] = [slice(None)] * view.ndim
        idx[axis[b]] = 1
        return self._sq_sums(view[tuple(idx)])

    def outcome_weights(self, qubit: int) -> np.ndarray:
        """Each row's ``Σ |ψ|²`` where ``qubit`` reads 0, and where it reads 1.

        Unlike ``prob_one`` this does not assume a normalised row: row r's p(1) is
        ``w[r, 1] / (w[r, 0] + w[r, 1])``, free of the drift of the row's norm.

        Args:
            qubit: A logical qubit.

        Returns:
            Host float64 ``w`` of shape ``(rows, 2)``, accumulated in float64; column v is
            the weight where ``qubit`` reads v.

        Raises:
            InternalError: ``qubit`` is not a qubit of the batch (``INTERNAL_INVARIANT``).
        """
        q = self._qubits([qubit], "outcome_weights")[0]
        self._scratch = None
        b = self._pos[q]
        view, axis = self._split([b])
        return self._branch_weights(view, axis, b)

    def collapse(self, qubit: int, outcomes: np.ndarray,
                 weights: np.ndarray | None = None) -> None:
        """Project row r onto ``qubit = outcomes[r]`` and renormalise it, in place.

        Args:
            qubit: The measured logical qubit.
            outcomes: Host array ``(rows,)`` of 0 / 1.
            weights: The rows' ``outcome_weights`` of ``qubit`` on the state as it is,
                when the caller has them: saves reading the state for them again.

        Raises:
            InternalError: A row's chosen outcome has probability 0 (``INTERNAL_INVARIANT``;
                the engine only collapses onto outcomes it drew), ``outcomes`` is not
                ``rows`` values of 0 or 1, or ``weights`` has the wrong shape. The state is
                unchanged.
        """
        self._collapse(qubit, outcomes, "collapse", weights)

    def reset(self, qubit: int, outcomes: np.ndarray,
              weights: np.ndarray | None = None) -> None:
        """Collapse row r onto ``qubit = outcomes[r]``, then return the qubit to 0, in place.

        The collapse is ``collapse``'s; the return to 0 is an X on the rows that read 1: the
        qubit's 1 half is added into its 0 half (the projection left one of the two zero on
        every row) and cleared, with no temporary.

        Args:
            qubit: The logical qubit to reset.
            outcomes: Host array ``(rows,)`` of 0 / 1: the value each row's qubit is
                collapsed onto first.
            weights: As ``collapse``.

        Raises:
            InternalError: As ``collapse``; the state is unchanged.
        """
        view, axis, b, o = self._collapse(qubit, outcomes, "reset", weights)
        if not o.any():
            return
        zero: list[Any] = [slice(None)] * view.ndim
        one = list(zero)
        zero[axis[b]], one[axis[b]] = 0, 1
        def fold(v: list[Any]) -> None:
            """Add the 1 half into the 0 half and clear it, on one piece.

            Args:
                v: The piece of the 0 half and of the 1 half, views of the state.
            """
            v[0] += v[1]
            v[1][...] = 0

        self._for_pieces([view[tuple(zero)], view[tuple(one)]], fold)

    def measure(self, qubits: Sequence[int], uniforms: np.ndarray) -> np.ndarray:
        """Measure ``qubits`` in every row, one shot per row, collapsing each row onto its outcome.

        The qubits are read one after another: row r reads ``qubits[j]`` as 1 when
        ``uniforms[r, j] * (p0 + p1) < p1``, for ``p0``, ``p1`` the row's weights on the
        qubit's two values at that point (after the earlier qubits' collapse), each a sum
        of ``|ψ|²`` accumulated in float64; the row is then projected onto that value and
        renormalised, as ``collapse``. This conditional sampling draws the outcomes jointly
        from the row's ``|ψ|²`` with no cumulative sum over the 2^N entries, so a
        single-precision state loses no small probability. Per qubit, one pass reads both
        halves of the state and one scales it; at most one temporary of half the state's
        size (in the real dtype) is live at a time. A value of weight 0 is never read
        (``u < 1``).

        Args:
            qubits: m >= 1 distinct logical qubits, read in this order.
            uniforms: Host float64 ``(rows, m)``, each in [0, 1).

        Returns:
            Host uint8 array of shape ``(rows, m)``; entry ``[r, j]`` is the value row r read
            on ``qubits[j]``.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch or are empty,
                ``uniforms`` has the wrong shape or a value outside [0, 1), or a row has no
                weight left on a qubit (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "measure", nonempty=True)
        rows, m = self.rows, len(qs)
        u = np.asarray(uniforms, dtype=np.float64)
        if u.shape != (rows, m) or not ((u >= 0.0) & (u < 1.0)).all():
            raise invariant(f"measure: uniforms must be {rows} x {m} values in [0, 1), got "
                            f"shape {u.shape}")
        out = np.empty((rows, m), dtype=np.uint8)
        every = np.arange(rows)
        self._scratch = None
        for j, q in enumerate(qs):
            b = self._pos[q]
            view, axis = self._split([b])
            p = self._branch_weights(view, axis, b)
            total = p[:, 0] + p[:, 1]
            bad = np.flatnonzero(~(total > 0) | ~np.isfinite(total))
            if bad.size:
                raise invariant(f"measure of qubit {q}: row {bad[0]} has weight "
                                f"{total[bad[0]]:g}"
                                + (f" (and {bad.size - 1} more rows)" if bad.size > 1 else ""))
            o = (u[:, j] * total < p[:, 1]).astype(np.int64)
            self._project(view, axis, b, p[every, o], o)
            out[:, j] = o
        return out

    def norms_after(self, ops: np.ndarray, qubits: Sequence[int]) -> Any:
        """``‖K_i ψ_r‖²`` for every operator ``K_i`` of ``ops`` and row r, state unchanged.

        Computed as ``Σ_ab (K†K)_ab G_r[a, b]`` from each row's Gram matrix
        ``G_r[a, b] = Σ conj(ψ_a) ψ_b`` over the target slices a, b, accumulated in
        float64 (complex128); entries no ``K†K`` uses are skipped.

        Args:
            ops: ``(m, 2^k, 2^k)`` host matrices; index bit i is ``qubits[i]``.
            qubits: k >= 1 distinct logical qubits.

        Returns:
            ``xp`` float64 array ``(m, rows)``, clipped at 0.

        Raises:
            InternalError: ``qubits`` are not distinct qubits of the batch or are empty, or
                ``ops`` is not ``(m, 2^k, 2^k)`` with m >= 1 (``INTERNAL_INVARIANT``).
        """
        qs = self._qubits(qubits, "norms_after", nonempty=True)
        k = len(qs)
        dim = 1 << k
        kraus = np.asarray(ops, dtype=np.complex128)
        if kraus.ndim != 3 or kraus.shape[0] < 1 or kraus.shape[1:] != (dim, dim):
            raise invariant(f"norms_after: operators of shape {kraus.shape} for {k} qubits")
        self._scratch = None
        kk = np.conj(np.swapaxes(kraus, 1, 2)) @ kraus           # K†K, (m, dim, dim)
        need = np.any(kk != 0, axis=0)
        xp = self.xp
        rows = self.rows
        bits = [self._pos[q] for q in qs]
        view, axis = self._split(bits)
        x = self._parts(view, axis, [slice(None)] * view.ndim, bits)
        size = 1 << (self.num_qubits - k)
        gram = xp.zeros((rows, dim, dim), dtype=xp.complex128)
        for a in range(dim):
            if need[a, a]:
                gram[:, a, a] = self._sq_sums(x[a])
            for b in range(a + 1, dim):
                if need[a, b] or need[b, a]:
                    s = (xp.conj(x[a]) * x[b]).reshape(rows, size).sum(axis=1,
                                                                        dtype=xp.complex128)
                    gram[:, a, b] = s
                    gram[:, b, a] = xp.conj(s)
        w = xp.asarray(np.ascontiguousarray(kk.reshape(len(kk), dim * dim))) @ gram.reshape(
            rows, dim * dim).T
        return xp.maximum(w.real, 0.0)

    # ------------------------------------------------------------ rows and readout

    def take_rows(self, index: np.ndarray) -> None:
        """Replace the rows by ``rows[index]``: gather, duplicate, reorder or drop.

        Args:
            index: Host 1-D integer array of at least one row number in ``[0, rows)``; it
                may repeat a row.

        Raises:
            InternalError: ``index`` is not 1-D, is empty, or is not integers in
                ``[0, rows)`` (``INTERNAL_INVARIANT``).
        """
        idx = np.asarray(index)
        if (idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu" or idx.min() < 0
                or idx.max() >= self.rows):
            raise invariant(f"take_rows: index must be 1-D integers in [0, {self.rows}), at "
                            f"least one, got {idx!r}")
        self._scratch = None
        self._data = self.xp.take(self._data, self.xp.asarray(idx.astype(np.int64)), axis=0)

    def split_rows(self, index: np.ndarray) -> StateBatch:
        """Move ``rows[index]`` out of this batch into a new one, and return it.

        The new batch holds those rows in the order of ``index``, in this batch's layout;
        this batch keeps the other rows, in their order. Two gathers: the state and one
        state-sized temporary at the peak.

        Args:
            index: Host 1-D array of distinct row numbers in ``[0, rows)``: at least one row,
                and not all of them.

        Returns:
            The new ``StateBatch``, of this batch's backend, qubits, precision and
            layout.

        Raises:
            InternalError: ``index`` is not 1-D distinct integers in ``[0, rows)``, or
                selects no row or every row (``INTERNAL_INVARIANT``).
        """
        idx = np.asarray(index)
        rows = self.rows
        if (idx.ndim != 1 or not 0 < idx.size < rows or idx.dtype.kind not in "iu"
                or idx.min() < 0 or idx.max() >= rows or np.unique(idx).size != idx.size):
            raise invariant(f"split_rows: index must be 1-D distinct integers in [0, {rows}), "
                            f"at least one and fewer than all, got {idx!r}")
        rest = np.ones(rows, dtype=bool)
        rest[idx] = False
        xp = self.xp
        self._scratch = None
        moved = self._like(xp.take(self._data, xp.asarray(idx.astype(np.int64)), axis=0))
        self._data = xp.take(self._data, xp.asarray(np.flatnonzero(rest)), axis=0)
        return moved

    def extend(self, others: Sequence[StateBatch]) -> None:
        """Append the rows of ``others``, in order, after this batch's rows.

        Each of ``others`` is first brought to this batch's layout, in place: its state is
        unchanged and it stays a usable batch. Then one concatenation: with the inputs, the
        state twice over at the peak.

        Args:
            others: Batches of the same backend, qubit count and precision, not this one.

        Raises:
            InternalError: An element of ``others`` is not a ``StateBatch``, is this
                batch, or has another array module, qubit count or precision
                (``INTERNAL_INVARIANT``).
        """
        for o in others:
            if (not isinstance(o, StateBatch) or o is self or o.xp is not self.xp
                    or o.num_qubits != self.num_qubits or o.dtype != self.dtype):
                raise invariant(f"extend: a batch of {getattr(o, 'num_qubits', '?')} qubits "
                                f"in {getattr(o, 'precision', '?')} precision cannot join "
                                f"this one of {self.num_qubits} in {self.precision}"
                                + (" (it is this batch)" if o is self else ""))
        self._scratch = None
        parts = [self._data]
        for o in others:
            o._relayout(self._pos)
            o._scratch = None
            parts.append(o._data)
        if len(parts) > 1:
            self._data = self.xp.concatenate(parts, axis=0)

    def probabilities(self, row: int) -> Any:
        """``|ψ_row|²`` in logical bit order (index bit q is qubit q).

        Args:
            row: The row, in ``[0, rows)``.

        Returns:
            A new ``xp`` array of shape ``(2^N,)`` in ``real_dtype``.

        Raises:
            InternalError: ``row`` is not in ``[0, rows)`` (``INTERNAL_INVARIANT``).
        """
        r = self._row(row)
        self._scratch = None
        src = self._data[r:r + 1]
        if self.backend.name == "numpy":
            p = np.empty(src.shape, dtype=self.real_dtype)

            def square(v: list[Any]) -> None:
                """``|ψ|²`` of one piece.

                Args:
                    v: The piece of the output and of the amplitudes.
                """
                np.abs(v[1], out=v[0])
                np.square(v[0], out=v[0])

            self._for_pieces([p, src], square)
        else:
            p = self.xp.abs(src)
            p *= p
        for shape, perm in _layout_steps(self._pos, tuple(range(self.num_qubits))):
            p = self._transposed(p, shape, perm)
        return p.reshape(1 << self.num_qubits)

    def statevector(self, row: int = 0) -> np.ndarray:
        """Row ``row`` as a host NumPy array of ``dtype`` in logical bit order (a copy).

        Args:
            row: The row, in ``[0, rows)``.

        Returns:
            A new host array of shape ``(2^N,)``, index bit q being qubit q.

        Raises:
            InternalError: ``row`` is not in ``[0, rows)`` (``INTERNAL_INVARIANT``).
        """
        r = self._row(row)
        self._scratch = None
        psi = self._data[r:r + 1]
        steps = _layout_steps(self._pos, tuple(range(self.num_qubits)))
        for shape, perm in steps:
            psi = self._transposed(psi, shape, perm)
        if not steps:
            psi = psi.copy()
        return self.backend.to_host(psi.reshape(1 << self.num_qubits))

    def diagonal_probabilities(self, row: int, num_qubits: int) -> Any:
        """The diagonal of the density matrix row ``row`` holds, clipped at 0.

        For a batch of 2n qubits holding a vectorised n-qubit ρ (ket qubit q at q, bra qubit q
        at q + n: logical index ``i + 2^n j`` holds ``ρ[i, j]``), ``max(Re ρ[j, j], 0)`` for
        every j.

        Read through a view of the row, so no second array of 4^n amplitudes is made: the
        only new arrays have 2^n entries. Consecutive logical qubits whose ket bits and whose
        bra bits are each consecutive and ascending physical bits form a *run*; the row is
        viewed with one axis per run and side, and each run's two axes are reduced to their
        diagonal. A layout of more than 16 runs (two axes per run against the array rank
        limit of 32, so only for n > 16) is first brought to the logical order, one
        transpose-copy of the batch, which changes the axis map.

        Args:
            row: The row, in ``[0, rows)``.
            num_qubits: n, half the batch's qubits.

        Returns:
            A new ``xp`` array of shape ``(2^n,)`` in ``real_dtype``, in logical order (index
            bit q is qubit q).

        Raises:
            InternalError: ``row`` is not in ``[0, rows)``, or ``num_qubits`` is not half the
                batch's qubits (``INTERNAL_INVARIANT``).
        """
        r = self._row(row)
        n = _index(num_qubits, "diagonal_probabilities: num_qubits")
        if n < 1 or 2 * n != self.num_qubits:
            raise invariant(f"diagonal_probabilities: a density matrix of {n} qubits needs "
                            f"{2 * n} batch qubits, not {self.num_qubits}")
        runs = self._diagonal_runs(n)
        if 2 * len(runs) > _MAX_RANK:
            self._relayout(tuple(range(self.num_qubits)))
            runs = self._diagonal_runs(n)
        self._scratch = None
        # (lowest physical bit, length, run, side 0 ket / 1 bra), most significant first
        groups = sorted(((self._pos[q0 + side * n], length, i, side)
                         for i, (q0, length) in enumerate(runs) for side in (0, 1)),
                        reverse=True)
        d = self._data[r].reshape(tuple(1 << g[1] for g in groups))
        axes = [(g[2], g[3]) for g in groups]             # what each axis of d holds
        for i in range(len(runs)):
            a, b = axes.index((i, 0)), axes.index((i, 1))
            d = d.diagonal(axis1=a, axis2=b)              # both axes go, the diagonal comes last
            axes = [x for j, x in enumerate(axes) if j not in (a, b)] + [(i, 2)]
        # axis i is now run i: transpose the most significant run first
        order = sorted(range(len(runs)), key=lambda i: -runs[i][0])
        p = self.xp.maximum(d.real, self.real_dtype.type(0))
        return self.xp.ascontiguousarray(p.transpose(tuple(order))).reshape(1 << n)

    # ------------------------------------------------------------ internals

    def _diagonal_runs(self, n: int) -> list[tuple[int, int]]:
        """The runs of ``diagonal_probabilities``, as (first logical qubit, length).

        The qubits q of a run have their ket bits ``pos[q]`` and their bra bits
        ``pos[q + n]`` each consecutive and ascending.

        Args:
            n: The density matrix's qubits, half the batch's.

        Returns:
            The maximal runs covering qubits ``0 .. n - 1``, in ascending order.
        """
        pos = self._pos
        runs: list[tuple[int, int]] = []
        q = 0
        while q < n:
            length = 1
            while (q + length < n and pos[q + length] == pos[q] + length
                   and pos[q + length + n] == pos[q + n] + length):
                length += 1
            runs.append((q, length))
            q += length
        return runs

    def _qubits(self, qubits: Sequence[int], what: str, nonempty: bool = False) -> list[int]:
        """``qubits`` as Python ints, checked: distinct logical qubits of the batch.

        Args:
            qubits: The logical qubits a kernel was given.
            what: The kernel's name, for the error message.
            nonempty: Whether at least one qubit is required.

        Returns:
            The qubits, in the order given.

        Raises:
            InternalError: A qubit is not an integer, is outside ``[0, num_qubits)`` or is
                repeated, or none is given when ``nonempty`` (``INTERNAL_INVARIANT``).
        """
        try:
            qs = [operator.index(q) for q in qubits]
        except TypeError as exc:
            raise invariant(f"{what}: qubits {qubits!r} are not integers") from exc
        n = self.num_qubits
        if len(set(qs)) != len(qs) or any(not 0 <= q < n for q in qs) or (nonempty and not qs):
            raise invariant(f"{what}: qubits {qs} must be distinct, in [0, {n})"
                            + (" and at least one" if nonempty else ""))
        return qs

    @staticmethod
    def _matrix(u: np.ndarray, k: int, what: str) -> np.ndarray:
        """``u`` as a host complex128 matrix, checked to act on ``k`` qubits.

        Args:
            u: The matrix.
            k: The number of qubits it must act on.
            what: The kernel's name, for the error message.

        Returns:
            ``u`` as complex128 (no copy when it is already).

        Raises:
            InternalError: ``u`` is not ``(2^k, 2^k)`` (``INTERNAL_INVARIANT``).
        """
        m = np.asarray(u, dtype=np.complex128)
        if m.shape != (1 << k, 1 << k):
            raise invariant(f"{what}: a matrix of shape {m.shape} does not act on {k} qubits")
        return m

    def _row_index(self, rows: np.ndarray, what: str) -> np.ndarray:
        """``rows`` as host int64, checked: 1-D, distinct, each in ``[0, rows)``.

        Args:
            rows: The row numbers a kernel was given.
            what: The kernel's name, for the error message.

        Returns:
            A host int64 array of the row numbers, in the order given.

        Raises:
            InternalError: ``rows`` is not 1-D, holds a non-integer or a row number outside
                ``[0, rows)``, or repeats one (``INTERNAL_INVARIANT``).
        """
        idx = np.asarray(rows)
        if (idx.ndim != 1 or (idx.size and (idx.dtype.kind not in "iu" or idx.min() < 0
                                            or idx.max() >= self.rows))
                or np.unique(idx).size != idx.size):
            raise invariant(f"{what}: rows must be 1-D distinct integers in [0, {self.rows}), "
                            f"got {idx!r}")
        return idx.astype(np.int64)

    def _row_diagonal(self, f: np.ndarray, bits: Sequence[int], axis: Mapping[int, int],
                      ndim: int) -> np.ndarray:
        """Per-row diagonals ``f`` laid onto a split view (``_split_shape``), to multiply.

        Args:
            f: Host ``(g, 2^k)``; index bit i is on physical ``bits[i]``.
            bits: The k physical bits, distinct.
            axis: The view's axis of each bit (``_split_shape``).
            ndim: The view's rank.

        Returns:
            A host array in ``dtype`` of rank ``ndim``: ``g`` on axis 0 (1 broadcasts one
            diagonal over every row, as ``apply_diagonal`` uses it), 2 on the target
            axes, 1 elsewhere.
        """
        k = len(bits)
        # f's row reshaped to (2,)*k has its axis k-1-i on matrix bit i; the view has the
        # target axes in descending physical bit order.
        order = sorted(range(k), key=lambda i: -bits[i])
        g = f.shape[0]
        t = f.astype(self.dtype).reshape((g,) + (2,) * k).transpose(
            [0] + [1 + (k - 1 - i) for i in order])
        shape = [1] * ndim
        shape[0] = g
        for i in order:
            shape[axis[bits[i]]] = 2
        return np.ascontiguousarray(t).reshape(shape)

    def _slot_write(self, dst: Any, src: Any, f: np.ndarray) -> None:
        """``dst <- f[r] * src`` per row r of the slice views ``dst`` and ``src``.

        A zero fill, a copy, a scalar multiply or a per-row one, by what ``f`` holds; nothing
        when every factor is 1 and ``dst`` is ``src``.

        Args:
            dst: The slice view written, its axis 0 the row.
            src: The slice view read, the same shape; may be ``dst`` itself.
            f: Host, one factor per row of the views.
        """
        if not f.any():
            dst[...] = 0
        elif (f == 1).all():
            if dst is not src:
                dst[...] = src
        elif (f == f[0]).all():
            self.xp.multiply(src, self.dtype.type(f[0]), out=dst)
        else:
            shape = (f.shape[0],) + (1,) * (dst.ndim - 1)
            self.xp.multiply(src, self.xp.asarray(f.astype(self.dtype).reshape(shape)),
                             out=dst)

    def _permute_in_place(self, parts: list[Any], src: Sequence[int], f: np.ndarray) -> None:
        """Slice ``parts[j] <- f[:, j] * parts[src[j]]`` for every j at once, in place.

        Each cycle of ``src`` goes round once, its first slice copied aside first (unless the
        slice that reads it is zeroed).

        Args:
            parts: The 2^k disjoint slice views of the state, axis 0 the row.
            src: A permutation of ``range(2^k)``.
            f: Host ``(rows of the views, 2^k)``, the factors.
        """
        done = [False] * len(parts)
        for j0 in range(len(parts)):
            if done[j0]:
                continue
            cycle = [j0]
            while src[cycle[-1]] != j0:
                cycle.append(src[cycle[-1]])
            for j in cycle:
                done[j] = True
            if len(cycle) == 1:
                self._slot_write(parts[j0], parts[j0], f[:, j0])
                continue
            last = cycle[-1]
            keep = parts[j0].copy() if f[:, last].any() else None
            for a, b in pairwise(cycle):
                self._slot_write(parts[a], parts[b], f[:, a])
            self._slot_write(parts[last], keep if keep is not None else parts[j0], f[:, last])
            del keep

    def _device_kernel(self, targets: int, fixed: int) -> bool:
        """Whether a gate of this size goes by the in-place device kernel (``_gpu_kernels``).

        Args:
            targets: The matrix's qubits.
            fixed: Its controls plus its targets.

        Returns:
            ``True`` on CuPy for up to ``_gpu_kernels.max_targets`` targets and
            ``_gpu_kernels.MAX_FIXED_BITS`` qubits in all, when the kernels work on the
            device.
        """
        return (self.backend.name == "cupy" and 1 <= targets <= _gk.max_targets(self.xp)
                and fixed <= _gk.MAX_FIXED_BITS and _gk.usable(self.xp))

    def _row(self, row: int) -> int:
        """``row`` as a Python int, checked to be a row of the batch.

        Args:
            row: A row number.

        Returns:
            ``operator.index(row)``.

        Raises:
            InternalError: ``row`` is not in ``[0, rows)`` (``INTERNAL_INVARIANT``).
        """
        r = _index(row, "row")
        if not 0 <= r < self.rows:
            raise invariant(f"row {r} is not in [0, {self.rows})")
        return r

    def _device_matrix(self, m: np.ndarray) -> Any:
        """A host matrix on the device, C-contiguous, in ``dtype``.

        Args:
            m: The host matrix (or stack of matrices).

        Returns:
            An ``xp`` array of the same shape.
        """
        return self.xp.asarray(np.ascontiguousarray(m, dtype=self.dtype))

    def _split(self, bits: Sequence[int]) -> tuple[Any, dict[int, int]]:
        """A view of the data with each of ``bits`` (physical) as its own axis of length 2.

        The bits between them are merged (``_split_shape``). The in-place kernels write
        through this view, so it must be a view: a reshape of a non-contiguous array would be
        a copy, and their writes would be lost.

        Args:
            bits: Distinct physical bits.

        Returns:
            ``(view, axis)``: the view, and ``axis[b]`` the axis that holds bit ``b``.

        Raises:
            InternalError: The data is not C-contiguous (``INTERNAL_INVARIANT``).
        """
        if not self._data.flags.c_contiguous:
            raise invariant(f"StateBatch data of shape {tuple(self._data.shape)} is not "
                            "C-contiguous; a reshape would copy it")
        shape, axis = _split_shape(self.rows, self.num_qubits, bits)
        return self._data.reshape(shape), axis

    @staticmethod
    def _parts(view: Any, axis: Mapping[int, int], base: Sequence[Any],
               bits: Sequence[int]) -> list[Any]:
        """The 2^k views of ``view[base]`` with ``bits[i]`` fixed to bit i of the part number.

        Args:
            view: A split view (``_split``, or a gathered sub-array reshaped likewise).
            axis: The view's axis of each bit.
            base: An index per axis of ``view``; the entries on the bits' axes are
                replaced (``base`` itself is not changed).
            bits: The k physical bits to fix.

        Returns:
            The 2^k views; part v reads ``bits[i]`` as bit i of v.
        """
        parts = []
        for v in range(1 << len(bits)):
            idx = list(base)
            for i, b in enumerate(bits):
                idx[axis[b]] = (v >> i) & 1
            parts.append(view[tuple(idx)])
        return parts

    def _collapse(self, qubit: int, outcomes: np.ndarray, what: str,
                  weights: np.ndarray | None) -> tuple[Any, dict[int, int], int, np.ndarray]:
        """``collapse``'s checks and projection, for ``collapse`` and ``reset``.

        Args:
            qubit: The logical qubit.
            outcomes: Host ``(rows,)`` of 0 / 1.
            what: The caller's name, for the error message.
            weights: The rows' ``outcome_weights`` of ``qubit``, or None to compute them.

        Returns:
            ``(view, axis, b, o)``: the split view, its axes, the qubit's physical bit and
            the outcomes as int64, for ``reset`` to go on from.

        Raises:
            InternalError: ``outcomes`` is not ``rows`` values of 0 or 1, ``weights`` is not
                ``(rows, 2)``, or a row's chosen outcome has no positive weight; the state is
                unchanged (``INTERNAL_INVARIANT``).
        """
        q = self._qubits([qubit], what)[0]
        rows = self.rows
        o = np.asarray(outcomes)
        if o.shape != (rows,) or not np.isin(o, (0, 1)).all():
            raise invariant(f"{what}: outcomes must be {rows} values of 0 or 1, "
                            f"got shape {o.shape}")
        o = o.astype(np.int64)
        b = self._pos[q]
        view, axis = self._split([b])
        if weights is None:
            p = self._branch_weights(view, axis, b)
        else:
            p = np.asarray(weights, dtype=np.float64)
            if p.shape != (rows, 2):
                raise invariant(f"{what}: weights must be {rows} x 2, got shape {p.shape}")
        kept = p[np.arange(rows), o]
        bad = np.flatnonzero(~(kept > 0))
        if bad.size:
            listed = ", ".join(f"row {r} has probability {kept[r]:g} for outcome {o[r]}"
                               for r in bad[:8])
            raise invariant(f"{what} of qubit {q}: {listed}"
                            + (f" (and {bad.size - 8} more rows)" if bad.size > 8 else ""))
        self._project(view, axis, b, kept, o)
        return view, axis, b, o

    def _like(self, data: Any) -> StateBatch:
        """A batch of this one's backend, qubits, precision and layout holding ``data``.

        Args:
            data: The amplitudes, an ``xp`` array ``(rows, 2^N)`` in this batch's layout.

        Returns:
            The new ``StateBatch``, which owns ``data``.
        """
        new = object.__new__(StateBatch)
        new._setup(self.backend, self.num_qubits, self.precision, self._pos, data)
        return new

    def _branch_weights(self, view: Any, axis: Mapping[int, int], b: int) -> np.ndarray:
        """Each row's float64 ``Σ |ψ|²`` where physical bit ``b`` reads 0 and where it reads 1.

        Args:
            view: ``self._split([b])[0]``.
            axis: ``self._split([b])[1]``.
            b: The physical bit.

        Returns:
            Host float64 ``(rows, 2)``: column v the weight where bit ``b`` reads v.
        """
        branch = []
        for v in (0, 1):
            idx: list[Any] = [slice(None)] * view.ndim
            idx[axis[b]] = v
            branch.append(self._sq_sums(view[tuple(idx)]))
        return self.backend.to_host(self.xp.stack(branch, axis=1))

    def _project(self, view: Any, axis: Mapping[int, int], b: int, kept: np.ndarray,
                 outcomes: np.ndarray) -> None:
        """Row r keeps the half where bit ``b`` reads ``outcomes[r]``, renormalised, in place.

        The kept half is scaled by ``1 / sqrt(kept[r])`` and the other half zeroed.

        Args:
            view: ``self._split([b])[0]``.
            axis: ``self._split([b])[1]``.
            b: The physical bit.
            kept: Host float64 ``(rows,)``, each row's weight on its outcome, > 0.
            outcomes: Host int64 ``(rows,)`` of 0 / 1.
        """
        rows = self.rows
        factor = np.zeros((rows, 2), dtype=np.float64)
        factor[np.arange(rows), outcomes] = 1 / np.sqrt(kept)
        shape = [1] * view.ndim
        shape[0], shape[axis[b]] = rows, 2
        self._for_pieces([view, self.xp.asarray(factor.astype(self.real_dtype).reshape(shape))],
                         self._scale)

    def _sq_sums(self, a: Any) -> Any:
        """Per-row ``Σ |a|²`` accumulated in float64.

        Args:
            a: An ``xp`` array whose axis 0 is the row (a slice view of the state).

        Returns:
            An ``xp`` float64 array of shape ``(a.shape[0],)``.
        """
        if (self.backend.name == "cupy" and _gk.RAW_MAX_TARGETS > 0
                and a.shape[0] >= _gk.NORMS_MIN_ROWS and _gk.usable(self.xp)):
            return _gk.squared_norms(self.xp, a)
        rows = a.shape[0]
        if self.backend.name == "numpy" and a.ndim > 1:
            ax = 1 + int(np.argmax(a.shape[1:]))
            cuts = _threads.pieces(a.shape[ax], a.size)
            if len(cuts) > 1:
                lead = (slice(None),) * ax

                def one(cut: tuple[int, int]) -> Any:
                    """The rows' sums over one piece.

                    Args:
                        cut: The piece's range along the cut axis.

                    Returns:
                        Float64 ``(rows,)``.
                    """
                    idx = (*lead, slice(*cut))
                    s = np.abs(a[idx])
                    s *= s
                    return s.reshape(rows, -1).sum(axis=1, dtype=np.float64)

                return np.sum(_threads.run(one, cuts), axis=0)
        s = self.xp.abs(a)
        s *= s
        return s.reshape(rows, int(np.prod(s.shape[1:]))).sum(axis=1, dtype=self.xp.float64)

    def _combine_in_place(self, a: list[Any], u: np.ndarray,
                          buf: list[Any] | None = None) -> None:
        """``a[j] <- Σ_i u[j, i] a[i]`` for disjoint views ``a`` of the state, in place.

        On NumPy the views are cut into pieces that the thread pool combines side by side
        (``_for_pieces``), each as ``_combine_piece`` describes.

        Args:
            a: The 2^t slice views of the state (``_parts``), overwritten.
            u: The host ``2^t x 2^t`` matrix; slice i is index i.
            buf: The same slices of the spare array (``_spare_view``), used as the
                temporaries, or None to allocate them.
        """
        if buf is None:
            self._for_pieces(a, lambda piece: self._combine_piece(piece, u))
            return
        d = len(a)
        self._for_pieces([*a, *buf], lambda piece: self._combine_piece(piece[:d], u, piece[d:]))

    def _combine_piece(self, a: list[Any], u: np.ndarray,
                       buf: list[Any] | None = None) -> None:
        """``a[j] <- Σ_i u[j, i] a[i]`` for disjoint views ``a`` of the state, in place.

        Zero entries are skipped. An output that reads only its own slice is a scale; of
        the others, all but one go to a temporary while every input is intact, the last is
        computed into its own slice, then the temporaries are written back. For a dense
        2^t x 2^t ``u`` that is 2^t - 1 slices plus one product, one state's worth. With
        ``buf`` nothing is allocated: temporary j is ``buf[j]``, and the products go through
        the buffer of the slice that is computed in place, which needs none.

        Args:
            a: The 2^t slice views of the state (``_parts``), overwritten.
            u: The host ``2^t x 2^t`` matrix; slice i is index i.
            buf: Arrays shaped as ``a`` that overlap neither it nor one another, or None.
        """
        d = len(a)
        coef = u.astype(self.dtype)
        terms = [[i for i in range(d) if u[j, i] != 0] for j in range(d)]
        own = [j for j in range(d) if all(i == j for i in terms[j])]
        mixed = [j for j in range(d) if j not in own]
        tmp = buf[mixed[-1]] if buf is not None and mixed else None
        pending = [(j, self._combination(a, u, coef, j, terms[j], None,
                                         None if buf is None else buf[j], tmp))
                   for j in mixed[:-1]]
        if mixed:
            j = mixed[-1]
            self._combination(a, u, coef, j, terms[j], a[j], None, tmp)
        for j in own:
            if not terms[j]:
                a[j][...] = 0
            elif u[j, j] != 1:
                a[j] *= coef[j, j]
        for j, tmp in pending:
            a[j][...] = tmp

    @staticmethod
    def _combination(a: list[Any], u: np.ndarray, coef: np.ndarray, j: int,
                     terms: list[int], out: Any, into: Any = None, tmp: Any = None) -> Any:
        """``Σ_{i in terms} u[j, i] a[i]`` into a new array, or into ``out`` (= ``a[j]``).

        A factor of exactly 1 is an add or a copy, not a multiply.

        Args:
            a: The slice views.
            u: The host matrix, compared with 1 and 0.
            coef: ``u`` in the state's dtype, the factors multiplied by.
            j: The output slice.
            terms: The non-empty list of i with ``u[j, i] != 0``.
            out: ``a[j]`` to accumulate in place (every other input still intact), or None
                for a new array.
            into: With ``out`` None, a NumPy array of ``a[j]``'s shape to hold the sum in
                place of a new one.
            tmp: A NumPy array of that shape for each product, in place of a new one.

        Returns:
            The sum: ``out`` itself, ``into``, or the new array.
        """
        if out is None:
            first, rest = terms[0], terms[1:]
            if into is None:
                acc = a[first].copy() if u[j, first] == 1 else a[first] * coef[j, first]
            elif u[j, first] == 1:
                acc = into
                acc[...] = a[first]
            else:
                acc = np.multiply(a[first], coef[j, first], out=into)
        else:
            acc = out
            if j in terms:
                if u[j, j] != 1:
                    acc *= coef[j, j]
                rest = [i for i in terms if i != j]
            else:
                first, rest = terms[0], terms[1:]
                acc[...] = a[first]
                if u[j, first] != 1:
                    acc *= coef[j, first]
        for i in rest:
            if u[j, i] == 1:
                acc += a[i]
            elif tmp is None:
                acc += a[i] * coef[j, i]
            else:
                acc += np.multiply(a[i], coef[j, i], out=tmp)
        return acc

    def _to_bottom(self, qs: Sequence[int]) -> None:
        """Make ``qs[i]`` physical bit i, by one transpose-copy unless it is so already.

        Two copies, through the logical order, when one would exceed the rank limit.

        Args:
            qs: Distinct logical qubits.
        """
        if all(self._pos[q] == i for i, q in enumerate(qs)):
            return
        self._relayout(_bottom_layout(self.num_qubits, qs))

    def _relayout(self, new: Sequence[int]) -> None:
        """Move to layout ``new``, by at most two transpose-copies.

        One transpose-copy, two through the logical order when one would exceed the rank
        limit, none when the layout is ``new`` already. The axis map follows the data step by
        step, so a copy that fails (out of memory) leaves a batch whose map still describes
        its data.

        Args:
            new: The layout, ``new[q]`` the physical bit of qubit q.
        """
        steps = _layout_steps(self._pos, new)
        for i, (shape, perm) in enumerate(steps):
            # Rebinding after each copy frees its source before the next one: the state
            # and one copy, never three arrays. The first of two steps ends in the logical
            # order (_layout_steps).
            if self.backend.name == "numpy":
                # NumPy: copy into the spare array and keep the source as the next spare
                old = self._data
                self._data = self._transposed(old, shape, perm, self._spare())
                self._scratch = old
            else:
                self._data = self._transposed(self._data, shape, perm)
            self._pos = tuple(new) if i == len(steps) - 1 else tuple(range(self.num_qubits))

    def _transposed(self, a: Any, shape: tuple[int, ...], perm: tuple[int, ...],
                    out: Any = None) -> Any:
        """A C-contiguous copy of ``a`` viewed as ``(lead,) + shape`` and transposed by ``perm``.

        On NumPy the copy is cut along its leading axes into pieces that the thread pool
        copies side by side.

        Args:
            a: An ``xp`` array of shape ``(lead, 2^N)``.
            shape: The view of each row (one step of ``_layout_steps``).
            perm: The permutation of the view's axes.
            out: NumPy only: an array of ``a``'s shape and dtype, not overlapping it, to
                copy into; None for a new array.

        Returns:
            The transposed copy, reshaped to ``(lead, 2^N)``: ``out`` when given.
        """
        lead = a.shape[0]
        t = a.reshape((lead, *shape)).transpose((0, *(p + 1 for p in perm)))
        if self.backend.name != "numpy":
            return self.xp.ascontiguousarray(t).reshape(lead, 1 << self.num_qubits)
        if out is None:
            out = np.empty(a.shape, dtype=a.dtype)
        self._copy(out.reshape(t.shape), t)
        return out

    @staticmethod
    def _copy(dst: Any, src: Any) -> None:
        """``dst[...] = src`` for NumPy arrays of one shape, cut into pieces for the thread pool.

        Args:
            dst: The array written; it does not overlap ``src``.
            src: The array read, of any strides.
        """

        def copy(idx: tuple[Any, ...]) -> None:
            """Copy one piece.

            Args:
                idx: The piece's index prefix.
            """
            dst[idx] = src[idx]

        _threads.run(copy, _threads.prefixes(src.shape, src.size))

    def _dense_numpy(self, m: np.ndarray, qs: Sequence[int], upcoming: Sequence[int]) -> None:
        """``apply_dense`` on NumPy: at most one transpose-copy, then one GEMM into the spare.

        Args:
            m: The checked ``(2^k, 2^k)`` complex128 matrix.
            qs: The checked target qubits.
            upcoming: ``apply_dense``'s hint.
        """
        n, k = self.num_qubits, len(qs)
        bits = sorted(self._pos[q] for q in qs)
        at_top = bits[0] == n - k and k < n
        if bits[-1] != k - 1 and not at_top:
            top: list[int] = []
            try:
                nxt = [operator.index(q) for q in upcoming]
            except TypeError:
                nxt = []
            # a pair only while every later layout change stays one transpose within the
            # rank limit: 2 (k + k') + 2 axes at most between two such layouts and the rows
            if (nxt and not set(nxt) & set(qs) and len(set(nxt)) == len(nxt)
                    and all(0 <= q < n for q in nxt) and k + len(nxt) < n
                    and 2 * (k + len(nxt)) + 2 <= _MAX_RANK):
                top = nxt
            new = _paired_layout(n, qs, top)
            plan = _transpose_plan(self._pos, new)
            if top and plan is not None and len(plan[0]) + 1 > _MAX_RANK:
                new = _bottom_layout(n, qs)
            self._relayout(new)
            at_top = False
        base = n - k if at_top else 0
        mm = _reordered(m, [self._pos[q] - base for q in qs])
        out = self._spare()
        dim, rest = 1 << k, 1 << (n - k)
        if at_top:
            np.matmul(self._device_matrix(mm), self._data.reshape(self.rows, dim, rest),
                      out=out.reshape(self.rows, dim, rest))
        else:
            x = self._data.reshape(self.rows * rest, dim)
            _matmul(np, x, self._device_matrix(mm.T), out.reshape(x.shape))
        # the spare array now holds the state: no allocation per gate
        self._data, self._scratch = out, self._data

    def _spare(self) -> Any:
        """Take the spare array of the state's shape and dtype (NumPy), allocating one if needed.

        The caller owns the array returned and stores what it replaces as the next spare.

        Returns:
            An uninitialised array of ``_data``'s shape and dtype that does not overlap it.
        """
        spare, self._scratch = self._scratch, None
        if spare is None or spare.shape != self._data.shape or spare.dtype != self._data.dtype:
            spare = np.empty(self._data.shape, dtype=self._data.dtype)
        return spare

    def _spare_view(self, view: Any) -> Any:
        """The spare array shaped as a split view of the state, for use as temporaries.

        A kernel that writes its temporaries there allocates nothing, so the spare a dense
        block left behind does not add to what the kernel holds. The spare stays the spare:
        its content is not kept between kernels.

        Args:
            view: A view of the whole state (``_split``).

        Returns:
            The spare reshaped to ``view.shape``, or None when there is none of the state's
            shape and dtype (always on CuPy).
        """
        spare = self._scratch
        if (spare is None or self.backend.name != "numpy" or spare.shape != self._data.shape
                or spare.dtype != self._data.dtype or not spare.flags.c_contiguous):
            return None
        return spare.reshape(view.shape)

    def _scale(self, v: list[Any]) -> None:
        """``v[0] *= v[1]`` in place: one piece of a broadcast multiply (``_for_pieces``).

        Args:
            v: The piece of the state's view, and the factor that broadcasts over it.
        """
        self.xp.multiply(v[0], v[1], out=v[0])

    def _for_pieces(self, views: Sequence[Any], fn: Callable[[list[Any]], None],
                    rows: bool = True) -> None:
        """Run an in-place kernel on ``views``, on NumPy cut into pieces for the thread pool.

        The views are cut alike along the longest axis of the first one; a view whose
        length on that axis differs (a factor that broadcasts over it) is passed whole.
        ``fn`` gets the pieces of every view and must write only them. On CuPy, and for
        an array too small to split, it runs once on the views as given.

        Args:
            views: Arrays of one rank; the first is an array the kernel covers whole.
            fn: The kernel on one piece of every view.
            rows: Whether axis 0 (the rows) may be the axis that is cut; False when ``fn``
                holds one value per row.
        """
        first = views[0]
        if self.backend.name == "numpy" and first.ndim > (0 if rows else 1):
            lo = 0 if rows else 1
            ax = lo + int(np.argmax(first.shape[lo:]))
            n = first.shape[ax]
            cuts = _threads.pieces(n, first.size)
            if len(cuts) > 1:
                lead = (slice(None),) * ax

                def one(cut: tuple[int, int]) -> None:
                    """Run the kernel on one piece.

                    Args:
                        cut: The piece's range along the cut axis.
                    """
                    idx = (*lead, slice(*cut))
                    fn([v[idx] if v.shape[ax] == n else v for v in views])

                _threads.run(one, cuts)
                return
        fn(list(views))


__all__ = ["PRECISIONS", "StateBatch"]
