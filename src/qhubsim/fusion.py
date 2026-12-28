# SPDX-License-Identifier: AGPL-3.0-or-later
"""Circuit-level gate fusion: noiseless gates into diagonal / controlled / dense blocks.

Commutation-aware planning on qubit sets, then one product per block. Host side, NumPy
complex128.

A ``Block`` is a unitary in the form one ``StateBatch`` kernel takes:

* ``diagonal``: ``matrix`` is the ``(2^k,)`` diagonal on ``qubits`` (index bit i is
  ``qubits[i]``): ``StateBatch.apply_diagonal(matrix, qubits)``.
* ``controlled``: ``qubits`` is ``controls + targets``; ``matrix`` is the ``2^t x 2^t``
  unitary on the targets (index bit i is ``targets[i]``), applied where control j reads bit j
  of ``ctrl_state``, the identity elsewhere (at least one control):
  ``StateBatch.apply_controlled(matrix, controls, ctrl_state, targets)``.
* ``dense``: ``matrix`` is ``2^k x 2^k`` on ``qubits``:
  ``StateBatch.apply_dense(matrix, qubits)``.

The kind is read off the matrix, never the gate's name (``classify``): diagonal when
every off-diagonal entry is within ``STRUCTURE_TOL``; controlled when, for some
non-empty set of matrix bits and a value for each, the matrix is the identity on every
column where those bits do not all take their values and keeps the other columns inside
that subspace (any bit positions, either polarity, as many controls as the matrix has); else
dense.

``fuse`` rules:

* Fences: a ``Measure``, ``Reset``, ``Barrier``, ``IfElse`` and every Gate that carries
  noise. A fence ends the run of blocks before it, passes through unchanged (the same
  object; an ``IfElse`` comes back as a new ``IfElse`` with its bodies fused the same way)
  and nothing moves across it. A noisy gate is never merged or dropped, the identity gate
  that carries a measure's noise included.
* Between fences, the noiseless gates are planned into blocks in three steps. A gate only
  ever moves past gates on other qubits (disjoint support is the only commutation used).

  1. Fold (``_fold``): the one-qubit gates waiting on a qubit join the next wider gate on
     it. A non-diagonal one does not join a diagonal gate, which keeps the latter diagonal.
  2. Grow (``_grow``): the first gate left opens a block, which takes the earliest gate
     that shares a qubit with it, fits, and has no gate left before it on any of its
     qubits, until there is none.
  3. Pack (``_pack``): each block in turn joins the latest block that shares a qubit with
     it, or else the newest block after that one that it fits (at most ``LOOKBACK`` tried).

  Growing breaks up long diagonal runs (a QFT, a dense QAOA), so the gates are also packed
  directly, without steps 1 and 2, and the plan with fewer blocks is used. Every step is
  linear in the gate count.
* Diagonal gates and blocks join while their qubit union has at most
  ``max(diag_max_width, max_width)`` qubits, and the block stays diagonal; any other join
  needs the union within ``max_width``. A gate wider than the cap it needs forms a block
  of its own.
* A block of one gate is ``classify`` of that gate (a dense one shares the gate's
  matrix). A block of several is their product on its qubits in ascending order, built
  in the block's own 2^k space, and is classified by that product, so a merged block can
  still come out controlled or diagonal.
* ``max_width = 0`` classifies every noiseless gate in place: no merging, no reordering.

Fusion never folds ``Circuit.global_phase`` in, never writes a gate's matrix, and is
deterministic.
"""

from __future__ import annotations

import operator
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from qhubsim.errors import InternalError, UsageError
from qhubsim.ir import Barrier, Gate, IfElse, Measure, Op, Reset, else_chain, frozen_matrix
from qhubsim.validate import MAX_GATE_ARITY

KINDS = ("diagonal", "controlled", "dense")
"""The values of ``Block.kind``, ``"diagonal"``, ``"controlled"`` and ``"dense"``."""

STRUCTURE_TOL = 1e-12
"""An entry within this (1e-12) of its structural value (0 off the diagonal, the identity
column outside a controlled subspace) is read as that value."""

LOOKBACK = 32
"""The most blocks (32) after the latest one sharing a qubit that a block tries to join."""

MAX_FUSION_WIDTH = MAX_GATE_ARITY
"""The largest ``max_width`` / ``diag_max_width`` ``fuse`` accepts, 10 qubits (a
2^10 x 2^10 matrix); equal to ``qhubsim.validate.MAX_GATE_ARITY``."""


@dataclass(frozen=True, eq=False)
class Block:
    """A fused unitary in the form of one ``StateBatch`` kernel (module docstring).

    Construction checks that the matrix's shape fits the kind and the qubits, and stores
    the matrix as a read-only complex128 array (``qhubsim.ir.frozen_matrix``: a view of an
    array that is read-only already, so a one-gate dense block shares its gate's matrix).
    Compares by identity.

    Attributes:
        kind: One of ``KINDS``.
        qubits: The matrix qubits (dense, diagonal) or ``controls + targets``
            (controlled), all distinct.
        matrix: The ``2^k x 2^k`` matrix (dense), the ``(2^k,)`` diagonal (diagonal) or the
            ``2^t x 2^t`` target unitary (controlled); index bit i is ``qubits[i]``
            (``targets[i]`` when controlled).
        controls: The control qubits, the first ``len(controls)`` of ``qubits``; ``()``
            unless controlled.
        ctrl_state: The value the controls must read, control j as bit j; 0 unless
            controlled.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when the kind is not one of ``KINDS``,
            a qubit repeats, or the matrix shape, the controls or ``ctrl_state`` do not fit
            the kind (a controlled block needs at least one control and one target).
    """

    kind: str
    qubits: tuple[int, ...]
    matrix: np.ndarray
    controls: tuple[int, ...] = ()
    ctrl_state: int = 0

    def __post_init__(self) -> None:
        qubits = tuple(int(q) for q in self.qubits)
        controls = tuple(int(q) for q in self.controls)
        matrix = frozen_matrix(self.matrix)
        k, c = len(qubits), len(controls)
        if self.kind == "diagonal":
            ok = matrix.shape == (1 << k,) and c == 0
        elif self.kind == "dense":
            ok = matrix.shape == (1 << k, 1 << k) and c == 0
        elif self.kind == "controlled":
            t = 1 << (k - c)
            ok = (1 <= c < k and qubits[:c] == controls and matrix.shape == (t, t)
                  and 0 <= self.ctrl_state < 1 << c)
        else:
            ok = False
        if not ok or len(set(qubits)) != k:
            raise InternalError(
                "INTERNAL_INVARIANT",
                f"Block(kind={self.kind!r}, qubits={qubits}, controls={controls}, "
                f"ctrl_state={self.ctrl_state}) cannot hold a matrix of shape {matrix.shape}")
        object.__setattr__(self, "qubits", qubits)
        object.__setattr__(self, "controls", controls)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "ctrl_state", int(self.ctrl_state))

    @property
    def targets(self) -> tuple[int, ...]:
        """The qubits after the controls, which is all of ``qubits`` unless controlled."""
        return self.qubits[len(self.controls):]


# ---- classification ---------------------------------------------------------------------

def _sealed(a: np.ndarray) -> np.ndarray:
    """Mark an array made here, which nothing else holds, read-only.

    A Block then takes it as a view instead of copying it (``ir.frozen_matrix``).

    Args:
        a: The array; its ``writeable`` flag is cleared in place.

    Returns:
        ``a`` itself.
    """
    a.flags.writeable = False
    return a


def _diagonal_of(m: np.ndarray) -> np.ndarray | None:
    """The diagonal of ``m``, if every off-diagonal entry is within tolerance.

    Args:
        m: A square ``2^k x 2^k`` matrix.

    Returns:
        A read-only copy of the diagonal, shape ``(2^k,)``; None when an off-diagonal entry
        exceeds ``STRUCTURE_TOL`` in absolute value.
    """
    dim = m.shape[0]
    a = np.abs(m)
    a.flat[::dim + 1] = 0.0
    if dim > 1 and a.max() > STRUCTURE_TOL:
        return None
    return _sealed(m.diagonal().copy())


def _controls_of(m: np.ndarray) -> tuple[list[int], int, list[int], np.ndarray] | None:
    """The controlled structure of a non-diagonal ``m``, or None when it has no control.

    The columns that differ from the identity's are the controlled subspace's, so the
    controls are the bits those columns all agree on (the most controls the matrix has);
    those columns must also have no weight outside the subspace.

    Args:
        m: A square, non-diagonal ``2^k x 2^k`` matrix.

    Returns:
        ``(ctrl_pos, ctrl_state, tgt_pos, u)``: the control bit positions; the value each
        must read, packed as ``ctrl_state`` (bit j for ``ctrl_pos[j]``); the target bit
        positions; and the read-only ``2^t x 2^t`` target unitary, index bit i on
        ``tgt_pos[i]``. Every position list is ascending. None when ``m`` has no control.
    """
    dim = m.shape[0]
    if dim < 4:
        return None
    off = np.abs(m - np.eye(dim)) > STRUCTURE_TOL
    active = np.flatnonzero(off.any(axis=0))
    if active.size == 0 or active.size == dim:
        return None
    # cast: numpy's stubs give ufunc.reduce no overload for a plain call (out and keepdims
    # left at their defaults)
    agree = int(cast(Any, np.bitwise_and).reduce(active))
    either = int(cast(Any, np.bitwise_or).reduce(active))
    mask = (dim - 1) & ~(agree ^ either)
    if mask == 0:
        return None
    value = agree & mask
    inside = (np.arange(dim) & mask) == value
    if off[np.ix_(~inside, active)].any():
        return None
    k = dim.bit_length() - 1
    ctrl_pos = [b for b in range(k) if mask >> b & 1]
    tgt_pos = [b for b in range(k) if not mask >> b & 1]
    state = sum(((value >> p) & 1) << j for j, p in enumerate(ctrl_pos))
    sub = np.flatnonzero(inside)      # ascending: subspace entry r has target bit i = r's bit i
    return ctrl_pos, state, tgt_pos, _sealed(m[np.ix_(sub, sub)])


def _nondiagonal_block(m: np.ndarray, qubits: tuple[int, ...]) -> Block:
    """The Block of a non-diagonal matrix: controlled if it has a control, else dense.

    Args:
        m: A non-diagonal ``2^k x 2^k`` matrix, index bit i on ``qubits[i]``.
        qubits: The qubits ``m`` acts on.

    Returns:
        A ``controlled`` Block (``_controls_of``), its qubits the controls then the
        targets, each in ascending bit position of ``m``; else a ``dense`` Block of ``m`` on
        ``qubits``.
    """
    found = _controls_of(m)
    if found is None:
        return Block("dense", qubits, m)
    ctrl_pos, state, tgt_pos, u = found
    controls = tuple(qubits[p] for p in ctrl_pos)
    return Block("controlled", controls + tuple(qubits[p] for p in tgt_pos), u, controls,
                 state)


def _block_of(m: np.ndarray, qubits: tuple[int, ...]) -> Block:
    """The Block of matrix ``m`` on ``qubits``, its kind read off the matrix.

    Args:
        m: A ``2^k x 2^k`` unitary, index bit i on ``qubits[i]``.
        qubits: The qubits ``m`` acts on.

    Returns:
        A ``diagonal`` Block when every off-diagonal entry is within
        ``STRUCTURE_TOL`` (``_diagonal_of``), else ``_nondiagonal_block``'s.
    """
    d = _diagonal_of(m)
    return _nondiagonal_block(m, qubits) if d is None else Block("diagonal", qubits, d)


def classify(gate: Gate) -> Block:
    """The Block of one gate, no merging (what the engine applies with fusion off).

    Reads the kind off ``gate.matrix`` (module docstring). The gate's noise is ignored:
    applying it is the caller's business.

    Args:
        gate: The gate to classify.

    Returns:
        A ``diagonal``, ``controlled`` or ``dense`` Block on the gate's qubits. A dense
        Block shares the gate's matrix; a diagonal or controlled one holds a new array.
    """
    return _block_of(gate.matrix, gate.qubits)


# ---- fusion -----------------------------------------------------------------------------

def _sub_index(idx: np.ndarray, positions: Sequence[int]) -> np.ndarray:
    """For every index of a block's 2^k space, the gate's sub-index.

    Args:
        idx: Integer indices of the block's 2^k space.
        positions: For each gate bit i, the block bit it sits on.

    Returns:
        An integer array shaped as ``idx`` whose entry has, as bit i, bit ``positions[i]``
        of the index.
    """
    sub = np.zeros_like(idx)
    for i, p in enumerate(positions):
        sub |= ((idx >> p) & 1) << i
    return sub


def _left_multiply(acc: np.ndarray, k: int, u: np.ndarray, positions: Sequence[int]
                   ) -> np.ndarray:
    """``E @ acc`` for ``E`` the gate ``u`` in the block's 2^k space, without forming ``E``.

    Args:
        acc: The ``2^k x 2^k`` product so far; not written.
        k: The block's qubit count.
        u: The gate's ``2^g x 2^g`` matrix, index bit i on block bit ``positions[i]``.
        positions: For each gate bit i, the block bit it sits on.

    Returns:
        The ``2^k x 2^k`` product, a new array.
    """
    g = len(positions)
    if g == 1:      # the common case: the qubit's axis between the bits above and below it
        r: np.ndarray = np.matmul(u, acc.reshape(1 << (k - 1 - positions[0]), 2, -1))
        return r.reshape(acc.shape)
    t = acc.reshape((2,) * k + (1 << k,))     # axis a holds block bit k-1-a
    ut = u.reshape((2,) * (2 * g))            # axis a: output bit g-1-a; g+a: input bit g-1-a
    r = np.tensordot(ut, t, axes=([2 * g - 1 - i for i in range(g)],
                                  [k - 1 - positions[i] for i in range(g)]))
    r = np.moveaxis(r, list(range(g)), [k - 1 - positions[g - 1 - a] for a in range(g)])
    return r.reshape(1 << k, 1 << k)


class _Open:
    """A block under construction, opened with one gate.

    Args:
        gate: The block's first gate.
        diag: That gate's diagonal (``_diagonal_of``), or None if it is not diagonal.

    Attributes:
        qubits: The union of the members' qubits.
        diagonal: Whether every member is diagonal.
        members: The gates in application order, each with its diagonal (None if not
            diagonal); empty once another block has absorbed this one.
    """

    __slots__ = ("qubits", "diagonal", "members")  # noqa: RUF023 - the docstring's order

    def __init__(self, gate: Gate, diag: np.ndarray | None) -> None:
        self.qubits = set(gate.qubits)
        self.diagonal = diag is not None
        self.members = [(gate, diag)]

    def fits(self, other: _Open, width: int, diag_width: int) -> bool:
        """Whether this block and ``other`` may become one under the width caps.

        Args:
            other: The other block.
            width: The cap unless both are diagonal.
            diag_width: The cap when both are diagonal.

        Returns:
            True when the union of their qubits is within the cap.
        """
        cap = diag_width if self.diagonal and other.diagonal else width
        return len(self.qubits | other.qubits) <= cap

    def absorb(self, other: _Open) -> None:
        """Take over the members of ``other``, applied after this block's, and empty it.

        Args:
            other: The block to absorb.
        """
        self.qubits |= other.qubits
        self.diagonal = self.diagonal and other.diagonal
        self.members += other.members
        other.members = []

    def finish(self) -> Block:
        """The Block the members make.

        One member is classified as ``classify`` would (a dense Block shares its
        gate's matrix). Several are multiplied in the block's own 2^k space, its qubits in
        ascending order: the diagonals entrywise when every member is diagonal, else each
        member left-multiplied onto the product (a diagonal one by scaling rows); the
        product is then classified (``_block_of``), so it can still come out
        controlled or diagonal.

        Returns:
            The finished Block.
        """
        if len(self.members) == 1:
            gate, diag = self.members[0]
            if diag is not None:
                return Block("diagonal", gate.qubits, diag)
            return _nondiagonal_block(gate.matrix, gate.qubits)
        qubits = tuple(sorted(self.qubits))
        k = len(qubits)
        at = {q: i for i, q in enumerate(qubits)}
        idx = np.arange(1 << k)
        if self.diagonal:
            d = np.ones(1 << k, dtype=np.complex128)
            for gate, diag in self.members:      # every diag is set: the block is diagonal
                d *= cast(np.ndarray, diag)[_sub_index(idx, [at[q] for q in gate.qubits])]
            return Block("diagonal", qubits, _sealed(d))
        acc = np.eye(1 << k, dtype=np.complex128)
        for gate, diag in self.members:
            positions = [at[q] for q in gate.qubits]
            if diag is not None:      # D @ acc scales the rows
                acc *= diag[_sub_index(idx, positions)][:, None]
            else:
                acc = _left_multiply(acc, k, gate.matrix, positions)
        return _block_of(_sealed(np.ascontiguousarray(acc)), qubits)


def _fold(gates: list[_Open], width: int, diag_width: int) -> list[_Open]:
    """Join each run of one-qubit gates to the next wider gate on its qubit.

    A run that does not fit there, or that would make a diagonal gate non-diagonal, stays a
    block of its own at the place of its first gate.

    Args:
        gates: One block per gate, in order; changed in place.
        width: The cap unless both sides of a join are diagonal.
        diag_width: The cap when both are.

    Returns:
        The blocks left, in an order that applies the gates correctly.
    """
    waiting: dict[int, _Open] = {}      # the run on each qubit since the last wider gate
    for gate in gates:
        if len(gate.qubits) == 1:
            (q,) = gate.qubits
            if q in waiting:
                waiting[q].absorb(gate)
            else:
                waiting[q] = gate
            continue
        for q in gate.qubits:
            run = waiting.pop(q, None)
            if (run is not None and (run.diagonal or not gate.diagonal)
                    and gate.fits(run, width, diag_width)):
                gate.members[:0] = run.members
                run.members = []
    return [g for g in gates if g.members]


def _grow(groups: list[_Open], width: int, diag_width: int) -> list[_Open]:
    """Grow one block at a time from the first group left.

    A group is ready when it is the first one left on each of its qubits. The block takes
    the earliest ready group that shares a qubit with it and fits, until there is none.
    Only the first group left on each of the block's qubits is looked at, so the cost per
    group does not depend on the circuit's size.

    Args:
        groups: The groups, in order; changed in place.
        width: The cap unless both sides of a join are diagonal.
        diag_width: The cap when both are.

    Returns:
        The blocks, in order.
    """
    left: defaultdict[int, deque[int]] = defaultdict(deque)     # per qubit, the groups left
    for i, group in enumerate(groups):
        for q in group.qubits:
            left[q].append(i)
    blocks = []
    for first, block in enumerate(groups):
        if not block.members:
            continue
        blocks.append(block)
        taken: int | None = first
        while taken is not None:
            for q in groups[taken].qubits:
                left[q].popleft()
            if taken != first:
                block.absorb(groups[taken])
            heads = sorted({left[q][0] for q in block.qubits if left[q]})
            taken = next((i for i in heads if block.fits(groups[i], width, diag_width)
                          and all(left[q][0] == i for q in groups[i].qubits)), None)
    return blocks


def _pack(groups: list[_Open], width: int, diag_width: int) -> list[_Open]:
    """Join each group to an earlier block, or keep it as a new block at the end.

    The latest block that shares a qubit with the group is tried first, then the blocks
    after it, newest first, at most ``LOOKBACK`` of them; the group commutes past the blocks
    in between, which act on other qubits.

    Args:
        groups: The groups, in order; changed in place.
        width: The cap unless both sides of a join are diagonal.
        diag_width: The cap when both are.

    Returns:
        The blocks, in order.
    """
    blocks: list[_Open] = []
    last: dict[int, int] = {}       # the latest block on each qubit
    for group in groups:
        end = len(blocks)
        floor = max((last.get(q, -1) for q in group.qubits), default=-1)
        tries = [floor] if floor >= 0 else []
        tries += range(end - 1, max(floor, end - 1 - LOOKBACK), -1)
        chosen = next((i for i in tries if blocks[i].fits(group, width, diag_width)), end)
        for q in group.qubits:
            last[q] = chosen
        if chosen == end:
            blocks.append(group)
        else:
            blocks[chosen].absorb(group)
    return blocks


def _plan(gates: list[Gate], width: int, diag_width: int) -> list[Block]:
    """The Blocks of the noiseless gates between two fences (module docstring).

    Args:
        gates: The gates, in order.
        width: The checked ``max_width``; 0 classifies each gate alone.
        diag_width: The checked ``diag_max_width``, at least ``width``.

    Returns:
        The finished Blocks, in order.
    """
    if width == 0:
        return [classify(g) for g in gates]
    members = [(g, _diagonal_of(g.matrix)) for g in gates]
    caps = (width, diag_width)
    grown = _pack(_grow(_fold([_Open(*m) for m in members], *caps), *caps), *caps)
    packed = _pack([_Open(*m) for m in members], *caps)
    return [b.finish() for b in min(grown, packed, key=len)]


def _width(value: Any, name: str) -> int:
    """Check a fusion width argument.

    Args:
        value: The width as given.
        name: The argument's name, for the message.

    Returns:
        The width as an int, 0 to ``MAX_FUSION_WIDTH``.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` when ``value`` is not an integer or is outside 0 to
            ``MAX_FUSION_WIDTH``.
    """
    try:
        if isinstance(value, bool):
            raise TypeError
        w = operator.index(value)
    except TypeError:
        raise UsageError("USAGE_BAD_VALUE",
                         f"fusion {name} must be an integer, got {value!r}") from None
    if not 0 <= w <= MAX_FUSION_WIDTH:
        raise UsageError("USAGE_BAD_VALUE",
                         f"fusion {name} must be 0 (off) to {MAX_FUSION_WIDTH}, got {w}")
    return w


def _fuse(ops: Sequence[Op], width: int, diag_width: int) -> list[Any]:
    """``fuse`` on checked widths.

    Args:
        ops: IR ops (``Circuit.ops`` or an ``if`` body).
        width: The checked ``max_width``; 0 classifies each gate alone.
        diag_width: The checked ``diag_max_width``, at least ``width``.

    Returns:
        ``fuse``'s list. Typed ``list[Any]`` because the fused ``if`` bodies go into an
        ``IfElse``, whose annotation names IR ops only, and they hold Blocks too.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when an element of ``ops`` is not an IR op.
    """
    out: list[Any] = []
    run: list[Gate] = []        # the noiseless gates since the last fence
    for op in ops:
        if isinstance(op, Gate) and not op.noise:
            run.append(op)
            continue
        out.extend(_plan(run, width, diag_width))
        run = []
        if isinstance(op, IfElse):
            # every body fused; the else-if chain walked in a loop (each link a new IfElse
            # whose else_ops is the next one), so a long chain does not recurse, and true
            # nesting costs one frame per level (this one; no helper in between)
            chain = else_chain(op)
            node = IfElse(chain[-1].cond, tuple(_fuse(chain[-1].then_ops, width, diag_width)),
                          tuple(_fuse(chain[-1].else_ops, width, diag_width)))
            for link in reversed(chain[:-1]):
                node = IfElse(link.cond, tuple(_fuse(link.then_ops, width, diag_width)),
                              (node,))
            out.append(node)
        elif isinstance(op, (Gate, Measure, Reset, Barrier)):
            out.append(op)
        else:
            raise InternalError("INTERNAL_INVARIANT",
                                f"fuse: {type(op).__name__} is not an IR op")
    out.extend(_plan(run, width, diag_width))
    return out


def fuse(ops: Sequence[Op], max_width: int, diag_max_width: int = 10) -> list[Block | Op]:
    """Fuse the noiseless gates of ``ops`` into Blocks (rules in the module docstring).

    Args:
        ops: IR ops (``Circuit.ops`` or an ``if`` body).
        max_width: The most qubits a dense or controlled block may merge into, 0 to 10;
            0 classifies each gate alone, with no merging.
        diag_max_width: The most qubits a block of diagonal gates may merge into, 0 to 10;
            raised to ``max_width`` when smaller, and unused when ``max_width`` is 0.

    Returns:
        A new list: Blocks in place of the noiseless gates, the other ops (fences) as they
        were and in their original order, each ``IfElse`` replaced by one with fused
        bodies. Blocks between two fences may be reordered where they commute.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` for a width that is not an integer in 0..10.
        InternalError: ``INTERNAL_INVARIANT`` when an element of ``ops`` is not an IR op.
    """
    width = _width(max_width, "max_width")
    diag_width = max(_width(diag_max_width, "diag_max_width"), width)
    return _fuse(ops, width, diag_width)


__all__ = ["KINDS", "LOOKBACK", "MAX_FUSION_WIDTH", "STRUCTURE_TOL", "Block", "classify",
           "fuse"]
