# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dynamic routes: ``if``/``else``, ``reset``, or a qubit used after its measurement.

* ``shot_branching`` (noiseless): one row starts with all the shots; a measurement splits
  each row's shots binomially between its two outcomes and a row whose outcomes both got
  shots becomes two collapsed rows. The work follows the number of distinct outcome
  histories, not the shots.
* ``batched_trajectory_dynamic`` (with ``@noise``): one trajectory per shot, every row of
  multiplicity 1, in chunks of rows; each row draws its own branch of every channel and its
  own outcome of every measurement, so rows never multiply.

The program
-----------
The fused op tree (``qhubsim.fusion.fuse``, ``if`` bodies fused the same way) is lowered to a
flat program with jumps: an ``if`` is a conditional jump (``_Branch``: the rows whose condition
is false jump to the else body) and an unconditional one over the else body (``_Jump``), so a
row's place in the program is one integer and every jump goes forward. Rows are grouped by that
position: a group is one ``qhubsim.state.StateBatch`` whose rows all run the same next
instruction. A ``_Branch`` whose condition is the same on every row moves the group as a whole;
otherwise it splits the group in two (``StateBatch.split_rows``), and the group at the smallest
position always runs next, so groups that meet at the same position (after the ``if``) are
merged back (``StateBatch.extend``) before it runs again.

A measurement whose qubit no later instruction touches and whose clbit no later condition
reads (a static scan of the flat program, else bodies included, so it errs towards
measuring in place) is *terminal* (``_Defer``): it only records which qubit the clbit reads,
and the qubit is read when the row reaches the end, from one joint sample of its final
state (one ``sample_indices`` call per row of several shots, one ``StateBatch.measure`` for
all the rows of one shot). A GHZ or random state measured at the end therefore stays one
row. A later write of the same clbit overrides the record, as the last write wins. A reset
of a qubit that no later instruction touches is dropped, so ``c = measure q; reset q;`` at the
end also stays one row.

The rows' classical side lives on the host: ``shots`` (int64), the clbits (a rows x
num_clbits uint8 matrix, so a condition compares registers of any width bit by bit), the
deferred reads, the outcome history (one column per non-terminal measure or reset) and a
64-bit key.

Memory
------
The device holds at most ``rows`` (the engine's chunk size, from the free memory) rows over all
groups. When a split would exceed it, the second children that do not fit are *parked*: only
their shots, outcome history and program position are kept, on the host, and their state is
dropped. When the device is empty the parked rows are materialised from ``|0…0⟩`` and replayed:
up to their parking position every measure and reset takes the outcome its history recorded,
after which they branch normally. A parked row costs its history, not its state, on either
backend; the price is the replay of its prefix.

Randomness
----------
Every random decision is keyed to its branch, not to the order in which rows are
processed, so the counts do not depend on the chunk size, the merges or the replays.
Shot branching: a row's key folds its outcome history into the seed; at a measurement a row
of n > 1 shots splits them with ``binomial(n, p1)`` from a generator seeded by (key,
measurement number), a row of one shot compares p1 with a uniform hashed from the same, and
a final row of several shots samples its terminal reads with a sampler seed hashed from its
key (one of a single shot as a trajectory does). Trajectories: row t's key is hashed from the
seed and its trajectory number; channel occurrence c, measurement m and the final read j
draw uniforms hashed from (key, c), (key, m) and (key, j). Measurements and channel
occurrences are numbered on the program, which fusion does not change.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

from ._engine_common import _apply_block, _channels, _lower_noisy_gate, _RouteOutput, _Tally
from .backend import Backend
from .channel_apply import apply_channel_with
from .errors import invariant
from .fusion import Block, fuse
from .ir import Barrier, Circuit, Condition, Gate, IfElse, Measure, Reset, else_chain
from .noise import Channel
from .sampling import sample_indices
from .state import StateBatch

if TYPE_CHECKING:
    import numpy.typing as npt

    from .engine import RunOptions

_log = logging.getLogger(__name__)

CERTAIN: dict[str, float] = {"single": 1e-6, "double": 1e-12}
"""The ``shot_branching`` route's snap threshold on a measured qubit's p(1), per precision.

1e-6 for ``"single"``, 1e-12 for ``"double"``. A p(1) within the threshold of 0 or 1 is taken
as exactly 0 or 1, so the row neither splits nor collapses onto an outcome whose weight is
only rounding, which would renormalise noise into a state. p(1) is the row's weight where
the qubit reads 1 over its total weight, both summed in float64.

By a rough estimate, not a bound, each fused block of k <= 10 qubits adds about 2^k ε² of
rounding weight (ε the amplitudes' unit roundoff, 6e-8 in single, 1.1e-16 in double): 3.7e-12
for the widest block in single, so 1e-6 leaves room for some 10^5 such blocks.

The cost is that an outcome of real probability below the threshold is never drawn at a
mid-circuit measurement or reset; terminal reads are sampled from |ψ|² without the snap. The
noisy ``batched_trajectory_dynamic`` route does not snap."""

_TAG_PATH, _TAG_SPLIT, _TAG_MEASURE, _TAG_NOISE, _TAG_FINAL, _TAG_SEED, _TAG_TRAJECTORY = \
    range(1, 8)
"""Domains of the hashed draws (the top byte of the salt), so no two kinds of draw of one
key share a value."""

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_SHIFTS = tuple(np.uint64(s) for s in (30, 27, 31, 11, 56))


# ---------------------------------------------------------------- hashed draws

def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser on a uint64 array (wrapping arithmetic, no warnings).

    Args:
        x: The values to mix, read as uint64.

    Returns:
        A new uint64 array of ``x``'s shape.
    """
    z = np.asarray(x, dtype=np.uint64) + _GOLDEN
    z = (z ^ (z >> _SHIFTS[0])) * _MIX1
    z = (z ^ (z >> _SHIFTS[1])) * _MIX2
    return cast(np.ndarray, z ^ (z >> _SHIFTS[2]))


def _hash(key: np.ndarray, tag: int, index: Any) -> np.ndarray:
    """A uint64 for each key and draw ``index`` of kind ``tag``.

    Args:
        key: The rows' uint64 keys.
        tag: The kind of draw, one of the ``_TAG_*`` domains (the salt's top byte).
        index: The draw's number: an int or an array below 2^56, broadcast against
            ``key``.

    Returns:
        A uint64 array of at least one dimension, ``key`` and ``index`` broadcast.
    """
    salt = (np.uint64(tag) << _SHIFTS[4]) | np.atleast_1d(np.asarray(index, dtype=np.uint64))
    return _mix(np.asarray(key, dtype=np.uint64) ^ _mix(salt))


def _unit(h: np.ndarray) -> np.ndarray:
    """Uniforms in [0, 1) from the top 53 bits of uint64 hashes.

    Args:
        h: uint64 hashes (``_hash``).

    Returns:
        A float64 array of ``h``'s shape.
    """
    return cast(np.ndarray, (h >> _SHIFTS[3]).astype(np.float64) * (1.0 / 9007199254740992.0))


# ---------------------------------------------------------------- the flat program

class _Apply(NamedTuple):
    """Apply a fused Block to every row.

    Attributes:
        block: The Block.
    """

    block: Block


class _Noise(NamedTuple):
    """Apply a channel, each row drawing its own branch.

    Attributes:
        channel: The channel.
        qubits: The qubits it acts on.
        occurrence: The channel occurrence's number: its draws' index.
    """

    channel: Channel
    qubits: tuple[int, ...]
    occurrence: int       # the channel occurrence's number: its draws' index


class _Measure(NamedTuple):
    """A measurement read in place: each row's outcome is drawn (or split) here.

    Attributes:
        qubit: The measured qubit.
        clbit: The clbit written.
        column: Its outcome's column in the history, and its draws' index (-1 until
            ``_lower`` numbers it).
    """

    qubit: int
    clbit: int
    column: int           # its outcome's column in the history, and its draws' index


class _Defer(NamedTuple):
    """A terminal measurement: the clbit is read from the qubit at the end.

    Attributes:
        qubit: The measured qubit.
        clbit: The clbit written.
    """

    qubit: int
    clbit: int


class _Reset(NamedTuple):
    """A reset: each row's qubit collapsed onto an outcome (drawn or split), then set to 0.

    Attributes:
        qubit: The qubit reset.
        column: Its outcome's column in the history, and its draws' index (-1 until
            ``_lower`` numbers it).
    """

    qubit: int
    column: int


class _Branch(NamedTuple):
    """The rows whose ``cond`` is false go to ``target``; the others to the next one.

    Attributes:
        cond: The ``if`` condition.
        target: The program position of the else body (or of what follows the ``if``).
    """

    cond: Condition
    target: int


class _Jump(NamedTuple):
    """Every row goes to ``target``: the jump over an else body, or a dropped reset's no-op.

    Attributes:
        target: The program position after the else body (or after the dropped reset).
    """

    target: int


class _Program(NamedTuple):
    """A circuit lowered to a flat program (``_lower``, module docstring).

    Attributes:
        instrs: The instructions in order: ``_Apply``, ``_Noise``,
            ``_Measure``, ``_Defer``, ``_Reset``, ``_Branch`` and
            ``_Jump``. A row's position is an index into it; ``len(instrs)`` is the
            end.
        columns: The non-terminal measures and resets: the width of the outcome history.
        deferred: The qubits a terminal measurement reads, ascending.
        blocks: The ``_Apply`` instructions.
    """

    instrs: tuple[Any, ...]
    columns: int                 # non-terminal measures and resets: the history's width
    deferred: tuple[int, ...]    # the qubits a terminal measurement reads, ascending
    blocks: int


def _lower(circuit: Circuit, width: int) -> _Program:
    """The fused circuit as a flat program (module docstring).

    A noisy gate is its own block (none for an exact identity, such as the ``id`` that carries
    a multi-qubit measure's noise) followed by its channels in stacked order; a measure's
    channels stand before it, applied before the readout; barriers go. An ``if`` with an empty
    else body has no ``_Jump``; one with both bodies empty leaves nothing. A backward scan then
    finds the terminal measurements, which become ``_Defer``, and the resets of a qubit
    nothing later uses, which change no outcome and become a ``_Jump`` to the next position
    (the slot stays, so every target does). The other measurements and resets are numbered by
    their history column.

    Args:
        circuit: A validated dynamic circuit.
        width: The fusion width.

    Returns:
        The ``_Program``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when fusion left a noiseless gate, or an op is
            not an IR op.
    """
    instrs: list[Any] = []
    occurrence = 0

    def channels(chans: Sequence[Channel], qubits: tuple[int, ...]) -> None:
        """Append a ``_Noise`` per channel, numbering the occurrences in order.

        Args:
            chans: The channels, in their stacked order.
            qubits: The qubits every one of them acts on.
        """
        nonlocal occurrence
        for channel in chans:
            instrs.append(_Noise(channel, qubits, occurrence))
            occurrence += 1

    def emit(items: Sequence[Any]) -> None:
        """Append the instructions of a fused op list, ``if`` bodies included.

        Args:
            items: ``qhubsim.fusion.fuse``'s list, or a fused ``if`` body.

        Raises:
            InternalError: ``INTERNAL_INVARIANT`` for a noiseless gate (fusion makes those
                Blocks) or an item that is not an IR op.
        """
        for item in items:
            if isinstance(item, Block):
                instrs.append(_Apply(item))
            elif isinstance(item, Barrier):
                continue
            elif isinstance(item, Gate):              # fuse passes only noisy gates through
                if not item.noise:
                    raise invariant(f"fusion left the noiseless gate {item.name!r}")
                block, chans = _lower_noisy_gate(item)
                if block is not None:
                    instrs.append(_Apply(block))
                channels(chans, item.qubits)
            elif isinstance(item, Measure):
                channels(_channels(item.noise, 1), (item.qubit,))
                instrs.append(_Measure(item.qubit, item.clbit, -1))
            elif isinstance(item, Reset):
                instrs.append(_Reset(item.qubit, -1))
            elif isinstance(item, IfElse):
                # An else-if chain in a loop (ir.else_chain), not by recursion: each link's
                # else body is everything emitted after its jump slot, so the links are
                # patched from the last back, each once its else body is final.
                links = []
                chain = else_chain(item)
                for link in chain:
                    at = len(instrs)
                    instrs.append(None)               # the _Branch, once its target is known
                    emit(link.then_ops)
                    jump = len(instrs)
                    instrs.append(None)               # the _Jump over the else body
                    links.append((link.cond, at, jump))
                emit(chain[-1].else_ops)
                for cond, at, jump in reversed(links):
                    if len(instrs) > jump + 1:
                        instrs[at] = _Branch(cond, jump + 1)
                        instrs[jump] = _Jump(len(instrs))
                        continue
                    instrs.pop()                      # no else body: no jump
                    if len(instrs) == at + 1:
                        instrs.pop()                  # no body at all: no branch
                    else:
                        instrs[at] = _Branch(cond, len(instrs))
            else:
                raise invariant(f"dynamic route: {type(item).__name__} is not an IR op")

    emit(fuse(circuit.ops, width))
    # Terminal measurements, by a backward scan: no later use of the qubit, no later read
    # of the clbit (a later write is no obstacle: it overrides the deferred read).
    used: set[int] = set()
    read: set[int] = set()
    terminal = [False] * len(instrs)
    for pc in range(len(instrs) - 1, -1, -1):
        ins = instrs[pc]
        if isinstance(ins, _Measure):
            terminal[pc] = ins.qubit not in used and ins.clbit not in read
            used.add(ins.qubit)
        elif isinstance(ins, _Reset):
            if ins.qubit not in used:
                instrs[pc] = _Jump(pc + 1)
        elif isinstance(ins, _Apply):
            used.update(ins.block.qubits)
        elif isinstance(ins, _Noise):
            used.update(ins.qubits)
        elif isinstance(ins, _Branch):
            read.update(ins.cond.bits)
    columns = 0
    for pc, ins in enumerate(instrs):
        if isinstance(ins, _Measure):
            if terminal[pc]:
                instrs[pc] = _Defer(ins.qubit, ins.clbit)
                continue
            instrs[pc] = _Measure(ins.qubit, ins.clbit, columns)
            columns += 1
        elif isinstance(ins, _Reset):
            instrs[pc] = _Reset(ins.qubit, columns)
            columns += 1
    deferred = tuple(sorted({ins.qubit for ins in instrs if isinstance(ins, _Defer)}))
    blocks = sum(1 for ins in instrs if isinstance(ins, _Apply))
    return _Program(tuple(instrs), columns, deferred, blocks)


def _holds(cond: Condition, clbits: np.ndarray) -> np.ndarray:
    """Per row, whether ``cond`` holds on its clbits.

    The clbits ``cond.bits`` (least significant first) are read as an unsigned integer and
    compared with ``cond.value`` from the highest bit that differs, so at any width (a
    clbit never written reads 0).

    Args:
        cond: The condition.
        clbits: The rows' clbits, uint8 ``(rows, num_clbits)``.

    Returns:
        A host bool array ``(rows,)``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` for a relation that is not one of the six.
    """
    k = len(cond.bits)
    x = clbits[:, list(cond.bits)]
    v = np.array([(cond.value >> i) & 1 for i in range(k)], dtype=np.uint8)
    differ = x != v
    eq: npt.NDArray[np.bool_] = ~differ.any(axis=1)
    top = k - 1 - np.argmax(differ[:, ::-1], axis=1)     # the highest bit that differs
    lt: npt.NDArray[np.bool_] = ~eq & (v[top] == 1)       # where the row reads 0
    rel = cond.rel
    if rel == "==":
        return eq
    if rel == "!=":
        return ~eq
    if rel == "<":
        return lt
    if rel == "<=":
        return lt | eq
    if rel == ">":
        return ~(lt | eq)
    if rel == ">=":
        return ~lt
    raise invariant(f"condition relation {rel!r}")


# ---------------------------------------------------------------- rows and groups

class _Rows:
    """The host side of a group's rows, one entry per row (module docstring).

    Constructed from its fields, in the order listed.

    Attributes:
        shots: int64 ``(rows,)``: each row's shots.
        key: uint64 ``(rows,)``: each row's key, which its random draws derive from.
        clbits: uint8 ``(rows, num_clbits)``: the clbits each row holds (0 until written).
        defer: int32 ``(rows, num_clbits)``: ``defer[r, c]`` is the qubit clbit c reads at
            the end, or -1 (read ``clbits[r, c]``).
        hist: uint8 ``(rows, columns)``: the outcome history, one column per non-terminal
            measure or reset; None on the trajectory route, which neither parks nor
            replays.
        replay_to: int64 ``(rows,)``: the position up to which recorded outcomes are
            replayed; None on the trajectory route.
    """

    # Unsorted on purpose: take and concat pass the fields to the constructor in this order.
    __slots__ = ("shots", "key", "clbits", "defer", "hist", "replay_to")  # noqa: RUF023

    def __init__(self, shots: np.ndarray, key: np.ndarray, clbits: np.ndarray,
                 defer: np.ndarray, hist: np.ndarray | None,
                 replay_to: np.ndarray | None) -> None:
        self.shots, self.key, self.clbits, self.defer = shots, key, clbits, defer
        self.hist, self.replay_to = hist, replay_to

    @property
    def n(self) -> int:
        """The number of rows."""
        return int(self.shots.shape[0])

    def take(self, idx: np.ndarray) -> _Rows:
        """The rows ``idx``, in that order.

        Args:
            idx: Integer row numbers; a row may repeat.

        Returns:
            A new ``_Rows`` of copies of those rows' fields.
        """
        fields: Iterator[Any] = (None if a is None else a[idx]
                                 for a in (getattr(self, s) for s in self.__slots__))
        return _Rows(*fields)

    @staticmethod
    def concat(parts: Sequence[_Rows]) -> _Rows:
        """The rows of ``parts``, one after another.

        Args:
            parts: At least one ``_Rows``, all of one route (``hist`` and
                ``replay_to`` set on all or on none).

        Returns:
            A new ``_Rows``.
        """
        def cat(name: str) -> np.ndarray | None:
            """One field of every part, concatenated.

            Args:
                name: The field.

            Returns:
                The concatenated array, or None when the first part's field is None.
            """
            arrays = [getattr(p, name) for p in parts]
            return None if arrays[0] is None else np.concatenate(arrays)
        fields: Iterator[Any] = (cat(s) for s in _Rows.__slots__)
        return _Rows(*fields)


class _Group:
    """Rows at one program position, their states one batch.

    Attributes:
        pc: The program position: the index of the instruction the rows run next.
        state: The rows' states, one batch row per row. Set to None once the group is
            merged into another or finished, which releases its arrays; such a group is no
            longer live and is never stepped again.
        rows: The host side of the rows.
    """

    __slots__ = ("pc", "state", "rows")  # noqa: RUF023 - constructor order

    def __init__(self, pc: int, state: StateBatch, rows: _Rows) -> None:
        self.pc, self.state, self.rows = pc, state, rows


class _Parked(NamedTuple):
    """Rows without a state: replayed from |0…0⟩ up to ``pc`` when the device is free.

    Attributes:
        pc: The position the rows resume from once replayed.
        shots: int64 ``(rows,)``: each row's shots.
        hist: The outcome history, ``np.packbits`` along each row.
    """

    pc: int
    shots: np.ndarray
    hist: np.ndarray      # the outcome history, np.packbits along each row


def _bits_value(bits: np.ndarray) -> int:
    """The integer whose bit c is set where ``bits[c]`` is non-zero.

    Args:
        bits: One row of clbits, least significant first.

    Returns:
        The value, a Python int of any width.
    """
    return sum(1 << c for c in np.flatnonzero(bits).tolist())


class _Executor:
    """Runs a ``_Program``: groups of rows, at most ``cap`` of them on the device.

    Args:
        program: The lowered circuit.
        circuit: The circuit it was lowered from.
        opts: The checked options (``shots``, ``seed``, ``precision``).
        backend: The array backend.
        slice_width: Dense blocks up to this many qubits go by slices.
        cap: The most rows on the device at once, over all groups; at least 1.
        branching: True on ``shot_branching`` (rows split, park and replay), False on
            ``batched_trajectory_dynamic`` (one shot per row).

    Attributes:
        program: As given.
        instrs: ``program.instrs``.
        end: The end position, ``len(instrs)``.
        num_qubits: The circuit's qubit count.
        num_clbits: The circuit's clbit count.
        precision: ``opts.precision``.
        shots: ``opts.shots``.
        backend: As given.
        slice_width: As given.
        cap: As given.
        branching: As given.
        certain: ``CERTAIN`` of the precision.
        root: The root key, the mixed seed, uint64 ``(1,)``.
        live: The groups with a state, not yet finished.
        parked: The parked rows, the latest parked last.
        counts: Key -> count of the rows finished so far.
        branches: The final rows counted.
        replays: The materialisations of parked rows.
        qpos: For each qubit, its index in ``program.deferred``, or -1.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``cap`` is below 1.
    """

    def __init__(self, program: _Program, circuit: Circuit, opts: RunOptions,
                 backend: Backend, slice_width: int, cap: int, branching: bool) -> None:
        if not cap >= 1:
            raise invariant(f"dynamic route given {cap} rows")
        self.program, self.instrs, self.end = program, program.instrs, len(program.instrs)
        self.num_qubits, self.num_clbits = circuit.num_qubits, circuit.num_clbits
        self.precision, self.shots = opts.precision, opts.shots
        self.backend, self.slice_width, self.cap = backend, slice_width, cap
        self.branching = branching
        self.certain = CERTAIN[opts.precision]
        self.root = _mix(np.array([opts.seed], dtype=np.uint64))
        self.live: list[_Group] = []
        self.parked: list[_Parked] = []
        self.counts: dict[str, int] = {}
        self.branches = 0
        self.replays = 0
        self.qpos = np.full(circuit.num_qubits, -1, dtype=np.int64)  # qubit -> its read
        for j, q in enumerate(program.deferred):
            self.qpos[q] = j

    # ------------------------------------------------------------ driving

    def run_branching(self) -> None:
        """All the shots from one row; then the parked rows, a device-full at a time."""
        rows = self._rows(np.array([self.shots], dtype=np.int64), self.root.copy(),
                          np.zeros((1, self.program.columns), dtype=np.uint8),
                          np.zeros(1, dtype=np.int64))
        self._start(_Group(0, StateBatch(self.backend, self.num_qubits, rows=1,
                                         precision=self.precision), rows))
        while self.parked:
            self._start(self._materialise())

    def run_trajectories(self, first: int, count: int) -> None:
        """Trajectories ``first .. first + count - 1``, one shot each.

        Args:
            first: The first trajectory's number (the index its key is hashed from).
            count: The trajectories, at most ``cap``.
        """
        t = np.arange(first, first + count, dtype=np.uint64)
        rows = self._rows(np.ones(count, dtype=np.int64), _hash(self.root, _TAG_TRAJECTORY, t),
                          None, None)
        self._start(_Group(0, StateBatch(self.backend, self.num_qubits, rows=count,
                                         precision=self.precision), rows))

    def _rows(self, shots: np.ndarray, key: np.ndarray, hist: np.ndarray | None,
              replay_to: np.ndarray | None) -> _Rows:
        """New host rows: no clbit written, no read deferred.

        Args:
            shots: Each row's shots.
            key: Each row's key.
            hist: The outcome histories, or None on the trajectory route.
            replay_to: The replay positions, or None on the trajectory route.

        Returns:
            The ``_Rows``, its clbits 0 and its ``defer`` -1.
        """
        r, c = len(shots), self.num_clbits
        return _Rows(shots, key, np.zeros((r, c), dtype=np.uint8),
                     np.full((r, c), -1, dtype=np.int32), hist, replay_to)

    def _start(self, group: _Group) -> None:
        """Run ``group`` and the groups it splits into until every one has finished.

        Only ``live`` refers to a group from here on: one merged away or finished drops
        its state (``_select``, ``_goto``), and a reference kept in this frame would
        hold that state on the device beyond ``cap``.

        Args:
            group: A new group with a state.
        """
        self.live.append(group)
        self._goto(group, group.pc)
        del group
        while self.live:
            self._step(self._select())

    def _goto(self, g: _Group, pc: int) -> None:
        """Move a group to ``pc``; at the end of the program, count it and release it.

        Args:
            g: A live group.
            pc: Its new position.
        """
        g.pc = pc
        if pc == self.end:
            self.live.remove(g)
            self._finish(g)
            g.state = None  # type: ignore[assignment]  # counted: release its rows

    def _select(self) -> _Group:
        """The group at the smallest position, merged with every other group there.

        The group of most rows is the base, whose layout is kept; the others' states are
        appended to it (``StateBatch.extend``) and released.

        Returns:
            The group to step next.
        """
        live = self.live
        if len(live) == 1:
            return live[0]
        pc = min(g.pc for g in live)
        at = [g for g in live if g.pc == pc]
        if len(at) == 1:
            return at[0]
        base = max(at, key=lambda g: g.rows.n)      # its layout is kept
        others = [g for g in at if g is not base]
        base.state.extend([g.state for g in others])
        for g in others:
            g.state = None  # type: ignore[assignment]  # its rows are base's now: release them
        base.rows = _Rows.concat([base.rows] + [g.rows for g in others])
        self.live = [g for g in live if g.pc != pc or g is base]
        return base

    def _step(self, g: _Group) -> None:
        """Run the instruction at the group's position and move it on.

        Args:
            g: The group ``_select`` chose.

        Raises:
            InternalError: ``INTERNAL_INVARIANT`` for an instruction of no known kind.
        """
        ins = self.instrs[g.pc]
        if isinstance(ins, _Apply):
            _apply_block(g.state, ins.block, self.slice_width)
            self._goto(g, g.pc + 1)
        elif isinstance(ins, _Jump):
            self._goto(g, ins.target)
        elif isinstance(ins, _Branch):
            self._branch(g, ins)
        elif isinstance(ins, _Defer):
            g.rows.defer[:, ins.clbit] = ins.qubit
            self._goto(g, g.pc + 1)
        elif isinstance(ins, (_Measure, _Reset)):
            self._measure(g, ins)
        elif isinstance(ins, _Noise):
            u = _unit(_hash(g.rows.key, _TAG_NOISE, ins.occurrence))
            apply_channel_with(g.state, ins.channel, ins.qubits, u)
            self._goto(g, g.pc + 1)
        else:
            raise invariant(f"dynamic route: instruction {ins!r}")

    # ------------------------------------------------------------ instructions

    def _branch(self, g: _Group, ins: _Branch) -> None:
        """Send the rows whose condition holds on, the others to the target.

        A group whose rows all agree moves as a whole; otherwise the rows that go to the
        target are split off into a new live group (``StateBatch.split_rows``).

        Args:
            g: The group at ``ins``.
            ins: The branch.
        """
        holds = _holds(ins.cond, g.rows.clbits)
        if holds.all():
            self._goto(g, g.pc + 1)
            return
        if not holds.any():
            self._goto(g, ins.target)
            return
        off = np.flatnonzero(~holds)
        other = _Group(g.pc, g.state.split_rows(off), g.rows.take(off))
        g.rows = g.rows.take(np.flatnonzero(holds))
        self.live.append(other)
        self._goto(g, g.pc + 1)
        self._goto(other, ins.target)

    def _measure(self, g: _Group, ins: _Measure | _Reset) -> None:
        """A measurement read in place, or a reset: each row's outcome drawn or split.

        On the trajectory route each row draws its outcome by p(1) from a hashed uniform.
        On ``shot_branching`` p(1) is snapped to 0 or 1 within ``CERTAIN``, and each
        row's shots are split between the outcomes (``_ones``): a row keeps outcome 0 if
        it got shots there, else outcome 1, and a row whose outcomes both got shots gets a
        second row for outcome 1, appended to the group while the device has room (``cap``
        rows over all live groups) and parked beyond it (``_park``).

        Args:
            g: The group at ``ins``.
            ins: The measurement or reset.

        Raises:
            InternalError: ``INTERNAL_INVARIANT`` when a row's total weight is not positive
                and finite.
        """
        rows = g.rows
        w = g.state.outcome_weights(ins.qubit)
        total = w[:, 0] + w[:, 1]
        bad = np.flatnonzero(~(total > 0) | ~np.isfinite(total))
        if bad.size:
            raise invariant(f"dynamic route: row {bad[0]} has weight {total[bad[0]]:g} at "
                            f"the measurement of qubit {ins.qubit}")
        p1 = w[:, 1] / total
        if not self.branching:      # trajectories: drawn by p1 itself, no CERTAIN snap
            u = _unit(_hash(rows.key, _TAG_MEASURE, ins.column))
            self._settle(g, ins, (u < p1).astype(np.uint8), w)
            return
        p1 = np.where(p1 <= self.certain, 0.0, np.where(p1 >= 1.0 - self.certain, 1.0, p1))
        n = rows.shots
        n1 = self._ones(rows, p1, ins.column, g.pc)
        n0 = n - n1
        out = (n0 == 0).astype(np.uint8)        # each row keeps its outcome 0 if it got shots
        first = np.where(n0 > 0, n0, n1)
        keep = np.flatnonzero((n0 > 0) & (n1 > 0))       # rows whose outcome 1 needs a row too
        if keep.size:
            room = self.cap - sum(o.rows.n for o in self.live)
            if keep.size > room:
                self._park(rows, keep[room:], ins.column, n1[keep[room:]], g.pc + 1)
                keep = keep[:room]
        if keep.size:
            src = np.concatenate([np.arange(rows.n), keep])
            g.state.take_rows(src)
            g.rows = rows.take(src)
            g.rows.shots = np.concatenate([first, n1[keep]])
            out = np.concatenate([out, np.ones(keep.size, dtype=np.uint8)])
            w = w[src]
        else:
            rows.shots = first
        self._settle(g, ins, out, w)

    def _ones(self, rows: _Rows, p1: np.ndarray, column: int, pc: int) -> np.ndarray:
        """Each row's shots that read 1 at measurement ``column``.

        A row being replayed (``replay_to`` beyond ``pc``) takes its recorded outcome; the
        others draw (module docstring, "Randomness"): a row of one shot by a hashed uniform,
        a row of several by a binomial.

        Args:
            rows: The rows, on the ``shot_branching`` route (``hist`` and ``replay_to``
                set).
            p1: Each row's p(1), snapped (``CERTAIN``).
            column: The measurement's history column and draw index.
            pc: The measurement's program position.

        Returns:
            int64 ``(rows,)``: each row's shots that read 1.
        """
        n = rows.shots
        n1 = np.where(p1 >= 1.0, n, 0).astype(np.int64)
        forced = cast(np.ndarray, rows.replay_to) > pc
        if forced.any():
            n1[forced] = np.where(cast(np.ndarray, rows.hist)[forced, column] == 1, n[forced], 0)
        draw = ~forced & (p1 > 0.0) & (p1 < 1.0)
        single = draw & (n == 1)
        if single.any():
            u = _unit(_hash(rows.key[single], _TAG_SPLIT, column))
            n1[single] = (u < p1[single]).astype(np.int64)
        for r in np.flatnonzero(draw & (n > 1)).tolist():
            gen = np.random.default_rng((int(rows.key[r]), column))
            n1[r] = gen.binomial(int(n[r]), float(p1[r]))
        return n1

    def _settle(self, g: _Group, ins: _Measure | _Reset, out: np.ndarray,
                weights: np.ndarray) -> None:
        """Collapse (or reset) every row onto its outcome and record it.

        On ``shot_branching`` the outcome goes into the history and is folded into the
        row's key; a measurement writes its clbit and cancels a deferred read of it.

        Args:
            g: The group at ``ins``.
            ins: The measurement or reset.
            out: Each row's outcome, uint8 0 / 1.
            weights: The rows' outcome weights, read once for the draw and the projection.
        """
        if isinstance(ins, _Reset):
            g.state.reset(ins.qubit, out, weights)
        else:
            g.state.collapse(ins.qubit, out, weights)
        rows = g.rows
        if self.branching:
            cast(np.ndarray, rows.hist)[:, ins.column] = out
            rows.key = _hash(rows.key, _TAG_PATH,
                             np.uint64(2 * ins.column) + out.astype(np.uint64))
        if isinstance(ins, _Measure):
            rows.clbits[:, ins.clbit] = out
            rows.defer[:, ins.clbit] = -1
        self._goto(g, g.pc + 1)

    # ------------------------------------------------------------ parking

    def _park(self, rows: _Rows, idx: np.ndarray, column: int, shots: np.ndarray,
              pc: int) -> None:
        """The outcome-1 children of rows ``idx``, without a state, to be replayed.

        Args:
            rows: The parents' rows.
            idx: The parents whose outcome-1 child is parked.
            column: The measurement's history column: the children's outcome there is 1.
            shots: Each child's shots.
            pc: The position the children resume from.
        """
        hist = cast(np.ndarray, rows.hist)[idx]
        hist[:, column] = 1
        self.parked.append(_Parked(pc, shots.astype(np.int64), np.packbits(hist, axis=1)))

    def _materialise(self) -> _Group:
        """Up to ``cap`` parked rows, the latest parked first (depth first), at |0…0⟩.

        Their keys restart from the root; the replay folds the recorded outcomes back in.

        Returns:
            A new group at position 0, its rows' ``replay_to`` their parking positions.
        """
        parts: list[_Parked] = []
        room = self.cap
        while self.parked and room > 0:
            top = self.parked[-1]
            if len(top.shots) <= room:
                parts.append(self.parked.pop())
                room -= len(top.shots)
            else:
                parts.append(_Parked(top.pc, top.shots[:room], top.hist[:room]))
                self.parked[-1] = _Parked(top.pc, top.shots[room:], top.hist[room:])
                room = 0
        shots = np.concatenate([p.shots for p in parts])
        hist = np.unpackbits(np.concatenate([p.hist for p in parts]), axis=1,
                             count=self.program.columns)
        replay_to = np.concatenate([np.full(len(p.shots), p.pc, dtype=np.int64)
                                    for p in parts])
        r = len(shots)
        self.replays += 1
        rows = self._rows(shots, np.repeat(self.root, r), hist, replay_to)
        return _Group(0, StateBatch(self.backend, self.num_qubits, rows=r,
                                    precision=self.precision), rows)

    # ------------------------------------------------------------ the end

    def _finish(self, g: _Group) -> None:
        """Count the group's rows: the clbits they hold, with the terminal reads sampled.

        Rows with no deferred read are counted as they are. A row of several shots samples
        its reads from its ``|ψ|²`` (``sample_indices``, a seed hashed from its key); rows
        whose deferred reads and other clbits agree are counted together. The rows of one
        shot are measured together (``StateBatch.measure``, hashed uniforms).

        Args:
            g: The group, at the end of the program.
        """
        rows, state = g.rows, g.state
        self.branches += rows.n
        reads = rows.defer >= 0
        sampled = reads.any(axis=1)
        plain = np.flatnonzero(~sampled)
        if plain.size:
            self._count(rows.clbits[plain], rows.shots[plain])
        tallies: dict[tuple[bytes, bytes], tuple[_Tally, int]] = {}
        for r in np.flatnonzero(sampled & (rows.shots > 1)).tolist():
            fixed = np.where(reads[r], 0, rows.clbits[r]).astype(np.uint8)
            group = (rows.defer[r].tobytes(), fixed.tobytes())
            entry = tallies.get(group)
            if entry is None:
                cmap = [int(q) if q >= 0 else None for q in rows.defer[r].tolist()]
                entry = tallies[group] = (_Tally(self.backend, cmap, self.num_qubits),
                                          _bits_value(fixed))
            seed = int(_hash(rows.key[r:r + 1], _TAG_SEED, 0)[0]) >> 1
            probs = state.probabilities(r)
            entry[0].add(sample_indices(self.backend, probs, int(rows.shots[r]), seed))
            del probs
        fmt = f"0{self.num_clbits}b"
        for tally, fixed_value in tallies.values():
            tally.flush()
            for key, n in tally.counts.items():
                k = format(int(key, 2) | fixed_value, fmt) if fixed_value else key
                self.counts[k] = self.counts.get(k, 0) + n
        one = np.flatnonzero(sampled & (rows.shots == 1))
        if one.size:
            # The rows of one shot only: the group is finished and its other rows are
            # counted above, so they are dropped first (one gather of these rows) rather than
            # measured too; the measure reads and scales its rows once per deferred qubit.
            if one.size < rows.n:
                state.take_rows(one)
            qubits = self.program.deferred
            u = _unit(_hash(rows.key[one][:, None], _TAG_FINAL,
                            np.arange(len(qubits), dtype=np.uint64)))
            got = state.measure(list(qubits), u)       # after the reads above: it collapses
            bits = rows.clbits[one]
            ri, ci = np.nonzero(reads[one])
            bits[ri, ci] = got[ri, self.qpos[rows.defer[one[ri], ci]]]
            self._count(bits, rows.shots[one])

    def _count(self, bits: np.ndarray, weights: np.ndarray) -> None:
        """Add ``weights[i]`` shots to the key of clbit row ``bits[i]``.

        Args:
            bits: uint8 ``(rows, num_clbits)``: each row's clbits, least significant first.
            weights: Each row's shots.
        """
        width = self.num_clbits
        if width <= 63:
            values = (bits.astype(np.int64) << np.arange(width, dtype=np.int64)).sum(axis=1)
            uniq, inv = np.unique(values, return_inverse=True)
            keys = [format(v, f"0{width}b") for v in uniq.tolist()]
        else:
            uniq, inv = np.unique(bits, axis=0, return_inverse=True)
            keys = ["".join("1" if b else "0" for b in row[::-1]) for row in uniq.tolist()]
        total = np.zeros(len(keys), dtype=np.int64)
        np.add.at(total, inv.reshape(-1), weights)
        for k, n in zip(keys, total.tolist()):
            self.counts[k] = self.counts.get(k, 0) + n


# ---------------------------------------------------------------- the routes

def _output(ex: _Executor, route: str, opts: RunOptions, blocks: int, fusion_time: float,
            compute_time: float, branches: int | None) -> _RouteOutput:
    """A dynamic route's output, from its finished executor.

    Args:
        ex: The executor, every row counted.
        route: The route's name, for the error message.
        opts: The checked options.
        blocks: The program's Blocks.
        fusion_time: Seconds spent lowering the circuit.
        compute_time: Seconds spent running the program.
        branches: The final rows sampled (``shot_branching``), or None.

    Returns:
        The counts (keys in ascending order), no state vector, ``blocks``, ``shots``
        trajectories, the times and ``branches``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when the counts do not sum to ``shots``.
    """
    counts = {k: ex.counts[k] for k in sorted(ex.counts)}
    if sum(counts.values()) != opts.shots:
        raise invariant(f"{route}: counts sum to {sum(counts.values())}, expected "
                        f"{opts.shots}")
    return _RouteOutput(counts, None, blocks, opts.shots, fusion_time, compute_time,
                        branches)


def run_shot_branching(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                       rows: int, slice_width: int) -> _RouteOutput:
    """The ``shot_branching`` route (module docstring): a noiseless dynamic circuit.

    Args:
        circuit: A validated dynamic circuit without noise.
        opts: Checked options; ``trajectories`` and ``sampling_mode`` do not apply.
        backend: The array backend.
        width: The fusion width.
        rows: The most rows the device holds at once (the engine's chunk size).
        slice_width: Dense blocks up to this many qubits go by slices.

    Returns:
        The counts (summing to ``shots``), ``trajectories = shots``, and ``branches``, the
        number of final rows, one per distinct outcome history.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``rows`` is below 1, a row loses all its
            weight at a measurement, or the counts do not sum to ``shots``.
    """
    t = time.perf_counter()
    program = _lower(circuit, width)
    fusion_time = time.perf_counter() - t
    _log.info("shot_branching: %d instructions (%d blocks, %d outcome points, %d terminal "
              "reads), at most %d live rows", len(program.instrs), program.blocks,
              program.columns, len(program.deferred), rows)
    ex = _Executor(program, circuit, opts, backend, slice_width, rows, branching=True)
    backend.synchronize()
    t0 = time.perf_counter()
    ex.run_branching()
    backend.synchronize()
    compute_time = time.perf_counter() - t0
    _log.info("shot_branching: %d final rows, %d replays of parked rows", ex.branches,
              ex.replays)
    return _output(ex, "shot_branching", opts, program.blocks, fusion_time, compute_time,
                   ex.branches)


def run_dynamic_noisy(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                      rows: int, slice_width: int) -> _RouteOutput:
    """The ``batched_trajectory_dynamic`` route (module docstring): one trajectory per shot.

    ``rows`` trajectories at a time, whatever ``trajectories`` and ``sampling_mode`` say.

    Args:
        circuit: A validated dynamic circuit with noise.
        opts: Checked options; ``trajectories`` and ``sampling_mode`` do not apply.
        backend: The array backend.
        width: The fusion width.
        rows: The most rows (trajectories) the device holds at once (the engine's chunk
            size).
        slice_width: Dense blocks up to this many qubits go by slices.

    Returns:
        The counts (summing to ``shots``), ``trajectories = shots``, and no ``branches``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``rows`` is below 1, a row loses all its
            weight at a measurement, or the counts do not sum to ``shots``.
    """
    t = time.perf_counter()
    program = _lower(circuit, width)
    fusion_time = time.perf_counter() - t
    _log.info("batched_trajectory_dynamic: %d trajectories in chunks of %d rows, %d "
              "instructions (%d blocks)", opts.shots, rows, len(program.instrs),
              program.blocks)
    ex = _Executor(program, circuit, opts, backend, slice_width, rows, branching=False)
    backend.synchronize()
    t0 = time.perf_counter()
    for first in range(0, opts.shots, rows):
        ex.run_trajectories(first, min(rows, opts.shots - first))
    backend.synchronize()
    compute_time = time.perf_counter() - t0
    return _output(ex, "batched_trajectory_dynamic", opts, program.blocks, fusion_time,
                   compute_time, None)


__all__ = ["CERTAIN", "run_dynamic_noisy", "run_shot_branching"]
