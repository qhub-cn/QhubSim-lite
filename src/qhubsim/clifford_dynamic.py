# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dynamic Clifford tableau: the ``stabilizer_dynamic`` route.

A dynamic circuit (``if``/``else``, ``reset``, a qubit used after its measurement) whose gates
are all Clifford and whose channels are all Pauli runs one Aaronson-Gottesman tableau per
shot, the shots advanced in lockstep, on the host in NumPy. It uses the tables and row
algebra of ``qhubsim.clifford`` and the channel draws of ``qhubsim.pauli_draws``.

The program
-----------
``lower_dynamic`` takes the flat program of the state-vector dynamic routes
(``dynamic._lower`` at fusion width 0: one block per gate, an ``if`` as forward jumps, terminal
measurements deferred to the end) and gives each gate block its conjugation table
(``qhubsim.clifford.clifford_table`` of ``qhubsim.clifford.block_matrix``, the matrix the
route planner tested) and each channel its Pauli form. Every instruction keeps its position,
so the jump targets hold.

Lockstep and masks
------------------
A chunk of shots walks the program once, position by position (every jump goes forward). The
shots at a position run its instruction together: all of them, or those a mask selects once an
``if`` has sent the others elsewhere, so no gate loops over shots in Python. Conditions are
read off the shots' clbits by ``dynamic._holds``. A measurement writes its clbit (the last
write wins) and cancels the clbit's deferred read; a deferred measurement records the qubit
the clbit reads at the end, where every deferred qubit is measured on every shot.

One x/z tableau while the shots agree
-------------------------------------
The x/z bits of a tableau change with non-Pauli Clifford gates and with random measurements,
never with an outcome: a random measurement's pivot, row products and new row depend on x/z
alone, the outcome lives in the signs. Pauli gates and Pauli channels change signs only. So a
chunk keeps one x/z tableau, ``(2n, W)`` words, with per-shot signs bit-packed across shots
(``(2n, ceil(S/64))`` uint64, lane t of a word being shot t), for as long as every operation
that ran on part of the shots only (under a mask) was a Pauli gate, a channel, or a
measurement or reset of a qubit whose outcome is certain. The first masked operation that
would change x/z on part of the shots, a non-Pauli gate or a measurement or reset of an
uncertain qubit, switches the chunk to the *full batch*: x and z ``(S, 2n, W)`` and signs
``(S, 2n)`` uint8, a tableau per shot, measured with each shot's own pivot row in one gather.
Teleportation, repetition-code syndromes and Pauli corrections stay on the shared x/z.

Randomness and chunks
---------------------
A random outcome is a fair coin: measurement or reset column j (the program's numbering; the
deferred reads follow its columns) draws for shot s bit s % 64 of ``splitmix(key, (s // 64)
K + j)``, K the columns and deferred reads together, ``key`` the outcome stream's seed. A
channel occurrence draws with ``qhubsim.pauli_draws.pauli_words`` from its own two seeds.
Every draw belongs to its shot, so the counts of a seed are the same in any chunking and in
either form (shared or full). A chunk holds a multiple of 64 shots (the last one the
remainder), as many as fit ``STABILIZER_DYNAMIC_CHUNK_BYTES`` and the host's free memory
(``chunk_shots``).

Cost per chunk on the shared x/z: a gate O(n) plus O(n S / 64) when it flips signs, a
measurement O(n^2 / 64 + n S / 64), a channel O(n S / 64) plus O(1) per hit shot, a condition
O(S); on the full batch a gate is O(S n) and a measurement O(S n^2 / 64).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, cast

import numpy as np

from .clifford import (
    CliffordTable,
    _bit,
    _ChannelStep,
    _GateStep,
    _key_strings,
    _pack,
    _popcount,
    _set_bit,
    _tally,
    _unpack,
    apply_table,
    block_matrix,
    chain_phase,
    clifford_table,
    counts_bytes,
    pair_phase,
    pauli_channel,
)
from .dynamic import _Apply, _Branch, _Defer, _holds, _Jump, _lower, _Measure, _Noise, _Reset
from .errors import invariant
from .ir import Circuit
from .pauli_draws import _ALL, _ONE, HIT_BYTES, MIX_CACHE_BYTES, CounterMix, pauli_words, splitmix

_log = logging.getLogger(__name__)

STABILIZER_DYNAMIC_CHUNK_BYTES = 1 << 28
"""Byte budget, 256 MiB (``1 << 28``), of a chunk's per-shot arrays on the dynamic tableau.

A chunk takes as many multiples of 64 shots as fit it and the host's free memory beside the
shared tableau and the counts (``chunk_shots``), and never fewer than 64, so a chunk of 64
wide shots (the full batch of a large tableau) can exceed it; the resource guard counts those
64 (``dynamic_bytes``). The counts do not depend on it. Read at run time, so a test can lower
it."""

_SHARED_XZ = True
"""Start each chunk on one shared x/z tableau (module docstring). A test sets it False to run
every chunk as the full batch from the start, which must give the same counts."""

_X_TABLE = cast(CliffordTable, clifford_table(np.array([[0, 1], [1, 0]], dtype=np.complex128)))
"""The conjugation table of X, which a reset applies to the shots that read 1."""

_FILL_BLOCKS = 8
"""The deferred reads are filled in (``_Chunk.keys``) an eighth of the clbits at a time,
ceil(C / 8) of C clbits: a block's index, gather and mask arrays take at most 18 bytes per
(shot, clbit) of the block, so at most 18 ceil(C / 8) <= 2.25 C + 18 bytes per shot, within
the 3 bytes per clbit (plus the fixed bytes) ``_shot_bytes`` counts for it."""


# ---------------------------------------------------------------- the program

class DynamicProgram(NamedTuple):
    """A dynamic Clifford circuit lowered for the tableau (``lower_dynamic``).

    Attributes:
        instrs: ``dynamic._lower``'s program with each gate block a ``clifford._GateStep``
            (an identity kept in place, as a no-op) and each channel a
            ``clifford._ChannelStep``.
        num_qubits: The number of qubits of the circuit.
        columns: The number of non-terminal measurements and resets, each numbered as a
            column that picks its coins.
        deferred: The qubits the terminal measurements read at the end, ascending.
        gates: The number of gate steps that are not the identity.
        channels: The number of channel occurrences.
        may_split: Some masked position holds a non-Pauli gate, a measurement or a reset, so
            a chunk may switch to the full batch (its memory is counted then).
    """

    instrs: tuple[Any, ...]
    num_qubits: int
    columns: int
    deferred: tuple[int, ...]
    gates: int
    channels: int
    may_split: bool


def _conditional(instrs: Sequence[Any]) -> np.ndarray:
    """Per position, whether some jump can skip it (an ``if`` body, or an else body).

    Args:
        instrs: The program.

    Returns:
        A ``(len(instrs),)`` bool array, True at the positions that lie strictly between a
        branch or jump and its target.
    """
    d = np.zeros(len(instrs) + 1, dtype=np.int64)
    for pc, ins in enumerate(instrs):
        if isinstance(ins, (_Branch, _Jump)):
            d[pc + 1] += 1
            d[ins.target] -= 1
    return np.cumsum(d)[:len(instrs)] > 0


def lower_dynamic(circuit: Circuit) -> DynamicProgram:
    """The flat program of ``circuit`` for the tableau (module docstring).

    Args:
        circuit: A dynamic circuit whose gates are Clifford and channels Pauli.

    Returns:
        The program.

    Raises:
        InternalError: A gate that is not Clifford or a channel that is not Pauli (the route
            planner refuses those first) (``INTERNAL_INVARIANT``).
    """
    program = _lower(circuit, 0)
    instrs: list[Any] = []
    gates = channels = 0
    for ins in program.instrs:
        if isinstance(ins, _Apply):
            table = clifford_table(block_matrix(ins.block))    # what the planner tested
            if table is None:
                raise invariant(f"stabilizer_dynamic route: a gate on qubits "
                                f"{ins.block.qubits} is not Clifford")
            instrs.append(_GateStep(table, ins.block.qubits))
            gates += not table.is_identity
        elif isinstance(ins, _Noise):
            pc = pauli_channel(ins.channel)
            if pc is None:
                raise invariant(f"stabilizer_dynamic route: @noise.{ins.channel.name} is "
                                "not Pauli")
            instrs.append(_ChannelStep(pc, ins.qubits, ins.occurrence))
            channels += 1
        else:
            instrs.append(ins)
    masked = _conditional(instrs)
    may_split = any(bool(masked[pc]) and (isinstance(ins, (_Measure, _Reset)) or (
        isinstance(ins, _GateStep) and not ins.table.is_pauli))
        for pc, ins in enumerate(instrs))
    return DynamicProgram(tuple(instrs), circuit.num_qubits, program.columns,
                          program.deferred, gates, channels, may_split)


# ---------------------------------------------------------------- memory and chunks

def _words(n: int) -> int:
    """The uint64 words that hold n bits.

    Args:
        n: The bits.

    Returns:
        ``ceil(n / 64)``.
    """
    return -(-n // 64)


def _fixed_bytes(program: DynamicProgram, num_clbits: int, shots: int) -> int:
    """The shared x/z tableau, as much again for a measurement's row products, and the counts.

    The coins depend on the outcomes, so the counts are bounded by the clbits measured
    (``clifford.counts_bytes``).

    Args:
        program: The lowered program.
        num_clbits: The circuit's clbits.
        shots: The shots requested.

    Returns:
        The bytes, independent of the chunk's shots.
    """
    written = {ins.clbit for ins in program.instrs if isinstance(ins, (_Measure, _Defer))}
    return (64 * program.num_qubits * _words(program.num_qubits)
            + counts_bytes(len(written), num_clbits, shots))


def _shot_bytes(program: DynamicProgram, num_clbits: int) -> int:
    """Bytes per shot of a chunk's arrays.

    The signs (2n bits, three times: the signs and a measurement's row products), the clbits
    (one byte), the deferred reads (four) and three bytes of work per clbit (a condition's,
    or the final fill's: ``_FILL_BLOCKS``), the final reads, the key, a channel's hits
    (``qhubsim.pauli_draws.HIT_BYTES``), the chunk's counter hashes
    (``qhubsim.pauli_draws.MIX_CACHE_BYTES``) and the position and masks; when the
    program may switch (``DynamicProgram.may_split``), the full batch: x and z and their
    temporaries (eight copies of a tableau) and 80 bytes per qubit of row-wise work.

    Args:
        program: The lowered program.
        num_clbits: The circuit's clbits.

    Returns:
        The bytes per shot, rounded up.
    """
    n = program.num_qubits
    b = (3 * 2 * n / 8 + 8.125 * num_clbits + len(program.deferred) + HIT_BYTES
         + MIX_CACHE_BYTES + 32)
    if program.may_split:
        b += 8 * (2 * n * _words(n) * 8) + 80 * n
    return math.ceil(b)


def dynamic_bytes(program: DynamicProgram, num_clbits: int, shots: int) -> int:
    """What the route needs at least, for the engine's resource guard.

    The shared tableau, its row products and the counts (``_fixed_bytes``), and one chunk
    of the fewest shots it runs, ``min(64, shots)`` (``_shot_bytes``).

    Args:
        program: The lowered program.
        num_clbits: The circuit's clbits.
        shots: The shots requested.

    Returns:
        The bytes.
    """
    return (_fixed_bytes(program, num_clbits, shots)
            + min(64, shots) * _shot_bytes(program, num_clbits))


def chunk_shots(program: DynamicProgram, num_clbits: int, shots: int, free: int) -> int:
    """Shots per chunk of the dynamic tableau.

    A multiple of 64 whose arrays fit both ``STABILIZER_DYNAMIC_CHUNK_BYTES`` and the
    free memory left beside the shared tableau and the counts; at least 64, at most
    ``shots`` rounded up to 64.

    Args:
        program: The lowered program.
        num_clbits: The circuit's clbits.
        shots: The shots requested.
        free: The host's free bytes.

    Returns:
        The chunk's shots.
    """
    budget = min(STABILIZER_DYNAMIC_CHUNK_BYTES, free - _fixed_bytes(program, num_clbits, shots))
    fit = int(budget // _shot_bytes(program, num_clbits)) // 64 * 64
    return max(64, min(fit, -(-shots // 64) * 64))


# ---------------------------------------------------------------- one chunk

def _apply_full(x: np.ndarray, z: np.ndarray, r: np.ndarray, table: CliffordTable,
                qubits: Sequence[int], act: np.ndarray | None) -> None:
    """A gate on the full batch, on the shots ``act`` selects (all when None).

    The table is looked up for every row of every shot, the new bits written where the mask
    is set and the old ones elsewhere.

    Args:
        x: The x words, ``(S, 2n, W)`` uint64; modified in place.
        z: The z words, ``(S, 2n, W)`` uint64; modified in place.
        r: The signs, ``(S, 2n)`` uint8; modified in place.
        table: The gate's conjugation table.
        qubits: The gate's qubits, ``qubits[j]`` the table's local qubit j.
        act: ``(S,)`` bool, the shots the gate acts on, or None for all.
    """
    if table.is_identity:
        return
    if act is None:
        apply_table(x, z, r, table, qubits)
        return
    k = table.num_qubits
    idx = np.zeros(r.shape, dtype=np.intp)
    for j, q in enumerate(qubits):
        idx |= _bit(x, q).astype(np.intp) << j
        idx |= _bit(z, q).astype(np.intp) << (k + j)
    m = act[:, None]
    r ^= table.sign[idx] & m
    if table.is_pauli:
        return
    new = np.where(m, table.image[idx], idx)
    for j, q in enumerate(qubits):
        _set_bit(x, q, (new >> j) & 1)
        _set_bit(z, q, (new >> (k + j)) & 1)


class _Chunk:
    """``count`` shots from shot ``first``: their tableaux, clbits and deferred reads.

    The chunk starts on one shared x/z tableau with per-shot signs, or on the full batch
    (module docstring).

    Args:
        program: The lowered program.
        num_clbits: The circuit's clbits.
        first: The chunk's first shot, a multiple of 64.
        count: The chunk's shots.
        key: The uint64 seed of the random outcomes.
        shared: Start on the shared x/z tableau; False starts on the full batch.

    Attributes:
        program: The lowered program.
        n: The qubits.
        first: The chunk's first shot.
        count: S, the chunk's shots.
        words: The uint64 words of a per-shot lane array, ``ceil(S / 64)``.
        key: The uint64 seed of the random outcomes.
        columns: K, the program's measurement and reset columns and the deferred reads
            together.
        x: The shared x bits, ``(2n, ceil(n/64))`` uint64; None on the full batch.
        z: The shared z bits, likewise.
        r: The signs on the shared x/z, ``(2n, words)`` uint64, lane t of a word shot t;
            None on the full batch.
        X: The full batch's x bits, ``(S, 2n, ceil(n/64))`` uint64; None before it.
        Z: The full batch's z bits, likewise.
        R: The full batch's signs, ``(S, 2n)`` uint8; None before it.
        clbits: ``(S, num_clbits)`` uint8, each shot's clbits.
        defer: ``(S, num_clbits)`` int32, the qubit each clbit reads at the end, or -1.
        mix: The channels' counter hashes for the chunk, built lazily.
        split: True once the chunk has switched to the full batch.
    """

    def __init__(self, program: DynamicProgram, num_clbits: int, first: int, count: int,
                 key: Any, shared: bool) -> None:
        n = program.num_qubits
        self.program, self.n, self.first, self.count = program, n, first, count
        self.words = _words(count)
        self.key = key
        self.columns = program.columns + len(program.deferred)
        w = _words(n)
        q = np.arange(n)
        bits = _ONE << (q & 63).astype(np.uint64)
        self.x: np.ndarray | None = np.zeros((2 * n, w), dtype=np.uint64)
        self.z: np.ndarray | None = np.zeros((2 * n, w), dtype=np.uint64)
        self.x[q, q >> 6] = bits
        self.z[n + q, q >> 6] = bits
        self.r: np.ndarray | None = np.zeros((2 * n, self.words), dtype=np.uint64)
        self.X: np.ndarray | None = None
        self.Z: np.ndarray | None = None
        self.R: np.ndarray | None = None
        self.clbits = np.zeros((count, num_clbits), dtype=np.uint8)
        self.defer = np.full((count, num_clbits), -1, dtype=np.int32)
        self.mix = CounterMix(first, count)          # the channels' counter hashes, lazily
        self.split = False
        if not shared:
            self._to_full()

    # ------------------------------------------------------------ helpers

    def _coins(self, column: int) -> np.ndarray:
        """Column ``column``'s fair coins, one lane per shot.

        Shot s's coin is bit s % 64 of ``splitmix(key, (s // 64) K + column)`` (module
        docstring), whatever the chunk.

        Args:
            column: The measurement or reset column, or a deferred read's.

        Returns:
            ``(words,)`` uint64, lane t of word w the coin of shot ``first + 64 w + t``.
        """
        w = np.uint64(self.first // 64) + np.arange(self.words, dtype=np.uint64)
        return splitmix(self.key, w * np.uint64(self.columns) + np.uint64(column))

    def _lanes(self, act: np.ndarray) -> np.ndarray:
        """Pack a per-shot mask into lane words.

        Args:
            act: ``(S,)`` bool, one flag per shot.

        Returns:
            ``(words,)`` uint64, lane t of a word set when shot t's flag is.
        """
        lanes: np.ndarray = _pack(act[None, :], self.words)[0]
        return lanes

    def _to_full(self) -> None:
        """Switch to the full batch.

        Every shot gets its own copy of the shared x/z and its signs unpacked; the shared
        arrays are dropped.

        Raises:
            InternalError: If the chunk is on the full batch already
                (``INTERNAL_INVARIANT``).
        """
        x, z, r = self.x, self.z, self.r
        if x is None or z is None or r is None:
            raise invariant("stabilizer_dynamic: the full batch made twice")
        s = self.count
        self.X = np.repeat(x[None], s, axis=0)
        self.Z = np.repeat(z[None], s, axis=0)
        self.R = np.ascontiguousarray(_unpack(r, s).T)
        self.x = self.z = self.r = None
        self.split = True

    # ------------------------------------------------------------ instructions

    def gate(self, table: CliffordTable, qubits: Sequence[int], act: np.ndarray | None) -> None:
        """Apply a Clifford gate on the shots ``act`` selects (all when None).

        On the shared x/z a gate on every shot, or a Pauli gate on some, changes x/z once and
        flips the sign lanes of the rows whose sign it flips; any other gate on part of the
        shots switches the chunk to the full batch first.

        Args:
            table: The gate's conjugation table.
            qubits: The gate's qubits, ``qubits[j]`` the table's local qubit j.
            act: ``(S,)`` bool, the shots the gate acts on, or None for all.
        """
        if table.is_identity:
            return
        if self.x is not None:
            if act is None or table.is_pauli:
                flip = np.zeros(2 * self.n, dtype=np.uint8)
                apply_table(self.x, cast(np.ndarray, self.z), flip, table, qubits)
                rows = flip.astype(bool)
                if rows.any():
                    lanes = _ALL if act is None else self._lanes(act)
                    np.bitwise_xor(self.r, lanes, out=self.r, where=rows[:, None])
                return
            self._to_full()
        _apply_full(cast(np.ndarray, self.X), cast(np.ndarray, self.Z), cast(np.ndarray, self.R),
                    table, qubits, act)

    def noise(self, step: _ChannelStep, keys: np.ndarray, act: np.ndarray | None) -> None:
        """Apply a channel occurrence on the shots ``act`` selects (all when None).

        Each shot's Pauli string (``qhubsim.pauli_draws.pauli_words``) flips the
        sign of every row it anticommutes with: X on q the rows holding z on q, Z those
        holding x.

        Args:
            step: The channel occurrence.
            keys: Its two uint64 seeds.
            act: ``(S,)`` bool, the shots the channel acts on, or None for all.
        """
        xw, zw = pauli_words(step.channel, keys, self.first, self.count, self.mix)
        if act is not None:
            lanes = self._lanes(act)
            xw &= lanes
            zw &= lanes
        if self.x is not None:
            for j, q in enumerate(step.qubits):
                if xw[j].any():
                    zc = _bit(cast(np.ndarray, self.z), q).astype(bool)
                    np.bitwise_xor(self.r, xw[j], out=self.r, where=zc[:, None])
                if zw[j].any():
                    xc = _bit(self.x, q).astype(bool)
                    np.bitwise_xor(self.r, zw[j], out=self.r, where=xc[:, None])
            return
        xb = _unpack(xw, self.count)
        zb = _unpack(zw, self.count)
        for j, q in enumerate(step.qubits):
            if xb[j].any():
                self.R ^= _bit(cast(np.ndarray, self.Z), q) & xb[j][:, None]
            if zb[j].any():
                self.R ^= _bit(cast(np.ndarray, self.X), q) & zb[j][:, None]

    def measure(self, q: int, column: int, act: np.ndarray | None) -> np.ndarray:
        """Measure qubit ``q`` on the shots ``act`` selects (all when None).

        Their tableaux collapse. On the shared x/z, a random outcome measured on part of the
        shots only switches the chunk to the full batch first; a random outcome is the
        column's coin (``_coins``).

        Args:
            q: The qubit.
            column: The measurement's column, which picks its coins.
            act: ``(S,)`` bool, the shots measured, or None for all.

        Returns:
            Every shot's outcome, ``(count,)`` uint8, meaningful under ``act``.

        Raises:
            InternalError: A broken tableau: two stabilizers that anticommute, no generator
                with Z on ``q``, or a sign that is not real (``INTERNAL_INVARIANT``).
        """
        if self.x is None:
            return self._measure_full(q, column, act)
        n, x, z, r = self.n, self.x, cast(np.ndarray, self.z), cast(np.ndarray, self.r)
        col = _bit(x, q).astype(bool)
        hit = np.flatnonzero(col[n:])
        if hit.size and act is not None:      # an uncertain outcome on part of the shots
            self._to_full()
            return self._measure_full(q, column, act)
        if hit.size:
            p = n + int(hit[0])
            rows = np.flatnonzero(col)
            rows = rows[rows != p]
            stab = rows[rows >= n]
            if stab.size:
                e = pair_phase(x[p], z[p], x[stab], z[stab])
                if (e & 1).any():
                    raise invariant("stabilizer_dynamic: two stabilizers anticommute")
                r[stab] ^= r[p]
                flip = stab[(e >> 1).astype(bool)]
                if flip.size:
                    r[flip] ^= _ALL
            x[rows] ^= x[p]
            z[rows] ^= z[p]
            d = p - n
            x[d], z[d], r[d] = x[p], z[p], r[p]
            x[p] = 0
            z[p] = 0
            z[p, q >> 6] = _ONE << np.uint64(q & 63)
            r[p] = self._coins(column)
            out = r[p].copy()
        else:
            rows = n + np.flatnonzero(col[:n])
            if not rows.size:
                raise invariant(f"stabilizer_dynamic: no generator holds Z on qubit {q}")
            e = chain_phase(x[rows], z[rows])
            if e & 1:
                raise invariant("stabilizer_dynamic: the stabilizers' product is not "
                                "Hermitian")
            # ignored: NumPy's stubs lose reduce's default overload when mypy targets 3.10
            out = np.bitwise_xor.reduce(  # type: ignore[call-overload, unused-ignore]
                r[rows], axis=0)
            if e >> 1:
                out ^= _ALL
        bits: np.ndarray = _unpack(out[None, :], self.count)[0]
        return bits

    def _measure_full(self, q: int, column: int, act: np.ndarray | None) -> np.ndarray:
        """Measure qubit ``q`` on the full batch, on the shots ``act`` selects (all when None).

        Each uncertain shot collapses on its own pivot row (the first stabilizer that
        anticommutes with Z_q), all of them in one gather, and reads its coin; each certain
        shot reads the sign of the product of its stabilizers whose destabilizers
        anticommute with Z_q.

        Args:
            q: The qubit.
            column: The measurement's column, which picks its coins.
            act: ``(S,)`` bool, the shots measured, or None for all.

        Returns:
            Every shot's outcome, ``(count,)`` uint8; 0 outside ``act``.

        Raises:
            InternalError: A broken tableau: two stabilizers that anticommute, no generator
                with Z on ``q``, or a sign that is not real (``INTERNAL_INVARIANT``).
        """
        n, s = self.n, self.count
        X, Z, R = cast(np.ndarray, self.X), cast(np.ndarray, self.Z), cast(np.ndarray, self.R)
        col = _bit(X, q).astype(bool)                          # (S, 2n)
        uncertain = col[:, n:].any(axis=1)
        out = np.zeros(s, dtype=np.uint8)
        coin = _unpack(self._coins(column)[None, :], s)[0]
        sr = np.flatnonzero(uncertain if act is None else uncertain & act)
        if sr.size:
            whole = sr.size == s
            xs, zs, rs, cs = (X, Z, R, col) if whole else (X[sr], Z[sr], R[sr], col[sr])
            ar = np.arange(sr.size)
            p = n + np.argmax(cs[:, n:], axis=1)               # each shot's pivot row
            xp, zp, rp = xs[ar, p], zs[ar, p], rs[ar, p]
            upd = cs.copy()
            upd[ar, p] = False
            stab = upd.copy()
            stab[:, :n] = False
            e = pair_phase(xp[:, None, :], zp[:, None, :], xs, zs)        # (Sr, 2n)
            if ((e & 1).astype(bool) & stab).any():
                raise invariant("stabilizer_dynamic: two stabilizers anticommute")
            rs ^= ((e >> 1).astype(np.uint8) ^ rp[:, None]) & stab
            del e, stab
            m3 = upd[:, :, None]
            xs ^= np.where(m3, xp[:, None, :], np.uint64(0))
            zs ^= np.where(m3, zp[:, None, :], np.uint64(0))
            del m3, upd
            d = p - n
            xs[ar, d], zs[ar, d], rs[ar, d] = xp, zp, rp
            xs[ar, p] = 0
            zs[ar, p] = 0
            zs[ar, p, q >> 6] = _ONE << np.uint64(q & 63)
            rs[ar, p] = coin[sr]
            if not whole:
                X[sr], Z[sr], R[sr] = xs, zs, rs
            out[sr] = coin[sr]
        sd = np.flatnonzero(~uncertain if act is None else ~uncertain & act)
        if sd.size:
            m = col[sd, :n]                                    # (Sd, n): rows n + i used
            if not m.any(axis=1).all():
                raise invariant(f"stabilizer_dynamic: no generator holds Z on qubit {q}")
            m3 = m[:, :, None]
            xs = np.where(m3, X[sd, n:], np.uint64(0))
            zs = np.where(m3, Z[sd, n:], np.uint64(0))
            zpre = np.bitwise_xor.accumulate(zs, axis=1)
            # ignored: NumPy's stubs lose reduce's default overload when mypy targets 3.10
            xall = np.bitwise_xor.reduce(xs, axis=1)  # type: ignore[call-overload, unused-ignore]
            e = (_popcount(xs & zs).sum(axis=1)
                 + 2 * _popcount(xs[:, 1:] & zpre[:, :-1]).sum(axis=1)
                 - _popcount(xall & zpre[:, -1])) & 3
            if (e & 1).any():
                raise invariant("stabilizer_dynamic: the stabilizers' product is not "
                                "Hermitian")
            out[sd] = ((e >> 1).astype(np.uint8)
                       ^ np.bitwise_xor.reduce(  # type: ignore[call-overload, unused-ignore]
                           R[sd, n:] & m, axis=1))
        return out

    def reset(self, q: int, column: int, act: np.ndarray | None) -> None:
        """Measure, then an X on the shots that read 1 (a Pauli: signs only).

        Args:
            q: The qubit.
            column: The reset's column, which picks its coins.
            act: ``(S,)`` bool, the shots reset, or None for all.
        """
        ones = self.measure(q, column, act).astype(bool)
        if act is not None:
            ones &= act
        if ones.any():
            self.gate(_X_TABLE, (q,), None if ones.all() else ones)

    def _write(self, clbit: int, out: np.ndarray, act: np.ndarray | None) -> None:
        """Write a measurement's outcomes to a clbit and cancel the clbit's deferred read.

        Args:
            clbit: The clbit.
            out: Every shot's outcome, ``(S,)`` uint8.
            act: ``(S,)`` bool, the shots written, or None for all.
        """
        if act is None:
            self.clbits[:, clbit] = out
            self.defer[:, clbit] = -1
        else:
            self.clbits[act, clbit] = out[act]
            self.defer[act, clbit] = -1

    # ------------------------------------------------------------ the walk

    def walk(self, channel_keys: Sequence[np.ndarray]) -> None:
        """Run the program on every shot: position by position, the shots there together.

        Args:
            channel_keys: Each channel occurrence's two uint64 seeds, by occurrence number.

        Raises:
            InternalError: For an instruction the tableau does not know
                (``INTERNAL_INVARIANT``).
        """
        s = self.count
        pos = np.zeros(s, dtype=np.int64)
        together = True                       # every shot is at this position (pos stale)
        for pc, ins in enumerate(self.program.instrs):
            act: np.ndarray | None = None
            if not together:
                act = pos == pc
                here = int(np.count_nonzero(act))
                if here == 0:
                    continue
                if here == s:
                    together, act = True, None
            if isinstance(ins, _Branch):
                holds = _holds(ins.cond, self.clbits)
                if act is None:
                    if holds.all():
                        continue
                    pos[:] = pc + 1
                    pos[~holds] = ins.target
                    together = False
                else:
                    pos[act & holds] = pc + 1
                    pos[act & ~holds] = ins.target
                continue
            if isinstance(ins, _Jump):
                if act is None:
                    pos[:] = ins.target
                    together = False
                else:
                    pos[act] = ins.target
                continue
            if isinstance(ins, _GateStep):
                self.gate(ins.table, ins.qubits, act)
            elif isinstance(ins, _ChannelStep):
                self.noise(ins, channel_keys[ins.occurrence], act)
            elif isinstance(ins, _Measure):
                self._write(ins.clbit, self.measure(ins.qubit, ins.column, act), act)
            elif isinstance(ins, _Reset):
                self.reset(ins.qubit, ins.column, act)
            elif isinstance(ins, _Defer):
                if act is None:
                    self.defer[:, ins.clbit] = ins.qubit
                else:
                    self.defer[act, ins.clbit] = ins.qubit
            else:
                raise invariant(f"stabilizer_dynamic: instruction {ins!r}")
            if act is not None:
                pos[act] = pc + 1

    def keys(self) -> np.ndarray:
        """The shots' final clbits, after the walk.

        Every deferred qubit is measured on every shot (columns after the program's), then
        each deferred read filled in, ``_FILL_BLOCKS`` blocks of clbits at a time
        (``_shot_bytes``).

        Returns:
            ``clbits``, ``(count, num_clbits)`` uint8, filled in place.
        """
        deferred = self.program.deferred
        if not deferred:
            return self.clbits
        finals = np.empty((self.count, len(deferred)), dtype=np.uint8)
        for j, q in enumerate(deferred):
            finals[:, j] = self.measure(q, self.program.columns + j, None)
        at = np.zeros(self.n, dtype=np.int32)                 # qubit -> its column of finals
        at[list(deferred)] = np.arange(len(deferred), dtype=np.int32)
        width = self.clbits.shape[1]
        block = max(1, -(-width // _FILL_BLOCKS))
        for c0 in range(0, width, block):
            d = self.defer[:, c0:c0 + block]                  # (S, B) int32: qubit or -1
            reads = d >= 0
            if not reads.any():
                continue
            idx = at[np.where(reads, d, 0)]
            np.copyto(self.clbits[:, c0:c0 + block], np.take_along_axis(finals, idx, axis=1),
                      where=reads)
        return self.clbits


# ---------------------------------------------------------------- the route

class DynamicRun(NamedTuple):
    """What ``run_dynamic`` returns.

    Attributes:
        counts: The counts, keys over every clbit, clbit 0 rightmost, ascending.
        gates: The number of the program's gate steps that are not the identity.
        channels: The number of the program's channel occurrences.
        chunk: The chunk size, in shots.
        chunks: The number of chunks run.
        full_chunks: The number of chunks that switched to the full batch.
    """

    counts: dict[str, int]
    gates: int
    channels: int
    chunk: int
    chunks: int
    full_chunks: int


def run_dynamic(program: DynamicProgram, num_clbits: int, shots: int, outcome_key: Any,
                channel_keys: Callable[[int], np.ndarray], free: int) -> DynamicRun:
    """Sample ``shots`` runs of a lowered dynamic Clifford circuit (module docstring).

    Args:
        program: From ``lower_dynamic``.
        num_clbits: The circuit's clbits (the keys' width).
        shots: 1 or more.
        outcome_key: The uint64 seed of the random outcomes.
        channel_keys: Maps channel occurrence c to its two uint64 seeds.
        free: The host's free bytes, which bound the chunk (``chunk_shots``).

    Returns:
        The counts (keys over every clbit, clbit 0 rightmost, ascending) with the gates,
        channel occurrences, chunk size, chunks and full-batch chunks of the run.

    Raises:
        InternalError: If the counts do not sum to ``shots``, or a tableau breaks an
            invariant (``INTERNAL_INVARIANT``).
    """
    chunk = chunk_shots(program, num_clbits, shots, free)
    keys = [channel_keys(c) for c in range(program.channels)]
    packed: dict[bytes, int] = {}
    done = chunks = full = 0
    while done < shots:
        count = min(chunk, shots - done)
        part = _Chunk(program, num_clbits, done, count, outcome_key, _SHARED_XZ)
        part.walk(keys)
        _tally(np.packbits(part.keys(), axis=1, bitorder="little"), packed)
        chunks += 1
        full += part.split
        del part
        done += count
    counts = _key_strings(packed, num_clbits)
    if sum(counts.values()) != shots:
        raise invariant(f"stabilizer_dynamic route: counts sum to {sum(counts.values())}, "
                        f"expected {shots}")
    _log.info("stabilizer_dynamic: %d chunk(s) of up to %d shots, %d on the full batch",
              chunks, chunk, full)
    return DynamicRun(counts, program.gates, program.channels, chunk, chunks, full)


__all__ = ["STABILIZER_DYNAMIC_CHUNK_BYTES", "DynamicProgram", "DynamicRun", "chunk_shots",
           "dynamic_bytes", "lower_dynamic", "run_dynamic"]
