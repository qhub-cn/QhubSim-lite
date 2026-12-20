# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``density_matrix`` route: exact noise, by evolving the density matrix ρ.

``method="density_matrix"`` (``qhubsim.engine``). No trajectories and no channel
draws: every channel acts on ρ as a whole, so the distribution sampled at the end is exact
(up to rounding). Static circuits only: the engine refuses a dynamic one before it gets here.

Layout
------
ρ of N qubits is one row of a 2N-qubit ``qhubsim.state.StateBatch``: ket qubit q
is batch qubit q and bra qubit q is batch qubit q + N, so the row's amplitude at index
``i + 2^N j`` is ``ρ[i, j]`` (bit q of i and of j is qubit q), and every StateBatch kernel
applies unchanged, on both backends. The row starts at the basis vector of index 0:
ρ = |0…0⟩⟨0…0|.

Unitaries
---------
``ρ → U ρ U†`` is, entry by entry, ``ρ'[i, j] = Σ U[i, i'] conj(U[j, j']) ρ[i', j']``: U on
the ket qubits Q and conj(U) on the bra qubits Q + N. A fused block (``qhubsim.
fusion.fuse``, the noiseless gates between channels) is therefore two kernel calls of its own
kind: a diagonal, controlled or dense block stays one under conjugation, its controls and
their states unchanged. The global phase cancels.

Channels
--------
``ρ → Σ_i K_i ρ K_i†`` on k qubits Q is, the same way, ``Σ_i (K_i on Q)(conj(K_i) on Q + N)``:
one block on the 2k batch qubits ``Q + (Q + N)``, in that order. Its matrix S
(``superoperator``) has index bit l on that list's entry l, as every gate matrix does, so
index ``a + 2^k b`` holds the ket sub-index a (bits of Q) and the bra sub-index b (bits of
Q + N), and ``S[a + 2^k b, a' + 2^k b'] = Σ_i K_i[a, a'] conj(K_i[b, b'])``. NumPy's
``kron(A, B)`` puts A on the high part of the index, so ``S = Σ_i kron(conj(K_i), K_i)``; a
mixed-unitary channel's operators are ``K_i = sqrt(p_i) U_i``. S is built on the host in
complex128 and classified as a fused gate is (``qhubsim.fusion.classify``), so a
diagonal one (phase_flip, phase_damping) is an in-place multiply. A channel on more than
``DM_MAX_CHANNEL_QUBITS`` qubits, whose S would have more than 64 x 64 entries, is refused,
except a depolarizing one.

Depolarizing
------------
A k-qubit depolarizing channel of parameter p (the identity with weight 1 - (4^k - 1) p / 4^k,
each other Pauli string with p / 4^k) is the affine mix

    E(ρ) = (1 - p) ρ + p (I / 2^k ⊗ Tr_Q ρ),

since the 4^k Pauli strings average any ρ to ``I / 2^k ⊗ Tr_Q ρ`` (the identity weight is
``1 - p + p / 4^k``). It is convex for p <= 1; the package accepts p up to 4^k / (4^k - 1),
where 1 - p < 0 (at the top of that range the identity's weight is 0). On the row that is
``StateBatch.apply_pair_trace_mix(Q, Q + N, 1 - p, p / 2^k)``: the 2^k slices where the ket
bits Q read what the bra bits Q + N read summed (the partial trace), the row scaled by 1 - p,
and p / 2^k times the sum added back onto those slices. That is three passes over the row at
any k, with no Pauli string and no superoperator built, and it is how every depolarizing
channel runs here, 1 to 10 qubits.

Sampling
--------
The terminal measurements sample diag(ρ), read through a view of the row
(``StateBatch.diagonal_probabilities``: no second array of 4^N amplitudes, the qubit layout
the dense blocks left resolved), its real part clipped at 0 and renormalised
(``probabilities``), with the sampler and the clbit mapping of the ``state_vector`` route.

Memory
------
One row of 4^N amplitudes; the kernels hold at most one more (a dense block's
transpose-copy and product). The engine's resource guard counts the row of 2N qubits two
times on NumPy and three times on CuPy, whose pool can hold a cached block the channels'
small arrays pin and a large request cannot reuse (``qhubsim.engine.route_memory``;
at two, a 16-qubit density matrix in single precision failed to allocate on an NVIDIA GH200
(Grace Hopper)).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ._engine_common import _apply_block, _RouteOutput, _static_steps
from .backend import Backend
from .errors import EngineError, invariant
from .fusion import Block, classify, fuse
from .ir import Circuit, Gate
from .noise import Channel
from .result import counts_for_clbits
from .sampling import sample_indices
from .state import StateBatch

if TYPE_CHECKING:
    from .engine import RunOptions

_log = logging.getLogger(__name__)

DM_MAX_CHANNEL_QUBITS = 3
"""Widest channel applied as its superoperator, in qubits (3, a 64 x 64 matrix on 6 batch
qubits). A wider depolarizing channel runs by its affine mix (module docstring); any other
wider one is refused (``ENGINE_FEATURE_UNSUPPORTED``). The package's other channels are no
wider (``@noise.kraus`` takes 1 to 3 qubits)."""

DM_FUSION_CAP = 4
"""Cap on the fusion width of a ``density_matrix`` run (4).

The engine takes the smaller of this and the width the run resolves (``fusion`` given, or the
backend's ``qhubsim.engine.DEFAULT_FUSION_WIDTH``); ``metadata.fusion_width`` records the
result. A fused block is applied twice here, to the ket and to the bra qubits."""


class Mix(NamedTuple):
    """A depolarizing channel on ρ, as one ``StateBatch.apply_pair_trace_mix`` call.

    The call is ``apply_pair_trace_mix(ket, bra, keep, spread)`` with ``keep = 1 - p`` and
    ``spread = p / 2^k`` (module docstring, "Depolarizing").

    Attributes:
        ket: The channel's qubits Q.
        bra: Their bra copies, ``Q + N``, in the same order.
        keep: ``1 - p``, the factor on every amplitude.
        spread: ``p / 2^k``, the factor on the partial trace added back onto the paired
            amplitudes.
    """

    ket: tuple[int, ...]
    bra: tuple[int, ...]
    keep: float
    spread: float


class Program(NamedTuple):
    """A static circuit lowered for the density matrix (``lower``).

    Attributes:
        steps: Applied in order, each once, to the 2N-qubit row: a
            ``qhubsim.fusion.Block`` (one of the two halves of a unitary, or a
            channel's superoperator) or a ``Mix``.
        num_qubits: The circuit's qubit count N.
        blocks: The circuit's fused unitary blocks (each two steps).
        channels: The circuit's channel occurrences, those lowered to no step (an exact
            identity) included.
    """

    steps: list[Block | Mix]
    num_qubits: int
    blocks: int
    channels: int


def superoperator(channel: Channel) -> np.ndarray:
    """The superoperator ``S = Σ_i kron(conj(K_i), K_i)`` of a channel with operators.

    Module docstring, "Channels". A mixed-unitary channel's operators are taken as
    ``K_i = sqrt(p_i) U_i``.

    Args:
        channel: A channel on k qubits that carries its operator list (``ops``).

    Returns:
        The ``4^k x 4^k`` complex128 matrix; index bits 0..k-1 are the channel's qubits
        (ket), k..2k-1 their bra copies.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when the channel carries no operator list (a
            depolarizing channel built without its Pauli strings).
    """
    if channel.ops is None:
        raise invariant(f"superoperator: the @noise.{channel.name} channel has no operators")
    ops = np.asarray(channel.ops, dtype=np.complex128)
    if channel.kind == "mixed_unitary":
        ops = np.sqrt(np.asarray(channel.probs, dtype=np.float64))[:, None, None] * ops
    dim = ops.shape[1]
    s = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
    for k in ops:
        s += np.kron(np.conj(k), k)
    return s


def _bra(block: Block, n: int) -> Block:
    """``block`` conjugated, on the bra copies of its qubits: the second half of a unitary.

    Args:
        block: A Block on ket qubits.
        n: The circuit's qubit count N, the offset of a bra copy.

    Returns:
        A Block of the same kind and control state, its qubits and controls shifted by
        ``n``, its matrix the complex conjugate of ``block``'s.
    """
    return Block(block.kind, tuple(q + n for q in block.qubits), np.conj(block.matrix),
                 tuple(c + n for c in block.controls), block.ctrl_state)


def lower_channel(channel: Channel, qubits: Sequence[int],
                  num_qubits: int) -> Block | Mix | None:
    """One channel occurrence on ``qubits`` of a ``num_qubits``-qubit circuit as its step.

    Args:
        channel: The channel, as built for the op it decorates.
        qubits: The qubits it acts on, one per channel qubit.
        num_qubits: The circuit's qubit count N.

    Returns:
        A ``Mix`` for a depolarizing channel; else the superoperator's Block
        (``superoperator``, classified as a gate is) on ``qubits + (qubits + N)``; None
        for a channel that is exactly the identity (a depolarizing ``p`` of 0, or a
        superoperator equal to the identity).

    Raises:
        EngineError: ``ENGINE_FEATURE_UNSUPPORTED`` for a channel other than depolarizing
            on more than ``DM_MAX_CHANNEL_QUBITS`` qubits.
        InternalError: ``INTERNAL_INVARIANT`` when the channel's width is not the number
            of ``qubits``, or a depolarizing channel carries no probability.
    """
    qs = tuple(int(q) for q in qubits)
    k = len(qs)
    if channel.num_qubits != k:
        raise invariant(f"lower_channel: a {channel.num_qubits}-qubit channel on qubits {qs}")
    bra = tuple(q + num_qubits for q in qs)
    if channel.name == "depolarizing":
        p = channel.probability
        if p is None:
            raise invariant("lower_channel: a depolarizing channel without its probability")
        return None if p == 0 else Mix(qs, bra, 1.0 - p, p / (1 << k))
    if k > DM_MAX_CHANNEL_QUBITS:
        raise EngineError(
            "ENGINE_FEATURE_UNSUPPORTED",
            f"method density_matrix: the @noise.{channel.name} channel on {k} qubits is wider "
            f"than the {DM_MAX_CHANNEL_QUBITS} qubits whose superoperator the density_matrix "
            f"route builds (a {1 << (2 * k)} x {1 << (2 * k)} matrix); of the wider channels "
            "it runs only depolarizing",
            hint="use the statevector method (or auto): the trajectory route samples the "
                 "channel's Kraus operators instead")
    s = superoperator(channel)
    if np.array_equal(s, np.eye(s.shape[0])):
        return None
    return classify(Gate(f"@noise.{channel.name}", qs + bra, s))


def lower(circuit: Circuit, width: int) -> Program:
    """The steps of a static circuit for the density matrix (host side, no device work).

    The noiseless gates between noisy ops are fused to ``width``
    (``qhubsim.fusion.fuse``); each Block becomes two steps, U on its qubits and
    conj(U) on their bra copies. The walk is the trajectory route's
    (``qhubsim._engine_common._static_steps``): a noisy gate is its own Block
    (none for an exact identity, such as the ``id`` that carries a multi-qubit measure's
    channel) followed by its channels in their stacked order; a measure's channels stand where
    the measure does, and the measure itself is read at the end.

    Args:
        circuit: A static circuit, noisy or not.
        width: The fusion width (0 = no merging).

    Returns:
        The ``Program`` with its steps in order and the counts of fused unitary blocks and
        channel occurrences.

    Raises:
        EngineError: From ``lower_channel``, for a channel the route cannot apply.
        InternalError: ``INTERNAL_INVARIANT`` for an op a static circuit cannot hold
            (``reset``, ``if``).
    """
    n = circuit.num_qubits
    steps: list[Block | Mix] = []
    blocks = channels = 0

    def unitary(block: Block) -> None:
        """Append a unitary's two steps, U then its bra half, and count one block.

        Args:
            block: The unitary's Block on the ket qubits.
        """
        nonlocal blocks
        steps.append(block)
        steps.append(_bra(block, n))
        blocks += 1

    for item in _static_steps(fuse(circuit.ops, width), "density_matrix"):
        if isinstance(item, Block):
            unitary(item)
        elif isinstance(item, Gate):
            unitary(classify(item))
        else:
            for channel in item.channels:
                step = lower_channel(channel, item.qubits, n)
                if step is not None:
                    steps.append(step)
                channels += 1
    return Program(steps, n, blocks, channels)


def evolve(program: Program, backend: Backend, precision: str, slice_width: int) -> StateBatch:
    """ρ after ``program``: |0…0⟩⟨0…0| walked through the steps.

    Args:
        program: The lowered circuit (``lower``).
        backend: The array backend the row is allocated on.
        precision: ``"single"`` or ``"double"``.
        slice_width: The engine's dense slice width (``engine._slice_width``): dense
            blocks up to this many qubits go by slices.

    Returns:
        A new one-row batch of 2N qubits holding the vectorised ρ (module docstring,
        "Layout").
    """
    state = StateBatch(backend, 2 * program.num_qubits, rows=1, precision=precision)
    for step in program.steps:
        if isinstance(step, Block):
            _apply_block(state, step, slice_width)
        else:
            state.apply_pair_trace_mix(step.ket, step.bra, step.keep, step.spread)
    return state


def probabilities(state: StateBatch, num_qubits: int) -> Any:
    """diag(ρ) of the one-row batch ``state`` as a distribution.

    The real part of the diagonal, clipped at 0
    (``StateBatch.diagonal_probabilities``), divided by its float64 sum.

    Args:
        state: A one-row batch of 2N qubits holding a vectorised ρ (``evolve``).
        num_qubits: N, half the batch's qubits.

    Returns:
        An ``xp`` array of ``2^N`` entries in the state's real dtype, in logical order
        (index bit q is qubit q), summing to 1.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when the diagonal sums to 0 or to a
            non-finite value.
    """
    p = state.diagonal_probabilities(0, num_qubits)
    total = float(p.sum(dtype=state.xp.float64))
    if not (np.isfinite(total) and total > 0.0):
        raise invariant(f"density_matrix: diag(rho) sums to {total}")
    p /= p.dtype.type(total)
    return p


def run_density_matrix(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                       slice_width: int, clbit_map: Sequence[int | None]) -> _RouteOutput:
    """The ``density_matrix`` route: ρ walked once, then ``shots`` samples of its diagonal.

    Args:
        circuit: A validated static circuit, noisy or not.
        opts: Checked options; ``trajectories`` and ``sampling_mode`` do not apply.
        backend: The array backend.
        width: The fusion width.
        slice_width: Dense blocks up to this many qubits go by slices.
        clbit_map: For each clbit, the qubit its last measurement reads, or None
            (``engine._terminal_clbit_map``).

    Returns:
        The counts (sampled with ``opts.seed``, as the ``state_vector`` route; empty when no
        clbit is measured), no state vector, the number of fused unitary blocks and
        ``trajectories = 1``, the one exact walk.

    Raises:
        EngineError: From ``lower``, for a channel the route cannot apply.
        InternalError: ``INTERNAL_INVARIANT`` when the counts do not sum to
            ``opts.shots``; or from ``lower`` and ``probabilities``.
    """
    t = time.perf_counter()
    program = lower(circuit, width)
    fusion_time = time.perf_counter() - t
    n = circuit.num_qubits
    _log.info("density_matrix: %d qubits as a %d-qubit row, %d blocks (each on the ket and the "
              "bra qubits) and %d channel occurrences", n, 2 * n, program.blocks,
              program.channels)
    backend.synchronize()
    t0 = time.perf_counter()
    state = evolve(program, backend, opts.precision, slice_width)
    counts: dict[str, int] = {}
    if any(q is not None for q in clbit_map):
        probs = probabilities(state, n)
        del state                        # the sampler needs only the 2^N probabilities
        indices = sample_indices(backend, probs, opts.shots, opts.seed)
        del probs
        counts = counts_for_clbits(backend, indices, list(clbit_map), n)
        if sum(counts.values()) != opts.shots:
            raise invariant(f"density_matrix: counts sum to {sum(counts.values())}, expected "
                            f"{opts.shots}")
    else:
        del state
    backend.synchronize()
    compute_time = time.perf_counter() - t0
    return _RouteOutput(counts, None, program.blocks, 1, fusion_time, compute_time)


__all__ = ["DM_FUSION_CAP", "DM_MAX_CHANNEL_QUBITS", "Mix", "Program", "evolve", "lower",
           "lower_channel", "probabilities", "run_density_matrix", "superoperator"]
