# SPDX-License-Identifier: AGPL-3.0-or-later
"""Helpers the simulation routes share.

A route's output record, the lowering of a noisy gate, the walk of a static circuit's gates
and channels, one Block's kernel dispatch, and the counting of sampled indices.

``qhubsim.engine`` (the static routes and the route planner),
``qhubsim.dynamic`` (the dynamic routes), ``qhubsim.density`` and
``qhubsim.clifford`` use them; they live here so that no route module imports
another's internals.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from .backend import Backend
from .errors import invariant
from .fusion import Block, classify
from .ir import Barrier, Gate, Measure
from .noise import Channel, NoiseAnnotation, make_channel
from .result import counts_for_clbits
from .state import StateBatch

_COUNT_BATCH = 1 << 22
"""Sampled indices gathered from several rows before they are counted together."""


class _RouteOutput(NamedTuple):
    """What a route function returns to ``qhubsim.engine.run``.

    ``run`` turns it into the ``qhubsim.result.Result``: the counts and the state
    vector as they are, the other fields as the ``metadata`` entries of the same names.

    Attributes:
        counts: Key -> count over the clbits (empty when the circuit measures nothing).
        statevector: The final state vector on the host, when the ``state_vector`` route
            was asked for it (``RunOptions.return_statevector``); None otherwise.
        blocks: The fused Blocks applied (``metadata["blocks"]``); on the tableau routes the
            Clifford gates.
        trajectories: The trajectories run (``metadata["trajectories"]``).
        fusion_time_s: Seconds spent fusing or lowering the circuit before the walk.
        compute_time_s: Seconds spent applying the circuit and sampling.
        branches: On ``shot_branching``, the final rows sampled (``metadata["branches"]``);
            None on the other routes.
    """

    counts: dict[str, int]
    statevector: np.ndarray | None
    blocks: int
    trajectories: int
    fusion_time_s: float
    compute_time_s: float
    branches: int | None = None      # shot_branching: the final rows sampled


def _channels(noise: Sequence[NoiseAnnotation], num_qubits: int) -> list[Channel]:
    """An op's ``@noise`` annotations as channels on its ``num_qubits`` qubits.

    A depolarizing channel is built by its closed form, never its 4^k Pauli strings
    (``make_channel(..., pauli_strings=False)``).

    Args:
        noise: The op's annotations, in their stacked order.
        num_qubits: The width of the op the annotations decorate.

    Returns:
        One channel per annotation, in the same order.
    """
    return [make_channel(a.name, a.args, num_qubits, pauli_strings=False) for a in noise]


def _lower_noisy_gate(gate: Gate) -> tuple[Block | None, list[Channel]]:
    """A noisy gate as the Block of its unitary and its channels, applied in that order.

    The gate's matrix comes first, then its channels.

    Args:
        gate: A gate that carries ``@noise`` annotations.

    Returns:
        ``(block, channels)``: the gate's ``qhubsim.fusion.classify`` Block, or
        None when the gate is exactly the identity (such as the ``id`` gate that carries a
        multi-qubit measure's channel); and its channels in their stacked order
        (``_channels``).
    """
    return (None if _is_identity(gate) else classify(gate)), _channels(gate.noise,
                                                                      len(gate.qubits))


def _is_identity(gate: Gate) -> bool:
    """Whether the gate's matrix is exactly the identity.

    Args:
        gate: The gate to test.

    Returns:
        True when every entry equals the identity's, with no tolerance.
    """
    return bool(np.array_equal(gate.matrix, np.eye(gate.matrix.shape[0])))


class _NoiseAt(NamedTuple):
    """Channel occurrences at one point of a static circuit.

    Attributes:
        qubits: The qubits every channel acts on.
        channels: The channels, in their stacked order.
    """

    qubits: tuple[int, ...]
    channels: list[Channel]


def _static_steps(items: Iterable[Any], route: str) -> Iterator[Block | Gate | _NoiseAt]:
    """The steps of a static circuit, in the order every static route applies them.

    Barriers and the measures themselves yield nothing. The trajectory route numbers the
    channel occurrences in this order (one host stream each), so the order is part of its
    seeded counts.

    Args:
        items: ``fuse(circuit.ops, width)`` (the fused Blocks and the fences fusion passes
            through, ``qhubsim.fusion.fuse``) or, unfused, ``circuit.ops`` itself.
        route: The calling route's name, for the error message.

    Yields:
        * a ``qhubsim.fusion.Block`` as it comes: noiseless gates fusion merged
          or classified;
        * a ``qhubsim.ir.Gate`` to apply as written: a noisy gate's unitary, or,
          from unfused ops, a noiseless gate; never one that is exactly the identity, such
          as the ``id`` gate that carries a multi-qubit measure's channel;
        * a ``_NoiseAt`` with a noisy gate's channels, right after its unitary; and with a
          measure's channels where the measure stands (its readout is deferred to the end
          of the walk, so this is before it).

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` for an op a static circuit cannot hold
            (``reset``, ``if``), naming ``route``.
    """
    for item in items:
        if isinstance(item, Block):
            yield item
        elif isinstance(item, Barrier):
            continue
        elif isinstance(item, Gate):
            if not _is_identity(item):
                yield item
            if item.noise:
                yield _NoiseAt(item.qubits, _channels(item.noise, len(item.qubits)))
        elif isinstance(item, Measure):
            if item.noise:
                yield _NoiseAt((item.qubit,), _channels(item.noise, 1))
        else:
            raise invariant(f"{route} route: unexpected {type(item).__name__} in a static "
                            "circuit")


def _apply_block(state: StateBatch, block: Block, slice_width: int,
                 upcoming: Sequence[int] = ()) -> None:
    """Apply one Block to every row with the kernel its kind takes.

    A ``diagonal`` block goes to ``apply_diagonal`` and a ``controlled`` one to
    ``apply_controlled``. A ``dense`` block of at most ``slice_width`` qubits goes through
    the slice path (``apply_controlled`` with no controls), a wider one through the GEMM
    (``apply_dense``).

    Args:
        state: The rows to update, in place.
        block: The Block to apply.
        slice_width: The widest dense block applied by slices
            (``qhubsim.engine.DENSE_SLICE_MAX_WIDTH`` of the backend).
        upcoming: The qubits of the next block that will go through the GEMM, when the
            caller knows them (``StateBatch.apply_dense``'s hint).
    """
    if block.kind == "diagonal":
        state.apply_diagonal(block.matrix, block.qubits)
    elif block.kind == "controlled":
        state.apply_controlled(block.matrix, block.controls, block.ctrl_state, block.targets)
    elif len(block.qubits) <= slice_width:
        state.apply_controlled(block.matrix, (), 0, block.qubits)
    else:
        state.apply_dense(block.matrix, block.qubits, upcoming)


class _Tally:
    """Counts of sampled indices, a few rows' worth counted together.

    Index arrays are held until ``_COUNT_BATCH`` indices have gathered, then
    concatenated and counted in one ``qhubsim.result.counts_for_clbits`` call, so
    a route that samples many rows counts them in a few calls rather than one per row.

    Attributes:
        backend: The backend the index arrays live on.
        clbit_map: For each clbit, the qubit whose bit it reads, or None.
        num_qubits: The circuit's qubit count.
        counts: Key -> count of everything flushed so far.
    """

    def __init__(self, backend: Backend, clbit_map: list[int | None], num_qubits: int) -> None:
        self.backend = backend
        self.clbit_map = clbit_map
        self.num_qubits = num_qubits
        self.counts: dict[str, int] = {}
        self._pending: list[Any] = []
        self._size = 0

    def add(self, indices: Any) -> None:
        """Queue sampled indices; count the queue once it holds ``_COUNT_BATCH`` of them.

        Args:
            indices: A 1-D integer array of sampled basis-state indices, on the backend.
        """
        self._pending.append(indices)
        self._size += int(indices.size)
        if self._size >= _COUNT_BATCH:
            self.flush()

    def flush(self) -> None:
        """Count the queued indices into ``counts`` and empty the queue."""
        if not self._pending:
            return
        xp = self.backend.xp
        idx = self._pending[0] if len(self._pending) == 1 else xp.concatenate(self._pending)
        self._pending, self._size = [], 0
        got = counts_for_clbits(self.backend, idx, self.clbit_map, self.num_qubits)
        for key, n in got.items():
            self.counts[key] = self.counts.get(key, 0) + n
