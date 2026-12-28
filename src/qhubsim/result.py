# SPDX-License-Identifier: AGPL-3.0-or-later
"""Store simulation results and serialize them as JSON.

A counts key has one character per classical bit, with bit 0 on the right. Bits
that were not written remain 0. Results from the engine list keys in ascending
order and omit outcomes with zero counts.

``Result.to_dict`` and ``Result.to_json`` produce the command-line result record.
They include counts and metadata but omit the state vector. The ``input_file`` key
is present only when the result has a file path.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .backend import Backend
from .sampling import counts_from_indices


@dataclass(eq=False)
class Result:
    """Measurement counts, execution metadata and an optional final state vector.

    Returned by ``qhubsim.simulate`` and ``qhubsim.engine.run``. Instances compare
    and hash by identity.

    Attributes:
        counts: Outcome strings mapped to Python integer counts. Engine results have
            sorted keys, one character per classical bit, with bit 0 on the right.
            Counts sum to ``shots`` when measurements are present; otherwise this is
            ``{}`` for a state-vector-only run.
        metadata: How the run executed. ``backend`` is ``"numpy"`` or ``"cupy"``,
            ``method`` the resolved method and ``dispatch_path`` the route, one of
            ``qhubsim.engine.ROUTES``. Timings are in seconds: ``parse_time_s``,
            ``fusion_time_s``, ``compute_time_s`` and ``total_time_s``.
            ``docs/reference.md`` lists every key.
        statevector: Final state before terminal measurement, including global phase,
            as a NumPy array of the run's complex dtype. Index bit q corresponds to
            qubit q. Defaults to ``None`` and is populated only when requested.
        seed: Random seed used for the run. Defaults to 0 when constructed directly.
        shots: Requested number of samples. Defaults to 0 when constructed directly.
        input_file: Source file path, or ``None`` (default) for text or a parsed circuit.
    """

    counts: dict[str, int]
    metadata: dict[str, Any]
    statevector: np.ndarray | None = None
    seed: int = 0
    shots: int = 0
    input_file: str | None = None

    @property
    def engine(self) -> str:
        """Return the backend name recorded in the metadata.

        Returns:
            ``metadata["backend"]`` as a string, or ``""`` if the key is absent.
        """
        return str(self.metadata.get("backend", ""))

    def to_dict(self) -> dict[str, Any]:
        """Build the command-line result record as a dictionary.

        Returns:
            A new dictionary with ``qhubsim_version``, ``status`` (``"ok"``), ``engine``,
                ``seed``, ``shots``, ``compute_time_s``, ``counts`` with sorted keys and
                ``metadata``. ``input_file`` follows ``shots`` when it is not ``None``.
                The state vector is omitted.
        """
        from . import __version__  # here, not at import time: the package imports this module

        blob: dict[str, Any] = {
            "qhubsim_version": __version__,
            "status": "ok",
            "engine": self.engine,
            "seed": int(self.seed),
            "shots": int(self.shots),
        }
        if self.input_file is not None:
            blob["input_file"] = self.input_file
        blob["compute_time_s"] = self.metadata.get("compute_time_s", 0.0)
        blob["counts"] = {k: int(self.counts[k]) for k in sorted(self.counts)}
        blob["metadata"] = dict(self.metadata)
        return blob

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize the result record as JSON text.

        Args:
            indent: Indentation passed to ``json.dumps``. Defaults to 2 spaces;
                ``None`` writes one line.

        Returns:
            The JSON representation of ``to_dict``, without a trailing newline or
                the state vector.

        Raises:
            TypeError: A value in the result record cannot be serialized as JSON.
            ValueError: The result record contains a circular reference.
        """
        return json.dumps(self.to_dict(), indent=indent)


def counts_for_clbits(backend: Backend, indices: Any, clbit_to_qubit: Sequence[int | None],
                      num_qubits: int) -> dict[str, int]:
    """Count sampled basis states as classical-bit strings.

    Args:
        backend: Backend holding ``indices``.
        indices: One-dimensional integer array of sampled basis-state indices.
            Index bit q corresponds to qubit q.
        clbit_to_qubit: Qubit index for each classical bit, or ``None`` for an
            unwritten bit. Indices must be in ``[0, num_qubits)`` and below 63.
            Its length sets the output width. Several classical bits may read
            the same qubit.
        num_qubits: Nonnegative number of qubits in the circuit.

    Returns:
        Outcome strings mapped to counts, in ascending key order, omitting outcomes
            with zero counts. Bit 0 is on the right; unwritten bits are 0.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` if ``indices`` is not a one-dimensional
            integer array, or a sampled qubit index is 63 or greater.
        IndexError: A qubit index cannot address the map of ``num_qubits`` entries.
    """
    width = len(clbit_to_qubit)
    clbits_of: dict[int, list[int]] = {}
    for c, q in enumerate(clbit_to_qubit):
        if q is not None:
            clbits_of.setdefault(int(q), []).append(c)
    clbit_of_qubit: list[int | None] = [None] * num_qubits
    copies: list[tuple[int, int]] = []        # (source clbit, copy clbit)
    for q, cs in clbits_of.items():
        clbit_of_qubit[q] = cs[0]
        copies.extend((cs[0], c) for c in cs[1:])
    counts = counts_from_indices(backend, indices, clbit_of_qubit, width)
    if copies:
        copied: dict[str, int] = {}
        for key, n in counts.items():
            chars = list(key)
            for src, dst in copies:
                chars[width - 1 - dst] = chars[width - 1 - src]
            k = "".join(chars)
            copied[k] = copied.get(k, 0) + n
        counts = copied
    return {k: counts[k] for k in sorted(counts)}


__all__ = ["Result", "counts_for_clbits"]
