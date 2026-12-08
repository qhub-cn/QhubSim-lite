# SPDX-License-Identifier: Apache-2.0
"""Noise channels applied to the rows of a ``qhubsim.state.StateBatch``.

``apply_channel`` applies one ``@noise`` channel occurrence to every row of a batch, each
row a trajectory of its own that draws its own branch from one uniform. The static
trajectory route (``qhubsim.engine``) draws the uniforms from a host stream per
occurrence; the dynamic one (``qhubsim.dynamic``) computes each row's uniform from
its trajectory number and passes them to ``apply_channel_with``.

Two ways to apply the drawn operators
-------------------------------------
*Grouped* (the usual one): only the rows that drew something other than the identity (for a
Kraus channel, other than a multiple of it) are touched. They are grouped by the operator
they drew; a diagonal one (Z, a damping's no-jump branch, a projector) is a per-row diagonal
multiply (``StateBatch.scale_rows``), any other with one non-zero per row and column (X, Y,
a jump) slice copies and per-row factors on its rows only (``StateBatch.permute_rows``). No
GEMM, and no work on the rows that drew the identity.

*Stacked*: one per-row product over every row (``StateBatch.apply_per_row``), the identity on
the rows that drew it. It is taken for a channel with an operator of more than one non-zero
in a row or column (only a ``@noise.kraus`` channel can have one), and for an occurrence
whose expected share of rows drawing a non-diagonal operator is at least
``STACKED_MIN_SHARE`` of the backend.

The choice is made per channel occurrence from the channel alone (its operators and their
weights; a Kraus branch's weight taken on the maximally mixed state), never from the rows of
the batch at hand, so it is the same whatever chunk a row is in. The two ways also give equal
values (identical up to the sign of a zero) for every operator of the eight fixed channels
(each entry real or imaginary, one per row: a product per amplitude, the same one either way;
the GEMM's other terms are exact zeros), which the tests check.

Memory: both ways work a quarter of the rows at a time (``state._GATHER_SHARE``), so on a batch
of four rows or more no state-sized array is requested: at most two copies of a quarter of
the rows beside the state (with fewer rows a pass is one row, the whole state for one). The
exception is a Kraus channel whose K†K is not diagonal (only a ``@noise.kraus`` one): its
weights (``StateBatch.norms_after``) take two half-state temporaries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple, cast

import numpy as np

from .errors import invariant
from .noise import KRAUS_BRANCH_FLOOR, PAULIS, Channel, depolarizing_weights
from .state import StateBatch

STACKED_MIN_SHARE: Mapping[str, float] = MappingProxyType({"numpy": 2.0, "cupy": 2.0})
"""Per backend name: the expected share of a channel occurrence's rows drawing a non-diagonal
operator at which the occurrence takes the stacked per-row product instead of the grouped
row-subset path (module docstring). Above 1, no occurrence takes it on that backend. The same
kernels serve both backends: the value is data. Measured (one occurrence, 1 row to 100 % of
the rows affected, 2^20 x 1024 and 2^22 x 256 on the GPUs, 2^20 x 256 and 2^18 x 1024 on the
CPU): the grouped path took at most 0.43 of the stacked time on an NVIDIA GH200 (Grace
Hopper), 0.30 on an AMD MI250X GPU and 0.93 on an AMD Zen 3 CPU node (2 x EPYC 7763), at
every share, so on neither backend does any share reach the stacked path.
``docs/design.md``, "Thresholds"."""


class _Form(NamedTuple):
    """An operator with at most one non-zero entry in each row and column.

    Entry ``(j, sources[j])`` is ``coef[j]``. ``sources`` is a permutation (a zero row takes a
    column no other row uses); ``diagonal`` when it is the identity permutation.

    Attributes:
        sources: ``sources[j]`` is the column of row j's entry; a permutation of
            ``range(dim)``.
        coef: The entries, complex128, shape ``(dim,)``.
        diagonal: True when ``sources`` is the identity permutation.
    """

    sources: tuple[int, ...]
    coef: np.ndarray
    diagonal: bool


def _form(op: np.ndarray) -> _Form | None:
    """``op`` as a ``_Form``, or None when a row or a column has two non-zeros.

    A zero row takes its own column when no row uses it, otherwise the lowest column still
    free, so ``sources`` is always a permutation.

    Args:
        op: A square operator, shape ``(dim, dim)``.

    Returns:
        The ``_Form``, or None when ``op`` has more than one non-zero in a row or a
        column.
    """
    nz = op != 0
    per_row, per_col = nz.sum(axis=1), nz.sum(axis=0)
    if (per_row > 1).any() or (per_col > 1).any():
        return None
    d = op.shape[0]
    src = [int(np.argmax(nz[j])) if per_row[j] else -1 for j in range(d)]
    free = [c for c in range(d) if not per_col[c]]
    for j in range(d):                       # a zero row: its own column when free
        if src[j] < 0 and j in free:
            src[j] = j
            free.remove(j)
    for j in range(d):
        if src[j] < 0:
            src[j] = free.pop(0)
    coef = np.array([op[j, src[j]] for j in range(d)], dtype=np.complex128)
    return _Form(tuple(src), coef, src == list(range(d)))


_PAULI_FORMS = tuple(_form(p) for p in PAULIS)
"""The ``_Form`` of I, X, Y and Z, in ``qhubsim.noise.PAULIS`` order."""


def _is_scalar(m: np.ndarray) -> bool:
    """True when ``m`` is exactly a multiple of the identity.

    Args:
        m: A square operator.

    Returns:
        Whether ``m`` equals ``m[0, 0]`` times the identity, entry for entry.
    """
    return bool(np.array_equal(m, m[0, 0] * np.eye(m.shape[0])))


def _stacked(state: StateBatch, forms: Sequence[_Form | None], share: float) -> bool:
    """Whether a channel occurrence takes the stacked per-row product (module docstring).

    Args:
        state: The batch; its backend's name selects the ``STACKED_MIN_SHARE`` entry.
        forms: The ``_Form`` of each operator the occurrence can draw, None for one with
            two non-zeros in a row or column.
        share: The expected share of rows drawing a non-diagonal operator.

    Returns:
        True when an operator has no form, or ``share`` reaches the backend's threshold.

    Raises:
        InternalError: ``STACKED_MIN_SHARE`` has no entry for the backend
            (``INTERNAL_INVARIANT``).
    """
    if any(f is None for f in forms):
        return True
    try:
        return share >= STACKED_MIN_SHARE[state.backend.name]
    except KeyError:
        raise invariant(f"no stacked-path share for backend {state.backend.name!r}") from None


def apply_channel(state: StateBatch, channel: Channel, qubits: Sequence[int],
                  rng: np.random.Generator) -> None:
    """Apply ``channel`` to ``qubits`` of every row of ``state``, each row drawing its own branch.

    Rows that draw an identity are left alone, and no kernel runs when all do.

    Exactly ``state.rows`` uniforms are drawn from ``rng``, one per row in row order,
    whatever the channel and the state, so a caller that gives each channel occurrence its
    own stream gets row r's draw from position r of it however the rows are batched.

    * ``depolarizing`` (any width up to 10; ``channel.ops`` is not used): the identity with
      weight ``1 - (4^k-1)p/4^k``, else a uniformly drawn other Pauli string
      (``qhubsim.noise.depolarizing_weights``), applied as one one-qubit Pauli per row on each
      of ``qubits`` whose drawn digit is not I in some row; base-4 digit j of the branch is the
      Pauli on ``qubits[j]``.
    * other ``mixed_unitary`` channels: branch i with weight ``probs[i]``.
    * ``kraus``: branch i of row r with weight ``‖K_i ψ_r‖²`` (``StateBatch.norms_after``,
      float64), normalised per row; a branch below
      ``qhubsim.noise.KRAUS_BRANCH_FLOOR`` is never drawn. Row r gets
      ``K_i / ‖K_i ψ_r‖``, so it stays normalised; a row that draws a multiple of the
      identity, which would only rescale it, is left as it is, bit for bit.

    The drawn operators go to the rows grouped or stacked (module docstring).

    Args:
        state: Any batch, modified in place; every row is a trajectory of its own.
        channel: A channel from ``qhubsim.noise.make_channel``.
        qubits: The ``channel.num_qubits`` qubits it acts on, in the op's order.
        rng: The host generator of the uniforms.

    Raises:
        InternalError: ``qubits`` does not match the channel's width, an unknown channel
            kind, or a row on which no Kraus branch reaches the floor (``INTERNAL_INVARIANT``).
    """
    qs = _channel_qubits(channel, qubits)
    _apply(state, channel, qs, rng.random(state.rows))


def apply_channel_with(state: StateBatch, channel: Channel, qubits: Sequence[int],
                       uniforms: np.ndarray) -> None:
    """``apply_channel`` with each row's uniform given.

    Row r draws its branch from ``uniforms[r]`` exactly as ``apply_channel`` draws it
    from the r-th uniform of its generator.

    Args:
        state: Any batch, modified in place.
        channel: A channel from ``qhubsim.noise.make_channel``.
        qubits: The ``channel.num_qubits`` qubits it acts on.
        uniforms: Host float64, shape ``(state.rows,)``, each in [0, 1).

    Raises:
        InternalError: As ``apply_channel``, or ``uniforms`` of the wrong shape or
            outside [0, 1) (``INTERNAL_INVARIANT``).
    """
    qs = _channel_qubits(channel, qubits)
    u = np.asarray(uniforms, dtype=np.float64)
    if u.shape != (state.rows,) or not ((u >= 0.0) & (u < 1.0)).all():
        raise invariant(f"apply_channel_with: uniforms must be {state.rows} values in [0, 1), "
                        f"got shape {u.shape}")
    _apply(state, channel, qs, u)


def _channel_qubits(channel: Channel, qubits: Sequence[int]) -> tuple[int, ...]:
    """``qubits`` as a tuple of ints, checked against the channel's width.

    Args:
        channel: The channel.
        qubits: The qubits it is applied to.

    Returns:
        ``qubits`` as Python ints, in order.

    Raises:
        InternalError: The number of qubits is not ``channel.num_qubits``
            (``INTERNAL_INVARIANT``).
    """
    qs = tuple(int(q) for q in qubits)
    if len(qs) != channel.num_qubits:
        raise invariant(f"noise channel '@noise.{channel.name}' spans {channel.num_qubits} "
                        f"qubit(s) but is applied to {len(qs)}")
    return qs


def _apply(state: StateBatch, channel: Channel, qs: tuple[int, ...], u: np.ndarray) -> None:
    """Dispatch a checked channel occurrence on its kind.

    Args:
        state: The batch, modified in place.
        channel: The channel.
        qs: Its qubits, checked by ``_channel_qubits``.
        u: One float64 uniform in [0, 1) per row, shape ``(state.rows,)``.

    Raises:
        InternalError: The channel's kind is neither ``mixed_unitary`` nor ``kraus``
            (``INTERNAL_INVARIANT``).
    """
    if channel.name == "depolarizing":
        _apply_depolarizing(state, channel, qs, u)
    elif channel.kind == "mixed_unitary":
        _apply_mixed_unitary(state, channel, qs, u)
    elif channel.kind == "kraus":
        _apply_kraus(state, channel, qs, u)
    else:
        raise invariant(f"noise channel '@noise.{channel.name}' has unknown kind "
                        f"{channel.kind!r}")


def _grouped(state: StateBatch, qubits: Sequence[int], forms: Sequence[_Form | None],
             branch: np.ndarray, skip: np.ndarray, weight: np.ndarray | None) -> None:
    """Apply operator ``branch[r]`` (its ``_Form``) to row r, the grouped way.

    Only the rows whose operator ``skip`` does not mark are touched. The rows of every
    diagonal operator are one ``scale_rows``; the rows of the non-diagonal operators one
    ``permute_rows`` per permutation (X and Y share theirs).

    Args:
        state: The batch, modified in place.
        qubits: The qubits the operators act on.
        forms: The ``_Form`` of each operator. An entry may be None only for an
            operator that no row draws or that ``skip`` marks: the caller has checked
            (``_stacked``) that every operator applied here has a form.
        branch: The operator each row drew, int, shape ``(state.rows,)``.
        skip: Per operator, True for one that leaves its rows as they are (an identity).
        weight: For a Kraus channel, each row's weight ``‖K_i ψ_r‖²`` of the branch it
            drew, which divides row r's factors by ``√weight[r]``; None otherwise.
    """
    dim = 1 << len(qubits)
    diag_rows: list[np.ndarray] = []
    diag_f: list[np.ndarray] = []
    by_perm: dict[tuple[int, ...], tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for i in np.unique(branch).tolist():
        if skip[i]:
            continue
        rows = np.flatnonzero(branch == i)
        form = cast(_Form, forms[i])            # a drawn operator has a form: see Args
        if weight is None:
            f = np.broadcast_to(form.coef, (rows.size, dim))
        else:   # as the stacked path forms K_i / √w: the same division, the same values
            f = form.coef[None, :] / np.sqrt(weight[rows])[:, None]
        if form.diagonal:
            diag_rows.append(rows)
            diag_f.append(f)
        else:
            group = by_perm.setdefault(form.sources, ([], []))
            group[0].append(rows)
            group[1].append(f)
    for sources, (rows_list, f_list) in by_perm.items():
        state.permute_rows(sources, np.concatenate(f_list), qubits, np.concatenate(rows_list))
    if diag_rows:
        state.scale_rows(np.concatenate(diag_f), qubits, np.concatenate(diag_rows))


def _off_diagonal_share(forms: Sequence[_Form | None], weights: np.ndarray) -> float:
    """The expected share of rows drawing a non-diagonal operator.

    Args:
        forms: The ``_Form`` of each operator, None for one with two non-zeros in a row
            or column (counted as non-diagonal).
        weights: Each operator's weight, in the order of ``forms``.

    Returns:
        The sum of ``weights`` over the operators that are not diagonal.
    """
    return float(sum(w for f, w in zip(forms, weights) if f is None or not f.diagonal))


def _apply_depolarizing(state: StateBatch, channel: Channel, qubits: tuple[int, ...],
                        u: np.ndarray) -> None:
    """Apply a ``depolarizing`` channel: a Pauli string per row, one qubit at a time.

    A row with ``u[r]`` below the identity's weight draws the identity; the others draw
    one of the ``4^k - 1`` other strings uniformly, base-4 digit j being the Pauli on
    ``qubits[j]``.

    Args:
        state: The batch, modified in place.
        channel: The depolarizing channel; its ``probability`` sets the weights.
        qubits: Its ``k`` qubits.
        u: One float64 uniform in [0, 1) per row.

    Raises:
        InternalError: The channel carries no probability (``INTERNAL_INVARIANT``).
    """
    k = channel.num_qubits
    if channel.probability is None:
        raise invariant("a depolarizing channel without its probability")
    first, each = depolarizing_weights(k, channel.probability)
    hit = u >= first
    if not each > 0.0 or not hit.any():
        return
    branch = np.zeros(state.rows, dtype=np.int64)
    step = np.floor((u[hit] - first) / each)
    branch[hit] = np.minimum(step, float((1 << (2 * k)) - 2)).astype(np.int64) + 1
    # a qubit's digit is X or Y on 2·4^(k-1) of the strings, each of weight `each`
    stacked = _stacked(state, _PAULI_FORMS, each * 2 * (1 << (2 * (k - 1))))
    skip = np.array([True, False, False, False])
    for j, q in enumerate(qubits):
        digit = (branch >> (2 * j)) & 3
        if not digit.any():
            continue
        if stacked:
            state.apply_per_row(PAULIS[digit], [q])
        else:
            _grouped(state, [q], _PAULI_FORMS, digit, skip, None)


def _apply_mixed_unitary(state: StateBatch, channel: Channel, qubits: tuple[int, ...],
                         u: np.ndarray) -> None:
    """Apply a ``mixed_unitary`` channel: row r takes the operator its uniform selects.

    Branch i has weight ``probs[i]``; a branch of weight 0 is never drawn. Nothing runs when
    every row drew an exact identity.

    Args:
        state: The batch, modified in place.
        channel: The channel, with ``probs`` and ``ops``.
        qubits: Its qubits.
        u: One float64 uniform in [0, 1) per row.

    Raises:
        InternalError: The channel carries no ``probs`` or no ``ops``
            (``INTERNAL_INVARIANT``).
    """
    probs, ops = channel.probs, channel.ops
    if probs is None or ops is None:
        raise invariant(f"mixed-unitary channel '@noise.{channel.name}' without operators")
    cum = np.cumsum(probs)
    branch = np.searchsorted(cum, u * cum[-1], side="right")
    np.minimum(branch, int(np.flatnonzero(probs > 0)[-1]), out=branch)
    identity = np.array([np.array_equal(op, np.eye(op.shape[0])) for op in ops])
    if identity[branch].all():
        return
    forms = [_form(op) for op in ops]
    used = probs > 0
    if _stacked(state, [f for f, w in zip(forms, used) if w],
                _off_diagonal_share(forms, np.asarray(probs, dtype=np.float64))):
        state.apply_per_row(ops[branch], qubits)
        return
    _grouped(state, qubits, forms, branch, identity, None)


def _apply_kraus(state: StateBatch, channel: Channel, qubits: tuple[int, ...],
                 u: np.ndarray) -> None:
    """Apply a ``kraus`` channel: row r takes ``K_i / ‖K_i ψ_r‖`` for the branch it draws.

    The branch weights are each row's ``‖K_i ψ_r‖²`` (``StateBatch.norms_after``),
    floored at ``qhubsim.noise.KRAUS_BRANCH_FLOOR``. A row that draws a multiple
    of the identity is left as it is, bit for bit.

    Args:
        state: The batch, modified in place.
        channel: The channel, with ``ops`` of shape ``(m, 2^k, 2^k)``.
        qubits: Its ``k`` qubits.
        u: One float64 uniform in [0, 1) per row.

    Raises:
        InternalError: The channel carries no ``ops``, or on some row no branch reaches the
            floor or the weights' total is not finite (``INTERNAL_INVARIANT``).
    """
    ops = channel.ops
    if ops is None:
        raise invariant(f"Kraus channel '@noise.{channel.name}' without operators")
    rows = state.rows
    w = np.asarray(state.backend.to_host(state.norms_after(ops, qubits)), dtype=np.float64)
    w = np.where(w >= KRAUS_BRANCH_FLOOR, w, 0.0)            # (m, rows)
    cum = np.cumsum(w, axis=0)
    total = cum[-1]
    bad = np.flatnonzero(~(total > 0) | ~np.isfinite(total))
    if bad.size:
        r = int(bad[0])
        raise invariant(f"noise channel '@noise.{channel.name}': no Kraus branch reaches "
                        f"weight {KRAUS_BRANCH_FLOOR:g} on row {r} (largest "
                        f"{float(np.max(w[:, r])):g}); the channel is not trace preserving "
                        "on this state")
    branch = np.count_nonzero(cum <= u * total, axis=0)
    last = len(ops) - 1 - np.argmax(w[::-1] > 0, axis=0)       # the last drawable branch
    np.minimum(branch, last, out=branch)
    scalar_op = np.array([_is_scalar(op) for op in ops])
    scalar = scalar_op[branch]                                  # per row
    if scalar.all():
        return
    weight = w[branch, np.arange(rows)]
    forms = [_form(op) for op in ops]
    # the weight a branch has on the maximally mixed state: tr(K†K) / 2^k, the state-free
    # share of the rows that draw it
    prior = np.array([np.vdot(op, op).real for op in ops]) / ops.shape[1]
    if _stacked(state, forms, _off_diagonal_share(forms, prior)):
        us = ops[branch] / np.sqrt(weight)[:, None, None]
        us[scalar] = np.eye(ops.shape[1])   # a row that drew c·I is left as it is, whatever
        state.apply_per_row(us, qubits)     # the other rows drew: its bits do not depend on them
        return
    _grouped(state, qubits, forms, branch, scalar_op, weight)


__all__ = ["STACKED_MIN_SHARE", "apply_channel", "apply_channel_with"]
