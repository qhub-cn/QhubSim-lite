# SPDX-License-Identifier: Apache-2.0
"""The nine ``@noise.*`` channels as explicit mixed-unitary or Kraus descriptions.

Host side, NumPy complex128. The channels, their positional arguments and operators:

.. list-table::
   :header-rows: 1

   * - annotation
     - arguments
     - kind
     - operators: weights
   * - ``depolarizing``
     - ``probability, bits``
     - mixed_unitary
     - the 4^k Pauli strings (below)
   * - ``bit_flip``
     - ``probability``
     - mixed_unitary
     - I, X: ``1-p``, ``p``
   * - ``bit_phase_flip``
     - ``probability``
     - mixed_unitary
     - I, Y: ``1-p``, ``p``
   * - ``phase_flip``
     - ``probability``
     - mixed_unitary
     - I, Z: ``1-p``, ``p``
   * - ``phase_damping``
     - ``probability``
     - mixed_unitary
     - I, Z: ``1-q``, ``q`` (below)
   * - ``pauli``
     - ``p1, p2, p3``
     - mixed_unitary
     - I, X, Y, Z: ``1-Σ``, p1, p2, p3
   * - ``amplitude_damping``
     - ``probability``
     - kraus
     - ``[[1,0],[0,√(1-γ)]]``, ``[[0,√γ],[0,0]]``
   * - ``reset``
     - ``p1, p2``
     - kraus
     - five operators (below)
   * - ``kraus``
     - ``krauses=[...]`` only
     - kraus
     - the user's operators (below)

A depolarizing channel's identity string has weight ``1 - (4^k-1)p/4^k`` and each other
string ``p/4^k``, for ``p`` in ``[0, 4^k/(4^k-1)]``. The other rates lie in [0, 1], and
``p1 + p2 (+ p3)`` may not exceed 1. γ is the damping channels' ``probability``; phase
damping's ``q`` is ``(1-√(1-γ))/2``. Amplitude damping with γ = 0 is the identity, a
mixed_unitary channel. Reset's operators are ``√(1-p1-p2) I``, ``√p1 |0><0|``,
``√p1 |0><1|``, ``√p2 |1><0|`` and ``√p2 |1><1|``. A ``kraus`` channel takes 1 to 3 qubits and
its operators must satisfy Σ K†K = I within 1e-6.

Operator index bit i acts on the op's ``qubits[i]``, as a gate matrix does; a depolarizing
branch index's base-4 digit j is the Pauli (0 I, 1 X, 2 Y, 3 Z) on ``qubits[j]``. A channel
spans exactly the qubits of the op it decorates. Every argument problem is a
``qhubsim.errors.CircuitError`` ``E_CIRCUIT_NOISE`` without a location; ``check_annotations``
adds the annotation's.

A depolarizing channel also carries its ``probability``: the engine draws its branch from
``depolarizing_weights`` and applies the drawn Pauli string one qubit at a time, so it
needs no operator list, and a channel wider than ``MAX_BUILT_DEPOLARIZING`` (up to
``bits=10``) has none (``ops`` and ``probs`` are None).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from qhubsim.errors import CircuitError, InternalError

NOISE_KINDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "depolarizing": ("probability", "bits"),
    "bit_flip": ("probability",),
    "bit_phase_flip": ("probability",),
    "phase_flip": ("probability",),
    "phase_damping": ("probability",),
    "pauli": ("p1", "p2", "p3"),
    "amplitude_damping": ("probability",),
    "reset": ("p1", "p2"),
    "kraus": (),                   # krauses=[...] only
})
"""Each of the nine channel kinds mapped to its positional argument names, in order
(``"pauli"`` to ``("p1", "p2", "p3")``); read-only. ``"kraus"`` has none."""

MAX_NOISE_ARITY = 10
"""Widest channel, in qubits (10); a depolarizing ``bits`` must be in [1, 10]."""
MAX_KRAUS_ARITY = 3
"""Widest ``@noise.kraus`` channel, in qubits (3)."""
MAX_BUILT_DEPOLARIZING = 6
"""Widest depolarizing channel, in qubits (6), whose 4^k Pauli strings ``make_channel``
builds (4^6 matrices of 64 x 64 are 256 MiB); a wider one is returned without them."""
KRAUS_CPTP_ATOL = 1e-6
"""Largest ``|(Σ K†K - I)_ij|`` a Kraus list may show (1e-6)."""
RATE_SUM_ATOL = 1e-9
"""How far a sum of rates (``pauli``'s ``p1 + p2 + p3``, ``reset``'s ``p1 + p2``) may exceed 1
(1e-9)."""
KRAUS_BRANCH_FLOOR = 1e-12
"""Smallest weight ``‖K ψ‖²`` at which a Kraus branch can be drawn (1e-12).

Dividing by the square root of a smaller weight would blow round-off up."""

_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_PAULIS = np.stack([_I, _X, _Y, _Z])
_PAULIS.flags.writeable = False
PAULIS = _PAULIS
"""The one-qubit Paulis I, X, Y, Z as a read-only ``(4, 2, 2)`` complex128 array, indexed by
the base-4 digit of a depolarizing branch."""


@dataclass(frozen=True, eq=False)
class NoiseAnnotation:
    """One parsed ``@noise.<name>(...)`` annotation, as an op's ``noise`` tuple holds it.

    The arguments are checked by ``check_annotations`` / ``make_channel``, not here;
    construction only copies ``args`` into a read-only mapping.

    Attributes:
        name: The channel kind written after ``@noise.`` (``"depolarizing"``).
        args: Each scalar argument the user gave mapped to its value
            (``{"probability": 0.01, "bits": 2}``), and for ``kraus`` ``"krauses"`` mapped to
            the tuple of operator matrices.
        loc: Where the annotation is written (``"file:line:col"``), or None for one built by
            hand.
    """

    name: str
    args: Mapping[str, Any]
    loc: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))


@dataclass(frozen=True, eq=False)
class Channel:
    """A channel ready to sample.

    A ``"mixed_unitary"`` channel draws one of the unitaries ``ops`` with the
    state-independent weights ``probs``; a ``"kraus"`` channel draws Kraus operator ``K_i``
    with the state-dependent weight ``‖K_i ψ‖²``.

    A depolarizing channel (``"mixed_unitary"``) also carries its ``probability``, from
    which ``depolarizing_weights`` gives its branch weights. Its ``ops`` and ``probs`` (the
    4^k Pauli strings and their weights) are None when it was built without them
    (``make_channel(..., pauli_strings=False)``, or wider than ``MAX_BUILT_DEPOLARIZING``).

    Attributes:
        name: The channel kind, a key of ``NOISE_KINDS``.
        num_qubits: k, the number of qubits the channel spans.
        kind: ``"mixed_unitary"`` or ``"kraus"``.
        probs: The ``m`` mixed-unitary branch weights, float64, summing to 1; None for a
            Kraus channel and a depolarizing channel built without its Pauli strings.
        ops: The ``m`` operators, complex128 of shape ``(m, 2^k, 2^k)``; operator index bit i
            acts on the op's ``qubits[i]``. None for a depolarizing channel built without its
            Pauli strings.
        probability: The depolarizing ``p``; None for the other kinds.
    """

    name: str
    num_qubits: int
    kind: str
    probs: np.ndarray | None
    ops: np.ndarray | None
    probability: float | None = None


def _noise_error(reason: str, hint: str | None = None) -> CircuitError:
    """Build the ``E_CIRCUIT_NOISE`` error every channel check raises.

    Args:
        reason: The sentence naming the offending value.
        hint: What to do about it; None takes the code's default hint.

    Returns:
        The error, not raised, without a location.
    """
    return CircuitError("CIRCUIT_NOISE", reason, hint)


def _arg_list(name: str) -> str:
    """The arguments of channel ``name``, as an error message lists them.

    Args:
        name: The channel kind, a key of ``NOISE_KINDS``.

    Returns:
        ``"krauses"`` for ``kraus``, else the positional names joined by ``", "``.
    """
    return "krauses" if name == "kraus" else ", ".join(NOISE_KINDS[name])


def _require(name: str, args: Mapping[str, Any], key: str) -> float:
    """Read the numeric argument ``key`` of a ``@noise.<name>`` annotation.

    Args:
        name: The channel kind, for the message.
        args: The annotation's arguments.
        key: The argument to read.

    Returns:
        ``float(args[key])``, not range-checked.

    Raises:
        CircuitError: If ``key`` is missing, or its value does not convert to a float
            (``E_CIRCUIT_NOISE``).
    """
    if key not in args:
        raise _noise_error(f"@noise.{name} is missing argument '{key}' (it takes: "
                           f"{_arg_list(name)})")
    try:
        return float(args[key])
    except (TypeError, ValueError):
        raise _noise_error(f"@noise.{name}: argument '{key}' must be a number, "
                           f"got {args[key]!r}") from None


def _require_rate(name: str, param: str, p: float) -> float:
    """Check that a rate lies in [0, 1].

    Args:
        name: The channel kind, for the message.
        param: The argument's name, for the message.
        p: The rate.

    Returns:
        ``p``, unchanged.

    Raises:
        CircuitError: If ``p`` is outside [0, 1] or NaN (``E_CIRCUIT_NOISE``).
    """
    if not 0.0 <= p <= 1.0:        # NaN fails too
        raise _noise_error(f"@noise.{name}: {param} must be in [0, 1] (got {p:g})")
    return p


def _require_rate_sum(name: str, what: str, total: float) -> float:
    """The residual weight ``1 - total``, clamped at 0 within ``RATE_SUM_ATOL``.

    Args:
        name: The channel kind, for the message.
        what: The sum as the message names it (``"p1 + p2"``).
        total: The sum of the rates.

    Returns:
        ``max(0, 1 - total)``.

    Raises:
        CircuitError: If ``total`` exceeds ``1 + RATE_SUM_ATOL`` or is NaN
            (``E_CIRCUIT_NOISE``).
    """
    if not total <= 1.0 + RATE_SUM_ATOL:
        raise _noise_error(f"@noise.{name}: {what} must not exceed 1 (got {total:g})")
    return max(0.0, 1.0 - total)


def _integral_arity(v: float) -> int:
    """The depolarizing ``bits``: a whole number in [1, ``MAX_NOISE_ARITY``].

    Args:
        v: The ``bits`` argument as given; within 1e-9 of an integer counts as that integer.

    Returns:
        ``bits`` as an int.

    Raises:
        CircuitError: If ``v`` is not finite, not a whole number, or outside
            [1, ``MAX_NOISE_ARITY``] (``E_CIRCUIT_NOISE``).
    """
    if not math.isfinite(v):
        raise _noise_error("@noise.depolarizing: bits must be a finite number")
    r = round(v)
    if abs(v - r) > 1e-9:
        raise _noise_error(f"@noise.depolarizing: bits must be a whole number of qubits "
                           f"(got {v:g})")
    if not 1 <= r <= MAX_NOISE_ARITY:
        raise _noise_error(f"@noise.depolarizing: bits must be in [1, {MAX_NOISE_ARITY}] "
                           f"(got {r})")
    return int(r)


def _require_depolarizing_rate(bits: int, p: float) -> None:
    """Check a depolarizing ``probability`` against the channel's domain.

    Args:
        bits: n, the qubits the channel spans.
        p: The ``probability`` argument.

    Raises:
        CircuitError: If ``p`` is outside ``[0, 4^n / (4^n - 1)]`` or NaN
            (``E_CIRCUIT_NOISE``).
    """
    four_n = 4.0 ** bits
    pmax = four_n / (four_n - 1.0)
    if not 0.0 <= p <= pmax:
        raise _noise_error(f"@noise.depolarizing: probability must be in [0, 4^n/(4^n-1)] = "
                           f"[0, {pmax:g}] for n={bits} qubit(s) (got {p:g})")


def depolarizing_weights(bits: int, probability: float) -> tuple[float, float]:
    """The branch weights of a ``bits``-qubit depolarizing channel of parameter ``p``.

    Args:
        bits: k, the qubits the channel spans.
        probability: The depolarizing parameter ``p``; not checked here.

    Returns:
        The pair ``(identity, each)`` of the identity string's weight
        ``1 - (4^k-1) p / 4^k`` (clamped at 0) and the weight ``p / 4^k`` of each of the other
        ``4^k - 1`` Pauli strings. They sum to 1 on the channel's domain
        ``0 <= p <= 4^k / (4^k - 1)``.
    """
    four_n = 4 ** bits
    return max(0.0, 1.0 - (four_n - 1) * probability / four_n), probability / four_n


def _krauses(args: Mapping[str, Any]) -> list[np.ndarray]:
    """Read and check the ``krauses`` operators of an annotation.

    Args:
        args: The annotation's arguments; ``args["krauses"]`` is the operator list.

    Returns:
        The operators as complex128 matrices, all ``2^k x 2^k`` for one k in
        1..``MAX_KRAUS_ARITY``, with ``Σ K†K`` within ``KRAUS_CPTP_ATOL`` of I.

    Raises:
        CircuitError: If the list is missing or empty, an operator is not a numeric square
            matrix, the operators differ in dimension, an entry is not finite, the dimension
            is not ``2^k`` with ``1 <= k <= MAX_KRAUS_ARITY``, or the list is not trace
            preserving (``E_CIRCUIT_NOISE``).
    """
    raw = args.get("krauses") or ()
    if len(raw) == 0:
        raise _noise_error("@noise.kraus has no operators; it takes krauses=[[[re, im], ...], ...]")
    try:
        ops = [np.asarray(k, dtype=np.complex128) for k in raw]
    except (TypeError, ValueError) as exc:
        raise _noise_error(f"@noise.kraus: an operator is not a numeric matrix ({exc})") from None
    for i, k in enumerate(ops):
        if k.ndim != 2 or k.shape[0] != k.shape[1]:
            raise _noise_error(f"@noise.kraus: operator {i} is "
                               f"{'x'.join(map(str, k.shape))}; Kraus operators must be square")
        if k.shape != ops[0].shape:
            d = ops[0].shape[0]
            raise _noise_error(f"@noise.kraus: operator {i} is {k.shape[0]}x{k.shape[1]} but "
                               f"operator 0 is {d}x{d}; every operator must share one dimension")
        if not np.isfinite(k).all():
            raise _noise_error(f"@noise.kraus: operator {i} contains a non-finite entry "
                               "(NaN / inf)")
    dim = ops[0].shape[0]
    bits = dim.bit_length() - 1
    if dim < 2 or dim != 1 << bits:
        raise _noise_error(f"@noise.kraus: operator dimension {dim} is not 2^k; a k-qubit Kraus "
                           "operator must be 2^k x 2^k")
    if bits > MAX_KRAUS_ARITY:
        raise _noise_error(f"@noise.kraus: channel spans {bits} qubits; 1..{MAX_KRAUS_ARITY} "
                           "are supported")
    total = sum(k.conj().T @ k for k in ops)
    dev = float(np.abs(total - np.eye(dim)).max())
    if not dev <= KRAUS_CPTP_ATOL:
        raise _noise_error(f"@noise.kraus: the operator list is not trace preserving — "
                           f"max|(sum K^dag K) - I| = {dev:g} exceeds the tolerance "
                           f"{KRAUS_CPTP_ATOL:g}")
    return ops


def declared_width(name: str, args: Mapping[str, Any]) -> int:
    """The channel width an annotation declares, read without building it.

    A depolarizing channel declares its ``bits``, a ``kraus`` channel the k of its first
    operator's ``2^k x 2^k`` shape, every other known kind 1.

    Args:
        name: The channel kind.
        args: The annotation's arguments.

    Returns:
        The declared number of qubits; 0 when it cannot be read (an unknown kind, a missing,
        ragged or non-``2^k`` Kraus list), and the full check then says why.

    Raises:
        CircuitError: ``E_CIRCUIT_NOISE`` for a depolarizing ``bits`` that is missing, not a
            number, or not a whole number in [1, ``MAX_NOISE_ARITY``].
    """
    if name == "depolarizing":
        return _integral_arity(_require(name, args, "bits"))
    if name == "kraus":
        raw: Sequence[Any] = args.get("krauses") or ()
        if len(raw) == 0:
            return 0
        try:
            shape = np.shape(raw[0])
        except ValueError:         # a ragged nested list; _krauses reports it
            return 0
        d = shape[0] if len(shape) == 2 else 0
        k = d.bit_length() - 1 if d > 0 else 0
        return k if k >= 1 and d == 1 << k else 0
    return 1 if name in NOISE_KINDS else 0


def _width_mismatch(name: str, bits: int, num_qubits: int) -> CircuitError:
    """Build the error for a channel whose width differs from its op's.

    Args:
        name: The channel kind.
        bits: The channel's width.
        num_qubits: The width of the op it decorates.

    Returns:
        The ``E_CIRCUIT_NOISE`` error, not raised, with a hint.
    """
    return _noise_error(
        f"@noise.{name} spans {bits} qubit(s) but decorates an op acting on {num_qubits} "
        "qubit(s); a channel must span exactly the qubits of its op",
        f"use bits={num_qubits} for a wider channel, or annotate one single-qubit op/measure "
        "per qubit")


def _check_kind(name: str) -> None:
    """Check that ``name`` is one of the nine channel kinds.

    Args:
        name: The channel kind.

    Raises:
        CircuitError: If ``name`` is not a key of ``NOISE_KINDS`` (``E_CIRCUIT_NOISE``).
    """
    if name not in NOISE_KINDS:
        raise _noise_error(f"unknown noise channel '@noise.{name}'; the channels are: "
                           + ", ".join(NOISE_KINDS))


def _check_declared(name: str, args: Mapping[str, Any], num_qubits: int) -> int:
    """Check the width an annotation declares against its op's, before its arguments.

    Args:
        name: The channel kind.
        args: The annotation's arguments.
        num_qubits: The width of the op the channel decorates.

    Returns:
        The declared width (``declared_width``), 0 when it cannot be read.

    Raises:
        CircuitError: If a readable declared width differs from ``num_qubits``, or a
            depolarizing ``bits`` is invalid (``E_CIRCUIT_NOISE``).
    """
    declared = declared_width(name, args)
    if declared > 0 and declared != num_qubits:
        raise _width_mismatch(name, declared, num_qubits)
    return declared


def _mixed(name: str, ops: np.ndarray, probs: Sequence[float]) -> Channel:
    """A mixed-unitary channel of the unitaries ``ops`` drawn with weights ``probs``.

    Args:
        name: The channel kind.
        ops: The unitaries, shape ``(m, 2^k, 2^k)``.
        probs: The ``m`` weights; normalised here to sum to 1.

    Returns:
        The ``"mixed_unitary"`` channel on k qubits, its ``ops`` C-contiguous complex128.
    """
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum()
    k = ops.shape[1].bit_length() - 1
    return Channel(name, k, "mixed_unitary", p, np.ascontiguousarray(ops, dtype=np.complex128))


def _pauli_strings(bits: int) -> np.ndarray:
    """The 4^bits Pauli strings; index digit j (base 4) is the Pauli on matrix bit j.

    Args:
        bits: The number of qubits, at least 1.

    Returns:
        A complex128 array of shape ``(4^bits, 2^bits, 2^bits)``; for ``bits = 1`` the
        read-only ``PAULIS`` itself.
    """
    ops = _PAULIS
    for _ in range(bits - 1):      # prepend a higher factor: kron(sigma[d], previous[r])
        r, n = ops.shape[0], ops.shape[1]
        ops = np.einsum("dac,rbe->drabce", _PAULIS, ops).reshape(4 * r, 2 * n, 2 * n)
    return ops


def _build(name: str, args: Mapping[str, Any], pauli_strings: bool = True) -> Channel:
    """Build channel ``name`` from its arguments, checking each argument on the way.

    The channel's width is not compared with an op's here; ``make_channel`` does that.

    Args:
        name: The channel kind.
        args: The annotation's arguments.
        pauli_strings: Whether a depolarizing channel of at most
            ``MAX_BUILT_DEPOLARIZING`` qubits gets its Pauli strings and weights
            (``make_channel``).

    Returns:
        The channel.

    Raises:
        CircuitError: For an unknown kind, a missing or out-of-range argument, or an invalid
            Kraus list (``E_CIRCUIT_NOISE``).
        InternalError: If a known kind has no builder here (``E_INTERNAL_INVARIANT``).
    """
    if name == "depolarizing":
        bits = _integral_arity(_require(name, args, "bits"))
        p = _require(name, args, "probability")
        _require_depolarizing_rate(bits, p)
        if not pauli_strings or bits > MAX_BUILT_DEPOLARIZING:
            return Channel(name, bits, "mixed_unitary", None, None, p)
        first, each = depolarizing_weights(bits, p)
        ch = _mixed(name, _pauli_strings(bits), [first] + [each] * (4 ** bits - 1))
        return Channel(name, bits, ch.kind, ch.probs, ch.ops, p)
    if name in ("bit_flip", "bit_phase_flip", "phase_flip"):
        p = _require_rate(name, "probability", _require(name, args, "probability"))
        pauli = {"bit_flip": _X, "bit_phase_flip": _Y, "phase_flip": _Z}[name]
        return _mixed(name, np.stack([_I, pauli]), [1.0 - p, p])
    if name == "phase_damping":
        g = _require_rate(name, "probability", _require(name, args, "probability"))
        q = (1.0 - math.sqrt(1.0 - g)) / 2.0   # the Z weight, never the raw γ
        return _mixed(name, np.stack([_I, _Z]), [1.0 - q, q])
    if name == "pauli":
        rates = [_require_rate(name, k, _require(name, args, k)) for k in ("p1", "p2", "p3")]
        rest = _require_rate_sum(name, "p1 + p2 + p3", rates[0] + rates[1] + rates[2])
        return _mixed(name, _PAULIS, [rest, *rates])
    if name == "amplitude_damping":
        g = _require_rate(name, "probability", _require(name, args, "probability"))
        if g == 0.0:
            return _mixed(name, _I[None], [1.0])
        ops = np.array([[[1, 0], [0, math.sqrt(1 - g)]], [[0, math.sqrt(g)], [0, 0]]],
                       dtype=np.complex128)
        return Channel(name, 1, "kraus", None, ops)
    if name == "reset":
        p1 = _require_rate(name, "p1", _require(name, args, "p1"))
        p2 = _require_rate(name, "p2", _require(name, args, "p2"))
        keep = math.sqrt(_require_rate_sum(name, "p1 + p2", p1 + p2))
        s1, s2 = math.sqrt(p1), math.sqrt(p2)
        ops = np.array([[[keep, 0], [0, keep]], [[s1, 0], [0, 0]], [[0, s1], [0, 0]],
                        [[0, 0], [s2, 0]], [[0, 0], [0, s2]]], dtype=np.complex128)
        return Channel(name, 1, "kraus", None, ops)
    if name == "kraus":
        ops = np.stack(_krauses(args))
        return Channel(name, ops.shape[1].bit_length() - 1, "kraus", None, ops)
    _check_kind(name)
    raise InternalError("INTERNAL_INVARIANT", f"noise channel '{name}' has no builder")


def make_channel(name: str, args: Mapping[str, Any], num_qubits: int, *,
                 pauli_strings: bool = True) -> Channel:
    """Build channel ``name`` with ``args`` for an op on ``num_qubits`` qubits.

    Args:
        name: The channel kind, a key of ``NOISE_KINDS``.
        args: The annotation's arguments (``NoiseAnnotation.args``).
        num_qubits: The width of the op the channel decorates.
        pauli_strings: Build a depolarizing channel's 4^k Pauli strings and their weights
            (``ops``, ``probs``) when it spans at most ``MAX_BUILT_DEPOLARIZING``
            qubits. False leaves them None at every width (the engine draws depolarizing
            branches from ``probability`` alone). The other kinds ignore it.

    Returns:
        The channel, spanning ``num_qubits`` qubits.

    Raises:
        CircuitError: ``E_CIRCUIT_NOISE`` for an unknown kind, a missing or out-of-range
            argument, an invalid Kraus list, or a width other than ``num_qubits``.
        InternalError: If a known kind has no builder (``E_INTERNAL_INVARIANT``; a bug).
    """
    _check_kind(name)
    _check_declared(name, args, num_qubits)
    channel = _build(name, args, pauli_strings)
    if channel.num_qubits != num_qubits:
        raise _width_mismatch(name, channel.num_qubits, num_qubits)
    return channel


def check_annotation(name: str, args: Mapping[str, Any], num_qubits: int) -> None:
    """Every check ``make_channel`` makes, without building a depolarizing channel.

    The declared width is checked first against the op's, then the arguments.

    Args:
        name: The channel kind.
        args: The annotation's arguments (``NoiseAnnotation.args``).
        num_qubits: The width of the op the channel decorates.

    Raises:
        CircuitError: ``E_CIRCUIT_NOISE``, as ``make_channel``.
        InternalError: As ``make_channel``.
    """
    _check_kind(name)
    declared = _check_declared(name, args, num_qubits)
    if name == "depolarizing":
        _require_depolarizing_rate(declared, _require(name, args, "probability"))
        return
    channel = _build(name, args)
    if channel.num_qubits != num_qubits:
        raise _width_mismatch(name, channel.num_qubits, num_qubits)


def check_annotations(annotations: Sequence[NoiseAnnotation], num_qubits: int) -> None:
    """``check_annotation`` on each annotation of an op, in order.

    An error without a location takes the annotation's ``loc``.

    Args:
        annotations: The op's ``noise`` tuple.
        num_qubits: The width of the op.

    Raises:
        CircuitError: ``E_CIRCUIT_NOISE`` on the first bad annotation.
        InternalError: An element that is not a ``NoiseAnnotation``
            (``E_INTERNAL_INVARIANT``).
    """
    for ann in annotations:
        if not isinstance(ann, NoiseAnnotation):
            raise InternalError("INTERNAL_INVARIANT", f"an op's noise holds a "
                                f"{type(ann).__name__}, not a NoiseAnnotation")
        try:
            check_annotation(ann.name, ann.args, num_qubits)
        except CircuitError as exc:
            if exc.loc is not None or ann.loc is None:
                raise
            raise CircuitError(exc.code, exc.reason, exc.hint, ann.loc) from None


__all__ = [
    "KRAUS_BRANCH_FLOOR",
    "KRAUS_CPTP_ATOL",
    "MAX_BUILT_DEPOLARIZING",
    "MAX_KRAUS_ARITY",
    "MAX_NOISE_ARITY",
    "NOISE_KINDS",
    "PAULIS",
    "RATE_SUM_ATOL",
    "Channel",
    "NoiseAnnotation",
    "check_annotation",
    "check_annotations",
    "declared_width",
    "depolarizing_weights",
    "make_channel",
]
