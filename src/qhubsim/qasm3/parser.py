# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parse OpenQASM 3 text into a ``qhubsim.ir.Circuit``.

``docs/qasm3.md`` describes the accepted dialect. Statements map to operations as follows:

* ``if``/``else`` becomes an ``IfElse``. An ``else if`` chain stores the next ``IfElse``
  alone in ``else_ops``.
* A ``measure`` or ``reset`` over n qubits becomes n one-qubit operations. A ``barrier``
  becomes one ``Barrier``.
* Noise on a one-qubit ``measure`` is stored on the ``Measure``. Noise on a measure of
  several qubits becomes an identity ``Gate`` named ``id`` that carries the channel,
  placed before the measurements.
* A custom gate called without modifiers or noise is inlined at the call site. A call
  with a modifier or ``@noise``, or one that expands to more than
  ``MAX_INLINE_EXPANSION`` gates, becomes one ``Gate`` holding the composed matrix.
* A top-level ``gphase`` adds to ``Circuit.global_phase``, kept in [-π, π]. A ``gphase``
  in a gate body multiplies a composed matrix, or adds to the global phase when the call
  is inlined. Inside an ``if`` body a global phase is unobservable and is dropped.
* A redefinition of a built-in that equals it up to a global phase is called as the
  built-in.
* In a static circuit, only the last measurement written to each classical bit is kept.

Errors are ``qhubsim.errors.CircuitError`` with a ``file:line:column`` location.
"""

from __future__ import annotations

import cmath
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NoReturn, cast

import numpy as np

from qhubsim.errors import CircuitError, ResourceError, UsageError
from qhubsim.gates import (
    STDGATES,
    adjoint,
    controlled,
    exact_factor,
    gate_matrix,
    param_range,
    power_with_factors,
)
from qhubsim.ir import (
    MAX_IF_NESTING,
    Barrier,
    Circuit,
    Condition,
    Gate,
    IfElse,
    Measure,
    Op,
    Reset,
    mark_parsed,
)
from qhubsim.noise import NOISE_KINDS, NoiseAnnotation, check_annotations
from qhubsim.qasm3.expr import Value, deep_recursion, evaluate
from qhubsim.qasm3.lexer import (
    ANNOTATION,
    EOF,
    IDENT,
    KEYWORD,
    NUMBER,
    PUNCT,
    STRING,
    Token,
    make_loc,
    parse_uint_text,
    tokenize,
)

# The IR's dataclasses take any sequence for a tuple field and store it as a tuple (their
# __post_init__); the parser passes the lists it builds, cast to the field type for the type
# checker. A parse method's `out` (the op list) is None only while a gate body is walked,
# where `self.body` is set and gates go to the body's sink instead.

_log = logging.getLogger("qhubsim.qasm3")

MAX_REGISTER_TOTAL = 4096
"""Most qubits a circuit may declare, 4096. Classical bits have the same limit."""
MAX_GATE_EXPANSION_DEPTH = 64
"""Deepest accepted chain of custom gates calling custom gates, 64."""
MAX_INLINE_EXPANSION = 1 << 14
"""Most gates an inlined custom-gate call may expand to, 16384.

A called body that emits no gate counts as one, which bounds the walk. A larger call becomes
one ``Gate`` holding the composed matrix.
"""
MAX_CIRCUIT_OPS = 1 << 22
"""Most operations broadcast and inlining may expand a circuit to, 4194304.

Each broadcast iteration of a gate call and each measured or reset qubit counts one; an
inlined call also counts its gates as ``MAX_INLINE_EXPANSION`` does.
"""
MAX_COMPOSITION_WORK = 1 << 38
"""Complex multiply-adds composing one call's body into its matrix may cost. A modifier's own
products (``pow``'s squarings and its order search, ``qhubsim.gates.power``) are not
counted."""
MIN_COMPOSITION_CHARGE = 1 << 14
"""Least work one composition step is charged against ``MAX_COMPOSITION_WORK``."""
MAX_GATE_MEMO_BYTES = 64 << 20
"""Bytes of composed custom-gate and modifier-built matrices kept for reuse."""
MAX_MODIFIED_QUBITS = 10
"""Widest gate a modifier may build or a ``gate`` statement may define, 10 qubits."""

STDGATES_INC = frozenset({
    "p", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy", "cz", "cp",
    "crx", "cry", "crz", "ch", "swap", "ccx", "cswap", "cu", "CX", "phase", "cphase", "id", "u1",
    "u2", "u3"})
"""Gate names declared by OpenQASM 3's ``stdgates.inc``.

Taken from openqasm/openqasm commit 4ca1d793833b24a1. ``CX`` and ``cphase`` are in this
set but are not built-in gates of this package.
"""
REDEFINABLE = frozenset(n for n in STDGATES if n not in STDGATES_INC and n != "U")
"""Built-in gate names a ``gate`` statement may redefine.

These are ``sxdg``, ``ecr``, ``u``, ``toffoli`` and ``fredkin``, the built-ins outside
``stdgates.inc``. ``U`` stays reserved.
"""
BUILTIN_DEFINITION_TOL = 1e-12
"""When such a definition is the built-in: its matrix M has ``M B^H`` within this of
``e^{i phi} I``, relative in the Frobenius norm (``|A - T| <= tol * min(|A|, |T|)``), B the
built-in's matrix. The parser's own constant; fusion's ``STRUCTURE_TOL`` has the same value
for another question."""

_DOCS = "see QhubSim-lite's docs/qasm3.md"
_DYNAMIC_DOCS = "see QhubSim-lite's docs/qasm3.md, 'Dynamic circuits'"
_NOISE_DOCS = "see QhubSim-lite's docs/qasm3.md, 'Noise'"
_MODIFIERS = ("ctrl", "negctrl", "inv", "pow")
_RELATIONS = ("==", "!=", "<", "<=", ">", ">=")
_QASM2 = {"qreg", "creg", "opaque"}
_SWITCH = {"switch", "case", "default"}
_LOOPS = {"for", "while", "break", "continue"}
_SUBROUTINES = {"def", "extern", "return"}
_TIMING = {"delay", "duration", "stretch", "defcal", "defcalgrammar", "cal", "box"}
_CLASSICAL = {"input", "output", "int", "uint", "float", "angle", "bool", "const"}

# ---- gate modifiers: the name rules ------------------------------------------------
# A chain keeps a stdgate name where the result has one; the names matter because
# pow(k) of a named rotation scales its angle (Qiskit's Gate.power overrides) where the
# principal matrix power would differ once an eigenphase crosses the branch cut. Which
# gates scale is decided on the name Qiskit gives the gate the chain built so far
# (`ctrl @ u1` is cp here but cu1 to Qiskit, which takes its principal power), so that
# name is tracked.

_SELF_INVERSE = {"id", "x", "y", "z", "h", "cx", "cy", "cz", "ch", "swap", "ccx", "cswap",
                 "toffoli", "fredkin", "ecr"}
_DAGGER = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
_ANGLE_SCALED = {"rx", "ry", "rz", "p", "u1", "phase", "crx", "cry", "crz", "cp"}
_QISKIT_POWER_SCALED = {"rx", "ry", "rz", "p", "phase", "cp"}
_QISKIT_POWER_RESULT = {
    "rx": "rx", "ry": "ry", "rz": "rz", "p": "p", "cp": "cp", "r": "r", "rxx": "rxx",
    "ryy": "ryy", "rzz": "rzz", "rzx": "rzx", "z": "p", "s": "p", "sdg": "p", "t": "p",
    "tdg": "p", "cs": "cp", "csdg": "cp", "iswap": "xx_plus_yy", "xx_plus_yy": "xx_plus_yy"}
_QISKIT_POWER_PHASE = {"z": math.pi, "s": math.pi / 2, "sdg": -math.pi / 2,
                       "t": math.pi / 4, "tdg": -math.pi / 4}
_QISKIT_BASE = {
    "cx": ("x", 1), "ccx": ("x", 2), "toffoli": ("x", 2), "cy": ("y", 1), "cz": ("z", 1),
    "ch": ("h", 1), "cswap": ("swap", 1), "fredkin": ("swap", 1), "crx": ("rx", 1),
    "cry": ("ry", 1), "crz": ("rz", 1), "cp": ("p", 1), "cu": ("u", 1), "U": ("u", 0),
    "phase": ("p", 0), "id": ("u", 0)}
_QISKIT_ALIAS = {"U": "u", "id": "u", "phase": "p", "toffoli": "ccx", "fredkin": "cswap"}
_CONTROLLED = {"x": "cx", "y": "cy", "z": "cz", "h": "ch", "swap": "cswap", "cx": "ccx",
               "rx": "crx", "ry": "cry", "rz": "crz", "p": "cp", "u1": "cp", "phase": "cp",
               "u": "cu", "U": "cu", "u3": "cu"}


def _qk_controlled_name(base: str, n: int) -> str:
    """Qiskit's name for gate ``base`` under ``n`` controls.

    Args:
        base: Qiskit's name of the gate without controls, such as ``"x"`` or ``"rz"``.
        n: The number of controls; 0 or fewer leaves ``base`` as it is.

    Returns:
        ``cx``, ``ccx``, ``mcx`` for ``x``; ``cp``, ``mcphase`` for ``p``; ``cu1``, ``mcu1``
        for ``u1``; otherwise ``base`` behind one ``c`` per control up to two controls
        (``crz``, ``ccz``) and ``c{n}{base}`` beyond (``c3sx``).
    """
    if n <= 0:
        return base
    if base == "x":
        return "cx" if n == 1 else "ccx" if n == 2 else "mcx"
    if base == "p":
        return "cp" if n == 1 else "mcphase"
    if base == "u1":
        return "cu1" if n == 1 else "mcu1"
    return "c" * n + base if n <= 2 else f"c{n}{base}"


def _qk_name_under_controls(base: str, n: int, controlled_before: bool) -> str:
    """Qiskit's name for gate ``base`` under ``n`` controls, a ``unitary`` base included.

    Args:
        base: Qiskit's base name of the gate.
        n: The total number of controls.
        controlled_before: Whether the gate already had controls before the ones being
            added.

    Returns:
        ``c-unitary`` for a ``unitary`` given its first controls; otherwise
        ``_qk_controlled_name`` of ``base`` and ``n``.
    """
    if base == "unitary" and n > 0 and not controlled_before:
        return "c-unitary"
    return _qk_controlled_name(base, n)


@dataclass
class _Mod:
    """One gate modifier of a call, as written.

    Attributes:
        kind: ``ctrl``, ``negctrl``, ``inv`` or ``pow``.
        at: The modifier's keyword token, where its errors point.
        n_ctrl: For ``ctrl(n)`` / ``negctrl(n)``, the number of controls ``n``; 1 when
            ``(n)`` is not written.
        exponent: For ``pow(k)``, the evaluated exponent ``k``.
    """

    kind: str                  # ctrl | negctrl | inv | pow
    at: Token
    n_ctrl: int = 1
    exponent: float = 1.0


@dataclass
class _Spec:
    """A gate under a modifier chain: a named stdgate, a dense matrix, or a global phase.

    Attributes:
        kind: ``std`` (a named stdgate), ``matrix`` (a dense matrix) or ``gphase``.
        nq: The number of qubits the gate acts on; 0 for ``gphase``.
        name: For ``std``, the stdgate's spelling.
        params: For ``std``, the evaluated parameters (radians).
        matrix: For ``matrix``, the ``2^nq x 2^nq`` matrix; None for the other kinds.
        factors: For ``matrix``, the number of rounded factors it was composed of
            (``qhubsim.gates.power_with_factors``).
        phase: For ``gphase``, the angle γ of e^{iγ}.
        std_phase: For ``std``, a global phase: the gate is e^{i std_phase} times the
            stdgate (a definition of a built-in name).
        qk_name: Qiskit's name for the gate the chain has built so far, when the chain
            gave it one; it decides which ``pow`` scales an angle.
        qk_base: The base gate of ``qk_name`` without its controls, as Qiskit names it.
        qk_nctrl: The number of controls ``qk_name`` puts on ``qk_base``.
    """

    kind: str                  # std | matrix | gphase
    nq: int
    name: str = ""             # std: the stdgate spelling
    params: list[float] = field(default_factory=list)
    matrix: np.ndarray | None = None
    factors: int = 1           # matrix: the rounded factors it was composed of (gates.power)
    phase: float = 0.0
    std_phase: float = 0.0     # std: e^{i std_phase} times the stdgate (a redefinition)
    qk_name: str = ""          # Qiskit's name for the gate, when the chain gave it one
    qk_base: str = ""
    qk_nctrl: int = 0


def _controlled_std_name(g: _Spec) -> str | None:
    """The stdgate that is ``ctrl @ g``, when there is one.

    Args:
        g: A ``std`` spec.

    Returns:
        The controlled stdgate's name (``x`` gives ``cx``, ``cx`` gives ``ccx``, ``u1``
        gives ``cp``), or None when there is none; ``cu`` only for ``u`` with its three
        parameters.
    """
    c = _CONTROLLED.get(g.name)
    return None if c is None or (c == "cu" and len(g.params) != 3) else c


def _add_angle(total: float, gamma: float) -> float:
    """``total + gamma`` reduced to [-π, π].

    ``gamma`` is first reduced to the angle of e^{iγ} (libm's argument reduction, exact for
    any finite γ): e^{i·result} is e^{i·total} e^{iγ}, and no number of ``gphase``
    statements overflows the sum (``gphase(1e308);`` twice is a phase, not ``inf``).

    Args:
        total: The phase so far, in [-π, π].
        gamma: The angle to add, any finite float.

    Returns:
        The sum, in [-π, π].
    """
    return math.remainder(total + math.atan2(math.sin(gamma), math.cos(gamma)), math.tau)


def _to_matrix(g: _Spec) -> _Spec:
    """The ``matrix`` form of a spec.

    A ``std`` spec becomes its stdgate's matrix times e^{i std_phase}, counted as one
    rounded factor (two with a ``std_phase``); a ``gphase`` spec becomes the 1x1 matrix
    e^{iγ}; a ``matrix`` spec is returned as it is.

    Args:
        g: The spec.

    Returns:
        A ``matrix`` spec, its ``name``, ``params`` and phases cleared and its ``qk_*``
        fields kept.
    """
    if g.kind == "matrix":
        return g
    m = gate_matrix(g.name, g.params) if g.kind == "std" else np.array([[cmath.exp(1j * g.phase)]])
    if g.std_phase:
        m = m * cmath.exp(1j * g.std_phase)
    return replace(g, kind="matrix", matrix=m, factors=2 if g.std_phase else 1, name="",
                   params=[], phase=0.0, std_phase=0.0)


def _with_global_phase(g: _Spec, phase: float) -> _Spec:
    """``g`` times e^{i phase}.

    Args:
        g: The spec.
        phase: The angle of the global phase.

    Returns:
        A copy of ``g``: a ``std`` spec with ``phase`` added to its ``std_phase``, a
        ``matrix`` spec with its matrix multiplied (one more rounded factor), a ``gphase``
        spec with ``phase`` added to its angle.
    """
    if g.kind == "std":
        return replace(g, std_phase=g.std_phase + phase)
    if g.kind == "matrix":
        return replace(g, matrix=cast(np.ndarray, g.matrix) * cmath.exp(1j * phase),
                       factors=g.factors + 1)
    return replace(g, phase=g.phase + phase)


def _builtin_phase_of(m: np.ndarray, b: np.ndarray) -> float | None:
    """The phi with ``m = e^{i phi} b`` (``b`` unitary), or None.

    The test compares ``m b^H`` with ``e^{i phi} I``, phi the phase of its trace, 0 when
    ``m b^H`` is ``I`` itself; relative in the Frobenius norm, within
    ``BUILTIN_DEFINITION_TOL``.

    Args:
        m: The matrix a definition composes to.
        b: The built-in's matrix, of the same shape.

    Returns:
        phi, in (-π, π] and 0.0 when ``m`` is ``b``; None when ``m`` is not a global phase
        times ``b``.
    """
    d = m @ b.conj().T
    eye = np.eye(d.shape[0], dtype=np.complex128)

    def approx(a: np.ndarray, target: np.ndarray) -> bool:
        """Relative closeness: ``|a - target| <= tol * min(|a|, |target|)``, Frobenius.

        Args:
            a: The matrix tested.
            target: The matrix it should approximate.

        Returns:
            True when ``a`` is within ``BUILTIN_DEFINITION_TOL``, relative, of
            ``target``.
        """
        tol = BUILTIN_DEFINITION_TOL * min(np.linalg.norm(a), np.linalg.norm(target))
        return bool(np.linalg.norm(a - target) <= tol)

    if approx(d, eye):
        return 0.0
    phi = float(np.angle(np.trace(d)))
    return phi if approx(d, cmath.exp(1j * phi) * eye) else None


def _call_text(mods: Sequence[_Mod], gate: str) -> str:
    """``ctrl(2) @ inv @ ry``: a modified call as messages and op names show it.

    Args:
        mods: The call's modifiers, outermost first.
        gate: The called gate's name.

    Returns:
        The modifiers and the name joined by ``@``; ``pow(k)`` shows ``k`` in ``%g`` form,
        and ``ctrl(n)`` / ``negctrl(n)`` drop an ``n`` of 1.
    """
    parts = []
    for m in mods:
        if m.kind == "pow":
            parts.append(f"pow({m.exponent:g})")
        else:
            parts.append(m.kind if m.kind == "inv" or m.n_ctrl == 1 else f"{m.kind}({m.n_ctrl})")
    return "".join(p + " @ " for p in parts) + gate


def _first_duplicate(seq: Sequence[int]) -> tuple[int, int] | None:
    """The first pair (i, j), i < j, with seq[i] == seq[j] in (i, j) order, or None.

    Args:
        seq: The values, such as an operation's qubits in operand order.

    Returns:
        ``(i, j)`` with the smallest ``i`` and, for it, the smallest ``j``; None when the
        values are distinct.
    """
    first: dict[int, int] = {}
    best: tuple[int, int] | None = None
    for j, v in enumerate(seq):
        i = first.setdefault(v, j)
        if i != j and (best is None or i < best[0]):
            best = (i, j)
    return best


def _apply_on(total: np.ndarray, k: int, gate: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """``lift(gate, qubits) @ total`` for a ``2^k``-row ``total``; gate bit i is ``qubits[i]``.

    Args:
        total: The matrix composed so far: ``2^k`` rows, qubit q as bit q of the row
            index, any number of columns.
        k: The number of qubits ``total``'s rows span.
        gate: The ``2^g x 2^g`` gate matrix, ``g = len(qubits)``.
        qubits: The qubits (bits of ``total``'s row index) the gate acts on.

    Returns:
        A new C-contiguous array of ``total``'s shape: the gate applied after ``total``.
    """
    g = len(qubits)
    t = total.reshape((2,) * k + (total.shape[1],))
    axes = [k - 1 - qubits[g - 1 - a] for a in range(g)]   # gate row axis a is bit g-1-a
    res = np.tensordot(gate.reshape((2,) * (2 * g)), t, axes=(list(range(g, 2 * g)), axes))
    return np.ascontiguousarray(np.moveaxis(res, list(range(g)), axes)).reshape(total.shape)


@dataclass
class _Register:
    """A declared register or a ``let`` alias.

    Attributes:
        name: The register's name.
        is_quantum: True for qubits, False for classical bits.
        indices: The global qubit (or clbit) index of each element, in order.
    """

    name: str
    is_quantum: bool
    indices: list[int]


@dataclass
class _GateDef:
    """A custom gate definition, its body kept as tokens to walk at each call.

    Attributes:
        name: The gate's name.
        params: The formal parameter names, in order.
        qubits: The formal qubit names, in order; formal qubit i is bit i of the gate's
            composed matrix.
        body: The body's tokens, ending in an ``eof`` token at the closing brace.
        line: The line of the gate's name in the definition, for messages.
        seq: The definition's place among the definitions, 0 first
            (``_Parser.custom_gate``).
        too_large: Whether a call was found to pass ``MAX_INLINE_EXPANSION``. The count
            depends on the definitions alone, not on a call's parameters or qubits.
    """

    name: str
    params: list[str]
    qubits: list[str]
    body: list[Token]          # ends in an eof token at the closing brace
    line: int
    seq: int = 0               # place among the definitions, 0 first (_Parser.custom_gate)
    too_large: bool = False    # a call passes MAX_INLINE_EXPANSION


class _InlineTooLarge(Exception):
    """An inlined call passed MAX_INLINE_EXPANSION gates; the call is composed instead."""


class _InlineSink:
    """Where an inlined body's gates go: Gate ops on the call-site qubits.

    Constructed on the op list the Gates are appended to.

    Attributes:
        out: The op list.
        phase: The global phase the body's ``gphase`` statements add up to, in [-π, π].
        count: The number of gates emitted so far, plus one per nested body without gates.
    """

    def __init__(self, out: list[Op]) -> None:
        self.out = out
        self.phase = 0.0
        self.count = 0

    def gate(self, name: str, qubits: Sequence[int], matrix: np.ndarray,
             factors: int = 1) -> None:
        """Append the gate to ``out`` as a ``qhubsim.ir.Gate``.

        Args:
            name: The gate's name.
            qubits: The call-site qubits it acts on.
            matrix: The gate's matrix.
            factors: Unused; the signature is ``_Accumulator.gate``'s.
        """
        self.add_one()
        self.out.append(Gate(name, cast("tuple[int, ...]", qubits), matrix))

    def add_one(self) -> None:
        """Count one gate, or one nested body without gates.

        Raises:
            _InlineTooLarge: When the count passes ``MAX_INLINE_EXPANSION``.
        """
        self.count += 1
        if self.count > MAX_INLINE_EXPANSION:
            raise _InlineTooLarge

    def add_phase(self, gamma: float) -> None:
        """Add a body's global phase e^{iγ} to ``phase``.

        Args:
            gamma: The angle γ.
        """
        self.phase = _add_angle(self.phase, gamma)


class _Accumulator:
    """Composes a body into one ``2^k x 2^k`` matrix (formal qubit i is bit i).

    Constructed with ``k`` and the parser, whose ``_Parser.charge`` budgets the work.

    Attributes:
        k: The number of qubits of the gate being composed.
        total: The matrix composed so far, starting from the identity.
        factors: The number of rounded factors composed so far
            (``qhubsim.gates.power_with_factors``).
        parser: The parser walking the body.
    """

    def __init__(self, k: int, parser: _Parser) -> None:
        self.k = k
        self.total = np.eye(1 << k, dtype=np.complex128)
        self.factors = 0          # the rounded factors composed so far (gates.power_with_factors)
        self.parser = parser

    def gate(self, name: str, qubits: Sequence[int], matrix: np.ndarray,
             factors: int = 1) -> None:
        """Compose ``matrix`` on ``qubits`` after the body so far.

        ``factors`` is the gate's own count of rounded factors; a single exact one (all
        entries 0, ±1, ±i: ``qhubsim.gates.exact_factor``) counts none, as its
        product rounds nothing. The step is charged ``2^(2k + len(qubits))`` multiply-adds.

        Args:
            name: The gate's name (unused: the matrix is what is composed).
            qubits: The bits of the composed matrix the gate acts on.
            matrix: The gate's matrix.
            factors: The gate's own count of rounded factors.
        """
        self.parser.charge(1 << (2 * self.k + len(qubits)))
        self.total = _apply_on(self.total, self.k, matrix, qubits)
        if not (factors <= 1 and exact_factor(matrix)):
            self.factors += factors

    def add_phase(self, gamma: float) -> None:
        """Multiply the composed matrix by e^{iγ}, one more rounded factor.

        Args:
            gamma: The angle γ.
        """
        self.parser.charge(1 << (2 * self.k))
        self.total = self.total * cmath.exp(1j * gamma)
        self.factors += 1


@dataclass
class _Body:
    """The gate body being walked: its formal bindings and where its gates go.

    Attributes:
        gate: The definition whose body is walked.
        env: The formal parameters, name to evaluated value.
        qenv: The formal qubits, name to the qubit bound: a call-site qubit for an
            ``_InlineSink``, a bit of the composed matrix for an ``_Accumulator``.
        sink: Where the body's gates and global phases go.
    """

    gate: _GateDef
    env: dict[str, float]
    qenv: dict[str, int]
    sink: _InlineSink | _Accumulator


class _Parser:
    """The recursive-descent parser: one instance parses one source.

    Constructed on the source's tokens and its file name; ``run`` parses them into a
    ``qhubsim.ir.Circuit``. A custom gate's body is parsed again at each call
    by ``walk_body``, which swaps ``toks`` and ``pos`` for the body's and sets ``body``.

    Attributes:
        toks: The tokens being parsed: the source's, or a gate body's while it is walked.
        pos: The index of the next token in ``toks``.
        filename: The file name used in error locations, or None.
        regs: The registers and aliases, by name.
        nq: The number of qubits declared so far.
        nc: The number of classical bits declared so far.
        gates: The custom gate definitions, by name.
        builtin_phases: Per definition of a built-in name, the phase it is the built-in
            up to, or None when it is not the built-in (``builtin_phase``).
        global_phase: The top-level global phase so far, in [-π, π].
        if_depth: The number of ``if``/``else`` bodies the parser is inside.
        body: The gate body being walked; None at top level and in ``if`` bodies.
        expanding: The names of the custom gates being expanded, outermost first.
        deepest: The longest ``expanding`` chain reached, from which ``materialise``
            records ``heights``.
        heights: Per composed custom gate, the expansion depth its body reaches, itself
            included; on a memo hit it stands in for the walk in the
            ``MAX_GATE_EXPANSION_DEPTH`` check.
        memo: Matrices with their rounded-factor counts: composed custom gates, keyed by
            the gate's name and the exact parameter values (``materialise``), and
            modifier-built gates, keyed by these, the definition's ``seq`` (None for a
            built-in) and the modifiers (``parse_gate_call``).
        memo_bytes: The bytes of the matrices in ``memo``, at most
            ``MAX_GATE_MEMO_BYTES``.
        work: The complex multiply-adds charged to the current composition budget.
        work_call: The call that started the current composition budget.
        ops: The operations counted against ``MAX_CIRCUIT_OPS``.
        last_annotation: The last annotation token read, for an error at end of file.
    """

    def __init__(self, tokens: list[Token], filename: str | None) -> None:
        self.toks = tokens
        self.pos = 0
        self.filename = filename
        self.regs: dict[str, _Register] = {}
        self.nq = 0
        self.nc = 0
        self.gates: dict[str, _GateDef] = {}
        self.builtin_phases: dict[str, float | None] = {}    # _Parser.builtin_phase
        self.global_phase = 0.0
        self.if_depth = 0
        self.body: _Body | None = None
        self.expanding: list[str] = []
        self.deepest = 0
        self.heights: dict[str, int] = {}
        self.memo: dict[tuple[object, ...], tuple[np.ndarray, int]] = {}
        self.memo_bytes = 0
        self.work = 0
        self.work_call: Token | None = None
        self.ops = 0
        self.last_annotation: Token | None = None

    # ---- token helpers ------------------------------------------------------------------
    def peek(self, off: int = 0) -> Token:
        """Look ``off`` tokens past the next one without consuming.

        Args:
            off: How far past the next token to look; 0 is the next token.

        Returns:
            ``toks[pos + off]``, or the last token (the ``eof``) past the end.
        """
        i = self.pos + off
        return self.toks[i] if i < len(self.toks) else self.toks[-1]

    def advance(self) -> Token:
        """Consume the next token; past the end the position stops moving.

        Returns:
            The token consumed, as ``peek`` returned it.
        """
        t = self.peek()
        if self.pos < len(self.toks):
            self.pos += 1
        return t

    def at_eof(self) -> bool:
        """Tell whether the next token ends the tokens being parsed.

        Returns:
            True at the ``eof`` token: the end of the source, or a gate body's closing
            brace.
        """
        return self.peek().kind == EOF

    def match(self, p: str) -> bool:
        """Consume the next token if it is the punctuation ``p``.

        Args:
            p: The punctuation to look for.

        Returns:
            True when the next token was ``p`` and has been consumed.
        """
        if self.peek().is_punct(p):
            self.pos += 1
            return True
        return False

    def loc(self, t: Token) -> str:
        """The ``"file:line:col"`` location of a token.

        A gate body's tokens are located in the gate's definition.

        Args:
            t: The token.

        Returns:
            Its location (``qhubsim.qasm3.lexer.make_loc``).
        """
        return make_loc(self.filename, t.line, t.col)

    def fail(self, code: str, t: Token, reason: str, hint: str | None = None) -> NoReturn:
        """Raise ``qhubsim.errors.CircuitError`` ``code`` located at ``t``.

        Args:
            code: The error code, a ``CIRCUIT_*`` row of ``qhubsim.errors.CODES``.
            t: The token at fault.
            reason: What is wrong, naming the offending value.
            hint: The remedy; None takes the code's default hint.

        Raises:
            CircuitError: Always.
        """
        raise CircuitError(code, reason, hint, self.loc(t))

    def missing_token_loc(self) -> Token:
        """Where to report a missing token such as ``;``.

        The end of the previous token when the token found is on a later line (the missing
        ';' belongs on the statement's own line), else the token found.

        Returns:
            The token to locate the error at: a copy of the previous token placed just past
            its end (past the closing quote of a string), or the token found.
        """
        found = self.peek()
        if self.pos > 0:
            prev = self.toks[self.pos - 1]
            if found.line > prev.line:
                col = prev.col + len(prev.text) + (2 if prev.kind == STRING else 0)
                return Token(prev.kind, prev.text, prev.line, col)
        return found

    def syntax_code(self) -> str:
        """The error code of a syntax error at this point.

        Returns:
            ``"CIRCUIT_GATE_DEFINITION"`` inside a gate body, ``"CIRCUIT_SYNTAX"``
            elsewhere.
        """
        return "CIRCUIT_GATE_DEFINITION" if self.body else "CIRCUIT_SYNTAX"

    def body_suffix(self) -> str:
        """The message suffix naming the gate body being walked.

        Returns:
            ``" in the body of gate 'name'"`` inside a gate body, ``""`` elsewhere.
        """
        return f" in the body of gate '{self.body.gate.name}'" if self.body else ""

    def expect_punct(self, p: str) -> None:
        """Consume the punctuation ``p``, or fail.

        Args:
            p: The punctuation expected.

        Raises:
            CircuitError: The code ``syntax_code`` gives, when the next token is not
                ``p``; located by ``missing_token_loc``.
        """
        if not self.match(p):
            self.fail(self.syntax_code(), self.missing_token_loc(),
                      f"expected '{p}'{self.body_suffix()}, found {self.peek().describe()}")

    def expect_ident(self, what: str) -> Token:
        """Consume an identifier, or fail.

        Args:
            what: What the identifier names, for the message (``"a register name"``).

        Returns:
            The identifier's token.

        Raises:
            CircuitError: The error of ``reject_unsupported`` for a token that starts
                a construct outside the dialect, else the code ``syntax_code`` gives.
        """
        t = self.peek()
        if t.kind != IDENT:
            self.reject_unsupported(t)
            self.fail(self.syntax_code(), t,
                      f"expected {what}{self.body_suffix()}, found {t.describe()}")
        return self.advance()

    def const_value(self) -> Value:
        """Evaluate the constant expression at the next token and step past it.

        Inside a gate body the body's formal parameters are in scope.

        Returns:
            The value: an ``int`` within int64 or a finite ``float``
            (``qhubsim.qasm3.expr.evaluate``).
        """
        v, self.pos = evaluate(self.toks, self.pos, self.body.env if self.body else None,
                               self.filename)
        return v

    def const(self) -> float:
        """Evaluate the constant expression at the next token as a float.

        Returns:
            The value of ``const_value`` as a ``float``.
        """
        return float(self.const_value())

    def reject_unsupported(self, t: Token) -> None:
        """Raise for a token that starts a construct outside the dialect; else return.

        Args:
            t: The token to test.

        Raises:
            CircuitError: ``CIRCUIT_VERSION`` for OpenQASM 2's ``qreg``, ``creg`` and
                ``opaque``; ``CIRCUIT_UNSUPPORTED`` for arrays, ``switch``, loops and
                jumps, subroutines, timing and pulse constructs, classical declarations,
                ``$`` physical qubits and ``#pragma``; ``CIRCUIT_SYNTAX`` for an ``@``
                that follows no gate modifier.
        """
        w = t.text
        if t.kind == KEYWORD:
            loop_hint = f"if/else feedback IS supported; {_DYNAMIC_DOCS}"
            if w in _QASM2:
                self.fail("CIRCUIT_VERSION", t, f"'{w}' is OpenQASM 2 syntax",
                          "QhubSim-lite reads OpenQASM 3: declare registers as `qubit[n] q;` / "
                          "`bit[n] c;` and start the file with `OPENQASM 3.0;`")
            unsupported = (
                "`array` types are not supported" if w == "array" else
                "`switch` statements are not supported" if w in _SWITCH else
                f"`{w}` loops and jumps are not supported" if w in _LOOPS else
                f"subroutines (`{w}`) are not supported" if w in _SUBROUTINES else
                f"pulse / timing construct `{w}` is not supported" if w in _TIMING else
                f"classical declarations (`{w}`) are not supported" if w in _CLASSICAL else None)
            if unsupported:
                self.fail("CIRCUIT_UNSUPPORTED", t, unsupported,
                          loop_hint if w in _SWITCH or w in _LOOPS else None)
        elif t.kind == PUNCT:
            if w == "$":
                self.fail("CIRCUIT_UNSUPPORTED", t,
                          "physical qubit references (`$0`) are not supported",
                          f"declare `qubit[n] q;` and address q[i]; {_DOCS}")
            if w == "#":
                self.fail("CIRCUIT_UNSUPPORTED", t, "`#pragma` directives are not supported")
            if w == "@":
                self.fail("CIRCUIT_SYNTAX", t, "'@' must follow a gate modifier (`ctrl @`, "
                          "`negctrl @`, `inv @`, `pow(k) @`)")

    def check_distinct(self, qubits: Sequence[int], at: Token, what: str) -> None:
        """Fail when an operation names a qubit twice.

        Args:
            qubits: The operation's qubits, in operand order.
            at: The token the error points at.
            what: The operation, for the message (``"the barrier statement"``).

        Raises:
            CircuitError: ``CIRCUIT_DUPLICATE_QUBIT`` naming the first repeated qubit
                and its two operand positions.
        """
        d = _first_duplicate(qubits)
        if d:
            self.fail("CIRCUIT_DUPLICATE_QUBIT", at,
                      f"{what} names qubit {qubits[d[0]]} twice (operands {d[0]} and {d[1]}); "
                      "an operation's qubits must be distinct")

    def count_ops(self, n: int, at: Token) -> None:
        """Count ``n`` operations towards ``MAX_CIRCUIT_OPS``.

        Args:
            n: The number of operations a statement expands to.
            at: The statement's token, where the error points.

        Raises:
            ResourceError: ``RESOURCE_LIMIT`` when the circuit passes the limit.
        """
        self.ops += n
        if self.ops > MAX_CIRCUIT_OPS:
            raise ResourceError("RESOURCE_LIMIT", f"the circuit expands to more than "
                                f"{MAX_CIRCUIT_OPS} operations", "register broadcast and inlined "
                                "custom gates multiply the operations; use fewer of them, or "
                                "split the circuit", self.loc(at))

    # ---- drive --------------------------------------------------------------------------
    def run(self) -> Circuit:
        """Parse the whole source.

        Returns:
            The circuit, as ``finish`` builds it.
        """
        self.parse_header()
        ops: list[Op] = []
        while not self.at_eof():
            self.parse_statement(ops, self.parse_annotations())
        return self.finish(ops)

    def finish(self, ops: list[Op]) -> Circuit:
        """Build the circuit from the top-level ops.

        A circuit with no ``if`` and no reset is static. When it uses a qubit after
        measuring it, it needs a dynamic route, which is logged (INFO); otherwise its
        overwritten measurements are dropped (``drop_overwritten_measures``).

        Args:
            ops: The top-level ops, in source order.

        Returns:
            The circuit, its global phase the top-level ``gphase`` sum, marked as built by
            the parser (``qhubsim.ir.mark_parsed``).
        """
        if not any(isinstance(op, (IfElse, Reset)) for op in ops):
            measured: set[int] = set()
            for op in ops:
                reused = [q for q in (op.qubits if isinstance(op, Gate) else
                                      (op.qubit,) if isinstance(op, Measure) else ())
                          if q in measured]
                if reused:
                    _log.info("[qasm3] qubit %d is used after it is measured; this circuit needs "
                              "a dynamic route (%s)", reused[0], _DYNAMIC_DOCS)
                    break
                if isinstance(op, Measure):
                    measured.add(op.qubit)
            else:
                ops = self.drop_overwritten_measures(ops)
        return mark_parsed(Circuit(self.nq, self.nc, cast("tuple[Op, ...]", ops),
                                   self.global_phase))

    @staticmethod
    def drop_overwritten_measures(ops: list[Op]) -> list[Op]:
        """Static circuits: a clbit written twice keeps its last write.

        The overwritten measurement measured a qubit never used again, so dropping it is a
        trace-out. A dropped measurement's noise annotations are still checked, and the
        number dropped is logged (INFO).

        Args:
            ops: The top-level ops of a static circuit.

        Returns:
            ``ops`` without the overwritten measurements, in order.
        """
        last = {op.clbit: i for i, op in enumerate(ops) if isinstance(op, Measure)}
        out: list[Op] = []
        for i, op in enumerate(ops):
            if isinstance(op, Measure) and last[op.clbit] != i:
                check_annotations(op.noise, 1)   # validated before it is dropped
                continue
            out.append(op)
        if len(out) != len(ops):
            _log.info("[qasm3] %d overwritten measurement(s) dropped: a classical bit written "
                      "more than once keeps its last write", len(ops) - len(out))
        return out

    # ---- header and statements ------------------------------------------------------------
    def parse_header(self) -> None:
        """Parse the optional ``OPENQASM 3.x;`` line and the ``include`` lines after it.

        Raises:
            CircuitError: ``CIRCUIT_SYNTAX`` for a missing version number, file name or
                ``;``; ``CIRCUIT_VERSION`` for a version other than 3;
                ``CIRCUIT_UNSUPPORTED`` for an include other than ``stdgates.inc``.
        """
        if self.peek().is_keyword("OPENQASM"):
            self.advance()
            v = self.peek()
            if v.kind != NUMBER:
                self.fail("CIRCUIT_SYNTAX", v,
                          f"expected a version number after OPENQASM, found {v.describe()}")
            self.advance()
            if not (v.text == "3" or v.text.startswith("3.")):
                self.fail("CIRCUIT_VERSION", v,
                          f"the file declares OPENQASM {v.text}; QhubSim-lite reads OpenQASM 3",
                          "convert the circuit to OpenQASM 3 (qiskit: `qiskit.qasm3.dumps`), or "
                          "start the file with `OPENQASM 3.0;` if it already is"
                          if v.text.startswith("2") else "start the file with `OPENQASM 3.0;`")
            self.expect_punct(";")
        while self.peek().is_keyword("include"):
            self.advance()
            if self.peek().kind != STRING:
                self.fail("CIRCUIT_SYNTAX", self.peek(), "expected a quoted file name after "
                          f"'include', found {self.peek().describe()}")
            f = self.advance()
            if f.text != "stdgates.inc":
                self.fail("CIRCUIT_UNSUPPORTED", f,
                          f'include "{f.text}" is not supported; the only include QhubSim-lite '
                          'knows is "stdgates.inc"',
                          "qelib1.inc is the OpenQASM 2 library; its gates are in stdgates.inc; "
                          + _DOCS if f.text == "qelib1.inc"
                          else f"define the gates the file needs with `gate` instead; {_DOCS}")
            self.expect_punct(";")

    def parse_annotations(self) -> list[NoiseAnnotation]:
        """Parse the ``@noise.*`` annotations stacked before a statement.

        Returns:
            The annotations in source order; empty when there are none.
        """
        pending = []
        while self.peek().kind == ANNOTATION:
            pending.append(self.parse_annotation())
        return pending

    def parse_statement(self, out: list[Op], pending: list[NoiseAnnotation]) -> None:
        """Parse one statement at top level or in an if/else body.

        ``pending`` holds the annotations stacked on it, which only gate calls and measures
        take.

        Args:
            out: The op list the statement's ops are appended to.
            pending: The noise annotations written before the statement.

        Raises:
            CircuitError: ``CIRCUIT_NOISE`` for annotations on anything but a gate call
                or a measure; ``CIRCUIT_SYNTAX`` (or the error of
                ``reject_unsupported``) for a token that cannot start a statement; the
                errors of the statement's own parser.
        """
        t = self.peek()
        kw = t.text if t.kind == KEYWORD else None
        if pending and not (t.kind == IDENT or kw in ("measure", *_MODIFIERS)):
            if t.kind == EOF:   # pending is not empty, so an annotation was read
                self.fail("CIRCUIT_NOISE", cast(Token, self.last_annotation),
                          "this @noise annotation is followed by nothing; it must precede a gate "
                          "call or a measure statement")
            if kw == "reset":
                self.fail("CIRCUIT_NOISE", t, "@noise annotations are not supported on reset",
                          f"put the channel on an `id` gate before or after the reset; "
                          f"{_NOISE_DOCS}")
            self.fail("CIRCUIT_NOISE", t, "a @noise annotation must be followed by a gate call or "
                      f"a measure statement, found {t.describe()}")
        if kw in ("qubit", "bit"):
            self.parse_register_decl()
        elif kw == "gate":
            self.parse_gate_def()
        elif kw == "let":
            self.parse_let()
        elif kw == "gphase":
            self.parse_gphase(out)
        elif kw in _MODIFIERS:
            self.parse_gate_call(out, pending, self.parse_modifier_chain())
        elif kw == "barrier":
            self.parse_barrier(out)
        elif kw == "measure":
            self.parse_measure(out, pending)
        elif kw == "if":
            self.parse_if(out)
        elif kw == "else":
            self.fail("CIRCUIT_SYNTAX", t, "'else' without a preceding 'if'")
        elif kw == "reset":
            self.parse_reset(out)
        elif t.kind == IDENT:
            if self.looks_like_assignment_measure():
                self.parse_assignment_measure(out, pending)
            else:
                self.parse_gate_call(out, pending, [])
        else:
            self.reject_unsupported(t)
            self.fail("CIRCUIT_SYNTAX", t, f"a statement cannot start with {t.describe()}",
                      "statements are register / gate / let declarations, gate calls (with "
                      "ctrl/negctrl/inv/pow modifiers), gphase, measure, reset, barrier and "
                      f"if/else; {_DOCS}")

    def looks_like_assignment_measure(self) -> bool:
        """Tell whether the statement at the next identifier is ``c[...] = measure ...``.

        Looks for ``<ident> [ [...] ] = measure`` without consuming, never looking past a
        gate call's own tokens: the bracket scan stops at ``;``.

        Returns:
            True for the assignment form of a measurement.
        """
        k = self.pos + 1
        tok: Callable[[int], Token]
        tok = lambda i: self.toks[i] if i < len(self.toks) else self.toks[-1]  # noqa: E731
        if tok(k).is_punct("["):
            depth = 0
            while k < len(self.toks):
                t = self.toks[k]
                if t.kind == EOF or t.is_punct(";"):
                    return False
                if t.is_punct("["):
                    depth += 1
                elif t.is_punct("]"):
                    depth -= 1
                    if depth == 0:
                        k += 1
                        break
                k += 1
        return tok(k).is_punct("=") and tok(k + 1).is_keyword("measure")

    # ---- annotations ----------------------------------------------------------------------
    def parse_annotation(self) -> NoiseAnnotation:
        """Parse one ``@noise.<channel>(args)`` annotation.

        Returns:
            The annotation, its ``loc`` that of the annotation token.

        Raises:
            CircuitError: ``CIRCUIT_UNSUPPORTED`` for an annotation other than
                ``@noise.*``; ``CIRCUIT_NOISE`` for an unknown channel or a
                ``@noise.kraus`` without operators.
        """
        at = self.advance()
        self.last_annotation = at
        if not at.text.startswith("noise."):
            self.fail("CIRCUIT_UNSUPPORTED", at, f"annotation '@{at.text}' is not recognised; "
                      "QhubSim-lite reads @noise.<channel> annotations only")
        kind = at.text[6:]
        if kind not in NOISE_KINDS:
            self.fail("CIRCUIT_NOISE", at, f"unknown noise channel '{kind}'",
                      f"the channels are {', '.join(NOISE_KINDS)}; {_NOISE_DOCS}")
        args: dict[str, Any] = {}
        if self.peek().is_punct("("):
            self.advance()
            self.parse_annotation_args(kind, args)
            self.expect_punct(")")
        if kind == "kraus" and not args.get("krauses"):
            self.fail("CIRCUIT_NOISE", at, "@noise.kraus needs its operators: "
                      "@noise.kraus(krauses=[[...], ...])",
                      f"each operator is a square matrix of [re, im] pairs; {_NOISE_DOCS}")
        return NoiseAnnotation(kind, args, self.loc(at))

    def parse_annotation_args(self, kind: str, args: dict[str, Any]) -> None:
        """Parse an annotation's arguments, up to its ``)``, into ``args``.

        A scalar argument is positional, in the channel's order
        (``qhubsim.noise.NOISE_KINDS``), or ``name=value``; ``@noise.kraus``
        takes its operator list as ``[...]`` or ``krauses=[...]``.

        Args:
            kind: The channel name.
            args: The arguments read so far, filled in place: name to value, and for
                ``kraus`` ``"krauses"`` to the tuple of operator matrices.

        Raises:
            CircuitError: ``CIRCUIT_NOISE`` for an unknown or repeated argument, too many
                arguments, an operator list on another channel, or a scalar on
                ``@noise.kraus``.
        """
        positional = NOISE_KINDS[kind]
        channel = f"@noise.{kind}"
        valid = "krauses" if kind == "kraus" else ", ".join(positional)
        idx = 0
        while not self.peek().is_punct(")"):
            if self.peek().kind == IDENT and self.peek(1).is_punct("="):
                name_t = self.advance()
                self.advance()
                name = name_t.text
                if name == "krauses":
                    if kind != "kraus":
                        self.fail("CIRCUIT_NOISE", name_t, "'krauses=' is only valid on "
                                  f"@noise.kraus, not on {channel}",
                                  f"the arguments of {channel} are {valid}")
                    if args.get("krauses"):
                        self.fail("CIRCUIT_NOISE", name_t,
                                  "argument 'krauses' of @noise.kraus is given twice")
                    args["krauses"] = self.parse_kraus_list()
                else:
                    if name not in positional:
                        self.fail("CIRCUIT_NOISE", name_t, f"{channel} has no argument '{name}'",
                                  f"the arguments of {channel} are {valid}; {_NOISE_DOCS}")
                    self.bind_noise_arg(args, name, self.const(), name_t, channel)
            elif self.peek().is_punct("["):
                if kind != "kraus":
                    self.fail("CIRCUIT_NOISE", self.peek(), "a matrix list is only valid on "
                              f"@noise.kraus, not on {channel}",
                              f"the arguments of {channel} are {valid}")
                if args.get("krauses"):
                    self.fail("CIRCUIT_NOISE", self.peek(),
                              "the operator list of @noise.kraus is given twice")
                args["krauses"] = self.parse_kraus_list()
            else:
                val_t = self.peek()
                if kind == "kraus":
                    self.fail("CIRCUIT_NOISE", val_t, "@noise.kraus takes its operators as "
                              "krauses=[...], not a scalar")
                if idx >= len(positional):
                    self.fail("CIRCUIT_NOISE", val_t, f"too many arguments to {channel}: it takes "
                              f"{len(positional)} ({valid})")
                self.bind_noise_arg(args, positional[idx], self.const(), val_t, channel)
                idx += 1
            if not self.match(","):
                return

    def bind_noise_arg(self, args: dict[str, Any], name: str, v: float, where: Token,
                       channel: str) -> None:
        """Set one scalar argument of an annotation, refusing a repeat.

        Args:
            args: The arguments read so far, filled in place.
            name: The argument's name.
            v: Its value.
            where: The token an error points at.
            channel: The channel as written (``"@noise.depolarizing"``), for the message.

        Raises:
            CircuitError: ``CIRCUIT_NOISE`` when ``name`` is already set.
        """
        if name in args:
            self.fail("CIRCUIT_NOISE", where, f"argument '{name}' of {channel} is given twice")
        args[name] = v

    def parse_kraus_list(self) -> tuple[np.ndarray, ...]:
        """Parse a Kraus operator list, ``[matrix, ...]``.

        A matrix is flat ``[[re, im], ...]`` (a square number of entries, row by row) or
        nested rows ``[[[re, im], ...], ...]``, told apart by bracket depth alone.

        Returns:
            The operators as complex128 arrays, in source order.

        Raises:
            CircuitError: ``CIRCUIT_NOISE`` for an entry that is not a ``[re, im]`` pair,
                a ragged or empty matrix, a flat one whose entry count is not a square, or
                a list not closed by ``]``.
        """
        self.expect_punct("[")
        mats: list[np.ndarray] = []

        def pair() -> complex:
            """Parse one ``[re, im]`` matrix entry.

            Returns:
                ``complex(re, im)``.

            Raises:
                CircuitError: ``CIRCUIT_NOISE`` when the entry is not a pair.
            """
            self.expect_punct("[")
            re_ = self.const()
            if not self.match(","):
                self.fail("CIRCUIT_NOISE", self.peek(), "a Kraus matrix entry is a [re, im] pair; "
                          f"found {self.peek().describe()} after the real part")
            im = self.const()
            if not self.match("]"):
                self.fail("CIRCUIT_NOISE", self.peek(), "a Kraus matrix entry is a [re, im] pair; "
                          f"found {self.peek().describe()} after the imaginary part")
            return complex(re_, im)

        def entries() -> list[complex]:
            """Parse the comma-separated ``[re, im]`` entries of a row or a flat matrix.

            Returns:
                The entries in order; empty when the next token is not ``[``.
            """
            row: list[complex] = []
            while self.peek().is_punct("["):
                row.append(pair())
                if not self.match(","):
                    break
            return row

        while self.peek().is_punct("["):
            mat_t = self.advance()
            if self.peek().is_punct("[") and self.peek(1).is_punct("["):
                rows: list[list[complex]] = []
                while self.peek().is_punct("["):
                    self.advance()
                    rows.append(entries())
                    self.expect_punct("]")
                    if not self.match(","):
                        break
                self.expect_punct("]")
                for i, row in enumerate(rows):
                    if len(row) != len(rows[0]):
                        self.fail("CIRCUIT_NOISE", mat_t, "ragged Kraus matrix in @noise.kraus: "
                                  f"row 0 has {len(rows[0])} entries, row {i} has {len(row)}")
                m = np.array(rows, dtype=np.complex128).reshape(len(rows), len(rows[0]))
            else:
                flat = entries()
                self.expect_punct("]")
                if not flat:
                    self.fail("CIRCUIT_NOISE", mat_t, "empty Kraus matrix in @noise.kraus")
                r = math.isqrt(len(flat))
                if r * r != len(flat):
                    self.fail("CIRCUIT_NOISE", mat_t, "a flat Kraus matrix needs a square number "
                              f"of entries (4 for 2x2, 16 for 4x4); this one has {len(flat)}")
                m = np.array(flat, dtype=np.complex128).reshape(r, r)
            mats.append(m)
            if not self.match(","):
                break
        if not self.match("]"):
            self.fail("CIRCUIT_NOISE", self.peek(), "expected a Kraus matrix '[' or the closing "
                      f"']' of the operator list, found {self.peek().describe()}")
        return tuple(mats)

    # ---- declarations ---------------------------------------------------------------------
    def parse_register_decl(self) -> None:
        """Parse ``qubit[n] name;`` or ``bit[n] name;``; ``qubit name;`` declares one.

        The register takes the next ``n`` global indices of its kind.

        Raises:
            CircuitError: ``CIRCUIT_REGISTER_SIZE`` for a size that is not a positive
                integer or that takes the register or the circuit past
                ``MAX_REGISTER_TOTAL``; ``CIRCUIT_REDECLARED`` for a name already
                declared.
        """
        kw = self.advance()
        is_q = kw.text == "qubit"
        unit = "qubits" if is_q else "classical bits"
        size, size_t = 1, kw
        if self.match("["):
            size_t = self.peek()
            if size_t.kind != NUMBER:
                self.fail("CIRCUIT_REGISTER_SIZE", size_t, f"expected a positive integer size in "
                          f"'{kw.text}[...]', found {size_t.describe()}")
            self.advance()
            # A prefixed literal past a double's range reads as inf (lexer): not "an
            # integer" to the floor test, it is a size over the limit.
            if math.isfinite(size_t.value) and size_t.value != math.floor(size_t.value):
                self.fail("CIRCUIT_REGISTER_SIZE", size_t,
                          f"register size must be an integer, got {size_t.text}")
            if size_t.value > MAX_REGISTER_TOTAL:
                self.fail("CIRCUIT_REGISTER_SIZE", size_t, f"register size {size_t.text} exceeds "
                          f"the limit of {MAX_REGISTER_TOTAL} {unit}")
            size = int(size_t.value)
            self.expect_punct("]")
        name_t = self.expect_ident("a register name")
        self.expect_punct(";")
        name = name_t.text
        if size == 0:
            self.fail("CIRCUIT_REGISTER_SIZE", size_t, f"register '{name}' has size 0; a register "
                      f"needs at least one {'qubit' if is_q else 'bit'}")
        if name in self.regs:
            self.fail("CIRCUIT_REDECLARED", name_t, f"register '{name}' is declared twice")
        before = self.nq if is_q else self.nc
        if before + size > MAX_REGISTER_TOTAL:
            self.fail("CIRCUIT_REGISTER_SIZE", name_t, f"declaring '{name}' brings the circuit to "
                      f"{before + size} {unit}; QhubSim-lite accepts at most "
                      f"{MAX_REGISTER_TOTAL}")
        self.regs[name] = _Register(name, is_q, list(range(before, before + size)))
        if is_q:
            self.nq += size
        else:
            self.nc += size

    def parse_let(self) -> None:
        """Parse ``let name = reg[spec] ++ reg ...;``, an alias of the joined elements.

        Raises:
            CircuitError: ``CIRCUIT_REDECLARED`` for a name already used by a register,
                an alias or a gate; ``CIRCUIT_UNKNOWN_IDENTIFIER`` for an unknown
                register; ``CIRCUIT_SYNTAX`` for an alias that mixes qubits and bits;
                ``CIRCUIT_REGISTER_SIZE`` for one of more than ``MAX_REGISTER_TOTAL``
                elements.
        """
        self.advance()
        name_t = self.expect_ident("an alias name")
        name = name_t.text
        if name in self.regs:
            self.fail("CIRCUIT_REDECLARED", name_t, f"'{name}' is already a register or alias name")
        if name in STDGATES or name in self.gates:
            self.fail("CIRCUIT_REDECLARED", name_t,
                      f"'{name}' is a gate name; pick another alias name")
        self.expect_punct("=")
        indices: list[int] = []
        is_q: bool | None = None
        while True:
            r_t = self.expect_ident("a register name")
            r = self.regs.get(r_t.text)
            if r is None:
                self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", r_t, f"unknown register '{r_t.text}' in "
                          "the alias", f"declare it first: `qubit[n] {r_t.text};`")
            if is_q is None:
                is_q = r.is_quantum
            elif is_q != r.is_quantum:
                self.fail("CIRCUIT_SYNTAX", r_t, f"alias '{name}' mixes qubits and classical bits")
            part = self.parse_index_spec(r, r_t) if self.match("[") else r.indices
            if len(indices) + len(part) > MAX_REGISTER_TOTAL:
                self.fail("CIRCUIT_REGISTER_SIZE", r_t, f"alias '{name}' has more than "
                          f"{MAX_REGISTER_TOTAL} elements")
            indices.extend(part)
            if not self.match("++"):
                break
        self.expect_punct(";")
        self.regs[name] = _Register(name, bool(is_q), indices)

    def parse_gphase(self, out: list[Op] | None) -> None:
        """``gphase(γ);``: the global phase at top level, a factor of the matrix in a body.

        Inside an ``if`` body the phase is unobservable and dropped.

        Args:
            out: The op list of the statement, unused (a phase is no op); None inside a
                gate body.

        Raises:
            CircuitError: ``CIRCUIT_SYNTAX`` when qubit operands follow ``gphase(γ)``.
        """
        self.advance()
        self.expect_punct("(")
        gamma = self.const()
        self.expect_punct(")")
        if not self.peek().is_punct(";"):
            self.fail("CIRCUIT_SYNTAX", self.peek(), f"gphase takes no qubit operands, found "
                      f"{self.peek().describe()}", "write `ctrl @ gphase(gamma) q[0];` for a "
                      "controlled phase")
        self.expect_punct(";")
        if self.body:
            self.body.sink.add_phase(gamma)
        elif not self.if_depth:
            self.global_phase = _add_angle(self.global_phase, gamma)

    def parse_gate_def(self) -> None:
        """``gate name(params) qubits { body }``: the body's tokens, walked at each call.

        A built-in ``STDGATES_INC`` does not declare (``REDEFINABLE``) may be
        defined; the definition is the gate from here on (``custom_gate``), as the
        built-in itself when the two are equal up to a global phase (``builtin_phase``).

        Raises:
            CircuitError: ``CIRCUIT_REDECLARED`` for a built-in that may not be
                redefined, a gate defined twice or a register's name;
                ``CIRCUIT_GATE_DEFINITION`` for a repeated formal name, a missing ``{``
                or a body that is never closed.
        """
        self.advance()
        name_t = self.expect_ident("a gate name")
        name = name_t.text
        if name in STDGATES and name not in REDEFINABLE:
            self.fail("CIRCUIT_REDECLARED", name_t, f"cannot redefine the built-in gate '{name}'",
                      "pick another name for the custom gate")
        if name in self.gates:
            self.fail("CIRCUIT_REDECLARED", name_t, f"gate '{name}' is defined twice")
        if name in self.regs:
            self.fail("CIRCUIT_REDECLARED", name_t, f"'{name}' is already a register name")
        params: list[str] = []
        qubits: list[str] = []

        def add(lst: list[str], t: Token, what: str) -> None:
            """Append a formal name, refusing one already listed.

            Args:
                lst: ``params`` or ``qubits``.
                t: The name's token.
                what: ``"parameter"`` or ``"qubit"``, for the message.

            Raises:
                CircuitError: ``CIRCUIT_GATE_DEFINITION`` for a name already among the
                    formal parameters or qubits.
            """
            if t.text in params or t.text in qubits:
                self.fail("CIRCUIT_GATE_DEFINITION", t, f"formal {what} '{t.text}' is listed twice "
                          f"in gate '{name}'")
            lst.append(t.text)

        if self.match("("):
            if not self.peek().is_punct(")"):
                while True:
                    add(params, self.expect_ident("a formal parameter name"), "parameter")
                    if not self.match(","):
                        break
            self.expect_punct(")")
        add(qubits, self.expect_ident("a formal qubit name"), "qubit")
        while self.match(","):
            add(qubits, self.expect_ident("a formal qubit name"), "qubit")
        if not self.peek().is_punct("{"):
            self.fail("CIRCUIT_GATE_DEFINITION", self.peek(), f"expected '{{' to open the body of "
                      f"gate '{name}', found {self.peek().describe()}")
        open_t = self.advance()
        body: list[Token] = []
        depth = 1
        while True:
            if self.at_eof():
                self.fail("CIRCUIT_GATE_DEFINITION", open_t, f"the body of gate '{name}' opened "
                          "here is never closed", "add the closing }")
            bt = self.advance()
            if bt.is_punct("{"):
                depth += 1
            elif bt.is_punct("}"):
                depth -= 1
                if depth == 0:
                    body.append(Token(EOF, "}", bt.line, bt.col))   # reads '}' (describe)
                    break
            body.append(bt)
        self.gates[name] = _GateDef(name, params, qubits, body, name_t.line, len(self.gates))

    def custom_gate(self, name: str) -> _GateDef | None:
        """The custom gate a call of ``name`` names here, or None.

        A body is walked at each call, so it sees every definition; the one of a built-in
        name counts only for the bodies of gates defined after it (in its own body, and in
        an earlier gate's, the name is still the built-in).

        Args:
            name: The called name.

        Returns:
            The definition, or None for a built-in or an unknown name.
        """
        g = self.gates.get(name)
        if g is not None and self.body and name in STDGATES and g.seq >= self.body.gate.seq:
            return None
        return g

    def builtin_phase(self, g: _GateDef, call_t: Token) -> float | None:
        """The phase by which a definition of a built-in name is the built-in, or None.

        A definition of a built-in name is the built-in up to a global phase when it has the
        built-in's qubits, takes no parameters (as the built-in: a parameterised definition is
        always its body) and composes to e^{i phi} times the built-in's matrix
        (``_builtin_phase_of``). The body is composed as any call composes it, so its errors
        are found where they are; the answer is kept per definition.

        Args:
            g: The definition.
            call_t: The call being parsed, where a composition error points.

        Returns:
            phi when ``g`` is the built-in times e^{i phi}; None for any other definition.
        """
        if g.name not in STDGATES or g.params:
            return None
        if g.name in self.builtin_phases:
            return self.builtin_phases[g.name]
        phase = None
        lo, _ = param_range(g.name)
        if lo == 0 and len(g.qubits) == STDGATES[g.name][1]:
            phase = _builtin_phase_of(self.materialise(g, [], call_t)[0],
                                      gate_matrix(g.name, []))
        self.builtin_phases[g.name] = phase
        return phase

    # ---- barrier / measure / reset --------------------------------------------------------
    def parse_barrier(self, out: list[Op] | None) -> None:
        """Parse ``barrier qubits;``, or ``barrier;`` for every qubit declared so far.

        It is one ``qhubsim.ir.Barrier``, and a no-op in a gate body.

        Args:
            out: The op list; None inside a gate body.

        Raises:
            CircuitError: ``CIRCUIT_DUPLICATE_QUBIT`` for a qubit listed twice.
        """
        at = self.advance()
        qubits = [] if self.peek().is_punct(";") else self.parse_qubit_list()
        self.expect_punct(";")
        if self.body:
            return                      # a no-op in a gate body
        self.check_distinct(qubits, at, "the barrier statement")
        ops = cast("list[Op]", out)    # outside a gate body: the op list
        ops.append(Barrier(cast("tuple[int, ...]",   # `barrier;`: every qubit
                                qubits if qubits else range(self.nq))))

    def parse_measure(self, out: list[Op], pending: list[NoiseAnnotation]) -> None:
        """Parse ``measure qubits -> clbits;``.

        Args:
            out: The op list.
            pending: The noise annotations on the statement.

        Raises:
            CircuitError: ``CIRCUIT_MEASURE`` for a measure without ``->``, and the
                errors of ``emit_measure``.
        """
        at = self.advance()
        qbits = self.parse_qubit_list()
        if not self.match("->"):
            self.fail("CIRCUIT_MEASURE", self.peek(), "measure without a '-> c' target: every "
                      "measurement must write a classical bit (found "
                      f"{self.peek().describe()} where '->' was expected)",
                      "write `measure q -> c;` or `c = measure q;`")
        cbits = self.parse_clbit_list()
        self.expect_punct(";")
        self.emit_measure(qbits, cbits, pending, "measure", at, out)

    def parse_assignment_measure(self, out: list[Op], pending: list[NoiseAnnotation]) -> None:
        """Parse ``clbits = measure qubits;``.

        Args:
            out: The op list.
            pending: The noise annotations on the statement.

        Raises:
            CircuitError: ``CIRCUIT_SYNTAX`` when ``measure`` does not follow the ``=``,
                and the errors of ``emit_measure``.
        """
        at = self.peek()
        cbits = self.parse_operand(False)
        self.expect_punct("=")
        if not self.peek().is_keyword("measure"):
            self.fail("CIRCUIT_SYNTAX", self.peek(),
                      f"expected 'measure', found {self.peek().describe()}")
        self.advance()
        qbits = self.parse_qubit_list()
        self.expect_punct(";")
        self.emit_measure(qbits, cbits, pending, "assignment-measure", at, out)

    def emit_measure(self, qbits: list[int], cbits: list[int], noise: list[NoiseAnnotation],
                     form: str, at: Token, out: list[Op]) -> None:
        """Emit a measurement as one ``qhubsim.ir.Measure`` per qubit.

        Readout noise on a one-qubit measure sits on its Measure; on several qubits the
        channel spans all of them, so an identity Gate named ``id`` carrying it comes
        first.

        Args:
            qbits: The measured qubits.
            cbits: The classical bits written, one per qubit.
            noise: The noise annotations on the statement.
            form: ``"measure"`` or ``"assignment-measure"``, for messages.
            at: The token errors point at.
            out: The op list.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` when the counts differ,
                ``CIRCUIT_DUPLICATE_QUBIT`` for a repeated qubit, ``CIRCUIT_MEASURE``
                for a repeated classical bit, and the error of a channel that does not fit.
        """
        if len(qbits) != len(cbits):
            self.fail("CIRCUIT_ARITY", at, f"{form}: {len(qbits)} qubit(s) but {len(cbits)} "
                      "classical bit(s); the counts must match", "measure a whole register into "
                      "a register of the same size, or list the bits one per qubit")
        self.check_distinct(qbits, at, f"the {form} statement")
        d = _first_duplicate(cbits)
        if d:
            self.fail("CIRCUIT_MEASURE", at, f"the {form} statement writes classical bit "
                      f"{cbits[d[0]]} twice (targets {d[0]} and {d[1]})")
        self.count_ops(len(qbits), at)
        readout = tuple(noise)
        if readout and len(qbits) > 1:
            # the channel spans every measured qubit: an identity gate carries it
            check_annotations(readout, len(qbits))
            out.append(Gate("id", cast("tuple[int, ...]", qbits),
                            np.eye(1 << len(qbits), dtype=np.complex128), readout))
            readout = ()
        out.extend(Measure(q, c, readout) for q, c in zip(qbits, cbits))

    def parse_reset(self, out: list[Op]) -> None:
        """Parse ``reset qubits;`` into one ``qhubsim.ir.Reset`` per qubit.

        Args:
            out: The op list.

        Raises:
            CircuitError: ``CIRCUIT_DUPLICATE_QUBIT`` for a qubit listed twice.
        """
        at = self.advance()
        qbits = self.parse_qubit_list()
        self.expect_punct(";")
        self.check_distinct(qbits, at, "the reset statement")
        self.count_ops(len(qbits), at)
        out.extend(Reset(q) for q in qbits)

    # ---- operands -------------------------------------------------------------------------
    def parse_qubit_list(self) -> list[int]:
        """Parse comma-separated qubit operands into one list.

        Returns:
            The global qubit indices of the operands, in order.
        """
        out = self.parse_operand(True)
        while self.match(","):
            out.extend(self.parse_operand(True))
        return out

    def parse_qubit_groups(self) -> list[list[int]]:
        """Parse comma-separated qubit operands, one group per operand.

        Returns:
            Per operand, its global qubit indices: one for ``q[0]``, the register's size
            for ``q``. Register broadcast works on these groups.
        """
        groups = [self.parse_operand(True)]
        while self.match(","):
            groups.append(self.parse_operand(True))
        return groups

    def parse_clbit_list(self) -> list[int]:
        """Parse comma-separated classical bit operands into one list.

        Returns:
            The global clbit indices of the operands, in order.
        """
        out = self.parse_operand(False)
        while self.match(","):
            out.extend(self.parse_operand(False))
        return out

    def parse_operand(self, want_quantum: bool) -> list[int]:
        """``name`` or ``name[spec]`` as global indices; in a gate body, a formal qubit.

        Args:
            want_quantum: True for a qubit operand, False for a classical bit operand.

        Returns:
            A new list of the indices the operand names, in order; in a gate body, the
            qubit the formal is bound to, alone.

        Raises:
            CircuitError: ``CIRCUIT_UNKNOWN_IDENTIFIER`` for an unknown register or
                formal qubit; ``CIRCUIT_SYNTAX`` for a register of the other kind;
                ``CIRCUIT_GATE_DEFINITION`` for an indexed formal qubit.
        """
        if self.body:
            t = self.expect_ident("a formal qubit name")
            q = self.body.qenv.get(t.text)
            g = self.body.gate
            if q is None:
                self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", t, f"'{t.text}' is not a formal qubit of "
                          f"gate '{g.name}' (its qubits are {', '.join(g.qubits)})",
                          "a gate body can only touch the qubits named in its header")
            if self.peek().is_punct("["):
                self.fail("CIRCUIT_GATE_DEFINITION", self.peek(), f"the formal qubit '{t.text}' of "
                          f"gate '{g.name}' cannot be indexed")
            return [q]
        name_t = self.expect_ident("a qubit register name" if want_quantum
                                   else "a classical bit register name")
        r = self.regs.get(name_t.text)
        if r is None:
            self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", name_t, f"unknown register '{name_t.text}'",
                      f"declare it first: `{'qubit' if want_quantum else 'bit'}[n] {name_t.text};`")
        if r.is_quantum != want_quantum:
            self.fail("CIRCUIT_SYNTAX", name_t,
                      f"expected a qubit register here, but '{r.name}' is a classical bit register"
                      if want_quantum else
                      f"expected a classical bit register here, but '{r.name}' is a qubit register")
        return self.parse_index_spec(r, name_t) if self.match("[") else list(r.indices)

    def parse_index_spec(self, reg: _Register, name_t: Token) -> list[int]:
        """After ``name[``: ``i``, ``lo:hi``, ``lo:step:hi`` (inclusive) or ``{i, j, ...}``.

        Negative values count from the end. An index is a typed constant expression:
        ``q[3/2]`` is ``q[1]``, and a float that is not an integer is refused.

        Args:
            reg: The register indexed.
            name_t: The register name's token, for messages.

        Returns:
            The global indices selected, in order.

        Raises:
            CircuitError: ``CIRCUIT_INDEX_RANGE`` for an index or bound that is not an
                integer or is out of range, a step of 0, or a range that selects nothing;
                ``CIRCUIT_SYNTAX`` for a missing index.
        """
        size = len(reg.indices)
        n = name_t.text

        def int_expr(what: str) -> tuple[int, Token]:
            """Parse one index or range bound as an integer.

            Args:
                what: ``"an index"`` or ``"a range bound"``, for messages.

            Returns:
                ``(value, token)``: the integer and the token it starts at.

            Raises:
                CircuitError: ``CIRCUIT_SYNTAX`` when no expression is there;
                    ``CIRCUIT_INDEX_RANGE`` for a value that is not an integer or whose
                    magnitude passes 1e15.
            """
            at = self.peek()
            if at.kind == PUNCT and at.text in ("]", ":", "}", ","):
                self.fail("CIRCUIT_SYNTAX", at,
                          f"expected {what} in '{n}[...]', found {at.describe()}")
            v = self.const_value()          # typed: q[3/2] is q[1]
            if isinstance(v, float) and v != math.floor(v):
                self.fail("CIRCUIT_INDEX_RANGE", at,
                          f"{what} in '{n}[...]' must be an integer, got {v!r}")
            if abs(v) > 1e15:
                self.fail("CIRCUIT_INDEX_RANGE", at, f"index {v!r} is out of range for '{n}' (size "
                          f"{size}; valid 0..{size - 1})")
            return int(v), at

        def resolve(v: int, at: Token) -> int:
            """The global index that register index ``v`` selects.

            Args:
                v: The index; a negative one counts from the end.
                at: The token an error points at.

            Returns:
                ``reg.indices`` at ``v``.

            Raises:
                CircuitError: ``CIRCUIT_INDEX_RANGE`` for an index outside the register.
            """
            i = size + v if v < 0 else v
            if not 0 <= i < size:
                self.fail("CIRCUIT_INDEX_RANGE", at, f"index {v} is out of range for '{n}' (size "
                          f"{size}; valid 0..{size - 1}, or -{size}..-1 from the end)",
                          "declare a larger register or use an index inside it")
            return reg.indices[i]

        if self.match("{"):
            out = []
            while True:
                out.append(resolve(*int_expr("an index")))
                if not self.match(","):
                    break
            self.expect_punct("}")
            self.expect_punct("]")
            return out
        a, at0 = int_expr("an index")
        if not self.match(":"):
            self.expect_punct("]")
            return [resolve(a, at0)]
        b, at1 = int_expr("a range bound")
        step = 1
        if self.match(":"):
            step = b
            b, _ = int_expr("a range bound")
            if step == 0:
                self.fail("CIRCUIT_INDEX_RANGE", at1, f"the step of the range in '{n}[...]' is 0")
        self.expect_punct("]")
        lo = size + a if a < 0 else a
        hi = size + b if b < 0 else b
        for v, raw, at in ((lo, a, at0), (hi, b, at1)):
            if not 0 <= v < size:
                self.fail("CIRCUIT_INDEX_RANGE", at, f"range bound {raw} is out of range for '{n}' "
                          f"(size {size}; valid 0..{size - 1})")
        out = [reg.indices[i] for i in range(lo, hi + (1 if step > 0 else -1), step)]
        if not out:
            shown = f"{a}:{step}:{b}" if step != 1 else f"{a}:{b}"
            self.fail("CIRCUIT_INDEX_RANGE", at0, f"the range {shown} of '{n}' selects nothing",
                      "a range is inclusive and counts up (`q[0:2]` is q[0], q[1], q[2]); give "
                      "a negative step to count down")
        return out

    # ---- if / else ------------------------------------------------------------------------
    def parse_if(self, out: list[Op]) -> None:
        """``if (cond) body [else body]``, with the ``else if`` chain that follows.

        The chain is read in a loop, not by recursion, and becomes one
        ``qhubsim.ir.IfElse`` whose ``else_ops`` is the next link's IfElse
        alone.

        Args:
            out: The op list the IfElse is appended to.

        Raises:
            CircuitError: ``CIRCUIT_UNSUPPORTED`` for an ``if`` nested deeper than
                ``qhubsim.ir.MAX_IF_NESTING``, and the errors of the conditions
                and bodies.
        """
        if self.if_depth >= MAX_IF_NESTING:
            self.fail("CIRCUIT_UNSUPPORTED", self.peek(), f"this `if` is nested "
                      f"{self.if_depth + 1} deep in the bodies of enclosing if/else statements; "
                      f"at most {MAX_IF_NESTING} levels are accepted",
                      "flatten the nesting: compare a register against a value (`if (c == 5)`), "
                      f"or chain the branches with `else if`, which does not nest; "
                      f"{_DYNAMIC_DOCS}")
        self.if_depth += 1
        chain: list[tuple[Condition, list[Op], list[Op] | None]] = []
        while True:
            self.advance()
            self.expect_punct("(")
            cond = self.parse_condition()
            self.expect_punct(")")
            then_ops: list[Op] = []
            self.parse_if_body(then_ops)
            if not self.peek().is_keyword("else"):
                chain.append((cond, then_ops, []))
                break
            self.advance()
            if self.peek().is_keyword("if"):     # else if: the next if is the else body
                chain.append((cond, then_ops, None))
                continue
            else_ops: list[Op] = []
            self.parse_if_body(else_ops)
            chain.append((cond, then_ops, else_ops))
            break
        self.if_depth -= 1
        node: IfElse | None = None
        for cond, then_ops, else_part in reversed(chain):
            # the last link always has an else list, so `node` is set when [node] is built
            node = IfElse(cond, cast("tuple[Op, ...]", then_ops),
                          cast("tuple[Op, ...]", [node] if else_part is None else else_part))
        out.append(cast(IfElse, node))         # the chain has at least one link

    def parse_if_body(self, out: list[Op]) -> None:
        """Parse an ``if`` or ``else`` body: a ``{ ... }`` block or a single statement.

        Args:
            out: The op list the body's ops are appended to.

        Raises:
            CircuitError: ``CIRCUIT_SYNTAX`` for a block that is never closed.
        """
        if self.peek().is_punct("{"):
            open_t = self.advance()
            while not self.peek().is_punct("}"):
                if self.at_eof():
                    self.fail("CIRCUIT_SYNTAX", open_t, "the if/else block opened here is never "
                              "closed", "add the closing }")
                self.parse_body_statement(out)
            self.expect_punct("}")
        else:
            self.parse_body_statement(out)

    def parse_body_statement(self, out: list[Op]) -> None:
        """Parse one statement of an ``if``/``else`` body, with its annotations.

        Args:
            out: The op list of the body.

        Raises:
            CircuitError: ``CIRCUIT_UNSUPPORTED`` for a register, gate or alias
                declaration inside the body.
        """
        pending = self.parse_annotations()
        t = self.peek()
        if t.kind == KEYWORD and t.text in ("qubit", "bit", "gate", "let"):
            self.fail("CIRCUIT_UNSUPPORTED", t, f"a `{t.text}` declaration is not allowed inside "
                      "an if/else body", "declare registers and gates at the top level, before "
                      f"the `if`; {_DYNAMIC_DOCS}")
        self.parse_statement(out, pending)

    def parse_condition(self) -> Condition:
        """``c``, ``c[i]``, ``!`` of those, or ``<reg-or-bits> <rel> <uint>``.

        Encoded as ``qhubsim.ir.Condition`` describes: a single bit tested
        alone is ``== 1``, several bits ``!= 0``, and ``!`` of either ``== 0``.

        Returns:
            The condition.

        Raises:
            CircuitError: ``CIRCUIT_CONDITION`` for a missing or quantum register, ``!``
                with a comparison, or a bit listed twice; ``CIRCUIT_UNKNOWN_IDENTIFIER``
                for an unknown register; ``CIRCUIT_UNSUPPORTED`` for ``&&`` and ``||``.
        """
        negate = self.match("!")
        if self.peek().kind != IDENT:
            self.reject_unsupported(self.peek())
            self.fail("CIRCUIT_CONDITION", self.peek(), "expected a classical bit register in the "
                      f"condition, found {self.peek().describe()}")
        name_t = self.advance()
        reg = self.regs.get(name_t.text)
        if reg is None:
            self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", name_t, f"unknown register '{name_t.text}' "
                      "in the condition", f"declare it first: `bit[n] {name_t.text};`")
        if reg.is_quantum:
            self.fail("CIRCUIT_CONDITION", name_t, f"a condition tests classical bits, but "
                      f"'{reg.name}' is a qubit register",
                      "measure into a `bit` register and test that")
        bits = self.parse_index_spec(reg, name_t) if self.match("[") else list(reg.indices)
        rel = self.advance().text if (self.peek().kind == PUNCT
                                      and self.peek().text in _RELATIONS) else None
        if rel is not None:
            if negate:
                self.fail("CIRCUIT_CONDITION", name_t, "'!' cannot be combined with a comparison "
                          "in a condition", "write the opposite comparison instead (`!=` for "
                          "`==`, `>=` for `<`)")
            value = self.parse_condition_value(reg, len(bits))
        else:
            if self.peek().kind == PUNCT and self.peek().text in ("&&", "||"):
                self.fail("CIRCUIT_UNSUPPORTED", self.peek(), f"'{self.peek().text}' in a "
                          "condition is not supported; a condition tests one bit or one register",
                          f"nest the ifs, or compare the whole register against a value; "
                          f"{_DYNAMIC_DOCS}")
            rel, value = ("==", 0) if negate else ("==", 1) if len(bits) == 1 else ("!=", 0)
        d = _first_duplicate(bits)
        if d:
            self.fail("CIRCUIT_CONDITION", name_t,
                      f"the condition lists classical bit {bits[d[0]]} twice")
        return Condition(rel, cast("tuple[int, ...]", bits), value)

    def parse_condition_value(self, reg: _Register, nbits: int) -> int:
        """The comparison value, read exactly from the token text at any width.

        Args:
            reg: The register compared, for messages.
            nbits: The number of bits compared.

        Returns:
            The value, a non-negative integer that fits ``nbits`` bits.

        Raises:
            CircuitError: ``CIRCUIT_CONDITION`` for a value that is negative, not an
                integer, ``true``/``false``, or too wide for ``nbits`` bits.
        """
        t = self.peek()
        if t.kind != NUMBER:
            if t.is_punct("-"):
                self.fail("CIRCUIT_CONDITION", t, "a condition compares against a non-negative "
                          "integer; registers hold unsigned values")
            if t.kind == IDENT and t.text in ("true", "false"):
                self.fail("CIRCUIT_CONDITION", t, f"'{t.text}' is not accepted in a condition; "
                          "compare against 1 or 0", "`if (c[0])` tests the bit directly; "
                          "`if (c == 1)` compares the register")
            self.fail("CIRCUIT_CONDITION", t, f"expected an unsigned integer after the comparison, "
                      f"found {t.describe()}")
        self.advance()
        v = parse_uint_text(t.text)
        if v is None:
            self.fail("CIRCUIT_CONDITION", t,
                      f"the comparison value must be an integer, got {t.text}")
        if v.bit_length() > nbits:
            maximum = f", maximum {(1 << nbits) - 1}" if nbits < 64 else ""
            what = "a single bit (0 or 1)" if nbits == 1 else (
                ("register '" if nbits == len(reg.indices) else "the selected bits of '")
                + f"{reg.name}' ({nbits} bits{maximum})")
            self.fail("CIRCUIT_CONDITION", t, f"the comparison value {t.text} does not fit {what}")
        return v

    # ---- gate calls -----------------------------------------------------------------------
    def parse_modifier_chain(self) -> list[_Mod]:
        """``(ctrl|negctrl)[(n)] @``, ``inv @``, ``pow(k) @``, repeated.

        Returns:
            The modifiers, outermost (leftmost) first; empty when there are none.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` for a control count that is not an integer of
                at least 1; ``CIRCUIT_UNSUPPORTED`` for one above
                ``MAX_MODIFIED_QUBITS``; ``CIRCUIT_SYNTAX`` for a missing ``@`` or when
                no gate name follows the chain.
        """
        mods: list[_Mod] = []
        while self.peek().kind == KEYWORD and self.peek().text in _MODIFIERS:
            t = self.advance()
            m = _Mod(t.text, t)
            if t.text in ("ctrl", "negctrl"):
                if self.match("("):
                    nt = self.peek()
                    v = self.const()
                    msg = (f"{t.text}(n): n must be an integer between 1 and "
                           f"{MAX_MODIFIED_QUBITS}, got {v:g}")
                    if abs(v - round(v)) >= 1e-12 or v < 1:
                        self.fail("CIRCUIT_ARITY", nt, msg)
                    if v > MAX_MODIFIED_QUBITS:
                        self.fail("CIRCUIT_UNSUPPORTED", nt, f"{msg}; a modifier-built gate is "
                                  f"limited to {MAX_MODIFIED_QUBITS} qubits")
                    m.n_ctrl = round(v)
                    self.expect_punct(")")
            elif t.text == "pow":
                self.expect_punct("(")
                m.exponent = self.const()
                self.expect_punct(")")
            if not self.match("@"):
                self.fail("CIRCUIT_SYNTAX", self.peek(), f"expected '@' after the gate modifier "
                          f"'{t.text}', found {self.peek().describe()}",
                          "a modifier is written `ctrl @ x q[0], q[1];`, `inv @ s q[0];`, "
                          "`pow(2) @ t q[0];`")
            mods.append(m)
        t = self.peek()
        if t.kind != IDENT and not t.is_keyword("gphase"):
            self.fail("CIRCUIT_SYNTAX", t, f"expected a gate name after the gate modifiers, found "
                      f"{t.describe()}")
        return mods

    def parse_gate_call(self, out: list[Op] | None, noise: Sequence[NoiseAnnotation],
                        mods: list[_Mod]) -> None:
        """``[modifiers] name[(params)] operands;`` with register broadcast.

        Register broadcast (OpenQASM 3 §7.2.1) gives one op per broadcast iteration (in a
        gate body, into the body's sink): register operands must have one size and a
        single qubit is repeated; a lone register whose size is a multiple of the gate's
        width is cut into that many columns.

        Args:
            out: The op list; None inside a gate body.
            noise: The noise annotations on the call.
            mods: The call's modifiers, from ``parse_modifier_chain``.

        Raises:
            CircuitError: ``CIRCUIT_UNKNOWN_IDENTIFIER`` for an unknown gate;
                ``CIRCUIT_UNSUPPORTED`` for a statement that starts with a register;
                ``CIRCUIT_SYNTAX`` for a missing ``;``; ``CIRCUIT_ARITY`` for operands
                that do not fit the gate; a modifier's error that carries no location,
                located at the gate name and naming the call as written.
        """
        is_gphase = self.peek().is_keyword("gphase")
        name_t = self.advance()
        name = name_t.text
        custom = None if is_gphase else self.custom_gate(name)   # a custom gate first
        if is_gphase:
            gate_nq = 0
        elif custom is not None:
            gate_nq = len(custom.qubits)
        elif name in STDGATES:
            gate_nq = STDGATES[name][1]
        else:
            if not self.body and name in self.regs:
                self.fail("CIRCUIT_UNSUPPORTED", name_t, "a statement cannot start with the "
                          f"register '{name}'; classical assignment and arithmetic are not "
                          f"supported", f"the only assignment form is `c = measure q;`; {_DOCS}")
            self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", name_t,
                      f"unknown gate '{name}'{self.body_suffix()}",
                      "the built-in gates are listed in "
                      "QhubSim-lite's docs/qasm3.md, 'Built-in gates', and the `gate` "
                      "definition form under 'Custom gates'; a custom gate must be defined "
                      "before it is called")
        params: list[float] = []
        if self.match("("):
            if not self.peek().is_punct(")"):
                params.append(self.const())
                while self.match(","):
                    params.append(self.const())
            self.expect_punct(")")
        total = gate_nq + sum(m.n_ctrl for m in mods if m.kind in ("ctrl", "negctrl"))
        text = _call_text(mods, name)
        groups = self.parse_qubit_groups() if total > 0 or not self.peek().is_punct(";") else []
        if not self.match(";"):
            self.fail("CIRCUIT_SYNTAX", self.missing_token_loc(), f"expected ';' to end the "
                      f"'{text}' gate call, found {self.peek().describe()}")
        if total == 0 and groups:
            self.fail("CIRCUIT_ARITY", name_t, "gphase takes no qubit operands",
                      "write `ctrl @ gphase(gamma) q[0];` for a controlled phase")
        spec = None
        if mods:
            spec = self.resolve_base_gate(name_t, is_gphase, params)
            key = (name, custom.seq if custom else None, tuple(p.hex() for p in params),
                   tuple((m.kind, m.n_ctrl, m.exponent.hex()) for m in mods))
            hit = self.memo.get(key)
            if hit is not None:
                spec = _Spec("matrix", total, matrix=hit[0], factors=hit[1])
            else:
                try:
                    for m in reversed(mods):     # innermost first
                        spec = self.apply_modifier(spec, m)
                except CircuitError as exc:
                    if exc.loc is not None:
                        raise
                    self.fail(exc.code, name_t, f"'{text}': {exc.reason}", exc.hint)  # its matrix
                if spec.kind == "matrix":
                    self.remember(key, (cast(np.ndarray, spec.matrix), spec.factors))
        noise = tuple(noise)

        def emit_one(qs: list[int]) -> None:
            """Emit one broadcast iteration of the call, on ``qs``.

            A modified call goes through ``emit_spec``. A stdgate is one Gate. A custom
            gate that is the built-in up to a phase is emitted as the built-in; any other
            is composed inside a gate body and inlined or composed at top level
            (``emit_custom_call``).

            Args:
                qs: The iteration's qubits, one per qubit of the (modified) gate.
            """
            if spec is not None:
                self.emit_spec(spec, qs, noise, name_t, text, out)
            elif custom is None:
                self.check_std_arity(name_t, len(params), len(qs))
                self.check_distinct(qs, name_t, f"gate '{name}'{self.body_suffix()}")
                m = self.std_matrix(name, params, name_t)
                if self.body:
                    self.body.sink.gate(name, qs, m)
                else:
                    ops = cast("list[Op]", out)    # outside a gate body: the op list
                    ops.append(Gate(name, cast("tuple[int, ...]", qs), m, noise))
            else:
                self.check_custom_arity(name_t, custom, len(params), len(qs))
                self.check_distinct(qs, name_t, f"gate '{name}'{self.body_suffix()}")
                phase = self.builtin_phase(custom, name_t)
                if phase is not None:
                    # a definition that is the built-in: { gphase(phase); <built-in> qs; }
                    self.emit_builtin(name, params, qs, phase, noise, name_t, out)
                elif self.body:
                    self.compose_custom_call(name_t, custom, params, qs)
                else:
                    self.emit_custom_call(name_t, custom, params, qs, noise,
                                          cast("list[Op]", out))

        if total == 0:                       # a modified gphase with no controls
            emit_one([])
            return
        if len(groups) == total:             # QASM3 §7.2.1 register broadcast
            mult = 1
            for g in groups:
                if len(g) > 1:
                    if mult == 1:
                        mult = len(g)
                    elif len(g) != mult:
                        self.fail("CIRCUIT_ARITY", name_t, f"register broadcast in '{name}' mixes "
                                  f"registers of size {mult} and {len(g)}; every register operand "
                                  "must have the same size (a single qubit may be repeated)")
            cols = groups
        elif len(groups) == 1 and len(groups[0]) % total == 0 and len(groups[0]) > total:
            mult = len(groups[0]) // total   # one register cut into `total` columns
            cols = [groups[0][r * mult:(r + 1) * mult] for r in range(total)]
        else:
            if len(groups) > 1:
                self.fail("CIRCUIT_ARITY", name_t, f"'{text}' acts on {total} qubit(s), got "
                          f"{len(groups)} operands", "pass one operand per qubit (registers of one "
                          "size broadcast the call over their qubits), or a single register whose "
                          f"size is a multiple of {total}")
            emit_one(groups[0])
            return
        if not self.body:
            self.count_ops(mult, name_t)
        for b in range(mult):
            emit_one([c[0] if len(c) == 1 else c[b] for c in cols])

    def std_matrix(self, name: str, params: Sequence[float], at: Token,
                   text: str | None = None) -> np.ndarray:
        """The matrix of stdgate ``name``, as ``qhubsim.gates.gate_matrix`` builds it.

        Its refusal (``CIRCUIT_EXPRESSION``: an entry that is not finite) is located at
        ``at`` and, when the call was written otherwise (``text``: ``ctrl @ U`` became
        ``cu``), names the call as written.

        Args:
            name: The stdgate's name.
            params: Its evaluated parameters.
            at: The token an error points at.
            text: The call as written, or None when it is ``name``.

        Returns:
            The ``2^k x 2^k`` matrix.

        Raises:
            CircuitError: The refusal of ``qhubsim.gates.gate_matrix``, located.
        """
        try:
            return gate_matrix(name, params)
        except CircuitError as exc:
            reason = exc.reason if text is None or text == name else f"'{text}': {exc.reason}"
            self.fail(exc.code, at, reason, exc.hint)

    def check_std_arity(self, name_t: Token, nparams: int, nqubits: int) -> None:
        """Check a stdgate call's parameter and qubit counts.

        Args:
            name_t: The gate name's token.
            nparams: The number of parameters given.
            nqubits: The number of qubits given.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` when either count is wrong.
        """
        name = name_t.text
        lo, hi = param_range(name)
        if not lo <= nparams <= hi:
            want = str(lo) if lo == hi else f"{lo} to {hi}"
            self.fail("CIRCUIT_ARITY", name_t,
                      f"gate '{name}' takes {want} parameter(s), got {nparams}")
        if nqubits != STDGATES[name][1]:
            self.fail("CIRCUIT_ARITY", name_t,
                      f"gate '{name}' acts on {STDGATES[name][1]} qubit(s), got {nqubits}")

    def check_custom_arity(self, call_t: Token, g: _GateDef, nparams: int, nqubits: int) -> None:
        """Check a custom gate call's parameter and qubit counts.

        Args:
            call_t: The gate name's token.
            g: The definition.
            nparams: The number of parameters given.
            nqubits: The number of qubits given.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` when either count differs from the
                definition's.
        """
        if nparams != len(g.params):
            self.fail("CIRCUIT_ARITY", call_t, f"gate '{g.name}' takes {len(g.params)} "
                      f"parameter(s) (defined at line {g.line}), got {nparams}")
        if nqubits != len(g.qubits):
            self.fail("CIRCUIT_ARITY", call_t, f"gate '{g.name}' acts on {len(g.qubits)} qubit(s) "
                      f"(defined at line {g.line}), got {nqubits}")

    def emit_builtin(self, name: str, params: list[float], qs: list[int], phase: float,
                     noise: tuple[NoiseAnnotation, ...], at: Token,
                     out: list[Op] | None) -> None:
        """Built-in ``name`` on ``qs`` and the global phase e^{i phase}.

        This is what an inlined body ``{ gphase(phase); name qs; }`` emits: in a gate body
        both go to the body's sink; at top level the Gate carries the noise and the phase
        adds to the global phase, except inside an ``if`` body.

        Args:
            name: The built-in's name.
            params: Its evaluated parameters.
            qs: The qubits.
            phase: The definition's global phase (``builtin_phase``).
            noise: The noise annotations on the call.
            at: The call's token, where errors point.
            out: The op list; None inside a gate body.
        """
        m = self.std_matrix(name, params, at)
        if self.body:
            if phase:
                self.body.sink.add_phase(phase)
            self.body.sink.gate(name, qs, m)
            return
        cast("list[Op]", out).append(Gate(name, cast("tuple[int, ...]", qs), m, noise))
        if phase and not self.if_depth:
            self.global_phase = _add_angle(self.global_phase, phase)

    def resolve_base_gate(self, name_t: Token, is_gphase: bool, params: list[float]) -> _Spec:
        """The base of a modified call: a stdgate, a composed custom gate, or gphase.

        Args:
            name_t: The gate name's token.
            is_gphase: True for ``gphase``.
            params: The call's evaluated parameters.

        Returns:
            The spec the modifiers apply to: ``gphase``; ``std`` for a stdgate, or for a
            definition that is the built-in, with its ``std_phase``; ``matrix`` for any
            other custom gate, composed.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` for a wrong parameter count.
        """
        if is_gphase:
            if len(params) != 1:
                self.fail("CIRCUIT_ARITY", name_t, f"gphase takes 1 parameter, got {len(params)}")
            return _Spec("gphase", 0, phase=params[0])
        name = name_t.text
        g = self.custom_gate(name)
        if g is None:
            nq = STDGATES[name][1]
            self.check_std_arity(name_t, len(params), nq)
            return _Spec("std", nq, name=name, params=list(params))
        self.check_custom_arity(name_t, g, len(params), len(g.qubits))
        phase = self.builtin_phase(g, name_t)
        if phase is not None:          # a definition that is the built-in, with its phase
            return _Spec("std", len(g.qubits), name=name, params=list(params), std_phase=phase)
        m, factors = self.materialise(g, params, name_t)
        return _Spec("matrix", len(g.qubits), matrix=m, factors=factors)

    def apply_modifier(self, g: _Spec, m: _Mod) -> _Spec:
        """Apply one modifier to ``g``.

        ``inv`` and ``pow`` keep a stdgate named where the result is one (``inv @ s`` is
        ``sdg``; ``pow(k)`` scales a rotation's angle where Qiskit's ``Gate.power`` does);
        ``ctrl`` turns a stdgate into its controlled stdgate where there is one; anything
        else becomes a matrix. The ``qk_*`` fields carry the name Qiskit gives the gate
        built so far (the comment on the modifier name rules, above, says why).

        Args:
            g: The gate the modifier applies to.
            m: The modifier.

        Returns:
            The modified gate.

        Raises:
            CircuitError: ``CIRCUIT_EXPRESSION`` for a scaled angle that is not finite;
                ``CIRCUIT_UNSUPPORTED`` for a controlled gate wider than
                ``MAX_MODIFIED_QUBITS``; a refused matrix power, located at the
                modifier.
        """
        if m.kind == "inv" and g.kind == "std" and g.std_phase:
            # e^{i phi} times a stdgate (a redefinition): the stdgate's inverse,
            # named as that is, times e^{-i phi}. pow and ctrl take its matrix, the phase in
            # it, as they take a custom gate's.
            return _with_global_phase(self.apply_modifier(replace(g, std_phase=0.0), m),
                                      -g.std_phase)
        prev: dict[str, Any] = {"qk_name": g.qk_name, "qk_base": g.qk_base,
                                "qk_nctrl": g.qk_nctrl}
        g = replace(g, qk_name="", qk_base="", qk_nctrl=0)
        if m.kind == "inv":
            if g.kind == "gphase":
                return replace(g, phase=-g.phase)
            if g.kind == "std":
                p = g.params
                if g.name in _SELF_INVERSE:
                    return g
                if g.name in _DAGGER:
                    return replace(g, name=_DAGGER[g.name])
                if g.name in _ANGLE_SCALED and len(p) == 1:
                    return replace(g, params=[-p[0]], **prev)
                if g.name == "u2" and len(p) == 2:      # U2Gate.inverse, exactly
                    return replace(g, params=[-p[1] - math.pi, -p[0] + math.pi])
                if ((g.name in ("u", "U", "u3") and len(p) == 3)
                        or (g.name == "cu" and len(p) in (3, 4))):   # U(-t, -l, -f), exactly
                    return replace(g, params=[-p[0], -p[2], -p[1]] + [-x for x in p[3:]], **prev)
                g = _to_matrix(g)
            g = replace(g, matrix=adjoint(cast(np.ndarray, g.matrix)))
            if prev["qk_name"] and prev["qk_base"] in ("rx", "ry", "rz", "p", "unitary"):
                base, nctrl = prev["qk_base"], prev["qk_nctrl"]   # Qiskit's inverse keeps them
                g = replace(g, qk_name=_qk_name_under_controls(base, nctrl, False),
                            qk_base=base, qk_nctrl=nctrl)
            return g
        if m.kind == "pow":
            k = m.exponent

            def finite(v: float) -> float:
                """Pass a scaled angle through, refusing one that is not finite.

                Args:
                    v: The scaled angle.

                Returns:
                    ``v``.

                Raises:
                    CircuitError: ``CIRCUIT_EXPRESSION`` at the ``pow`` when ``v`` is an
                        infinity or NaN.
                """
                if not math.isfinite(v):
                    self.fail("CIRCUIT_EXPRESSION", m.at, "pow: the scaled angle is not a finite "
                              "number (the product overflows)", "reduce the angle modulo 4*pi "
                              "before the pow")
                return v

            if g.kind == "gphase":
                return replace(g, phase=finite(g.phase * k))
            qk_gate = prev["qk_name"] or (
                _QISKIT_ALIAS.get(g.name, g.name) if g.kind == "std" else "")
            qk_result = _QISKIT_POWER_RESULT.get(qk_gate, "unitary")
            base, nctrl = _QISKIT_BASE.get(qk_result, (qk_result, 0))
            named: dict[str, Any] = {"qk_name": qk_result, "qk_base": base, "qk_nctrl": nctrl}
            if g.kind == "std" and not g.std_phase:
                integer_k = math.isfinite(k) and math.floor(k) == k
                if len(g.params) == 1 and (qk_gate in _QISKIT_POWER_SCALED
                                           or (integer_k and g.name in _ANGLE_SCALED)):
                    return replace(g, params=[finite(g.params[0] * k)], **named)
                if g.name in _QISKIT_POWER_PHASE:
                    phase = _QISKIT_POWER_PHASE[g.name]
                    if integer_k and abs(k) > 1 << 16:     # modulo the order, as gates.power
                        k = math.fmod(k, math.tau / abs(phase))
                    return replace(g, name="p", params=[finite(phase * k)], **named)
            g = _to_matrix(g)
            try:
                mat, factors = power_with_factors(cast(np.ndarray, g.matrix), k, g.factors)
            except CircuitError as exc:
                self.fail(exc.code, m.at, exc.reason, exc.hint)
            return replace(g, matrix=mat, factors=factors, **named)
        # ctrl / negctrl
        neg = m.kind == "negctrl"
        if g.nq + m.n_ctrl > MAX_MODIFIED_QUBITS:
            self.fail("CIRCUIT_UNSUPPORTED", m.at, f"the controlled gate would act on "
                      f"{g.nq + m.n_ctrl} qubits; a modifier-built gate is limited to "
                      f"{MAX_MODIFIED_QUBITS}", "decompose the multi-controlled gate, or define it "
                      "with `gate` over fewer qubits")
        base, nctrl = "", 0
        if not neg:
            if prev["qk_base"]:
                base, nctrl = prev["qk_base"], prev["qk_nctrl"] + m.n_ctrl
            elif g.kind == "std":
                b, b_nctrl = _QISKIT_BASE.get(g.name, (g.name, 0))
                base, nctrl = b, b_nctrl + m.n_ctrl
        named = {
            "qk_name": _qk_name_under_controls(base, nctrl, nctrl > m.n_ctrl) if base else "",
            "qk_base": base, "qk_nctrl": nctrl}
        if not neg and m.n_ctrl > 1 and g.kind == "std" and not g.std_phase:
            h = g                            # ctrl(n) @ g == ctrl @ ... @ ctrl @ g
            for _ in range(m.n_ctrl):
                c = _controlled_std_name(h)
                if c is None:
                    break
                h = replace(h, name=c, nq=h.nq + 1)
            else:
                return replace(h, **named)
        if not neg and m.n_ctrl == 1:
            if g.kind == "gphase":           # ctrl @ gphase(γ) = p(γ)
                return _Spec("std", 1, name="p", params=[g.phase])
            if g.kind == "std" and not g.std_phase:
                c = _controlled_std_name(g)
                if c is not None:
                    return replace(g, name=c, nq=g.nq + 1, **named)
        g = _to_matrix(g)
        return replace(g, matrix=controlled(cast(np.ndarray, g.matrix), m.n_ctrl,
                                            [neg] * m.n_ctrl),
                       nq=g.nq + m.n_ctrl, **named)

    def emit_spec(self, spec: _Spec, qs: list[int], noise: tuple[NoiseAnnotation, ...],
                  name_t: Token, text: str, out: list[Op] | None) -> None:
        """Emit the gate a modified call built, on ``qs``.

        A ``gphase`` spec adds its phase: to the body's sink in a gate body, to the global
        phase at top level, nowhere inside an ``if`` body. Any other spec is one gate,
        named after the stdgate it is or, for a matrix, after the call as written; a
        ``std_phase`` goes along as a global phase.

        Args:
            spec: The gate the modifiers built.
            qs: The qubits.
            noise: The noise annotations on the call.
            name_t: The gate name's token, where errors point.
            text: The call as written (``"ctrl(2) @ inv @ ry"``).
            out: The op list; None inside a gate body.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` for a wrong qubit count,
                ``CIRCUIT_DUPLICATE_QUBIT`` for a repeated qubit, ``CIRCUIT_NOISE``
                for an annotation on a gate that acts on no qubit.
        """
        if len(qs) != spec.nq:
            self.fail("CIRCUIT_ARITY", name_t,
                      f"'{text}' acts on {spec.nq} qubit(s), got {len(qs)}")
        self.check_distinct(qs, name_t, f"'{text}'")
        if spec.kind == "gphase":
            if noise:
                self.fail("CIRCUIT_NOISE", name_t, f"a @noise annotation on '{text}', which acts "
                          "on no qubit", "put the annotation on a gate that acts on qubits")
            if self.body:
                self.body.sink.add_phase(spec.phase)
            elif not self.if_depth:
                self.global_phase = _add_angle(self.global_phase, spec.phase)
            return
        if spec.kind == "std":
            name, m = spec.name, self.std_matrix(spec.name, spec.params, name_t, text)
        else:
            name, m = text, cast(np.ndarray, spec.matrix)
        if self.body:
            if spec.std_phase:             # a redefinition's phase: a factor of the body
                self.body.sink.add_phase(spec.std_phase)
            self.body.sink.gate(name, qs, m, spec.factors if spec.kind == "matrix" else 1)
        else:
            cast("list[Op]", out).append(Gate(name, cast("tuple[int, ...]", qs), m, noise))
            if spec.std_phase and not self.if_depth:
                self.global_phase = _add_angle(self.global_phase, spec.std_phase)

    # ---- custom gates ---------------------------------------------------------------------
    def check_gate_width(self, g: _GateDef, call_t: Token) -> None:
        """Refuse a custom gate wider than ``MAX_MODIFIED_QUBITS``.

        Args:
            g: The definition.
            call_t: The call's token, where the error points.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` for a gate on more than
                ``MAX_MODIFIED_QUBITS`` qubits.
        """
        if len(g.qubits) > MAX_MODIFIED_QUBITS:
            self.fail("CIRCUIT_ARITY", call_t, f"gate '{g.name}' acts on {len(g.qubits)} qubits "
                      f"(defined at line {g.line}); a gate acts on 1 to {MAX_MODIFIED_QUBITS} "
                      "qubits", "split the gate into narrower ones")

    def emit_custom_call(self, call_t: Token, g: _GateDef, params: list[float], qs: list[int],
                         noise: tuple[NoiseAnnotation, ...], out: list[Op]) -> None:
        """An unmodified call outside a gate body: inlined, or one composed Gate.

        A call without noise is inlined through an ``_InlineSink``, its body's phase
        added to the global phase (except inside an ``if`` body). A call with noise, or
        one whose expansion passes ``MAX_INLINE_EXPANSION`` gates, is one Gate holding
        the composed matrix (``materialise``); the definition remembers the latter
        (``_GateDef.too_large``), so its later calls are not walked.

        Args:
            call_t: The call's token.
            g: The definition.
            params: The call's evaluated parameters.
            qs: The call-site qubits, one per formal qubit.
            noise: The noise annotations on the call.
            out: The op list.
        """
        self.check_gate_width(g, call_t)
        if not noise and not g.too_large:
            mark = len(out)
            sink = _InlineSink(out)
            try:
                self.walk_body(g, params, dict(zip(g.qubits, qs)), sink, call_t)
            except _InlineTooLarge:
                del out[mark:]
                g.too_large = True
            else:
                self.count_ops(sink.count, call_t)
                if not self.if_depth:
                    self.global_phase = _add_angle(self.global_phase, sink.phase)
                return
        out.append(Gate(g.name, cast("tuple[int, ...]", qs),
                        self.materialise(g, params, call_t)[0], noise))

    def compose_custom_call(self, call_t: Token, g: _GateDef, params: list[float],
                            qs: list[int]) -> None:
        """An unmodified call inside a gate body.

        Into an inlining walk the call is inlined; into a composing one it is composed as
        its (memoised) matrix.

        Args:
            call_t: The call's token.
            g: The definition.
            params: The call's evaluated parameters.
            qs: The qubits the formal qubits are bound to.
        """
        sink = cast(_Body, self.body).sink     # called inside a gate body only
        if isinstance(sink, _InlineSink):
            self.check_gate_width(g, call_t)
            before = sink.count
            self.walk_body(g, params, dict(zip(g.qubits, qs)), sink, call_t)
            if sink.count == before:
                sink.add_one()
        else:
            sink.gate(g.name, qs, *self.materialise(g, params, call_t))

    def materialise(self, g: _GateDef, params: list[float],
                    call_t: Token) -> tuple[np.ndarray, int]:
        """The ``2^k x 2^k`` matrix of ``g`` with ``params``, and its rounded-factor count.

        Formal qubit i is bit i of the matrix. The count is the number of rounded factors
        the matrix was composed of (the sum over the body's gates, an exact one none, a
        phase one; ``qhubsim.gates.power_with_factors``), at least 1. The two are
        memoised together by the gate and the exact parameter values: one key composes one
        way, so a hit has the count a fresh composition would. A hit is taken only while
        the expansion depth it stands for stays within ``MAX_GATE_EXPANSION_DEPTH``.
        A call from outside a composition starts a fresh ``MAX_COMPOSITION_WORK``
        budget; the memo is emptied before it would pass ``MAX_GATE_MEMO_BYTES``.

        Args:
            g: The definition.
            params: The evaluated parameters.
            call_t: The call's token, where errors point.

        Returns:
            ``(matrix, factors)``: the read-only complex128 matrix, shared by the memo and
            the Gates built from it, and its rounded-factor count.

        Raises:
            CircuitError: ``CIRCUIT_ARITY`` for a gate wider than
                ``MAX_MODIFIED_QUBITS``; ``CIRCUIT_GATE_DEFINITION`` for a gate that
                calls itself, an expansion deeper than ``MAX_GATE_EXPANSION_DEPTH`` or
                a composition past ``MAX_COMPOSITION_WORK``; the errors of the body.
        """
        self.check_gate_width(g, call_t)
        if not (self.body and isinstance(self.body.sink, _Accumulator)):
            self.work, self.work_call = 0, call_t     # a fresh budget per call from the circuit
        key = (g.name, tuple(float(p).hex() for p in params))
        hit = self.memo.get(key)
        if hit is not None:
            reach = len(self.expanding) + self.heights[g.name]
            if reach <= MAX_GATE_EXPANSION_DEPTH:
                self.deepest = max(self.deepest, reach)
                return hit
        acc = _Accumulator(len(g.qubits), self)
        base, outer = len(self.expanding), self.deepest
        self.deepest = base
        self.walk_body(g, params, {q: i for i, q in enumerate(g.qubits)}, acc, call_t)
        self.heights[g.name] = self.deepest - base
        self.deepest = max(outer, self.deepest)
        m = acc.total
        m.flags.writeable = False         # shared by the memo and its Gates (ir.frozen_matrix)
        composed = (m, max(acc.factors, 1))
        self.remember(key, composed)
        return composed

    def remember(self, key: tuple[object, ...], composed: tuple[np.ndarray, int]) -> None:
        """Store a matrix in ``memo``, emptied first if it would pass its byte limit.

        Args:
            key: The gate's key (``memo``).
            composed: The read-only matrix and its rounded-factor count.
        """
        nbytes = composed[0].nbytes
        if self.memo_bytes + nbytes > MAX_GATE_MEMO_BYTES:
            self.memo.clear()
            self.memo_bytes = 0
        if key not in self.memo:
            self.memo[key] = composed
            self.memo_bytes += nbytes

    def charge(self, work: int) -> None:
        """Charge one composition step to the current call's budget.

        A step counts at least ``MIN_COMPOSITION_CHARGE``.

        Args:
            work: The complex multiply-adds of the step.

        Raises:
            CircuitError: ``CIRCUIT_GATE_DEFINITION`` at the call being composed when the
                budget passes ``MAX_COMPOSITION_WORK``.
        """
        self.work += max(work, MIN_COMPOSITION_CHARGE)
        if self.work > MAX_COMPOSITION_WORK:
            # charged only while materialise composes a body: both are set
            work_call, body = cast(Token, self.work_call), cast(_Body, self.body)
            self.fail("CIRCUIT_GATE_DEFINITION", work_call, f"composing gate "
                      f"'{work_call.text}' into its matrix exceeds {MAX_COMPOSITION_WORK} "
                      "complex multiply-adds (reached in the body of gate "
                      f"'{body.gate.name}')",
                      "a gate call composes its whole expansion into one matrix, reusing a "
                      "sub-gate only when it is called with the same parameters; call the parts "
                      "as separate top-level gates instead")

    def walk_body(self, g: _GateDef, params: list[float], qenv: dict[str, int],
                  sink: _InlineSink | _Accumulator, call_t: Token) -> None:
        """Parse ``g``'s body as the token stream, its formals bound, its gates to ``sink``.

        The parser's tokens, position and body are swapped for the body's during the walk
        and restored after it, also when it fails.

        Args:
            g: The definition.
            params: The evaluated parameters, bound to the formal parameters in order.
            qenv: The formal qubits' bindings: call-site qubits for an inlining walk, bits
                of the composed matrix for a composing one.
            sink: Where the body's gates and phases go.
            call_t: The call's token, where a recursion or depth error points.

        Raises:
            CircuitError: ``CIRCUIT_GATE_DEFINITION`` for a gate that calls itself or an
                expansion deeper than ``MAX_GATE_EXPANSION_DEPTH``.
        """
        if g.name in self.expanding:
            chain = " -> ".join([*self.expanding, g.name])
            self.fail("CIRCUIT_GATE_DEFINITION", call_t, f"gate '{g.name}' is defined in terms "
                      f"of itself ({chain})",
                      "a gate body may only call gates that do not call it back")
        if len(self.expanding) >= MAX_GATE_EXPANSION_DEPTH:
            self.fail("CIRCUIT_GATE_DEFINITION", call_t, f"expanding gate '{g.name}' nests custom "
                      f"gates more than {MAX_GATE_EXPANSION_DEPTH} deep")
        self.expanding.append(g.name)
        self.deepest = max(self.deepest, len(self.expanding))
        saved = (self.toks, self.pos, self.body)
        self.toks, self.pos = g.body, 0
        self.body = _Body(g, dict(zip(g.params, params)), qenv, sink)
        try:
            while not self.at_eof():
                self.parse_body_op()
        finally:
            self.toks, self.pos, self.body = saved
            self.expanding.pop()

    def parse_body_op(self) -> None:
        """One statement of a gate body: a gate call (modifiers allowed), gphase, barrier.

        Raises:
            CircuitError: ``CIRCUIT_NOISE`` for an annotation in the body;
                ``CIRCUIT_GATE_DEFINITION`` (or the error of ``reject_unsupported``)
                for any other statement.
        """
        t = self.peek()
        g = cast(_Body, self.body).gate        # walk_body has set it
        if t.is_keyword("barrier"):
            self.parse_barrier(None)
        elif t.is_keyword("gphase"):
            self.parse_gphase(None)
        elif t.kind == KEYWORD and t.text in _MODIFIERS:
            self.parse_gate_call(None, (), self.parse_modifier_chain())
        elif t.kind == IDENT:
            self.parse_gate_call(None, (), [])
        elif t.kind == ANNOTATION:
            self.fail("CIRCUIT_NOISE", t, "@noise annotations are not allowed inside the body "
                      f"of gate '{g.name}'",
                      f"attach the channel to the gate call that uses '{g.name}'")
        else:
            self.reject_unsupported(t)
            self.fail("CIRCUIT_GATE_DEFINITION", t, f"the body of gate '{g.name}' may contain gate "
                      f"calls, gphase and barriers only, found {t.describe()}")


def parse(text: str, filename: str | None = None) -> Circuit:
    """Parse OpenQASM 3 text into a circuit.

    Registers are flattened into global qubit and classical-bit indices in declaration
    order. Parsing does not run the circuit or check every requirement for execution;
    ``qhubsim.engine.run`` validates the circuit before running it.

    Args:
        text: OpenQASM 3 source text in the dialect described in ``docs/qasm3.md``.
        filename: File label used in error locations. Defaults to ``None``, which uses
            ``<string>``; an empty string also uses ``<string>``. No file is read.

    Returns:
        A ``qhubsim.ir.Circuit`` marked as parser-built. Static circuits retain only
            the last measurement writing to each classical bit.

    Raises:
        CircuitError: The first parsing error, with a ``file:line:column`` location
            when available.
        UsageError: ``USAGE_BAD_VALUE`` if ``text`` is not a string.
        ResourceError: ``RESOURCE_LIMIT`` if the circuit expands to more than
            ``MAX_CIRCUIT_OPS`` operations or parsing reaches the interpreter's
            recursion limit.
    """
    if not isinstance(text, str):
        raise UsageError("USAGE_BAD_VALUE", f"parse() takes the OpenQASM source as a str, "
                         f"got {type(text).__name__}")
    try:
        with deep_recursion():
            return _Parser(tokenize(text, filename), filename).run()
    except RecursionError:
        raise ResourceError("RESOURCE_LIMIT", "the circuit nests deeper than the parser's "
                            "recursion limit", "flatten nested gate definitions, if bodies or "
                            "expressions") from None


__all__ = ["MAX_CIRCUIT_OPS", "MAX_GATE_EXPANSION_DEPTH", "MAX_IF_NESTING", "MAX_INLINE_EXPANSION",
           "MAX_MODIFIED_QUBITS", "MAX_REGISTER_TOTAL", "REDEFINABLE", "STDGATES_INC", "parse"]
