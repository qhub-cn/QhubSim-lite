# SPDX-License-Identifier: Apache-2.0
"""Semantic validation of a Circuit before any run.

``validate`` holds a circuit to the rules an engine relies on, whether it was parsed
or built by hand; the parser already enforces most of them with source locations, so on a
parsed circuit the checks that usually fire are those of the ``@noise`` annotations (whose
errors carry the annotation's location). What an engine may assume afterwards:

* ``num_qubits >= 1``, and for a counts run ``num_clbits >= 1`` and at least one
  measurement (inside an ``if`` body counts);
* every qubit index is in ``[0, num_qubits)`` and every clbit index in
  ``[0, num_clbits)``; no gate or barrier lists a qubit twice; a gate acts on 1 to
  ``MAX_GATE_ARITY`` qubits;
* a gate's matrix is finite and unitary within ``UNITARY_TOL`` (probed once per
  distinct matrix of a hand-built circuit, and hashed once per array, not per gate that
  shares it; a parsed circuit's are unitary by construction,
  ``qhubsim.ir.mark_parsed``);
* an ``if`` nests at most ``qhubsim.ir.MAX_IF_NESTING`` deep in the bodies of
  enclosing ones, as the parser allows;
* an ``if`` condition tests distinct, declared bits against a value no wider than them;
* every ``@noise`` annotation is a known channel with valid arguments, as wide as its op
  (a Measure: one qubit);
* a static circuit (``not circuit.is_dynamic``) measures each qubit at most once and
  writes each clbit at most once (the parser already dropped overwritten writes);
* the global phase is a finite number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from typing import TypeAlias

import numpy as np

from qhubsim.errors import CircuitError, InternalError
from qhubsim.ir import (
    MAX_IF_NESTING,
    Barrier,
    Circuit,
    Condition,
    Gate,
    IfElse,
    Measure,
    Reset,
    else_chain,
    is_parsed,
)
from qhubsim.noise import check_annotations

MAX_GATE_ARITY = 10
"""Widest gate an engine applies."""

UNITARY_TOL = 1e-6
"""How far from unitary a hand-built gate's matrix U may be: ``|U^H U v - v| <= UNITARY_TOL``
for each of two fixed unit probe vectors v (Freivalds' check: two matrix-vector products,
O(4^k) for k qubits, where U^H U costs O(8^k)). A matrix written to 7 digits passes, one
written to 4 (``0.7071``) does not; a matrix off unitary in a direction both probes miss,
which random probes make unlikely, is not caught."""

_PROBES = 2
"""How many probe vectors ``UNITARY_TOL``'s check multiplies each matrix with."""

_BufferRef: TypeAlias = tuple[int, tuple[int, ...], tuple[int, ...]]
"""The buffer an array reads: its data address, its shape and its strides."""


@cache
def _probes(dim: int) -> np.ndarray:
    """Make the fixed probe vectors of the unitarity check for one matrix size.

    The vectors are seeded by ``dim`` alone, so every run probes a matrix of that size with
    the same vectors; the result is cached per ``dim``.

    Args:
        dim: The vector length, the matrix's side ``2**k``.

    Returns:
        A read-only complex128 array of shape ``(dim, _PROBES)``: ``_PROBES`` complex
            Gaussian unit vectors, as columns.
    """
    rng = np.random.default_rng(0x5EED + dim)
    v = rng.standard_normal((dim, _PROBES)) + 1j * rng.standard_normal((dim, _PROBES))
    v /= np.linalg.norm(v, axis=0)
    v.flags.writeable = False
    return v


def _content_key(m: np.ndarray) -> bytes:
    """Key a gate matrix by its content.

    The shape and dtype need not be part of the key: the byte length fixes them, a square
    complex128 matrix.

    Args:
        m: A gate's complex128 matrix.

    Returns:
        The matrix's bytes, which two arrays of the same content share.
    """
    return m.tobytes()


def _check_unitary(op: Gate, seen: set[bytes], held: dict[_BufferRef, np.ndarray]) -> None:
    """Refuse a gate whose matrix is not finite or not unitary within ``UNITARY_TOL``.

    ``held`` maps the buffer an already checked matrix reads (address, shape, strides) to
    that matrix, which it keeps alive so the address cannot be reused while ``validate``
    runs; a gate's matrix is read-only (``qhubsim.ir.frozen_matrix``), so the
    same buffer is the same content and is not hashed again. ``seen`` holds the content
    (bytes) of every matrix checked, for distinct arrays of equal content.

    Args:
        op: The gate whose matrix is checked.
        seen: The content keys (``_content_key``) of the matrices checked so far;
            updated.
        held: The buffers checked so far, each mapped to its matrix; updated.

    Raises:
        CircuitError: If an entry of the matrix is not finite (``CIRCUIT_EXPRESSION``), or
            the matrix is not unitary within ``UNITARY_TOL``
            (``CIRCUIT_GATE_DEFINITION``).
    """
    m = op.matrix
    ref = (m.__array_interface__["data"][0], m.shape, m.strides)
    if ref in held:
        return
    key = _content_key(m)
    if key in seen:
        held[ref] = m
        return
    if not np.isfinite(m).all():
        raise _fail("CIRCUIT_EXPRESSION", f"{_describe(op)}: its matrix has an entry that is "
                    "not a finite number")
    v = _probes(m.shape[0])
    off = float(np.linalg.norm(m.conj().T @ (m @ v) - v, axis=0).max())
    if not off <= UNITARY_TOL:
        raise _fail("CIRCUIT_GATE_DEFINITION", f"{_describe(op)}: its matrix is not unitary "
                    f"(|U^H U v - v| = {off:.3g} for a unit probe vector v, more than "
                    f"{UNITARY_TOL:g})", "a gate's matrix must be unitary, U^H U = I; a "
                    "channel is an @noise annotation on a gate, not a gate")
    seen.add(key)
    held[ref] = m


def _fail(code: str, reason: str, hint: str | None = None) -> CircuitError:
    """Build the error of a failed check, for the caller to raise.

    The IR holds no source positions, so the error has no location.

    Args:
        code: A ``CIRCUIT_*`` code of ``qhubsim.errors.CODES``.
        reason: What is wrong, naming the op and the offending value.
        hint: What to do about it; None takes the code's default.

    Returns:
        A new ``qhubsim.errors.CircuitError``.
    """
    return CircuitError(code, reason, hint)


def _describe(op: object) -> str:
    """Name an op for an error message.

    Args:
        op: An IR op.

    Returns:
        ``"gate 'cx' on qubits [0, 1]"`` for a gate, the lower-case class name and its
            qubits for another op (``"measure on qubit [2]"``), and that name alone for an
            op without qubits (``"ifelse"``).
    """
    head = f"gate '{op.name}'" if isinstance(op, Gate) else type(op).__name__.lower()
    qubits = op.qubits if isinstance(op, (Gate, Barrier)) else (
        (op.qubit,) if isinstance(op, (Measure, Reset)) else ())
    if not qubits:
        return head
    return f"{head} on qubit{'s' if len(qubits) > 1 else ''} [{', '.join(map(str, qubits))}]"


def _check_qubits(op: object, qubits: Sequence[int], n: int) -> None:
    """Refuse an op whose qubits are out of range or not distinct.

    Every index is checked for range before any for duplicates.

    Args:
        op: The op, for the message.
        qubits: The qubits it acts on.
        n: The circuit's qubit count.

    Raises:
        CircuitError: If a qubit is outside ``[0, n)`` (``CIRCUIT_INDEX_RANGE``) or
            appears twice (``CIRCUIT_DUPLICATE_QUBIT``).
    """
    for q in qubits:
        if not 0 <= q < n:
            raise _fail("CIRCUIT_INDEX_RANGE", f"{_describe(op)}: qubit index {q} is outside the "
                        f"circuit's {n} qubit(s) [0, {n - 1}]")
    seen: set[int] = set()
    for q in qubits:
        if q in seen:
            raise _fail("CIRCUIT_DUPLICATE_QUBIT", f"{_describe(op)}: qubit {q} appears more than "
                        "once in one operation", "an operation's qubits must be distinct; check "
                        "register broadcasts such as `cx q[0], q`")
        seen.add(q)


def _check_condition(cond: Condition, c: int) -> None:
    """Refuse an ``if`` condition that does not test distinct, declared bits.

    Args:
        cond: The condition.
        c: The circuit's clbit count.

    Raises:
        CircuitError: ``CIRCUIT_CONDITION`` if the condition reads no bit, a bit outside
            ``[0, c)`` or a bit twice, or compares with a value that is negative or wider
            than the bits it tests.
    """
    if not cond.bits:
        raise _fail("CIRCUIT_CONDITION", "if: the condition addresses no classical bit")
    seen: set[int] = set()
    for b in cond.bits:
        if not 0 <= b < c:
            raise _fail("CIRCUIT_CONDITION", f"if: the condition reads classical bit {b} but the "
                        f"circuit declares {c} bit(s) [0, {c - 1}]")
        if b in seen:
            raise _fail("CIRCUIT_CONDITION", f"if: the condition lists classical bit {b} twice")
        seen.add(b)
    if cond.value < 0 or cond.value.bit_length() > len(cond.bits):
        raise _fail("CIRCUIT_CONDITION", f"if: the comparison value {cond.value} does not fit the "
                    f"{len(cond.bits)} bit(s) the condition tests")


def validate(circuit: Circuit, *, for_counts: bool = True) -> None:
    """Check ``circuit`` against the rules an engine relies on (the module docstring's list).

    The qubit and clbit counts and the global phase are checked first, then the ops in
    program order, ``if`` bodies included, and last whether a counts run measures anything;
    the first violation raises.

    Args:
        circuit: The circuit, parsed or built by hand.
        for_counts: A counts run (the default) also needs a classical bit and a
            measurement; False for a state-vector-only run, which needs neither.

    Raises:
        CircuitError: ``CIRCUIT_EMPTY``, ``CIRCUIT_INDEX_RANGE``,
            ``CIRCUIT_DUPLICATE_QUBIT``, ``CIRCUIT_ARITY``, ``CIRCUIT_MEASURE``,
            ``CIRCUIT_CONDITION``, ``CIRCUIT_NOISE``, ``CIRCUIT_EXPRESSION`` for a global
            phase or a gate matrix entry that is not finite, ``CIRCUIT_GATE_DEFINITION``
            for a gate matrix that is not unitary, ``CIRCUIT_UNSUPPORTED`` for an ``if``
            nested deeper than ``qhubsim.ir.MAX_IF_NESTING``. A noise error
            carries the annotation's ``loc``; the IR holds no other source positions.
        InternalError: If an op is of a type the IR does not define
            (``INTERNAL_INVARIANT``).
    """
    n, c = circuit.num_qubits, circuit.num_clbits
    if n < 1:
        raise _fail("CIRCUIT_EMPTY", f"the circuit declares no qubits (num_qubits={n})",
                    "declare a register, e.g. `qubit[3] q;`")
    if for_counts and c < 1:
        raise _fail("CIRCUIT_EMPTY", f"the circuit declares no classical bits (num_clbits={c})",
                    "declare a register, e.g. `bit[3] c;`, and measure into it")
    if not math.isfinite(circuit.global_phase):
        raise _fail("CIRCUIT_EXPRESSION", f"the circuit's global phase {circuit.global_phase} "
                    "is not a finite number", "give the global phase in radians, reduced "
                    "modulo 2*pi")
    static = not circuit.is_dynamic
    measured: set[int] = set()
    written: set[int] = set()
    n_measure = 0
    probe = not is_parsed(circuit)
    unitary: set[bytes] = set()
    held: dict[_BufferRef, np.ndarray] = {}

    def walk(ops: Sequence[object], depth: int) -> None:
        """Check ``ops`` and, recursively, the bodies of their ``if``s.

        An else-if chain is walked in a loop (``qhubsim.ir.else_chain``), so
        only true nesting recurses, and the depth is checked before recursing: a nesting
        too deep raises ``CIRCUIT_UNSUPPORTED``, never ``RecursionError``.

        Args:
            ops: The ops of one body, the circuit's top level included.
            depth: How many ``if`` bodies enclose ``ops``; 0 at the top level.

        Raises:
            CircuitError: On the first op that breaks a rule (``validate``).
            InternalError: If an op is of a type the IR does not define
                (``INTERNAL_INVARIANT``).
        """
        nonlocal n_measure
        for op in ops:
            if isinstance(op, Gate):
                k = len(op.qubits)
                if not 1 <= k <= MAX_GATE_ARITY:
                    raise _fail("CIRCUIT_ARITY", f"{_describe(op)}: a gate acts on 1 to "
                                f"{MAX_GATE_ARITY} qubits, not {k}")
                _check_qubits(op, op.qubits, n)
                if probe:
                    _check_unitary(op, unitary, held)
                check_annotations(op.noise, k)
            elif isinstance(op, Measure):
                n_measure += 1
                _check_qubits(op, (op.qubit,), n)
                if not 0 <= op.clbit < c:
                    raise _fail("CIRCUIT_INDEX_RANGE", f"{_describe(op)}: classical bit index "
                                f"{op.clbit} is outside the circuit's {c} bit(s) [0, {c - 1}]")
                if static:
                    if op.qubit in measured:
                        raise _fail("CIRCUIT_MEASURE", f"qubit {op.qubit} is measured more than "
                                    "once in a static circuit")
                    if op.clbit in written:
                        raise _fail("CIRCUIT_MEASURE", f"classical bit {op.clbit} is written by "
                                    "more than one measure in a static circuit",
                                    "each classical bit can receive one measurement; use another "
                                    "bit or `if`/feedback")
                    measured.add(op.qubit)
                    written.add(op.clbit)
                check_annotations(op.noise, 1)
            elif isinstance(op, Reset):
                _check_qubits(op, (op.qubit,), n)
            elif isinstance(op, Barrier):
                _check_qubits(op, op.qubits, n)
            elif isinstance(op, IfElse):
                if depth >= MAX_IF_NESTING:   # before recursing: no RecursionError
                    raise _fail("CIRCUIT_UNSUPPORTED", f"an IfElse is nested {depth + 1} deep "
                                "in the bodies of enclosing ones; at most "
                                f"{MAX_IF_NESTING} levels are accepted, as the parser accepts",
                                "flatten the nesting: test a register against a value, or "
                                "chain the branches as an else-if chain (an IfElse alone in "
                                "else_ops), which does not nest")
                chain = else_chain(op)         # a loop over an else-if chain, not recursion
                for link in chain:
                    _check_condition(link.cond, c)
                    walk(link.then_ops, depth + 1)
                walk(chain[-1].else_ops, depth + 1)
            else:
                raise InternalError("INTERNAL_INVARIANT", f"validate: {type(op).__name__} is not "
                                    "an op of qhubsim.ir")

    walk(circuit.ops, 0)
    if for_counts and n_measure == 0:
        raise _fail("CIRCUIT_EMPTY", "the circuit has no measurement; QhubSim-lite reports "
                    "counts, so at least one qubit must be measured", "add `c = measure q;` (or "
                    "`measure q[i] -> c[j];`) at the end of the circuit")


__all__ = ["MAX_GATE_ARITY", "UNITARY_TOL", "validate"]
