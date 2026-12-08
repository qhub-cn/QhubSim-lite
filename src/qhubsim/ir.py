# SPDX-License-Identifier: Apache-2.0
"""The intermediate representation: what the parser produces and the engine runs.

A ``Circuit`` is a tuple of ops over one global qubit index space and one global clbit
index space (multi-register declarations flatten in declaration order). An op is one of:

* ``Gate``: a unitary given by its dense matrix; index bit i of the matrix is ``qubits[i]``
  (LSB first).
* ``Measure``: one qubit into one clbit.
* ``Reset``: collapse one qubit and return it to |0>.
* ``Barrier``: a fence for fusion; no effect on the state.
* ``IfElse``: classical feedback, ``then_ops`` when ``cond`` holds, else ``else_ops``;
  nests. The structured node suits the row-batch engine, which applies a branch to the rows
  whose classical bits satisfy the condition.

``noise`` on a Gate or Measure is the tuple of ``@noise.*`` annotations attached to it
(their type is ``qhubsim.noise``'s); empty for a noiseless op.

Every class is a frozen dataclass. Those that hold an array, or may (Gate its matrix,
Measure its noise annotations, IfElse and Circuit their ops), compare and hash by identity
(``eq=False``): a NumPy array has no truth value under ``==`` and is unhashable. Condition,
Reset and Barrier hold integers only and compare by value. Constructors normalise sequences
to tuples and a matrix to a read-only complex128 ndarray. A gate matrix that is not an
array of numbers, or of the wrong shape, raises
``qhubsim.errors.CircuitError`` (a hand-built gate's mistake); a condition
relation outside ``RELATIONS`` raises ``qhubsim.errors.InternalError``. The
other checks a user can trigger are the validator's (with source locations, the parser's).
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from qhubsim.errors import CircuitError, InternalError

if TYPE_CHECKING:
    from qhubsim.noise import NoiseAnnotation

RELATIONS = ("==", "!=", "<", "<=", ">", ">=")
"""The comparison operators a ``Condition`` takes."""

MAX_IF_NESTING = 256
"""Deepest nesting of an ``IfElse`` in the bodies of enclosing ones: the parser refuses
an ``if`` nested deeper (``qasm3.parser``), the validator a hand-built circuit."""


def _set(obj: object, name: str, value: object) -> None:
    """Set a field of a frozen dataclass from its ``__post_init__``, to normalise it.

    Args:
        obj: The dataclass instance being built.
        name: The field's name.
        value: Its normalised value.
    """
    object.__setattr__(obj, name, value)  # normalising a frozen dataclass's field


def frozen_matrix(value: object) -> np.ndarray:
    """Return ``value`` as a read-only complex128 array, copying only when needed.

    A read-only complex128 array comes back as a read-only view (no copy); anything else as
    a read-only copy. A copy cannot change afterwards. A view is only as fixed as what it
    views: a read-only view of a writable array still changes when that array is written.
    The arrays given here read-only are made read-only by their builders
    (``qhubsim.gates``, the parser's composed matrices, fusion's blocks) and
    nothing keeps a writable handle on them; a caller that passes a read-only view of an
    array it still writes must pass a copy instead.

    A ``value`` NumPy cannot convert to complex128 raises NumPy's ``TypeError`` or
    ``ValueError``, which ``Gate`` reports as ``CIRCUIT_GATE_DEFINITION``.

    Args:
        value: An array or nested sequence of numbers.

    Returns:
        A read-only complex128 ndarray of ``value``'s shape.
    """
    a: np.ndarray = np.asarray(value, dtype=np.complex128)
    a = a.view() if not a.flags.writeable else a.copy()
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class Gate:
    """A unitary operation represented by a dense matrix.

    The matrix defines the operation; ``name`` is a label. Construction checks the
    matrix's numeric type and shape. ``validate`` checks unitarity for hand-built
    circuits before execution.

    Writable matrices are copied. An already read-only complex128 array is shared
    through a read-only view; pass a copy if another writable view can change its data.

    Attributes:
        name: Label used in diagnostics and metadata.
        qubits: Qubit indices, stored as a tuple of integers. Matrix index bit i
            corresponds to ``qubits[i]``, least significant bit first.
        matrix: Read-only complex128 array of shape ``(2**k, 2**k)``, where
            ``k = len(qubits)``.
        noise: Noise annotations applied in order after the gate, on its qubits.
            Stored as a tuple; defaults to ``()``.

    Raises:
        CircuitError: ``CIRCUIT_GATE_DEFINITION`` if the matrix cannot be converted
            to complex numbers; ``CIRCUIT_ARITY`` if its shape is wrong.
    """

    name: str
    qubits: tuple[int, ...]
    matrix: np.ndarray
    noise: tuple[NoiseAnnotation, ...] = ()

    def __post_init__(self) -> None:
        qubits = tuple(int(q) for q in self.qubits)
        try:
            matrix = frozen_matrix(self.matrix)
        except (TypeError, ValueError) as exc:
            raise CircuitError("CIRCUIT_GATE_DEFINITION", f"gate {self.name!r}: its matrix is "
                               f"not an array of complex numbers ({exc})") from None
        dim = 1 << len(qubits)
        if matrix.shape != (dim, dim):
            raise CircuitError(
                "CIRCUIT_ARITY",
                f"gate {self.name!r} on {len(qubits)} qubit(s) needs a {dim}x{dim} matrix, "
                f"got shape {matrix.shape}",
                hint="a gate on k qubits takes a 2^k x 2^k unitary whose index bit i is "
                     "qubits[i]")
        _set(self, "qubits", qubits)
        _set(self, "matrix", matrix)
        _set(self, "noise", tuple(self.noise))


@dataclass(frozen=True, eq=False)
class Measure:
    """Measure one qubit in the computational basis and write a classical bit.

    The measurement replaces the classical bit's previous value.

    Attributes:
        qubit: Index of the measured qubit, stored as an integer.
        clbit: Index of the classical bit receiving the outcome, stored as an integer.
        noise: One-qubit noise annotations applied in order before measurement.
            Stored as a tuple; defaults to ``()``.
    """

    qubit: int
    clbit: int
    noise: tuple[NoiseAnnotation, ...] = ()

    def __post_init__(self) -> None:
        _set(self, "qubit", int(self.qubit))
        _set(self, "clbit", int(self.clbit))
        _set(self, "noise", tuple(self.noise))


@dataclass(frozen=True)
class Reset:
    """Collapse a qubit and return it to the zero state.

    Any reset makes the circuit dynamic.

    Attributes:
        qubit: Index of the qubit to reset, stored as an integer.
    """

    qubit: int

    def __post_init__(self) -> None:
        _set(self, "qubit", int(self.qubit))


@dataclass(frozen=True)
class Barrier:
    """End a fusion block without changing the quantum state.

    ``qhubsim.fusion.fuse`` ends the current block at every barrier, regardless
    of which qubits it names. Gates are not moved across it.

    Attributes:
        qubits: Indices named by the barrier, stored as a tuple of integers.
    """

    qubits: tuple[int, ...]

    def __post_init__(self) -> None:
        _set(self, "qubits", tuple(int(q) for q in self.qubits))


@dataclass(frozen=True)
class Condition:
    """Compare selected classical bits with an unsigned integer.

    Read ``bits`` as an unsigned integer, least significant bit first, then apply
    ``rel`` against ``value``. The parser represents a single-bit truth test as
    ``== 1``, a multi-bit truth test as ``!= 0``, and a negated truth test as ``== 0``.

    Attributes:
        rel: One of ``"=="``, ``"!="``, ``"<"``, ``"<="``, ``">"`` or ``">="``.
        bits: Classical-bit indices, stored as a tuple of integers in least-to-most
            significant order. Validation requires a nonempty tuple of distinct,
            in-range indices.
        value: Comparison value, stored as a Python integer. Validation requires
            ``0 <= value < 2**len(bits)``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` if ``rel`` is not in ``RELATIONS``.
    """

    rel: str
    bits: tuple[int, ...]
    value: int

    def __post_init__(self) -> None:
        if self.rel not in RELATIONS:
            raise InternalError("INTERNAL_INVARIANT",
                                f"condition relation {self.rel!r} is not one of {RELATIONS}")
        _set(self, "bits", tuple(int(b) for b in self.bits))
        _set(self, "value", int(self.value))


@dataclass(frozen=True, eq=False)
class IfElse:
    """Choose an operation sequence according to a classical condition.

    Either branch may be empty. An ``else if`` chain is represented by a single
    nested ``IfElse`` in each preceding node's ``else_ops``.

    Attributes:
        cond: Condition evaluated on the circuit's classical bits.
        then_ops: Operations run when the condition is true, stored as a tuple.
        else_ops: Operations run when the condition is false, stored as a tuple.
    """

    cond: Condition
    then_ops: tuple[Op, ...]
    else_ops: tuple[Op, ...]

    def __post_init__(self) -> None:
        _set(self, "then_ops", tuple(self.then_ops))
        _set(self, "else_ops", tuple(self.else_ops))


Op: TypeAlias = Gate | Measure | Reset | Barrier | IfElse
"""Any element of ``Circuit.ops``."""


def else_chain(node: IfElse) -> list[IfElse]:
    """List ``node`` and the ``else if`` links that follow it, in order.

    The parser stores ``if (a) A else if (b) B else C`` as an IfElse whose ``else_ops`` is the
    next IfElse alone; each link here is the previous one's ``else_ops`` when that is a lone
    IfElse, and the last link's ``else_ops`` is the chain's final else body. Code that walks
    the op tree loops over this list rather than recursing into ``else_ops``, so a chain of
    any length stays off the Python stack; only true nesting, which the parser and the
    validator bound at ``MAX_IF_NESTING``, recurses.

    Args:
        node: The first ``if`` of the chain.

    Returns:
        The links, ``node`` first; a single element when ``node`` has no ``else if``.
    """
    chain = [node]
    while len(node.else_ops) == 1 and isinstance(node.else_ops[0], IfElse):
        node = node.else_ops[0]
        chain.append(node)
    return chain


def _any_noise(ops: tuple[Op, ...]) -> bool:
    """Tell whether an op of ``ops``, ``if`` bodies included, carries noise.

    One Python frame per level of true nesting (a plain loop over the bodies, no generator
    in between).

    Args:
        ops: The ops to search.

    Returns:
        True when a Gate or Measure among them, or in an ``if``/``else`` body, has a
            ``@noise`` annotation.
    """
    for op in ops:
        if isinstance(op, (Gate, Measure)) and op.noise:
            return True
        if isinstance(op, IfElse):
            chain = else_chain(op)
            for body in [link.then_ops for link in chain] + [chain[-1].else_ops]:
                if _any_noise(body):
                    return True
    return False


@dataclass(frozen=True, eq=False)
class Circuit:
    """A sequence of operations over global qubit and classical-bit indices.

    Create one with ``qhubsim.qasm3.parse`` or construct it directly.
    ``qhubsim.engine.run`` validates either form before execution. The parser
    assigns register indices in declaration order.

    Attributes:
        num_qubits: Number of qubits, stored as an integer.
        num_clbits: Number of classical bits, stored as an integer.
        ops: Operations in program order, stored as a tuple.
        global_phase: Accumulated global phase in radians, stored as a float.
            Defaults to 0.0. The parser reduces the phase to [-π, π] as it accumulates;
            direct construction does not reduce it.
        has_noise: Whether any gate or measurement carries noise, including in branches.
        is_dynamic: Whether execution requires feedback, reset or reuse of a measured qubit.
    """

    num_qubits: int
    num_clbits: int
    ops: tuple[Op, ...]
    global_phase: float = 0.0

    def __post_init__(self) -> None:
        _set(self, "num_qubits", int(self.num_qubits))
        _set(self, "num_clbits", int(self.num_clbits))
        _set(self, "ops", tuple(self.ops))
        _set(self, "global_phase", float(self.global_phase))

    @property
    def has_noise(self) -> bool:
        """Check for noise annotations anywhere in the circuit.

        Returns:
            ``True`` if a gate or measurement carries noise, including inside
                ``if`` or ``else`` bodies; ``False`` otherwise.
        """
        return _any_noise(self.ops)

    @property
    def is_dynamic(self) -> bool:
        """Check whether the circuit needs more than terminal measurement sampling.

        Returns:
            ``True`` if the circuit contains an ``IfElse``, a ``Reset``, a gate on a
                previously measured qubit or a repeated measurement of a qubit.
                Barriers do not count as qubit reuse. Otherwise, ``False``.
        """
        measured: set[int] = set()
        for op in self.ops:
            if isinstance(op, (IfElse, Reset)):
                return True
            if isinstance(op, Gate):
                if not measured.isdisjoint(op.qubits):
                    return True
            elif isinstance(op, Measure):
                if op.qubit in measured:
                    return True
                measured.add(op.qubit)
        return False


_PARSED: weakref.WeakSet[Circuit] = weakref.WeakSet()


def mark_parsed(circuit: Circuit) -> Circuit:
    """Record that the parser built ``circuit``.

    Its gate matrices are the stdgates', their modifiers' and their products, unitary by
    construction, so ``qhubsim.validate.validate`` skips their unitarity probe. A
    Circuit built any other way, from a parsed circuit's ops included, is probed. The
    record is weak: it does not keep the circuit alive.

    Args:
        circuit: The circuit the parser just built.

    Returns:
        ``circuit`` itself.
    """
    _PARSED.add(circuit)
    return circuit


def is_parsed(circuit: Circuit) -> bool:
    """Tell whether ``mark_parsed`` recorded ``circuit``.

    Args:
        circuit: Any circuit.

    Returns:
        True for a circuit the parser built (its matrices need no unitarity probe).
    """
    return circuit in _PARSED


__all__ = [
    "MAX_IF_NESTING", "RELATIONS", "Barrier", "Circuit", "Condition", "Gate", "IfElse",
    "Measure", "Op", "Reset", "else_chain", "frozen_matrix",
]
