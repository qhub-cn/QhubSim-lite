# SPDX-License-Identifier: AGPL-3.0-or-later
"""Represent a circuit as the operations the parser produces and the engine runs.

A ``Circuit`` holds a tuple of operations over global qubit and classical-bit indices;
registers are flattened in declaration order. An operation is one of:

* ``Gate``: a unitary given by its dense matrix. Matrix index bit i is ``qubits[i]``.
* ``Measure``: one qubit read into one classical bit.
* ``Reset``: one qubit returned to |0>.
* ``Barrier``: a boundary for gate fusion, with no effect on the state.
* ``IfElse``: ``then_ops`` when ``cond`` holds, otherwise ``else_ops``. Nodes may nest.

Every class is a frozen dataclass. Constructors store sequences as tuples and a gate
matrix as a read-only complex128 array. ``Condition``, ``Reset`` and ``Barrier`` compare
by value; the classes that hold arrays or operations compare and hash by identity.
Constructors check only a gate matrix's type and shape and a condition's relation;
``qhubsim.validate.validate`` checks everything else.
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
"""Comparison operators accepted by ``Condition.rel``."""

MAX_IF_NESTING = 256
"""Deepest accepted nesting of ``if`` statements, 256.

The parser and ``qhubsim.validate.validate`` both refuse a deeper one.
"""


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

    A read-only complex128 array is returned as a read-only view; anything else is
    copied. A view still changes if its base array is written through another handle,
    so pass a copy of an array that will be modified later.

    Args:
        value: An array or nested sequence of numbers.

    Returns:
        A read-only complex128 array of ``value``'s shape.

    Raises:
        TypeError: NumPy cannot convert ``value`` to complex128.
        ValueError: NumPy cannot convert ``value`` to complex128.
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
        qubits: Qubit indices. Matrix index bit i
            corresponds to ``qubits[i]``, least significant bit first.
        matrix: Read-only complex128 array of shape ``(2**k, 2**k)``, where
            ``k = len(qubits)``.
        noise: Noise annotations applied in order after the gate, on its qubits. Defaults to ``()``.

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
        qubit: Index of the measured qubit.
        clbit: Index of the classical bit receiving the outcome.
        noise: One-qubit noise annotations applied in order before measurement. Defaults to ``()``.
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
        qubit: Index of the qubit to reset.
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
        qubits: Qubit indices named by the barrier.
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
        bits: Classical-bit indices in least-to-most
            significant order. Validation requires a nonempty tuple of distinct,
            in-range indices.
        value: Comparison value. Validation requires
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
        then_ops: Operations run when the condition is true.
        else_ops: Operations run when the condition is false.
    """

    cond: Condition
    then_ops: tuple[Op, ...]
    else_ops: tuple[Op, ...]

    def __post_init__(self) -> None:
        _set(self, "then_ops", tuple(self.then_ops))
        _set(self, "else_ops", tuple(self.else_ops))


Op: TypeAlias = Gate | Measure | Reset | Barrier | IfElse
"""Any operation, a ``Gate``, ``Measure``, ``Reset``, ``Barrier`` or ``IfElse``."""


def else_chain(node: IfElse) -> list[IfElse]:
    """List ``node`` and the ``else if`` links that follow it, in order.

    A link follows when the previous node's ``else_ops`` is a single ``IfElse``. The last
    link's ``else_ops`` is the final ``else`` body. Walking this list instead of recursing
    into ``else_ops`` keeps a long chain off the Python stack.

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
        num_qubits: Number of qubits.
        num_clbits: Number of classical bits.
        ops: Operations in program order.
        global_phase: Accumulated global phase in radians. Defaults to 0.0. The parser
            reduces the phase to [-π, π] as it accumulates;
            direct construction does not reduce it.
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
