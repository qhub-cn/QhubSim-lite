# SPDX-License-Identifier: Apache-2.0
"""Define typed errors and their command-line exit codes.

Catch ``QhubSimError`` for all typed errors, or a subclass for one family.
Each error carries a stable ``code``, a specific ``reason``, a corrective ``hint``
and an optional source location, ``loc``. ``code_str`` adds the ``E_`` prefix used
in command-line output.

.. list-table::
   :header-rows: 1

   * - Family
     - Class
     - Exit code
     - Meaning
   * - usage
     - UsageError
     - 2
     - Invalid argument, option or path
   * - engine
     - EngineError
     - 5
     - Backend unavailable or request unsupported
   * - internal
     - InternalError
     - 6
     - Broken invariant
   * - circuit
     - CircuitError
     - 7
     - Invalid circuit source or operations
   * - resource
     - ResourceError
     - 8
     - Memory, size limit or output I/O failure

``INTERNAL_UNCAUGHT`` is an exception to the family mapping: it uses exit code 1.
The command line uses it for exceptions outside the typed hierarchy. Exit codes
3, 4 and 9 are reserved and unused by ``CODES``.

``CODES`` also includes five reserved codes that the package does not raise:
``USAGE_CONFLICT``, ``ENGINE_QUBIT_RANGE``, ``ENGINE_DYNAMIC_UNSUPPORTED``,
``ENGINE_NOISE_UNSUPPORTED`` and ``ENGINE_CONFIG``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

FAMILY_EXIT: Mapping[str, int] = MappingProxyType({
    "usage": 2, "mpi": 3, "gpu": 4, "engine": 5,
    "internal": 6, "circuit": 7, "resource": 8, "checkpoint": 9,
})
"""Default exit code for each error family.

``INTERNAL_UNCAUGHT`` uses ``UNCAUGHT_EXIT`` instead of its family's code.
"""

UNCAUGHT_EXIT = 1
"""Exit code 1 for an exception outside the typed error hierarchy.

The command line reports these exceptions as ``INTERNAL_UNCAUGHT``.
"""


@dataclass(frozen=True)
class ErrorCodeInfo:
    """An error code's family, title and default hint.

    Attributes:
        family: Key in ``FAMILY_EXIT`` identifying the error family.
        title: One-line description of the error.
        hint: Advice used when no explicit hint is supplied. Defaults to ``""``.
    """

    family: str
    title: str
    hint: str = ""


def _row(family: str, title: str, hint: str = "") -> ErrorCodeInfo:
    """Create an error-code table entry.

    Args:
        family: Error family, a key in ``FAMILY_EXIT``.
        title: One-line description of the error.
        hint: Default advice. Defaults to ``""``.

    Returns:
        An ``ErrorCodeInfo`` with the supplied fields.
    """
    return ErrorCodeInfo(family, title, hint)


_BUG_HINT = "this is a bug in qhubsim: report it with the circuit and the command line"

CODES: Mapping[str, ErrorCodeInfo] = MappingProxyType({
    # ---- usage: the command line and API arguments (exit 2)
    "USAGE_UNKNOWN_FLAG": _row("usage", "unknown command-line option",
                               "run with --help for the option table"),
    "USAGE_MISSING_FLAG": _row("usage", "a required option is missing",
                               "run with --help for the option table"),
    "USAGE_BAD_VALUE": _row("usage", "an option value is out of range or of the wrong type",
                            "run with --help for each option's range"),
    "USAGE_CONFLICT": _row("usage", "two options cannot be combined"),
    "USAGE_INPUT_NOT_FOUND": _row("usage", "the --input file does not exist or cannot be read",
                                  "check the path"),
    "USAGE_OUTPUT_NOT_WRITABLE": _row("usage", "the --output path cannot be written",
                                      "create the directory or pick a writable path"),
    # ---- engine: what the backend or route can run (exit 5)
    "ENGINE_NOT_BUILT": _row("engine", "the engine is not available in this installation"),
    "ENGINE_QUBIT_RANGE": _row("engine", "the qubit count is outside the engine's range"),
    "ENGINE_DYNAMIC_UNSUPPORTED": _row("engine",
                                       "the engine or route cannot run a dynamic circuit"),
    "ENGINE_NOISE_UNSUPPORTED": _row("engine",
                                     "the engine or route cannot run this noise channel"),
    "ENGINE_FEATURE_UNSUPPORTED": _row("engine", "the engine or route cannot run this request"),
    "ENGINE_CONFIG": _row("engine", "the engine's settings are inconsistent"),
    # ---- internal: a broken invariant, i.e. a bug (exit 6)
    "INTERNAL_INVARIANT": _row("internal", "an internal invariant was violated", _BUG_HINT),
    "INTERNAL_UNCAUGHT": _row("internal", "an exception escaped the typed error hierarchy",
                              _BUG_HINT),
    # ---- circuit: the OpenQASM 3 file (exit 7)
    "CIRCUIT_FILE": _row("circuit", "the circuit file cannot be opened or read"),
    "CIRCUIT_VERSION": _row("circuit", "the file is not OpenQASM 3",
                            "start the file with `OPENQASM 3.0;`; "
                            "OpenQASM 2 (qreg/creg) is not accepted"),
    "CIRCUIT_SYNTAX": _row("circuit", "a syntax error"),
    "CIRCUIT_UNSUPPORTED": _row("circuit",
                                "an OpenQASM 3 feature outside QhubSim-lite's dialect",
                                "QhubSim-lite's docs/qasm3.md lists what is accepted"),
    "CIRCUIT_UNKNOWN_IDENTIFIER": _row("circuit",
                                       "an undeclared register, gate, function or name"),
    "CIRCUIT_REDECLARED": _row("circuit", "a register or gate is declared twice"),
    "CIRCUIT_INDEX_RANGE": _row("circuit", "a qubit or bit index is outside its register"),
    "CIRCUIT_REGISTER_SIZE": _row("circuit",
                                  "a register size is zero, negative or not an integer"),
    "CIRCUIT_ARITY": _row("circuit", "wrong number of qubits, parameters or bits for the op"),
    "CIRCUIT_DUPLICATE_QUBIT": _row("circuit", "the same qubit appears twice in one operation"),
    "CIRCUIT_MEASURE": _row("circuit", "a measurement is missing, repeated or has no target"),
    "CIRCUIT_GATE_DEFINITION": _row("circuit", "a `gate` definition is invalid"),
    "CIRCUIT_CONDITION": _row("circuit", "an `if` condition is invalid",
                              "conditions are `c`, `c[i]`, `!c[i]` or `c <op> <uint>`; "
                              "the value must be an integer that fits the tested bits"),
    "CIRCUIT_EXPRESSION": _row("circuit",
                               "a numeric literal or constant expression is invalid"),
    "CIRCUIT_NOISE": _row("circuit", "a @noise annotation is invalid",
                          "QhubSim-lite's docs/qasm3.md, 'Noise', lists the channels and "
                          "their arguments"),
    "CIRCUIT_EMPTY": _row("circuit", "the circuit has no qubits, no bits or no measurement"),
    # ---- resource: memory and size limits (exit 8)
    "RESOURCE_MEMORY_INFEASIBLE": _row("resource", "the state does not fit the memory available",
                                       "use single precision, fewer trajectories, "
                                       "the CPU backend, or a smaller circuit"),
    "RESOURCE_ALLOC_FAILED": _row("resource", "a memory allocation failed",
                                  "the host or device ran out of memory; free some or use a "
                                  "smaller circuit"),
    "RESOURCE_LIMIT": _row("resource", "a size limit of the implementation was exceeded"),
    "RESOURCE_IO_FAILED": _row("resource", "writing a file failed after it was opened",
                               "check free space and the quota of the output filesystem"),
})
"""Error definitions keyed by unprefixed code names.

Includes the codes raised by the package and the five reserved codes listed
in the module documentation.
"""


class QhubSimError(Exception):
    """Base exception for typed simulator errors.

    ``str(err)`` is the reason, followed by ``(at <loc>)`` when the location is
    nonempty. Copying and pickling preserve the code, reason, hint and location.

    Args:
        code: Key in ``CODES``. For a subclass, the code must belong to that class's
            family; the base class accepts any family.
        reason: Description of the failure.
        hint: Corrective advice. ``None`` (default) or ``""`` uses the code's default.
        loc: Source location, usually ``file:line:column``. Defaults to ``None``.

    Attributes:
        code: Unprefixed code, such as ``"CIRCUIT_INDEX_RANGE"``.
        reason: Description supplied by the caller.
        hint: Explicit advice or the code's default; ``""`` if neither supplies any.
        loc: Source location supplied by the caller, or ``None``.
        family: Family recorded in ``CODES``.
        exit_code: Family's exit code, except that ``INTERNAL_UNCAUGHT`` uses 1.
        code_str: Code with the ``E_`` prefix used in output.
        title: One-line description from ``CODES``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` if the code is unknown or belongs to
            a different family from the subclass.
    """

    _FAMILY: ClassVar[str | None] = None  # pinned by each family subclass

    code: str
    reason: str
    hint: str
    loc: str | None
    family: str
    exit_code: int

    def __init__(self, code: str, reason: str, hint: str | None = None,
                 loc: str | None = None) -> None:
        info = CODES.get(code)
        if info is None:
            raise InternalError("INTERNAL_INVARIANT",
                                f"error code {code!r} is not a row of qhubsim.errors.CODES")
        if self._FAMILY is not None and info.family != self._FAMILY:
            raise InternalError(
                "INTERNAL_INVARIANT",
                f"error code {code!r} is of family {info.family!r}, "
                f"not {self._FAMILY!r} as {type(self).__name__} requires")
        self.code = code
        self.reason = reason
        self.hint = hint or info.hint
        self.loc = loc
        self.family = info.family
        # INTERNAL_UNCAUGHT exits as an escaped exception does.
        self.exit_code = UNCAUGHT_EXIT if code == "INTERNAL_UNCAUGHT" else FAMILY_EXIT[info.family]
        super().__init__(reason if not loc else f"{reason} (at {loc})")

    @property
    def code_str(self) -> str:
        """Return the code with its output prefix.

        Returns:
            ``E_`` followed by ``code``, such as ``"E_CIRCUIT_INDEX_RANGE"``.
        """
        return f"E_{self.code}"

    @property
    def title(self) -> str:
        """Return the code's one-line description.

        Returns:
            The title stored in ``CODES`` for this code.
        """
        return CODES[self.code].title

    def __reduce__(self) -> tuple[type[QhubSimError], tuple[str, str, str, str | None]]:
        # keep pickling / copying working with the 4-argument __init__
        return (type(self), (self.code, self.reason, self.hint, self.loc))


class UsageError(QhubSimError):
    """An invalid argument, command-line option or path, with exit code 2.

    Inherits the constructor arguments and attributes of ``QhubSimError``.
    """

    _FAMILY = "usage"


class EngineError(QhubSimError):
    """An unavailable backend or unsupported execution request, with exit code 5.

    Inherits the constructor arguments and attributes of ``QhubSimError``.
    """

    _FAMILY = "engine"


class InternalError(QhubSimError):
    """A broken invariant or an exception reported by the command-line handler.

    Uses exit code 6, except for ``INTERNAL_UNCAUGHT``, which uses 1. Inherits the
    constructor arguments and attributes of ``QhubSimError``.
    """

    _FAMILY = "internal"


class CircuitError(QhubSimError):
    """Invalid circuit syntax, operations or noise annotations, with exit code 7.

    Inherits the constructor arguments and attributes of ``QhubSimError``.
    """

    _FAMILY = "circuit"


class ResourceError(QhubSimError):
    """A memory, size-limit or output I/O failure, with exit code 8.

    Inherits the constructor arguments and attributes of ``QhubSimError``.
    """

    _FAMILY = "resource"


def invariant(reason: str) -> InternalError:
    """Create an error for a broken invariant.

    The caller raises the returned exception with ``raise invariant(reason)``.

    Args:
        reason: Description of the invariant that failed.

    Returns:
        An ``InternalError`` with code ``INTERNAL_INVARIANT`` and its default hint.
    """
    return InternalError("INTERNAL_INVARIANT", reason)


__all__ = [
    "CODES", "FAMILY_EXIT", "UNCAUGHT_EXIT", "CircuitError", "EngineError", "ErrorCodeInfo",
    "InternalError", "QhubSimError", "ResourceError", "UsageError", "invariant",
]
