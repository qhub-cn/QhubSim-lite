# SPDX-License-Identifier: AGPL-3.0-or-later
"""Expose circuit tools through the Model Context Protocol over stdio.

Start the server with ``qhubsim-mcp`` or ``python -m qhubsim.mcp_server``.

.. list-table::
   :header-rows: 1

   * - Tool
     - Return value
   * - ``guide``
     - Markdown guide to the dialect, tools and examples
   * - ``simulate``
     - Measurement counts and run metadata, or a typed error record
   * - ``check_circuit``
     - Circuit size and planned route, or a typed error record
   * - ``capabilities``
     - Gates, noise channels, methods, limits and available backend
   * - ``explain_error``
     - Error-code details, or a list of known codes

``guide`` is also available as the ``qhubsim://guide`` resource. The
``write_circuit`` prompt combines a task with the guide. ``simulate`` and
``check_circuit`` return ``status="ok"`` on success and ``status="error"`` for
``QhubSimError`` failures; error locations are included when available.
``capabilities`` returns a dictionary without a status field.

Every tool is declared read-only, and ``simulate`` runs one circuit at a time: a
second call waits for the first, so two runs never share the memory one was sized for.

The tool functions can be called directly without the ``mcp`` package.
``build_server`` imports it (version 2 or later) when needed. Install server support
with ``pip install "qhubsim-lite[mcp]"``; see ``docs/mcp.md`` for client setup.
"""

from __future__ import annotations

import inspect
import threading
from typing import Any

from . import __version__
from .backend import DEVICES, get_backend
from .cli import error_record
from .engine import (
    AUTO_TRAJECTORIES,
    MAX_SHOTS,
    METHODS,
    ROUTE_METHOD,
    ROUTES,
    SAMPLING_MODES,
    RunOptions,
    _plan_route,
    check_options,
    run,
)
from .errors import CODES, FAMILY_EXIT, EngineError, QhubSimError
from .gates import STDGATES, param_range
from .noise import NOISE_KINDS
from .qasm3 import parse
from .qasm3.parser import MAX_REGISTER_TOTAL

SOURCE_NAME = "<mcp>"
"""Source label used in errors from circuits submitted through MCP.

The label is ``<mcp>``.
"""

DEFAULT_MAX_OUTCOMES = 64
"""Default limit of 64 outcomes in an MCP simulation response.

Outcomes are ranked by descending count, then ascending bitstring.
"""

_RUN_LOCK = threading.Lock()
"""Held by ``simulate`` while it parses and runs, so calls run one at a time."""

EXAMPLES: dict[str, str] = {
    "bell": """\
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
""",
    "noisy_bell": """\
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
@noise.depolarizing(probability=0.05, bits=2)
cx q[0], q[1];
@noise.bit_flip(0.02)
c[0] = measure q[0];
@noise.bit_flip(0.02)
c[1] = measure q[1];
""",
    "teleport": """\
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[2] m;
bit out;
ry(pi / 3) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
m[0] = measure q[0];
m[1] = measure q[1];
if (m[1]) x q[2];
if (m[0]) z q[2];
out = measure q[2];
""",
    "rotations": """\
OPENQASM 3.0;
include "stdgates.inc";
gate layer(theta) a, b { ry(theta) a; ry(theta) b; cz a, b; }
qubit[4] q;
bit[4] c;
layer(pi / 4) q[0], q[1];
layer(pi / 8) q[2], q[3];
ctrl @ rz(pi / 2) q[1], q[2];
c = measure q;
""",
}
"""Example OpenQASM circuits returned by the guide and capabilities tools.

Includes Bell, noisy Bell, teleportation and rotation circuits.
"""

GUIDE = """\
# QhubSim-lite for agents

QhubSim-lite simulates OpenQASM 3 circuits. Send the circuit text to the `simulate` tool
and read `counts` in the answer.

## Workflow

1. Write the circuit as OpenQASM 3 text (rules below). It must measure at least one qubit.
2. Call `simulate(qasm=...)`. Unsure about the syntax or the size? Call `check_circuit`
   first: it parses without running and names the method that would run.
3. On `"status": "error"`, read `error.code`, `error.location` (line and column in your
   text) and `error.hint`, fix the circuit and call again.

## Reading the answer

- `counts` maps an outcome to its number of shots. A key has one character per classical
  bit, **bit 0 rightmost** (as in Qiskit): with `bit[2] c`, the key `"01"` means
  `c[1] = 0`, `c[0] = 1`. Bits are numbered in declaration order across registers.
- `simulate` returns the `max_outcomes` most frequent keys; `distinct_outcomes` is how many
  there were and `truncated` says whether some were left out.
- `metadata.dispatch_path` names the route that ran and `metadata.method` the method.
- The same `seed` gives the same counts on the same backend.

## Methods and size

| `method` | Use | Practical size |
|---|---|---|
| `auto` (default) | tableau for Clifford circuits with Pauli noise, else state vector | - |
| `statevector` | any circuit; noise by sampled trajectories | 30 qubits = 8 GiB (single) |
| `density_matrix` | exact noise, static circuits only | about 15 qubits |
| `stabilizer` | Clifford gates (h, s, cx, cz, swap, ...) and Pauli noise | 4096 qubits |

A state vector of N qubits takes 2^N x 8 bytes in single precision, twice that in double.
A run that would not fit in memory is refused with `E_RESOURCE_MEMORY_INFEASIBLE` before it starts.

## Writing circuits

```qasm
OPENQASM 3.0;                  // optional
include "stdgates.inc";        // optional; the only include accepted
qubit[3] q;                    // registers: qubit[n] name; bit[n] name;
bit[3] c;
h q[0];                        // gate call
rx(pi / 4) q[1];               // angles are constant expressions: pi, + - * / **, sin, cos, sqrt
cx q[0], q[1];
ctrl @ rz(0.3) q[0], q[2];     // modifiers: ctrl @, negctrl @, inv @, pow(k) @
h q;                           // a register broadcasts: h on every qubit of q
c = measure q;                 // or: c[0] = measure q[0];   measure q[0] -> c[0];
```

- Built-in gates: call `capabilities` for the list with parameter and qubit counts. Define
  your own with `gate name(params) a, b { ... }`.
- `1/2` is integer division (0). Write `pi/2` or `1.0/2`.
- Dynamic circuits: measure mid-circuit, `reset q[0];`, and
  `if (c[0]) x q[1];` or `if (c == 2) { ... } else { ... }`. Conditions cannot be joined
  with `&&` or `||`.
- Noise: put `@noise.<channel>(args)` on the line before a gate or a `measure`. The
  channel acts on that operation's qubits, so a two-qubit gate takes
  `@noise.depolarizing(probability=0.01, bits=2)`. For noise on an idle qubit annotate an
  `id` gate. `capabilities` lists the channels and their arguments.
- Not supported: `for`/`while` loops, `def` subroutines, classical variables and
  arithmetic, `delay`/timing, `defcal`, `input`/`output`, and OpenQASM 2 (`qreg`, `creg`).
  Unroll loops yourself and write each gate out.

## Examples

Each of these runs as written (`capabilities` returns them under `examples`).
"""
"""Markdown guide to calling the tools and writing accepted circuit syntax.

``guide`` appends the circuits in ``EXAMPLES``.
"""


def guide() -> str:
    """Return the circuit-writing guide and example circuits.

    The guide covers tool usage, result fields, methods and accepted syntax.

    Returns:
        Markdown containing ``GUIDE``, followed by each circuit in ``EXAMPLES``
            under its example name.
    """
    parts = [GUIDE]
    for name, text in EXAMPLES.items():
        parts.append(f"### {name}\n\n```qasm\n{text}```\n")
    return "\n".join(parts)


def _failure(err: QhubSimError) -> dict[str, Any]:
    """Convert a typed exception to an MCP error response.

    Args:
        err: Exception to report.

    Returns:
        A dictionary with ``status="error"`` and an ``error`` record containing
            ``code``, ``family``, ``exit_code``, ``reason`` and ``hint``. When available,
            ``location`` contains ``file``, ``line`` and ``column``.
    """
    return {"status": "error", "error": error_record(err)}


def simulate(qasm: str, shots: int = 1024, seed: int = 0, method: str = "auto",
             device: str = "auto", precision: str = "single", trajectories: int = 0,
             sampling_mode: str = "average",
             max_outcomes: int = DEFAULT_MAX_OUTCOMES) -> dict[str, Any]:
    """Run OpenQASM 3 text and return ranked measurement counts.

    Source is always text; this tool does not read files. Call ``guide`` for syntax
    and ``capabilities`` for supported gates and noise channels. String execution
    options ignore case and surrounding whitespace. Calls run one at a time; a call
    made while another runs waits for it.

    Args:
        qasm: Circuit source. At least one measurement must write a classical bit.
        shots: Number of measurement samples, from 1 to 10,000,000. Defaults to 1024.
        seed: Random seed from 0 to ``2**64 - 1``. Defaults to 0. Repeating the same
            circuit and execution options on the same backend reproduces the counts.
        method: ``"auto"`` (default) uses a stabilizer route for supported Clifford
            circuits with only Pauli noise, otherwise a state-vector route. ``"statevector"``
            samples noise through trajectories. ``"density_matrix"`` (alias ``"dm"``)
            evolves static circuits exactly; non-depolarizing channels are limited
            to 3 qubits. ``"stabilizer"`` accepts one- and two-qubit Clifford gate
            matrices and Pauli noise. Wider gate matrices must be exactly a phase
            times the identity.
        device: ``"auto"`` (default) uses a GPU if CuPy can run on it, otherwise the
            CPU. Also accepts ``"cpu"`` and ``"gpu"``. Stabilizer routes always use
            the CPU and record an explicit GPU request in metadata.
        precision: ``"single"`` (default) for complex64 amplitudes, or ``"double"``
            for complex128. Stabilizer routes do not store amplitudes.
        trajectories: Trajectory count, from 0 to 10,000,000, for static noisy
            state-vector runs in ``"average"`` mode. The default, 0, selects 1060. Other
            routes and ``"per_trajectory"`` mode ignore it.
        sampling_mode: ``"average"`` (default) samples each trajectory and rescales
            counts to ``shots``. ``"per_trajectory"`` uses one trajectory per shot.
            Only static noisy state-vector runs use this option.
        max_outcomes: Integer limit on returned outcomes. Defaults to 64; any value
            less than or equal to 0 returns all outcomes.

    Returns:
        On success, a dictionary with ``status="ok"``, ``counts``,
            ``distinct_outcomes``, ``truncated``, ``shots``, ``seed`` and ``metadata``.
            Counts use one character per classical bit, bit 0 on the right. Keys
            are ordered by descending count, then ascending bitstring.
            ``distinct_outcomes`` counts all observed keys; ``truncated`` reports
            whether any were omitted. On a ``QhubSimError``, returns
            ``status="error"`` and an error record with ``code``, ``family``,
            ``exit_code``, ``reason``, ``hint`` and, when available, ``location``.

    Raises:
        TypeError: ``max_outcomes`` cannot be compared with zero or used as a slice
            bound. This argument is not checked with the execution options.
    """
    try:
        with _RUN_LOCK:
            circuit = parse(qasm, SOURCE_NAME)
            options = RunOptions(shots=shots, seed=seed, precision=precision,
                                 trajectories=trajectories, sampling_mode=sampling_mode,
                                 method=method)
            result = run(circuit, options, device)
    except QhubSimError as err:
        return _failure(err)
    ranked = sorted(result.counts.items(), key=lambda item: (-item[1], item[0]))
    kept = ranked if max_outcomes <= 0 else ranked[:max_outcomes]
    return {
        "status": "ok",
        "counts": {key: int(n) for key, n in kept},
        "distinct_outcomes": len(ranked),
        "truncated": len(kept) < len(ranked),
        "shots": int(result.shots),
        "seed": int(result.seed),
        "metadata": dict(result.metadata),
    }


def check_circuit(qasm: str, method: str = "auto") -> dict[str, Any]:
    """Parse a circuit and report its planned simulation route.

    This tool does not execute the circuit, initialize a backend or perform the
    validation and memory checks used by ``run``. A successful response does not
    guarantee that the circuit can run.

    Args:
        qasm: OpenQASM 3 source text.
        method: Method to plan for, using the choices accepted by ``simulate``.
            Defaults to ``"auto"``.

    Returns:
        On success, a dictionary with ``status="ok"``, ``num_qubits``, ``num_clbits``,
            ``num_operations``, ``has_noise``, ``is_dynamic``, ``dispatch_path`` and
            the resolved ``method``. ``num_operations`` is the number of top-level
            IR operations after parsing, including any expansion or simplification.
            ``is_dynamic`` is true for an ``if``, reset or reuse of a measured qubit.
            ``state_bytes`` is ``8 * 2**N`` for a state vector or ``8 * 4**N`` for a
            density matrix: one state in single precision, excluding working memory.
            Stabilizer routes omit it. On a ``QhubSimError``, returns
            ``status="error"`` and an error record as in ``simulate``.
    """
    try:
        circuit = parse(qasm, SOURCE_NAME)
        route = _plan_route(circuit, check_options(RunOptions(method=method)).method)
    except QhubSimError as err:
        return _failure(err)
    answer: dict[str, Any] = {
        "status": "ok",
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "num_operations": len(circuit.ops),
        "has_noise": bool(circuit.has_noise),
        "is_dynamic": bool(circuit.is_dynamic),
        "dispatch_path": route,
        "method": ROUTE_METHOD[route],
    }
    if ROUTE_METHOD[route] == "statevector":
        answer["state_bytes"] = 8 << circuit.num_qubits
    elif ROUTE_METHOD[route] == "density_matrix":
        answer["state_bytes"] = 8 << (2 * circuit.num_qubits)
    return answer


def capabilities() -> dict[str, Any]:
    """Describe supported circuits and the automatically selected backend.

    Calls ``get_backend("auto")``, which may initialize and probe a GPU.

    Returns:
        A dictionary with ``version``, ``backend``, ``device``, ``devices``,
            ``methods``, ``sampling_modes`` and ``dispatch_paths``. ``gates`` maps
            names to ``params`` (minimum and maximum parameter counts) and ``qubits``.
            ``modifiers`` lists gate modifiers. ``noise_channels`` maps channel names
            to positional argument names. ``limits`` gives maximum shots, trajectories,
            declared qubits and classical bits, and the automatic trajectory count.
            ``not_supported`` lists unsupported language features; ``examples`` maps
            names to OpenQASM source. There is no ``status`` field.
    """
    backend = get_backend("auto")
    return {
        "version": __version__,
        "backend": backend.name,
        "device": backend.device,
        "devices": list(DEVICES),
        "methods": sorted(set(METHODS.values())),
        "sampling_modes": list(SAMPLING_MODES),
        "dispatch_paths": list(ROUTES),
        "gates": {name: {"params": list(param_range(name)), "qubits": qubits}
                  for name, (_, qubits) in STDGATES.items()},
        "modifiers": ["ctrl @", "negctrl @", "inv @", "pow(k) @"],
        "noise_channels": {name: list(args) for name, args in NOISE_KINDS.items()},
        "limits": {"max_shots": MAX_SHOTS, "max_trajectories": MAX_SHOTS,
                   "max_qubits": MAX_REGISTER_TOTAL, "max_clbits": MAX_REGISTER_TOTAL,
                   "auto_trajectories": AUTO_TRAJECTORIES},
        "not_supported": ["for/while loops", "def subroutines", "classical variables",
                          "timing (delay, duration, stretch, box)", "defcal",
                          "input/output", "OpenQASM 2 (qreg, creg)"],
        "examples": dict(EXAMPLES),
    }


def explain_error(code: str) -> dict[str, Any]:
    """Look up an error code and its default advice.

    Args:
        code: Code with or without the ``E_`` prefix, such as ``E_CIRCUIT_SYNTAX``.
            Case and surrounding whitespace are ignored.

    Returns:
        ``status="ok"`` with ``code``, ``family``, ``exit_code``, ``title`` and ``hint``
            for a known code. ``exit_code`` is the family default from ``FAMILY_EXIT``;
            for ``INTERNAL_UNCAUGHT`` this is 6, although the command line exits with 1.
            Unknown codes return ``status="error"`` and ``known_codes``.
    """
    key = code.strip().upper().removeprefix("E_")
    info = CODES.get(key)
    if info is None:
        return {"status": "error", "known_codes": [f"E_{name}" for name in CODES]}
    return {"status": "ok", "code": f"E_{key}", "family": info.family,
            "exit_code": FAMILY_EXIT[info.family], "title": info.title, "hint": info.hint}


def write_circuit_prompt(task: str) -> str:
    """Combine a circuit task with tool instructions and the guide.

    Args:
        task: Description of the circuit to write.

    Returns:
        Prompt text containing the task, instructions to check and run it, and the
            output of ``guide``.
    """
    return (f"Write an OpenQASM 3 circuit for QhubSim-lite that does the following:\n\n"
            f"{task}\n\n"
            "Check it with the `check_circuit` tool, run it with `simulate`, and report "
            "the counts (a key has one character per classical bit, bit 0 rightmost). "
            "Follow these rules:\n\n" + guide())


def _tool_description(tool: Any) -> str:
    """Return the part of a tool's docstring an assistant needs.

    Args:
        tool: A tool function.

    Returns:
        The docstring up to its ``Raises`` section, which describes direct Python
            calls and not calls through the protocol.
    """
    return (inspect.getdoc(tool) or "").split("\nRaises:", 1)[0].rstrip()


def build_server() -> Any:
    """Create the MCP server with its tools, guide resource and prompt.

    Every tool is registered as read-only and closed-world: none changes anything
    or reaches outside the process.

    Returns:
        An ``MCPServer`` instance. Call ``run()`` to start serving requests.

    Raises:
        EngineError: ``ENGINE_NOT_BUILT`` if version 2 or later of the ``mcp``
            package cannot be imported.
    """
    try:
        from mcp.server import MCPServer
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise EngineError("ENGINE_NOT_BUILT",
                          f"version 2 or later of the mcp package is not installed ({exc})",
                          'pip install "qhubsim-lite[mcp]"') from exc
    server = MCPServer(
        "qhubsim",
        instructions=("Quantum circuit simulator for OpenQASM 3. Call the guide tool "
                      "once, then call simulate with the circuit text. "
                      "Counts keys put classical bit 0 rightmost."))
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    for tool in (guide, simulate, check_circuit, capabilities, explain_error):
        server.tool(description=_tool_description(tool), annotations=read_only)(tool)
    server.resource("qhubsim://guide", name="guide", mime_type="text/markdown",
                    description="How to write circuits for QhubSim-lite and read "
                                "its answers.")(guide)
    server.prompt(name="write_circuit",
                  description="Write, check and run a circuit for a task.")(
                      write_circuit_prompt)
    return server


def main() -> None:
    """Start the MCP server over stdio.

    Raises:
        EngineError: ``ENGINE_NOT_BUILT`` if ``build_server`` cannot import version 2
            or later of the ``mcp`` package.
    """
    build_server().run()


__all__ = ["DEFAULT_MAX_OUTCOMES", "EXAMPLES", "GUIDE", "build_server", "capabilities",
           "check_circuit", "explain_error", "guide", "main", "simulate",
           "write_circuit_prompt"]

if __name__ == "__main__":
    main()
