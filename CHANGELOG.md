# Changelog

## Unreleased

- `average` sampling: rare outcomes now appear at their exact expected rate over seeds. The
  seeded counts of noisy static state-vector runs change.
- `average` sampling of circuits of up to 16 qubits takes a few passes instead of one per
  trajectory: a noisy 5-qubit run on a GPU takes 0.03 s instead of 1.5 s.
- A `reset` of a qubit nothing later uses no longer creates branches or a full pass per shot.
  The seeded counts of such circuits change.
- `--output /dev/stdout`, `/dev/stderr`, `/dev/fd/N` and `/proc/self/fd/N` write to the open
  descriptor and keep what a redirected file already holds; an empty `--output` is refused
  before the run.
- A GPU that another process holds in exclusive compute mode is reported as busy, not as a
  library mismatch.
- The memory check of the stabilizer routes includes the counts.
- The memory of a mid-circuit measurement stays within the checked estimate on the CPU.
- `trajectories` is at most 10,000,000; the MCP tool `capabilities` reports the limit.
- A source of the wrong type, such as a Qiskit circuit, gets a hint that names the conversion.
- `QhubSimError` can be imported from `qhubsim`.
- Nested custom gates whose bodies hold no gate no longer take exponential time to parse, and a
  custom gate too large to inline is expanded once instead of at every call.
- A circuit that broadcast and custom gates expand to more than 2^22 operations is refused
  (`E_RESOURCE_LIMIT`).
- A `let` alias of more than 4096 elements is refused (`E_CIRCUIT_REGISTER_SIZE`).
- Long operand lists and long runs of `)@` parse in linear time; parameterless gates parse
  faster.
- Repeated calls of one modified gate, such as `ctrl(9) @ x`, share one matrix.
- `pow(k)` of `z`, `s`, `sdg`, `t` and `tdg` with an integer k past 2^16 takes k modulo the
  gate's order.
- A gate modifier must be followed by a gate name or `gphase`: `inv @ "s" q[0];` is
  `E_CIRCUIT_SYNTAX`.
- Gate fusion plans fewer blocks: random, CZ-layer and QAOA circuits run faster. Rounding can
  change seeded counts in rare cases.
- The default fusion width on ROCm is 4 (was 3); it stays 3 on CUDA and 6 on NumPy.

## 0.0.1

The first release of QhubSim-lite, a quantum circuit simulator in pure Python.

- Reads OpenQASM 3 circuits: the built-in one-, two- and three-qubit gates listed in
  `docs/qasm3.md`, custom `gate` definitions, the modifiers `ctrl`, `negctrl`, `inv` and
  `pow`, nine `@noise` channels, and dynamic circuits with mid-circuit measurement, `reset`
  and `if`/`else`.
- Runs them on a CPU with NumPy or on one NVIDIA or AMD GPU with CuPy, in single or double
  precision.
- Simulates with a state vector (noise by trajectories, dynamic circuits by shot branching),
  an exact density matrix, or a stabilizer tableau, which it picks automatically for Clifford
  circuits.
- Returns counts in Qiskit's bit order from the Python function `simulate` and from the
  command `qhubsim`, which writes the result as JSON.
- Reports failures as typed errors with stable codes and exit codes.
- Ships its type hints (`py.typed`, checked with `mypy --strict`) and a Google-style
  docstring on every module, class and function.
- Documentation under `docs/`, which also builds into a site with an API reference
  (Sphinx).
- An MCP server (`qhubsim-mcp`, the `mcp` extra) with which an AI assistant writes, checks
  and runs circuits by itself.
- State-vector speed: on a GPU, blocks of up to 5 qubits (4 on AMD GPUs) are applied in place
  by one device kernel; on a CPU, the passes NumPy runs on one core are split over a pool of
  threads (`QHUBSIM_NUM_THREADS`).
- Licensed under the GNU Affero General Public License, version 3 or later.
