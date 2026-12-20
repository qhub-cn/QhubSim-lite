# Changelog

## Unreleased

Faster state-vector simulation on both backends; results are unchanged.

- GPU: blocks of up to 5 qubits (4 on AMD GPUs) are applied in place by one device kernel
  instead of a transpose-copy and a matrix product. The default fusion width on CuPy is
  now 3.
- CPU: the passes NumPy runs on one core (transpose-copies, slice arithmetic, norms) are
  split over a pool of threads, one per CPU of the process (`QHUBSIM_NUM_THREADS`). A dense
  block reuses one spare array instead of allocating per gate, and one transpose-copy
  serves two consecutive blocks on disjoint qubits. The default fusion width on NumPy is
  now 6.
- On Arm, `qhubsim` sets `OPENBLAS_THREAD_TIMEOUT=8` when it is imported before NumPy and
  the variable is unset (`docs/reference.md`, "CPU threads").
- CPU: a one- or two-qubit gate, or a depolarizing channel on the density matrix, that
  follows a wider block no longer holds a third state-sized array; a run stays within the
  two the memory check counts.

Errors:

- `qhubsim.errors.CODES` no longer holds the five codes that were never raised
  (`USAGE_CONFLICT`, `ENGINE_QUBIT_RANGE`, `ENGINE_DYNAMIC_UNSUPPORTED`,
  `ENGINE_NOISE_UNSUPPORTED`, `ENGINE_CONFIG`), nor `FAMILY_EXIT` the three families
  without a code.
- `gate_matrix` reports a parameter that is not a number as `E_CIRCUIT_EXPRESSION`, and
  `fuse` refuses a boolean width, where a bare `TypeError` or a silent 0 or 1 came before.

MCP server:

- The `mcp` extra now needs version 2 or later of the `mcp` package.
- Every tool is declared read-only, and `simulate` runs one circuit at a time.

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
