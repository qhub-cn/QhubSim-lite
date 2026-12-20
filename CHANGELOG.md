# Changelog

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
