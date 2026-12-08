# QhubSim-lite

:::{div} hero
```{div} hero-title
QhubSim-lite
```
```{div} hero-sub
中科量枢高性能本地模拟器
```
```{div} hero-text
A quantum circuit simulator in pure Python. It runs OpenQASM 3 circuits, with noise and
mid-circuit measurement, on a CPU with NumPy or on one NVIDIA or AMD GPU with CuPy.
```
:::

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Install
:link: install
:link-type: doc

CPU, NVIDIA and AMD GPUs, and a check that the GPU was found.
:::

:::{grid-item-card} The OpenQASM 3 dialect
:link: qasm3
:link-type: doc

Gates, modifiers, noise, dynamic circuits, and what is not supported.
:::

:::{grid-item-card} Options, results and errors
:link: reference
:link-type: doc

Every option, the result file, reproducibility and the error codes.
:::

:::{grid-item-card} Simulation methods
:link: methods
:link-type: doc

State vector, density matrix and stabilizer tableau; precision and memory.
:::

:::{grid-item-card} Use from an AI assistant
:link: mcp
:link-type: doc

The MCP server: an assistant writes, checks and runs circuits by itself.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

`simulate`, `Result`, the errors and the modules behind them.
:::
::::

## Quick start

Install it ([Install](install.md) covers GPUs):

```bash
pip install git+https://github.com/qhub-cn/QhubSim-lite.git
```

Save a circuit as `bell.qasm`. This one entangles two qubits and measures both:

```qasm
// doctest
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
```

Run it from Python:

```python
# doctest
from qhubsim import simulate

result = simulate("bell.qasm", shots=1000, seed=7)
print(result.counts)                     # about 500 shots each of '00' and '11'
assert set(result.counts) == {"00", "11"}
```

or from the command line, which writes the same counts to `bell.json`:

```bash
python -m qhubsim --input bell.qasm --output bell.json --shots 1000 --seed 7
```

A counts key has one character per classical bit, bit 0 on the right, as in Qiskit. The
`doctest` comment that opens an example on these pages marks it as run by the test suite;
leave it out of your own files.

## What it supports

| Area | Supported |
|---|---|
| Methods | State vector, with noise simulated by sampling many noisy runs (trajectories). Exact density matrix, on request. Stabilizer tableau, chosen automatically for Clifford circuits: those built from gates such as H, S and CX. |
| Size | A state vector of N qubits takes 2^N × 8 bytes in single precision: 30 qubits need 8 GiB. The density matrix reaches about 15 qubits. The tableau handles up to 4096 qubits. |
| Gates | The usual one-, two- and three-qubit gates, such as `h`, `rz`, `u`, `cx`, `cp`, `swap`, `ecr` and `ccx` ([the full list](qasm3.md#built-in-gates)). Your own `gate` definitions. The modifiers `ctrl @`, `negctrl @`, `inv @` and `pow(k) @`. |
| Noise | Nine channels, written as an annotation before a gate or a measurement, for example `@noise.depolarizing(probability=0.01, bits=2)`. Your own Kraus operators are one of them. |
| Dynamic circuits | Measurements in the middle of a circuit, `reset`, and `if`/`else` on measured bits. |
| Not supported | Loops, subroutines, classical variables and arithmetic, and OpenQASM 2. |

## Main options

The keyword arguments of `simulate` and the command-line flags are the same settings.

| Python | Command line | Default | Values |
|---|---|---|---|
| `shots` | `--shots N` | `1024` | how many times the circuit is sampled |
| `seed` | `--seed N` | `0` | the random seed; the same seed gives the same counts on the same backend |
| `device` | `--device D` | `auto` | `auto` (the GPU when CuPy can use one, else the CPU), `cpu`, `gpu` |
| `method` | `--method M` | `auto` | `auto`, `statevector`, `density_matrix`, `stabilizer` |
| `precision` | `--precision P` | `single` | `single` or `double` |

With `method="auto"`, a circuit made only of Clifford gates and Pauli noise runs on the
stabilizer tableau, and every other circuit on the state vector. The density matrix runs
only when you ask for it. [Options, results and errors](reference.md#options) lists every
option.

```{toctree}
:hidden:
:caption: Get started

install
```

```{toctree}
:hidden:
:caption: User guide

qasm3
reference
methods
mcp
```

```{toctree}
:hidden:
:caption: API reference

api/index
api/simulate
api/errors
api/circuit
api/backend
api/mcp
api/internals
```

```{toctree}
:hidden:
:caption: Background

performance
design
```

```{toctree}
:hidden:
:caption: Development

contributing
testing
changelog
```
