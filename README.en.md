# QhubSim-lite

[简体中文](README.md) | **English**

QhubSim-lite is a quantum circuit simulator written in pure Python. It supports a subset of
OpenQASM 3, noise and mid-circuit measurement. The CPU backend uses NumPy; the GPU backend
uses CuPy on a single NVIDIA or AMD GPU.

- **Three methods.** State vector, density matrix and stabilizer tableau. A circuit of
  Clifford gates whose only noise is Pauli channels runs on the
  [tableau](docs/methods.md#the-stabilizer-tableau) by default, up to 4096 qubits.
- **Noise.** Nine channels, including `kraus` for your own Kraus operators. Noise is sampled
  as trajectories by default; a static circuit can also be computed exactly with the density
  matrix.
- **Dynamic circuits.** Mid-circuit measurement, `reset` and `if`/`else` based on measurement
  results.
- **Few dependencies.** On a CPU it needs only NumPy.

## Install

You need Python 3.10 or later:

```bash
pip install git+https://github.com/qhub-cn/QhubSim-lite.git
```

To use a GPU, install the CuPy build that matches your system, for example
`pip install cupy-cuda13x` for CUDA 13. The [installation guide](docs/install.md) covers
CUDA 12, AMD GPUs and how to check GPU availability.

## Quick start

Save this circuit as `bell.qasm`:

```qasm
// doctest: bell.qasm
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
print(result.metadata["dispatch_path"])  # 'stabilizer': the execution path
assert set(result.counts) == {"00", "11"}
```

Or from the command line, which writes the same counts to `bell.json`:

```console
$ python -m qhubsim --input bell.qasm --output bell.json --shots 1000 --seed 7
```

Each `counts` key has one character per classical bit, with bit 0 on the right, as in Qiskit.
The `doctest` comments are there for the test suite; leave them out of your own files.

## Options

The first argument of `simulate` is a file path or circuit text. The table lists common
keyword arguments and their command-line flags; `qhubsim --help` lists all CLI options.

| Python | Command line | Default | Values |
|---|---|---|---|
| `shots` | `--shots N` | `1024` | number of samples |
| `seed` | `--seed N` | `0` | random seed; the same circuit, options and backend give the same counts |
| `device` | `--device D` | `auto` | `auto` (GPU if CuPy can use one, CPU otherwise), `cpu`, `gpu`; the tableau always uses the CPU |
| `method` | `--method M` | `auto` | `auto`, `statevector`, `density_matrix` (or `dm`), `stabilizer` |
| `precision` | `--precision P` | `single` | `single`, `double` |

In single precision, the state vector alone uses 2^N × 8 bytes: 8 GiB at 30 qubits.
See the [options reference](docs/reference.md#options) for all options, including
`return_statevector`, which is only available in Python.

## Documentation

The documentation is in English:

| Page | Contents |
|---|---|
| [Install](docs/install.md) | installing and checking CPU, NVIDIA GPU and AMD GPU backends |
| [The OpenQASM 3 dialect](docs/qasm3.md) | gates, modifiers, noise, dynamic circuits and unsupported syntax |
| [Options, results and errors](docs/reference.md) | all options, result format, reproducibility, error codes |
| [Simulation methods](docs/methods.md) | simulation methods, precision and memory |
| [Use from an AI assistant (MCP)](docs/mcp.md) | using MCP to let an AI assistant write and run circuits, then read the results |
| [Performance](docs/performance.md) | measured speed and maximum circuit sizes |
| [Design notes](docs/design.md) | design choices and tradeoffs |
| [Contributing](docs/contributing.md), [Testing](docs/testing.md) | checks before a commit, docstring style, the test suite |

From the repository directory, run `pip install -e ".[docs]"`, then `sphinx-build -W -b html docs docs/_build/html` and open `docs/_build/html/index.html` to browse
these pages and the API reference locally.

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright © 2025-2026
Beijing Zhongke Liangshu Technology Co., Ltd.
