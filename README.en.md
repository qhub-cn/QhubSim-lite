# QhubSim-lite

[![CI](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/ci.yml)
[![Security](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/security.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://qhub-cn.github.io/QhubSim-lite/coverage/badge.json)](https://qhub-cn.github.io/QhubSim-lite/coverage/)
[![Docs](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/pages.yml/badge.svg?branch=main)](https://qhub-cn.github.io/QhubSim-lite/)
[![Release](https://img.shields.io/github/v/release/qhub-cn/QhubSim-lite)](https://github.com/qhub-cn/QhubSim-lite/releases)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/qhub-cn/QhubSim-lite/blob/main/pyproject.toml)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/qhub-cn/QhubSim-lite/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue)](https://mypy-lang.org)

[简体中文](README.md) | **English**

QhubSim-lite is the open-source lightweight edition of QhubSim. It is at its best on one
machine with one GPU: the GPU backend supports NVIDIA and AMD cards through CuPy, and it
also runs on a CPU alone. It is written in pure Python and supports a subset of OpenQASM 3,
noise and mid-circuit measurement.

- **Three methods.** State vector, density matrix and stabilizer tableau. A circuit of
  Clifford gates whose only noise is Pauli channels runs on the
  [tableau](docs/methods.md#the-stabilizer-tableau) by default, up to 4096 qubits.
- **Noise.** Nine channels, including `kraus` for your own Kraus operators. Noise is sampled
  as trajectories by default; a static circuit can also be computed exactly with the density
  matrix.
- **Dynamic circuits.** Mid-circuit measurement, `reset` and `if`/`else` based on measurement
  results.
- **Few dependencies.** On a CPU it needs only NumPy; on a GPU it also needs CuPy.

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

## Speed

The state-vector simulator beside Qiskit Aer 0.17.2: random circuits of depth 50, 1000 shots,
single precision on the left and double precision on the right. The vertical axis is the
compute time on a logarithmic scale; lower is faster.

![NVIDIA GH200, GPU: compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec, single and double precision](docs/_static/speed-gh200-gpu.svg)

![NVIDIA GH200, CPU: compute time of QhubSim-lite and Qiskit Aer, single and double precision](docs/_static/speed-gh200-cpu.svg)

![AMD MI250X: compute time of QhubSim-lite and Qiskit Aer, single and double precision](docs/_static/speed-mi250x.svg)

- **GH200 GPU**: from 23 qubits on, 1.5 to 1.7 times as fast as Aer in both precisions; up to
  20 qubits Aer is level or faster.
- **GH200 CPU**: in single precision 1.1 to 1.3 times as fast from 22 qubits on; in double
  precision level with Aer from 27 qubits on, and slower before.
- **AMD MI250X**: from 22 qubits on, 2.2 to 3 times as fast in single precision and 1.3 to
  1.5 times in double.

[Performance](docs/performance.md) gives the environment, the circuits and the parameters.

## Documentation

Each page covers one subject and is reached from here:

| Page | Contents |
|---|---|
| [Install](docs/install.md) | installing on a CPU, an NVIDIA GPU or an AMD GPU, and checking it |
| [OpenQASM 3](docs/qasm3.md) | how to write a circuit: gates, modifiers, noise, dynamic circuits, what is refused |
| [Options, results and errors](docs/reference.md) | what a run takes and returns: every option, the result, reproducibility, error codes |
| [Simulation methods](docs/methods.md) | how a circuit is computed: the three methods, their limits, precision and memory |
| [Use from an AI assistant](docs/mcp.md) | the MCP server: an assistant writes and runs circuits and reads the results |
| [Performance](docs/performance.md) | speed beside Qiskit Aer |
| [Design](docs/design.md) | how it works inside and why; read before changing the engine |
| [Contributing](docs/contributing.md) | set-up, the checks before a commit, tests, docstring style |

## Platforms and the full edition

Apple silicon is not yet supported as a target, and speed there is very limited.

Visit [qhub.cn](https://qhub.cn): in the first quarter of 2027 the **Liangshu cloud
platform** (量枢云平台) will offer the full simulator, running on H200 GPUs.

## Citation

If QhubSim-lite helps your work, please cite:

```bibtex
@article{liu2026qsimadv,
  title         = {{QSimAdv}: A Late-Bound, Vendor-Agnostic Architecture for
                   High-Performance Quantum-Circuit Simulation},
  author        = {Liu, Shusen and Elahi, Pascal Jahan and Sun, Wenyun and Lv, Shenjin
                   and Shan, Xiaohan and Varetto, Ugo},
  year          = {2026},
  eprint        = {2608.16940},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2608.16940}
}
```

## Contact

Shusen Liu: <shusen88.liu@gmail.com>

## Licence

GNU Affero General Public License, version 3 or any later version (AGPL-3.0-or-later); see
[LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright © 2025-2026 Beijing Zhongke Liangshu
Technology Co., Ltd.
