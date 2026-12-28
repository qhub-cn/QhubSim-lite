# QhubSim-lite：中科量枢高性能本地模拟器

[![CI](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/ci.yml)
[![Security](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/security.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://qhub-cn.github.io/QhubSim-lite/coverage/badge.json)](https://qhub-cn.github.io/QhubSim-lite/coverage/)
[![Docs](https://github.com/qhub-cn/QhubSim-lite/actions/workflows/pages.yml/badge.svg?branch=main)](https://qhub-cn.github.io/QhubSim-lite/)
[![Release](https://img.shields.io/github/v/release/qhub-cn/QhubSim-lite)](https://github.com/qhub-cn/QhubSim-lite/releases)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/qhub-cn/QhubSim-lite/blob/main/pyproject.toml)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/qhub-cn/QhubSim-lite/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue)](https://mypy-lang.org)

**简体中文** | [English](https://github.com/qhub-cn/QhubSim-lite/blob/main/README.en.md)

QhubSim-lite 是 QhubSim 的开源轻量版，在单机单卡上表现最好：GPU 后端通过 CuPy 支持 NVIDIA 和 AMD 显卡，也可以只用 CPU。它用纯 Python 编写，支持 OpenQASM 3 子集、噪声和中途测量。

- **三种模拟方法**：态矢量、密度矩阵和稳定子表（tableau）。只含 Clifford 门、噪声只有 Pauli 信道的线路默认走[稳定子表](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/methods.md#the-stabilizer-tableau)，最多可到 4096 个量子比特。
- **噪声**：九种信道，包括可以自己写 Kraus 算符的 `kraus`。噪声默认按轨迹采样，静态线路也可以用密度矩阵精确计算。
- **动态线路**：中途测量、`reset`，以及按测量结果分支的 `if`/`else`。
- **依赖少**：在 CPU 上只需要 NumPy，在 GPU 上额外需要 CuPy。

## 安装

需要 Python 3.10 或更高版本：

```bash
pip install qhubsim-lite
```

要用 GPU，再装一个和本机环境匹配的 CuPy，例如 CUDA 13 对应 `pip install cupy-cuda13x`。[安装文档](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/install.md)引导安装 CUDA 12、AMD GPU 对应的 CuPy，并确认 GPU 已被识别。

## 快速上手

把下面的线路存成 `bell.qasm`：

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

用 Python 运行：

```python
# doctest
from qhubsim import simulate

result = simulate("bell.qasm", shots=1000, seed=7)
print(result.counts)                     # '00' 和 '11' 各约 500 次
print(result.metadata["dispatch_path"])  # 'stabilizer'：实际执行路径
assert set(result.counts) == {"00", "11"}
```

也可以用命令行，同样的计数会写进 `bell.json`：

```console
$ python -m qhubsim --input bell.qasm --output bell.json --shots 1000 --seed 7
```

`counts` 的键是经典比特串，每个经典比特占一位，第 0 位在最右边，和 Qiskit 一致。示例里的 `doctest` 注释是给测试用的，自己写线路时不用加。

## 常用选项

`simulate` 的第一个参数是文件路径或线路文本。下表列出常用关键字参数及对应的命令行选项；全部命令行选项可用 `qhubsim --help` 查看。

| Python | 命令行 | 默认值 | 取值 |
|---|---|---|---|
| `shots` | `--shots N` | `1024` | 采样次数 |
| `seed` | `--seed N` | `0` | 随机种子；同样的线路、选项和后端，种子相同结果就相同 |
| `device` | `--device D` | `auto` | `auto`（CuPy 能用 GPU 就用 GPU，否则用 CPU）、`cpu`、`gpu`；稳定子表总在 CPU 上算 |
| `method` | `--method M` | `auto` | `auto`、`statevector`、`density_matrix`（或 `dm`）、`stabilizer` |
| `precision` | `--precision P` | `single` | `single`、`double` |

单精度下，N 个量子比特的态矢量占 2^N × 8 字节，30 个量子比特就是 8 GiB。全部选项（包括只能在 Python 里用的 `return_statevector`）见[选项参考](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/reference.md#options)。

## 速度

态矢量模拟和 Qiskit Aer 的计算时间对比：深度 50 的随机线路，1000 次采样，左边单精度，右边双精度。纵轴是对数坐标，越低越快。

![NVIDIA H200：QhubSim-lite、Qiskit Aer、Qiskit Aer + cuStateVec 的计算时间，单精度和双精度](https://raw.githubusercontent.com/qhub-cn/QhubSim-lite/main/docs/_static/speed-h200-gpu.svg)

![Intel Xeon Platinum 8558 CPU：QhubSim-lite 与 Qiskit Aer 的计算时间，单精度和双精度](https://raw.githubusercontent.com/qhub-cn/QhubSim-lite/main/docs/_static/speed-xeon-cpu.svg)

![AMD MI250X：QhubSim-lite 与 Qiskit Aer 的计算时间，单精度和双精度](https://raw.githubusercontent.com/qhub-cn/QhubSim-lite/main/docs/_static/speed-mi250x.svg)

- **NVIDIA H200**：15 个量子比特起，速度是 Aer 的 1.3 到 1.9 倍；更小的线路 Aer 更快。
- **Xeon CPU（96 核）**：16 个量子比特以内和 27 个以上比 Aer 快，30 个时速度是 Aer 的 2.3 倍（单精度）和 1.5 倍（双精度）。17 到 26 个时，双精度 Aer 更快，单精度互有快慢。
- **AMD MI250X（单个 GCD）**：15 个量子比特起，速度是 Aer 的 1.8 到 3.8 倍（单精度）和 1.7 到 2.6 倍（双精度）。

实验环境、线路和参数见 [Performance](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/performance.md)。

## 文档

目前只有英文：

| 页面 | 内容 |
|---|---|
| [Install](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/install.md) | 安装与检查 |
| [OpenQASM 3](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/qasm3.md) | 线路语法 |
| [Options, results and errors](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/reference.md) | 选项、结果和错误码 |
| [Simulation methods](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/methods.md) | 模拟方法、精度与内存 |
| [Use from an AI assistant](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/mcp.md) | MCP 服务 |
| [Performance](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/performance.md) | 速度对比 |
| [Design](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/design.md) | 内部实现 |
| [Contributing](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/contributing.md) | 开发与测试 |

## 平台与全量版

Apple 芯片的机器尚未适配，速度非常有限。

QhubSim-lite 与 Qiskit Aer 在三款消费级显卡上的单精度计算时间，数据见 [Performance](https://github.com/qhub-cn/QhubSim-lite/blob/main/docs/performance.md#nvidia-rtx-cards)。

![NVIDIA RTX 5090、RTX 4090 D、RTX 4080 SUPER：QhubSim-lite、Qiskit Aer、Qiskit Aer + cuStateVec 的计算时间，单精度](https://raw.githubusercontent.com/qhub-cn/QhubSim-lite/main/docs/_static/speed-rtx.svg)

欢迎访问 [qhub.cn](https://qhub.cn)：2027 年第一季度，**量枢云平台**将上线在 H200 上运行的全量版模拟器。

## 引用

如果 QhubSim-lite 对你的工作有帮助，请引用：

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

## 联系

Shusen Liu：<shusen88.liu@gmail.com>

## 许可证

GNU Affero 通用公共许可证第 3 版或更高版本（AGPL-3.0-or-later），见 [LICENSE](https://github.com/qhub-cn/QhubSim-lite/blob/main/LICENSE) 和 [NOTICE](https://github.com/qhub-cn/QhubSim-lite/blob/main/NOTICE)。版权所有 © 2025-2026 北京中科量枢科技有限公司。
