# QhubSim-lite：中科量枢高性能本地模拟器

**简体中文** | [English](README.en.md)

QhubSim-lite 是用纯 Python 编写的量子线路模拟器，支持 OpenQASM 3 子集、噪声和中途测量。CPU 后端使用 NumPy，单块 NVIDIA 或 AMD GPU 后端使用 CuPy。

- **三种模拟方法**：态矢量、密度矩阵和稳定子表（tableau）。只含 Clifford 门、噪声只有 Pauli 信道的线路默认走[稳定子表](docs/methods.md#the-stabilizer-tableau)，最多可到 4096 个量子比特。
- **噪声**：九种信道，包括可以自己写 Kraus 算符的 `kraus`。噪声默认按轨迹采样，静态线路也可以用密度矩阵精确计算。
- **动态线路**：中途测量、`reset`，以及按测量结果分支的 `if`/`else`。
- **依赖少**：在 CPU 上只需要 NumPy。

## 安装

需要 Python 3.10 或更高版本：

```bash
pip install git+https://github.com/qhub-cn/QhubSim-lite.git
```

要用 GPU，再装一个和本机环境匹配的 CuPy，例如 CUDA 13 对应 `pip install cupy-cuda13x`。CUDA 12、AMD GPU 的装法，以及怎样确认 GPU 已被识别，见[安装文档](docs/install.md)。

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

单精度下，N 个量子比特的态矢量占 2^N × 8 字节，30 个量子比特就是 8 GiB。全部选项（包括只能在 Python 里用的 `return_statevector`）见[选项参考](docs/reference.md#options)。

## 速度

下面三张图是态矢量模拟和 Qiskit Aer 0.17.2 的对比：10 到 33 个量子比特的随机线路（深度 50），单精度，1000 次采样。上半部分是计算时间，下半部分是 Aer 的时间除以 QhubSim-lite 的时间，高于 1× 表示 QhubSim-lite 更快。

<p>
<img src="docs/_static/speed-gh200-gpu.svg" alt="NVIDIA GH200 GPU：QhubSim-lite、Qiskit Aer、Qiskit Aer + cuStateVec 的计算时间" width="640"><br>
<img src="docs/_static/speed-gh200-cpu.svg" alt="NVIDIA GH200 CPU：QhubSim-lite 与 Qiskit Aer 的计算时间" width="640"><br>
<img src="docs/_static/speed-mi250x.svg" alt="AMD MI250X：QhubSim-lite 与 Qiskit Aer 的计算时间" width="640">
</p>

- **GH200 GPU**：23 到 32 个量子比特时，比 Aer 快 1.5 到 1.7 倍，比开启 cuStateVec 的 Aer 快约 1.5 倍；14 个量子比特以下 Aer 快约一倍。
- **GH200 CPU**（70 核）：22 个量子比特起快 1.1 到 1.3 倍；15 到 20 个量子比特时 Aer 更快，最多快 1.8 倍。
- **AMD MI250X**：22 个量子比特起快 2.2 到 3 倍；19 个量子比特以下 Aer 多数时候更快。

两个模拟器在同一个作业、同一个节点上运行同一份 OpenQASM 3 文件，Aer 不经过 `transpile`。测量方法和各图的细节见 [Performance](docs/performance.md#against-qiskit-aer)。

## 文档

文档目前只有英文：

| 页面 | 内容 |
|---|---|
| [Install](docs/install.md) | CPU、NVIDIA GPU、AMD GPU 的安装与检查 |
| [The OpenQASM 3 dialect](docs/qasm3.md) | 门、修饰符、噪声、动态线路及不支持的语法 |
| [Options, results and errors](docs/reference.md) | 全部选项、结果格式、可复现性、错误码 |
| [Simulation methods](docs/methods.md) | 模拟方法、精度与内存 |
| [Use from an AI assistant (MCP)](docs/mcp.md) | 通过 MCP 让 AI 助手编写和运行线路、读取结果 |
| [Performance](docs/performance.md) | 实测速度与最大线路规模 |
| [Design notes](docs/design.md) | 设计思路和取舍 |
| [Contributing](docs/contributing.md)、[Testing](docs/testing.md) | 提交前的检查、文档字符串规范、测试 |

在仓库目录里先 `pip install -e ".[docs]"`，再 `sphinx-build -W -b html docs docs/_build/html`，打开 `docs/_build/html/index.html` 就能在本地浏览这些文档和 API 参考。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。版权所有 © 2025-2026 北京中科量枢科技有限公司。
