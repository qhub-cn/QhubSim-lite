# Installing QhubSim-lite

How to install QhubSim-lite on a CPU, an NVIDIA GPU or an AMD GPU, how to check which of
them it uses, and the platforms it was tested on.

## Install

QhubSim-lite needs Python 3.10 or later and NumPy 1.26 or later; pip installs NumPy with it.
From a clone of the repository:

```bash
pip install .                 # the qhubsim package and the qhubsim command
pip install -e ".[test]"      # or editable, with pytest, to work on the code
```

A release wheel installs the same way: `pip install qhubsim_lite-<version>-py3-none-any.whl`.

## NVIDIA GPUs (CUDA)

CuPy is optional and is not a declared dependency, because the right wheel depends on your
system. Install the one for your CUDA version:

```bash
pip install cupy-cuda13x      # CUDA 13.x
pip install cupy-cuda12x      # CUDA 12.x
```

If CuPy does not find the CUDA runtime, NVRTC (its kernel compiler) or cuBLAS, set
`CUDA_PATH` to the CUDA toolkit and put its `lib64` directory on `LD_LIBRARY_PATH`.

## AMD GPUs (ROCm)

AMD publishes CuPy for ROCm as `amd-cupy`, on its own package index, one index per ROCm
version; upstream CuPy's ROCm support is experimental. The wheel needs the ROCm it was built
for, with `ROCM_HOME` pointing at it when CuPy is imported:

```bash
export ROCM_HOME=<your ROCm 7.0.2 directory>     # for example /opt/rocm-7.0.2
pip install .
pip install amd-cupy --extra-index-url=https://pypi.amd.com/rocm-7.0.2/simple
```

Tested: amd-cupy 13.5.1 on ROCm 7.0.2, on one MI250X GCD.

## Check the install

This prints the version, the backend that `device="auto"` picks and its device; without a
usable GPU it also prints why CuPy cannot run and what to do about it:

```python
# doctest: any backend
import qhubsim
from qhubsim.backend import get_backend
from qhubsim.errors import EngineError

backend = get_backend("auto")
print(qhubsim.__version__, backend.name, backend.device)
if backend.name == "numpy":
    try:
        get_backend("gpu")              # ask for the GPU to learn why there is none
    except EngineError as err:
        print(err.reason)
        print(err.hint)
```

It prints `0.0.1 cupy cuda:0 NVIDIA GH200 480GB` on a GH200, `0.0.1 cupy hip:0 AMD Instinct
MI250X` on an MI250X, and `0.0.1 numpy cpu` without a usable GPU, followed by the reason:
CuPy is not installed, no device is visible, or its libraries are not found.

## Tested platforms

The test suite passes on Linux on these configurations; the last two are the oldest supported
versions (Python 3.10, NumPy 1.26, CuPy 13 on CUDA 12):

| Hardware | Backend | Versions |
|---|---|---|
| 2 × AMD EPYC 7763 | NumPy | Python 3.11.6, NumPy 2.4.6 |
| AMD MI250X, one GCD (gfx90a) | CuPy | amd-cupy 13.5.1, ROCm 7.0.2, Python 3.11.6, NumPy 2.4.6 |
| NVIDIA GH200 | CuPy | cupy-cuda13x 14.2.0, CUDA 13.1, Python 3.11.10, NumPy 2.4.6 |
| 2 × AMD EPYC 7763 | NumPy | Python 3.10.10, NumPy 1.26.4 |
| NVIDIA GH200 | CuPy | cupy-cuda12x 13.6.0, CUDA 12.9, Python 3.10.14, NumPy 1.26.4 |

Continuous integration runs the NumPy cases on Python 3.10 to 3.13 on every push. Not tested:
Windows and macOS, and CuPy on a CUDA older than 12.9. An MI250X holds two GCDs (graphics
compute dies); each is a GPU of its own, with 64 GiB of memory.
