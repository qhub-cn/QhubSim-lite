# SPDX-License-Identifier: AGPL-3.0-or-later
"""Simulate OpenQASM 3 circuits in pure Python.

QhubSim-lite accepts the dialect in ``docs/qasm3.md``, including ``@noise`` annotations.
State-vector and density-matrix methods use NumPy on the CPU or CuPy on one GPU.
Stabilizer methods run on the CPU.

Use ``simulate`` to run circuit text or a file and receive a ``Result``; a failed run raises
a ``QhubSimError``. For repeated runs, parse the circuit once with ``qhubsim.qasm3.parse``
and pass it with ``RunOptions`` to ``qhubsim.engine.run``.
"""

__version__ = "0.0.1"   # a literal: pyproject.toml reads it without importing the package

import os as _os
import platform as _platform

# OpenBLAS keeps its threads spinning for a while after a matrix product. On Arm they spin
# without yielding and compete with the thread pool that copies the state for the next gate
# (qhubsim._threads): a short spin (2^8 cycles) hands the cores over at once, and a 26-qubit
# circuit ran twice as fast with it on a 70-core Neoverse node. On x86 the spinning threads
# yield, and the short spin was the slower setting (by 1.4 on a 128-core EPYC node), so
# nothing is set there. OpenBLAS reads the variable when NumPy is first imported, so this
# takes effect when qhubsim is imported before NumPy; a value already set is kept.
if _platform.machine().lower() in ("aarch64", "arm64"):
    _os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "8")

from qhubsim.api import simulate
from qhubsim.engine import RunOptions
from qhubsim.errors import QhubSimError
from qhubsim.result import Result

__all__ = ["QhubSimError", "Result", "RunOptions", "__version__", "simulate"]
