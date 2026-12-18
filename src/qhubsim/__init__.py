# SPDX-License-Identifier: Apache-2.0
"""Simulate OpenQASM 3 circuits in pure Python.

QhubSim-lite accepts the dialect in ``docs/qasm3.md``, including ``@noise`` annotations.
State-vector and density-matrix methods use NumPy on the CPU or CuPy on one GPU.
Stabilizer methods run on the CPU.

Use ``simulate`` to run circuit text or a file and receive a ``Result``. For repeated
runs, parse the circuit once with ``qhubsim.qasm3.parse`` and pass it with ``RunOptions``
to ``qhubsim.engine.run``.
"""

__version__ = "0.0.1"   # a literal: pyproject.toml reads it without importing the package

import os as _os

# OpenBLAS keeps its threads spinning for a while after a matrix product; they then compete
# with the thread pool that copies the state for the next gate (qhubsim._threads). A short
# spin (2^8 cycles) hands the cores over at once. Read by OpenBLAS when NumPy is first
# imported, so it takes effect when qhubsim is imported before NumPy; a value already set
# is kept.
_os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "8")

from qhubsim.api import simulate
from qhubsim.engine import RunOptions
from qhubsim.result import Result

__all__ = ["Result", "RunOptions", "__version__", "simulate"]
