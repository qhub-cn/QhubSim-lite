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

from qhubsim.api import simulate
from qhubsim.engine import RunOptions
from qhubsim.result import Result

__all__ = ["Result", "RunOptions", "__version__", "simulate"]
