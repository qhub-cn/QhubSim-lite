# SPDX-License-Identifier: Apache-2.0
"""Parse OpenQASM 3 source into circuit operations.

``parse`` returns a ``qhubsim.ir.Circuit``. The accepted dialect is described in
``docs/qasm3.md``; ``qhubsim.qasm3.parser`` describes how source statements map to
circuit operations. Parsing does not run the circuit or perform all run-time checks.
"""

from qhubsim.qasm3.parser import parse

__all__ = ["parse"]
