# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parse OpenQASM 3 source into circuit operations.

``parse`` returns a ``qhubsim.ir.Circuit``. ``docs/qasm3.md`` describes the accepted
dialect, and ``qhubsim.qasm3.parser`` how statements map to circuit operations.
"""

from qhubsim.qasm3.parser import parse

__all__ = ["parse"]
