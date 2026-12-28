# SPDX-License-Identifier: AGPL-3.0-or-later
"""``python -m qhubsim``: the command line of ``qhubsim.cli``.

The same program as the installed ``qhubsim`` command: it calls
``qhubsim.cli.main`` and exits with the code that returns.
"""

import sys

from qhubsim.cli import main

if __name__ == "__main__":
    sys.exit(main())
