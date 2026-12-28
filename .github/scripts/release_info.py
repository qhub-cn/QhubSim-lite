#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the release workflow needs to know, read without importing the package.

    python .github/scripts/release_info.py version        # the package version
    python .github/scripts/release_info.py notes VERSION  # that version's CHANGELOG entry

``version`` prints the ``__version__`` literal of ``src/qhubsim/__init__.py`` (the one
pyproject.toml reads). ``notes`` prints the body of the ``## VERSION`` section of
``CHANGELOG.md``, without its heading, and exits 1 when there is no such section or it is
empty. Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def version() -> str:
    text = (ROOT / "src" / "qhubsim" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__ = "([^"]+)"', text, re.MULTILINE)
    if not m:
        raise SystemExit("no __version__ literal in src/qhubsim/__init__.py")
    return m.group(1)


def notes(ver: str) -> str:
    body: list[str] | None = None
    for line in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if body is not None:
                break
            if line[3:].strip() == ver:
                body = []
        elif body is not None:
            body.append(line)
    text = "\n".join(body or []).strip()
    if not text:
        raise SystemExit(f"CHANGELOG.md has no entry for {ver}")
    return text + "\n"


def main(argv: list[str]) -> int:
    if argv == ["version"]:
        print(version())
        return 0
    if len(argv) == 2 and argv[0] == "notes":
        sys.stdout.write(notes(argv[1]))
        return 0
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
