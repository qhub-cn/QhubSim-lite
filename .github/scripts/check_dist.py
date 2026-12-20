#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check what the built sdist and wheel hold.

    python .github/scripts/check_dist.py DIST_DIR

``DIST_DIR`` holds exactly one ``qhubsim_lite-<version>.tar.gz`` and one
``qhubsim_lite-<version>-py3-none-any.whl``, of the version in
``src/qhubsim/__init__.py``. The wheel holds the package (``qhubsim`` and
``qhubsim.qasm3``, ``py.typed``), the licence files and the console script, and nothing
from ``tests/``, ``docs/`` or ``.github/``; its METADATA names the SPDX licence, both licence
files, the project URLs and Shusen Liu as the only author and maintainer. The sdist holds the
sources, the tests, the documentation and the licence files, and no ``.github/`` or build
output. Prints both file lists and exits 1 on a problem. Standard
library only.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHOR_EMAIL = "liushusen@qhub.cn"
"""The one author and maintainer's address, the only one the metadata may name."""


def version() -> str:
    text = (ROOT / "src" / "qhubsim" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__ = "([^"]+)"', text, re.MULTILINE)
    if not m:
        raise SystemExit("no __version__ literal in src/qhubsim/__init__.py")
    return m.group(1)


def check_wheel(path: Path, ver: str) -> list[str]:
    names = zipfile.ZipFile(path).namelist()
    print(f"{path.name}: {len(names)} files")
    for n in names:
        print(f"  {n}")
    info = f"qhubsim_lite-{ver}.dist-info"
    meta = zipfile.ZipFile(path).read(f"{info}/METADATA").decode()
    need = {"qhubsim/__init__.py", "qhubsim/py.typed", "qhubsim/cli.py",
            "qhubsim/qasm3/__init__.py", "qhubsim/qasm3/parser.py",
            f"{info}/licenses/LICENSE", f"{info}/licenses/NOTICE", f"{info}/entry_points.txt"}
    problems = [f"wheel lacks {n}" for n in sorted(need - set(names))]
    top = {n.split("/", 1)[0] for n in names}
    problems += [f"wheel has a top-level {t}" for t in sorted(top - {"qhubsim", info})]
    problems += [f"wheel has {n}" for n in names
                 if {"tests", "docs", ".github"} & set(n.split("/")[:-1])
                 or n.endswith((".pyc", ".orig", ".rej"))]
    fields = set(meta.splitlines())
    for want in (f"Version: {ver}", "License-Expression: AGPL-3.0-or-later",
                 "License-File: LICENSE", "License-File: NOTICE", "Requires-Python: >=3.10"):
        if want not in fields:
            problems.append(f"METADATA lacks '{want}'")
    if not any(f.startswith("Project-URL: Source, https://github.com/qhub-cn/QhubSim-lite")
               for f in fields):
        problems.append("METADATA lacks the Source URL")
    emails = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", meta.split("\n\n", 1)[0]))
    if emails != {AUTHOR_EMAIL}:
        problems.append(f"METADATA's header names {sorted(emails)}, not only {AUTHOR_EMAIL}")
    if f"Author-email: Shusen Liu <{AUTHOR_EMAIL}>" not in fields:
        problems.append("METADATA does not name Shusen Liu as the only author")
    entry = zipfile.ZipFile(path).read(f"{info}/entry_points.txt").decode()
    if "qhubsim = qhubsim.cli:main" not in entry:
        problems.append("the console script qhubsim is not declared")
    return problems


def check_sdist(path: Path, ver: str) -> list[str]:
    prefix = f"qhubsim_lite-{ver}/"
    with tarfile.open(path) as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
    print(f"{path.name}: {len(names)} files")
    for n in names:
        print(f"  {n}")
    if not all(n.startswith(prefix) for n in names):
        return [f"sdist files outside {prefix}"]
    rel = {n[len(prefix):] for n in names}
    need = {"pyproject.toml", "README.md", "README.en.md", "CHANGELOG.md", "LICENSE", "NOTICE",
            "PKG-INFO",
            "src/qhubsim/__init__.py", "src/qhubsim/py.typed",
            "tests/conftest.py", "tests/test_readme_examples.py", "tests/test-floor",
            "docs/reference.md", "docs/design.md", "docs/conf.py"}
    problems = [f"sdist lacks {n}" for n in sorted(need - rel)]
    problems += [f"sdist has {n}" for n in sorted(rel)
                 if n.startswith((".github/", "dist/", "build/", "venv/", "docs/_build/"))
                 or "__pycache__" in n]
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    dist, ver = Path(argv[0]), version()
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    want_w, want_s = f"qhubsim_lite-{ver}-py3-none-any.whl", f"qhubsim_lite-{ver}.tar.gz"
    if [p.name for p in wheels] != [want_w] or [p.name for p in sdists] != [want_s]:
        print(f"{dist}: expected {want_w} and {want_s}, found "
              f"{[p.name for p in wheels + sdists]}")
        return 1
    problems = check_wheel(wheels[0], ver) + check_sdist(sdists[0], ver)
    print("dist check: " + ("ok" if not problems else "FAIL"))
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
