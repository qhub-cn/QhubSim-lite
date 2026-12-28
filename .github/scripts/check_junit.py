#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check a pytest JUnit report from a machine without a GPU.

    python .github/scripts/check_junit.py REPORT.xml [--floor N | --floor-file FILE]
                                          [--min-gpu-skips N]

GitHub's runners have no GPU, so every CuPy case of the suite is skipped there. This checks
that they really were collected and skipped for that reason, and did not vanish from the
count:

* no test failed or errored;
* every skipped test was skipped for a GPU reason (:data:`GPU_REASONS`), and there are at
  least ``--min-gpu-skips`` of them (default 1);
* with ``--floor`` or ``--floor-file`` (the first line of the file that is a number, as in
  ``tests/test-floor``), the report holds at least that many tests.

It prints one summary line and exits 1 when a check fails. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET  # nosec B405: reads the junit.xml this job wrote
from collections import Counter
from pathlib import Path

GPU_REASONS = (
    "cupy backend unusable",           # tests/conftest.py: the backend and gpu_backend fixtures
    "auto is NumPy here",              # tests/test_readme_examples.py: the CuPy re-run of a block
)
"""The skip reasons (prefixes) of the tests that need a GPU."""


def floor_from_file(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.fullmatch(r"\d+", line.strip()):
            return int(line.strip())
    raise SystemExit(f"{path}: no line holds a test count")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--floor", type=int, help="the fewest tests the report must hold")
    group.add_argument("--floor-file", type=Path, help="a file whose first number is the floor")
    ap.add_argument("--min-gpu-skips", type=int, default=1,
                    help="the fewest tests that must be skipped for a GPU reason")
    args = ap.parse_args(argv)

    cases = ET.parse(args.report).getroot().iter("testcase")  # nosec B314
    outcome: Counter[str] = Counter()
    gpu_skips = 0
    other_skips: list[str] = []
    bad: list[str] = []
    for case in cases:
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        skipped = case.find("skipped")
        if case.find("failure") is not None or case.find("error") is not None:
            outcome["failed"] += 1
            bad.append(name)
        elif skipped is not None:
            outcome["skipped"] += 1
            reason = skipped.get("message", "")
            if reason.startswith(GPU_REASONS):
                gpu_skips += 1
            else:
                other_skips.append(f"{name}: {reason}")
        else:
            outcome["passed"] += 1
    total = sum(outcome.values())
    floor = args.floor if args.floor is not None else (
        floor_from_file(args.floor_file) if args.floor_file else None)

    problems = []
    if bad:
        problems.append(f"{len(bad)} failed or errored: {', '.join(bad[:10])}")
    if other_skips:
        problems.append(f"{len(other_skips)} skipped for a reason that is not the missing GPU: "
                        + "; ".join(other_skips[:10]))
    if gpu_skips < args.min_gpu_skips:
        problems.append(f"{gpu_skips} tests skipped for the missing GPU, fewer than "
                        f"{args.min_gpu_skips}: were the CuPy cases collected?")
    if floor is not None and total < floor:
        problems.append(f"{total} tests in the report, fewer than the floor {floor}")
    print(f"{args.report}: {total} tests, {outcome['passed']} passed, {outcome['skipped']} "
          f"skipped ({gpu_skips} for the missing GPU), {outcome['failed']} failed; floor "
          f"{floor if floor is not None else 'not applied'}: "
          + ("ok" if not problems else "FAIL"))
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
