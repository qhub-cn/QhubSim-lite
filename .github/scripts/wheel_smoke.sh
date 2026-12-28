#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Install a built wheel into a new virtual environment, as a user would, and run it there.
#
#   bash .github/scripts/wheel_smoke.sh <wheel> <venv-dir>
#
# From an empty directory outside the checkout: the package must import from the venv, not
# from the checkout's src/; `qhubsim --help` must list the main flags; a three-qubit GHZ
# circuit must run from the console script on the state vector and, with the default method,
# on the stabilizer tableau, giving 100 shots of 000 and 111 only. The venv is left in place
# for the steps that follow (the documentation's tests run against it in CI).
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: bash .github/scripts/wheel_smoke.sh <wheel> <venv-dir>" >&2; exit 2; }
WHEEL=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
VENV=$2

python -m venv "$VENV"
VENV=$(cd "$VENV" && pwd)
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet "$WHEEL"
"$VENV/bin/python" -m pip list | grep -i -E '^(numpy|qhubsim-lite) '

RUN=$(mktemp -d)
cd "$RUN"
"$VENV/bin/python" - "$VENV" <<'PY'
import sys

import qhubsim

print(f"qhubsim {qhubsim.__version__} imported from {qhubsim.__file__}")
sys.exit(0 if qhubsim.__file__.startswith(sys.argv[1] + "/") else 1)
PY

"$VENV/bin/qhubsim" --help > help.txt
head -n 1 help.txt
for flag in --input --output --shots --seed --device --method --precision; do
    grep -q -- "$flag" help.txt || { echo "qhubsim --help does not list $flag" >&2; exit 1; }
done

cat > ghz3.qasm <<'QASM'
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
c = measure q;
QASM
"$VENV/bin/qhubsim" --input ghz3.qasm --output sv.json --shots 100 --seed 1 \
    --method statevector --device cpu
"$VENV/bin/qhubsim" --input ghz3.qasm --output auto.json --shots 100 --seed 1
"$VENV/bin/python" - <<'PY'
import json
import sys

good = True
for name, route in (("sv.json", "state_vector"), ("auto.json", "stabilizer")):
    blob = json.load(open(name, encoding="utf-8"))
    counts, md = blob["counts"], blob["metadata"]
    ok = (blob["status"] == "ok" and sum(counts.values()) == 100
          and set(counts) <= {"000", "111"} and md["dispatch_path"] == route)
    print(f"{name}: status {blob['status']}, engine {blob['engine']}, route "
          f"{md['dispatch_path']}, counts {counts}: {'ok' if ok else 'WRONG'}")
    good = good and ok
sys.exit(0 if good else 1)
PY
rm -rf "$RUN"
echo "wheel smoke test: ok"
