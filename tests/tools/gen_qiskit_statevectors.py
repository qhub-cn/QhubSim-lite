# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qiskit's state vectors of the convention circuits, a second external pin for QhubSim-lite.

For each circuit file, every line holding a ``measure`` is dropped, the rest is read by
``qiskit.qasm3.loads`` and its state vector is ``qiskit.quantum_info.Statevector`` of the
circuit, global phase included. Qiskit's index order is QhubSim-lite's: bit q of the
amplitude index is qubit q. ``sxdg``, ``ecr``, ``u``, ``toffoli`` and ``fredkin``, built-ins
of the dialect that OpenQASM 3's ``stdgates.inc`` does not declare (and
``qiskit.qasm3.loads`` therefore does not know), are given to the importer as gate
definitions of Qiskit's own decompositions (``DEFINITIONS``, global phase included), and a
three-parameter ``cu`` gets its γ = 0; each definition is first checked to be exactly
Qiskit's ``SXdgGate``, ``ECRGate``, ``UGate``, ``CCXGate`` or ``CSwapGate`` (``Operator``
equality to 1e-12), and the script fails if one is not. A circuit the importer refuses is
recorded with the error instead of a vector. Each circuit records its input path and
SHA-256; ``--run-id`` is recorded as ``reference_run``, which ``tests/test_conventions.py``
requires to equal the one of ``tests/golden/conventions/MANIFEST.json``.

Run with ``qiskit`` and ``qiskit-qasm3-import`` installed, from the repository root::

    python tests/tools/gen_qiskit_statevectors.py --run-id reference-2026-11 \
        --out tests/fixtures/conventions/qiskit_statevectors.json \
        tests/fixtures/conventions/{gates1q,gates2q,modifiers,gphase_bodies,clifford6}.qasm

The test suite only reads the JSON this writes; it never runs the script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

DEFINITIONS = {   # name -> (its definition, the call that checks it)
    "sxdg": ("gate sxdg a { gphase(-pi/4); s a; h a; s a; }", "sxdg q[0];"),
    "ecr": ("gate ecr a, b { gphase(-pi/4); s a; sx b; cx a, b; x a; }", "ecr q[0], q[1];"),
    # not u(t, p, l): the importer read the parameter p as something else (U off by 0.73)
    "u": ("gate u(a0, a1, a2) a { U(a0, a1, a2) a; }", "u(0.3, -0.7, 1.1) q[0];"),
    "toffoli": ("gate toffoli a, b, c { ccx a, b, c; }", "toffoli q[0], q[1], q[2];"),
    "fredkin": ("gate fredkin a, b, c { cswap a, b, c; }", "fredkin q[0], q[1], q[2];"),
}
_HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


_CU3 = re.compile(r"\bcu\(([^,()]+),([^,()]+),([^,()]+)\)")


def with_definitions(text: str) -> str:
    """``text`` with every definition of DEFINITIONS after its include line, and each
    three-parameter ``cu`` (the dialect's form, γ = 0) written with its γ, as
    ``stdgates.inc`` declares ``cu`` and Qiskit's importer requires."""
    text = _CU3.sub(r"cu(\1,\2,\3, 0)", text)
    lines = text.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("include")) + 1
    return "\n".join(lines[:at] + [d for d, _ in DEFINITIONS.values()] + lines[at:]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="",
                    help="the reference run the vectors belong to, recorded as reference_run")
    ap.add_argument("circuits", nargs="+")
    args = ap.parse_args()

    import numpy as np
    import qiskit
    import qiskit.qasm3 as qasm3
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library import CCXGate, CSwapGate, ECRGate, SXdgGate, UGate
    from qiskit.quantum_info import Operator, Statevector

    try:
        import qiskit_qasm3_import
        importer = qiskit_qasm3_import.__version__
    except Exception:
        importer = "unknown"
    gates = {"sxdg": SXdgGate(), "ecr": ECRGate(), "u": UGate(0.3, -0.7, 1.1),
             "toffoli": CCXGate(), "fredkin": CSwapGate()}
    for name, (_, call) in DEFINITIONS.items():
        k = gates[name].num_qubits
        loaded = qasm3.loads(with_definitions(_HEADER + f"qubit[{k}] q;\n{call}\n"))
        ref = QuantumCircuit(k)
        ref.append(gates[name], list(range(k)))
        diff = float(np.abs(Operator(loaded).data - Operator(ref).data).max())
        print(f"definition {name}: max |imported - Qiskit's {type(gates[name]).__name__}| "
              f"= {diff:.2e}")
        if not diff <= 1e-12:
            print(f"definition {name} is not Qiskit's gate", file=sys.stderr)
            return 1
    out: dict = {"generator": "tests/tools/gen_qiskit_statevectors.py",
                 "reference_run": args.run_id,
                 "qiskit": qiskit.__version__, "qiskit_qasm3_import": importer,
                 "numpy": np.__version__, "python": platform.python_version(),
                 "index_order": "bit q of the amplitude index is qubit q",
                 "definitions": {n: d for n, (d, _) in DEFINITIONS.items()},
                 "circuits": {}}
    rc = 0
    for path in args.circuits:
        name = Path(path).stem
        raw = Path(path).read_bytes()
        source = {"input": path, "input_sha256": hashlib.sha256(raw).hexdigest()}
        text = "\n".join(ln for ln in raw.decode("utf-8").splitlines()
                         if "measure" not in ln) + "\n"
        try:
            circ = qasm3.loads(with_definitions(text))
            sv = Statevector(circ).data
            out["circuits"][name] = {
                **source,
                "num_qubits": circ.num_qubits, "global_phase": float(circ.global_phase),
                "statevector": [[float(a.real), float(a.imag)] for a in sv]}
            print(f"{name}: {circ.num_qubits} qubits, {len(circ.data)} instructions, "
                  f"|sv| = {float(np.linalg.norm(sv)):.15f}")
        except Exception as exc:
            out["circuits"][name] = {**source, "error": f"{type(exc).__name__}: {exc}"}
            print(f"{name}: refused: {type(exc).__name__}: {exc}", file=sys.stderr)
            rc = 1
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
