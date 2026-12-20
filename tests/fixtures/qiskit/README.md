# Qiskit-exported circuits with `gate sxdg` and `gate ecr`

`qiskit.qasm3.dumps` writes a `gate` definition for every gate that OpenQASM 3's
`stdgates.inc` does not declare, so a circuit holding an `SXdgGate` and an `ECRGate` arrives
with `gate sxdg …` and `gate ecr …` ahead of its first call. These six files are that output,
byte for byte, as Qiskit wrote them:

| File | Written by | Contents |
|---|---|---|
| `qiskit_redef_mix3.qasm` | qiskit 2.5.2 | 3 qubits: `ry` layers, `rx`, `t`, three `ecr`, three `sxdg`; outcomes 000 0.351, 001 0.089, 010 0.048, 011 0.012, 100 0.299, 101 0.163, 110 0.031, 111 0.006 |
| `qiskit_redef_mix3_builtin.qasm` | qiskit 2.5.2, `basis_gates=["sxdg", "ecr"]` | the same circuit calling the two gates without a definition |
| `qiskit1_redef_mix3.qasm` | qiskit 1.4.6 | the same circuit; its `ecr` is built from `rzx(pi/4)` pieces, with a `gate rzx` before it |
| `qiskit_redef_clifford3.qasm` | qiskit 2.5.2 | a 3-qubit Clifford circuit with two `ecr` and two `sxdg`; 001, 011, 101, 111 at 1/4 each |
| `qiskit_redef_clifford3_builtin.qasm` | qiskit 2.5.2, `basis_gates=["sxdg", "ecr"]` | the same circuit without definitions |
| `qiskit1_redef_clifford3.qasm` | qiskit 1.4.6 | the same circuit, `ecr` from `rzx(pi/4)` |

Qiskit 2.5.2 writes `ecr` as `s; sx; cx; x` and `sxdg` as `s; h; s`: the definition circuits
of the gates without their global phase 7π/4, so each body is e^{iπ/4} times its gate. The
parser reads each definition as the built-in gate with that global phase
([docs/qasm3.md](../../../docs/qasm3.md#defining-a-built-in-gate)), so every file parses to
the op stream of its `_builtin` twin. `tests/test_parser.py` and `tests/test_clifford.py`
check that, and the stabilizer route of the Clifford circuits.
