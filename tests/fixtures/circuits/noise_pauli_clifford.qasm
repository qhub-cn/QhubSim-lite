OPENQASM 3.0;
include "stdgates.inc";
// GHZ3 with single-qubit Pauli noise on each qubit (pauli is a 1-qubit channel,
// so it attaches to 1-qubit gates only). Clifford gate content + Pauli-only noise
// -> method "auto" runs it on the stabilizer tableau (one trajectory per shot) and
// "statevector" on the trajectory route. Distribution stays concentrated on 000/111.
qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
@noise.pauli(0.03, 0.03, 0.03) id q[0];
@noise.pauli(0.03, 0.03, 0.03) id q[1];
@noise.pauli(0.03, 0.03, 0.03) id q[2];
measure q -> c;
