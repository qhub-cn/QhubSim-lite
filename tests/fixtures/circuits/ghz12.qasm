OPENQASM 3.0;
include "stdgates.inc";
// 12-qubit GHZ state. Clifford -> method "auto" runs it on the stabilizer tableau.
// Deterministic support set: all-zeros / all-ones only.
qubit[12] q;
bit[12] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
cx q[2], q[3];
cx q[3], q[4];
cx q[4], q[5];
cx q[5], q[6];
cx q[6], q[7];
cx q[7], q[8];
cx q[8], q[9];
cx q[9], q[10];
cx q[10], q[11];
measure q -> c;
