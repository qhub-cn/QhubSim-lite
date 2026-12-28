OPENQASM 3.0;
include "stdgates.inc";
// Bell pair on q0,q1 with an idle, unmeasured q2.
// Entirely Clifford -> method "auto" runs it on the stabilizer tableau, method
// "statevector" on the state vector. Deterministic support set: {"00", "11"} (c[1]==c[0]).
qubit[3] q;
bit[2] c;
h q[0];
cx q[0], q[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
