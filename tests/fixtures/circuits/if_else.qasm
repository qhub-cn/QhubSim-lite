OPENQASM 3.0;
include "stdgates.inc";
// if/else on a coin flip: h q0, measure into c[0], then EITHER x q1 (then-branch)
// OR x q2 (else-branch). Exercises both arms ~50/50. 3 qubits.
// Support set: {"011" (c0=1 -> q1=1), "100" (c0=0 -> q2=1)}.
qubit[3] q;
bit[3] c;
h q[0];
measure q[0] -> c[0];
if (c[0]) x q[1]; else x q[2];
measure q[1] -> c[1];
measure q[2] -> c[2];
