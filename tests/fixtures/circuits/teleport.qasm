OPENQASM 3.0;
include "stdgates.inc";
// 3-qubit teleportation of a |1> payload (prepared on q0 by the leading x).
// q1,q2 are the Bell pair; q2 receives the state. Two mid-circuit measures
// (c[0], c[1]) feed the classical X/Z corrections on q2. The teleported bit is
// read into c[2] (the leftmost char of the 3-char key) and is 1 on EVERY shot.
qubit[3] q;
bit[3] c;
x q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c[1]) x q[2];
if (c[0]) z q[2];
measure q[2] -> c[2];
