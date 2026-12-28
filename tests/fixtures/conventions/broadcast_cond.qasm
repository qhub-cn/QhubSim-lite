OPENQASM 3.0;
include "stdgates.inc";
// Register broadcasting and register / bit conditions after mid-circuit measures.
qubit[4] q;
bit[2] a;
bit[2] b;
ry(0.7) q[0]; ry(1.3) q[1]; ry(2.1) q[2]; ry(0.4) q[3];
rx(0.35) q;
cx q[0:1], q[2:3];
a = measure q[0:1];
if (a == 2) x q[2];
if (a[0]) { ry(0.8) q[3]; } else { rz(0.6) q[3]; h q[3]; }
if (a != 1) cx q[2], q[3];
if (!a) { h q[2]; }
b = measure q[2:3];
