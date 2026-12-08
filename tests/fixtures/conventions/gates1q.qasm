OPENQASM 3.0;
include "stdgates.inc";
// Every one-qubit built-in, each followed by basis-mixing gates so its phases reach the counts.
qubit[5] q;
bit[5] c;
// a product prefix: every qubit at its own angles, so no output is symmetric
ry(0.31) q[0]; ry(0.87) q[1]; ry(1.42) q[2]; ry(2.03) q[3]; ry(2.61) q[4];
rz(0.27) q[0]; rz(-0.53) q[1]; rz(0.91) q[2]; rz(-1.37) q[3]; rz(1.73) q[4];
cx q[0], q[1]; cx q[2], q[3]; cx q[4], q[0];
id q[0]; x q[1]; y q[2]; z q[3]; h q[4];
cx q[1], q[2]; cx q[3], q[4];
s q[0]; sdg q[1]; t q[2]; tdg q[3]; sx q[4];
h q[0]; h q[1]; h q[2]; h q[3];
cx q[0], q[3]; cx q[4], q[2];
sxdg q[0]; rx(0.73) q[1]; ry(-1.21) q[2]; rz(0.66) q[3]; p(1.05) q[4];
h q[3]; h q[4];
cx q[2], q[1]; cx q[0], q[4];
phase(-0.81) q[0]; u1(0.44) q[1]; u2(0.35, -1.12) q[2]; u(0.95, 0.61, -0.28) q[3];
u3(1.33, -0.72, 0.18) q[4];
U(0.58, 1.31, -0.92) q[0];
h q[1];
cx q[3], q[0]; cx q[1], q[4];
h q[0]; sx q[1]; h q[2]; ry(0.5) q[3]; h q[4];
c = measure q;
