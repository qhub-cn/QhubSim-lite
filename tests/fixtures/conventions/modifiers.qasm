OPENQASM 3.0;
include "stdgates.inc";
// ctrl, negctrl, inv and pow, alone and chained; integer, negative and fractional powers
// (none at an eigenvalue -1, where a fractional power depends on the branch taken).
qubit[5] q;
bit[5] c;
// a product prefix: every qubit at its own angles, so no output is symmetric
ry(0.31) q[0]; ry(0.87) q[1]; ry(1.42) q[2]; ry(2.03) q[3]; ry(2.61) q[4];
rz(0.27) q[0]; rz(-0.53) q[1]; rz(0.91) q[2]; rz(-1.37) q[3]; rz(1.73) q[4];
ctrl @ ry(0.93) q[0], q[1];
negctrl @ rx(0.61) q[1], q[2];
ctrl(2) @ h q[0], q[2], q[3];
negctrl(2) @ u(0.4, 0.3, -0.2) q[1], q[3], q[4];
ctrl @ negctrl @ x q[0], q[4], q[2];
inv @ u(0.37, 1.02, -0.66) q[3];
inv @ ecr q[2], q[4];
inv @ t q[1];
h q[1];
pow(2) @ t q[0];
pow(3) @ sx q[4];
pow(-1) @ s q[2];
h q[0]; h q[2];
pow(0.5) @ ry(1.3) q[3];
pow(0.37) @ u(0.9, 0.4, -0.7) q[1];
pow(-0.25) @ rz(0.8) q[0];
ctrl @ pow(0.5) @ u(1.1, -0.3, 0.6) q[4], q[0];
inv @ pow(0.3) @ ry(1.7) q[2];
pow(2) @ inv @ s q[3];
pow(0.5) @ pow(0.5) @ ctrl @ s q[1], q[2];
ctrl @ inv @ ctrl @ rx(0.5) q[0], q[1], q[3];
negctrl @ pow(1.5) @ p(0.9) q[4], q[1];
h q[0]; h q[1]; h q[2]; ry(0.6) q[3]; h q[4];
c = measure q;
