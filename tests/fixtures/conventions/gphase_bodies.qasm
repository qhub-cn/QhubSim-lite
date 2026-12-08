OPENQASM 3.0;
include "stdgates.inc";
// gphase inside gate bodies, made observable by ctrl / negctrl (and carried through inv and pow).
gate gp(a) t { gphase(a); ry(a) t; }
gate pair(a) x, y { gphase(-0.5 * a); cx x, y; rz(a) y; }
gate tri x, y, z { gphase(0.3); h x; ccx x, y, z; }
qubit[4] q;
bit[4] c;
ry(0.42) q[0]; ry(1.13) q[1]; ry(1.91) q[2]; ry(2.47) q[3];
rz(-0.36) q[0]; rz(0.72) q[1]; rz(-1.08) q[2]; rz(1.44) q[3];
ctrl @ gp(0.7) q[0], q[1];
negctrl @ gp(-1.1) q[2], q[3];
ctrl(2) @ gp(0.45) q[0], q[2], q[1];
ctrl @ pair(0.9) q[3], q[0], q[2];
inv @ pair(0.6) q[1], q[3];
pow(2) @ gp(0.35) q[2];
ctrl @ pow(0.5) @ gp(0.8) q[1], q[0];
ctrl @ inv @ gp(1.2) q[2], q[3];
ctrl @ tri q[3], q[0], q[1], q[2];
h q[0]; h q[1]; h q[2]; h q[3];
c = measure q;
