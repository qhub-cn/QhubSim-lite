OPENQASM 3.0;
include "stdgates.inc";
// Every two- and three-qubit built-in (cu with and without its phase gamma; the toffoli and
// fredkin spellings), operands in both orders.
qubit[5] q;
bit[5] c;
// a product prefix: every qubit at its own angles, so no output is symmetric
ry(0.31) q[0]; ry(0.87) q[1]; ry(1.42) q[2]; ry(2.03) q[3]; ry(2.61) q[4];
rz(0.27) q[0]; rz(-0.53) q[1]; rz(0.91) q[2]; rz(-1.37) q[3]; rz(1.73) q[4];
cx q[0], q[1]; cy q[1], q[2]; cz q[2], q[3]; ch q[3], q[4];
swap q[0], q[4]; ecr q[1], q[3];
h q[0]; h q[2];
crx(0.83) q[0], q[2]; cry(-1.17) q[2], q[4]; crz(1.49) q[4], q[1]; cp(0.77) q[1], q[3];
h q[4]; h q[1];
cu(0.71, 0.23, -0.38) q[3], q[0]; cu(1.21, -0.52, 0.64, 0.45) q[0], q[2];
h q[3];
ccx q[0], q[1], q[2]; cswap q[2], q[3], q[4]; toffoli q[4], q[2], q[0]; fredkin q[1], q[0], q[3];
ecr q[4], q[2]; cy q[3], q[1]; ch q[2], q[0];
h q[0]; h q[1]; sx q[2]; h q[3]; ry(0.4) q[4];
c = measure q;
