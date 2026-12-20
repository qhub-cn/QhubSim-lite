OPENQASM 3.0;
include "stdgates.inc";
// A non-Clifford circuit with damping, dephasing and depolarizing channels (a trajectory and
// density-matrix golden, asymmetric outcomes).
qubit[3] q;
bit[3] c;
ry(0.6) q[0]; ry(1.7) q[1]; ry(2.4) q[2];
cx q[0], q[1];
@noise.amplitude_damping(0.2) id q[1];
@noise.phase_damping(0.3) h q[2];
@noise.depolarizing(0.1, 2) cx q[1], q[2];
@noise.amplitude_damping(0.15) rx(0.9) q[0];
h q[1];
c = measure q;
