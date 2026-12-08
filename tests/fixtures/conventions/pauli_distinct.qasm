OPENQASM 3.0;
include "stdgates.inc";
// One pauli(p1, p2, p3) channel, distinct weights, on |0>, |+> and |+i>, each read in its own
// basis: P(c[0] = 1) = p1 + p2, P(c[1] = 1) = p2 + p3, P(c[2] = 1) = p1 + p3.
qubit[3] q;
bit[3] c;
h q[1]; h q[2]; s q[2];
@noise.pauli(0.02, 0.05, 0.11) id q[0];
@noise.pauli(0.02, 0.05, 0.11) id q[1];
@noise.pauli(0.02, 0.05, 0.11) id q[2];
h q[1]; sdg q[2]; h q[2];
c = measure q;
