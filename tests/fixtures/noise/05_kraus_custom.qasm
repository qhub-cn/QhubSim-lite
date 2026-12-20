OPENQASM 3.0;
include "stdgates.inc";
// 5. A custom channel given as Kraus operators.
//
// `@noise.kraus(krauses=[...])` takes a list of operators. Each operator is a
// list of [re, im] pairs in row-major order; four pairs make a 2x2 matrix
// (the shape is inferred, so sixteen pairs would be a 4x4 two-qubit channel).
// Entries may be constant expressions (sqrt, pi, arithmetic).
//
// This writes amplitude damping with gamma = 0.3 by hand:
//     K0 = [[1, 0], [0, sqrt(1 - gamma)]]     K1 = [[0, sqrt(gamma)], [0, 0]]
// so the result must match 03_amplitude_damping_idle.qasm: P(001) = 0.7,
// P(000) = 0.3 (q[1], q[2] are idle, as in 03).
//
// The operators must satisfy sum_i K_i^dagger K_i = I; the parser checks this.
qubit[3] q;
bit[3] c;

x q[0];
@noise.kraus(krauses=[
  [[1, 0], [0, 0],         [0, 0], [sqrt(0.7), 0]],
  [[0, 0], [sqrt(0.3), 0], [0, 0], [0, 0]]
])
id q[0];
c = measure q;
