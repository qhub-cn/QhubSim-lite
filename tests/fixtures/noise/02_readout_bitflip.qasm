OPENQASM 3.0;
include "stdgates.inc";
// 2. Readout error: a bit flip attached to each measurement.
//
// An annotation on a `measure` statement applies the channel to the qubit just
// before it is read out, which is how a classical readout error is written.
//
// Ideal:  GHZ on 4 qubits, "0000" and "1111" at 50 % each.
// Noisy:  each readout flips independently with p = 0.05, so the two ideal
//         strings keep 0.95^4 = 81.5 % of the shots between them; strings at
//         Hamming distance 1 from an ideal one get 4 * 0.05 * 0.95^3 = 17.1 %
//         in total (about 2.1 % each), distance 2 about 1.4 % in total.
//
// Clifford + Pauli noise: the tableau route again, exact per shot.
qubit[4] q;
bit[4] c;

h q[0];
cx q[0], q[1];
cx q[1], q[2];
cx q[2], q[3];

@noise.bit_flip(0.05) measure q[0] -> c[0];
@noise.bit_flip(0.05) measure q[1] -> c[1];
@noise.bit_flip(0.05) measure q[2] -> c[2];
@noise.bit_flip(0.05) measure q[3] -> c[3];
