OPENQASM 3.0;
include "stdgates.inc";
// Stacked channels that do not commute, in both orders, and a non-Pauli channel on a measure.
// From |0>: amplitude_damping(0.5) then bit_flip(0.3) gives P(1) = 0.3; the reverse 0.15.
// From |1>: amplitude_damping(0.4) on the measure gives P(1) = 0.6.
qubit[3] q;
bit[3] c;
x q[2];
@noise.amplitude_damping(0.5) @noise.bit_flip(0.3) id q[0];
@noise.bit_flip(0.3) @noise.amplitude_damping(0.5) id q[1];
c[0] = measure q[0];
c[1] = measure q[1];
@noise.amplitude_damping(0.4) measure q[2] -> c[2];
