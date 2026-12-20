OPENQASM 3.0;
include "stdgates.inc";
// 3. Amplitude damping (T1 relaxation) on an idle qubit.
//
// Noise on a qubit that is waiting, not being gated, is written as an
// annotated identity gate: `id` does nothing, the channel does the work.
//
// amplitude_damping(gamma) takes |1> to |0> with probability gamma and leaves
// |0> alone. It is a state-dependent (Kraus) channel, not a Pauli mixture, so
// the trajectory sampler draws each Kraus branch by its weight on the current
// state — the statevector route, not the tableau.
//
// Ideal:  x prepares |1> on q[0], so "001" at 100 %.
// Noisy:  gamma = 0.3, so P(001) = 0.7 and P(000) = 0.3.
//
// (q[1] and q[2] are idle and never change: their bits are always 0
// and keys read c[2] c[1] c[0].)
qubit[3] q;
bit[3] c;

x q[0];
@noise.amplitude_damping(0.3)
id q[0];
c = measure q;
