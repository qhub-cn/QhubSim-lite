OPENQASM 3.0;
include "stdgates.inc";
// 4. Phase errors made visible: measure in the X basis.
//
// A Z or Y error on |+> is invisible in the Z basis (both outcomes stay
// 50/50), so this circuit prepares |+>, applies the channel, and rotates back
// with h before measuring: a flipped bit then means the phase was flipped.
//
// q[0]: pauli(p1, p2, p3) applies X, Y, Z with those probabilities.
//       X commutes with the X-basis readout; Y and Z flip it:
//       P(c[0] = 1) = p2 + p3 = 0.05 + 0.05 = 0.10.
// q[1]: phase_damping(lambda) is the T2 dephasing channel; its Z-flip weight
//       is pz = (1 - sqrt(1 - lambda)) / 2, so with lambda = 0.5
//       P(c[1] = 1) = (1 - sqrt(0.5)) / 2 = 0.146.
//
// The two qubits are independent: read each marginal off the counts
// (c[1] is the left character of the key, c[0] the right one).
qubit[2] q;
bit[2] c;

h q[0];
h q[1];

@noise.pauli(0.10, 0.05, 0.05)
id q[0];
@noise.phase_damping(0.5)
id q[1];

h q[0];
h q[1];
c = measure q;
