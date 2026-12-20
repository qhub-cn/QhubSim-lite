OPENQASM 3.0;
include "stdgates.inc";
// 7. Noise in a dynamic circuit (mid-circuit measurement and `if` feedback).
//
// A dynamic circuit runs one trajectory per shot (fresh state and classical
// bits each shot), with the noise sampled inline on that walk; --trajectories
// and --sampling-mode do not apply. The channel here is amplitude damping, so
// the run takes the per-shot state-vector path (a Pauli-only version of the
// same circuit would take the dynamic tableau instead).
//
// q[0] is measured in superposition; its outcome decides whether q[1] is
// flipped; q[1] then relaxes with gamma = 0.2 before readout.
//   c[0] = 0 (50 %): q[1] stays |0>              -> "000"
//   c[0] = 1 (50 %): q[1] = |1>, keeps it w.p. 0.8 -> "011" (40 %), "001" (10 %)
// Keys read c[2] c[1] c[0] (q[2] is idle, so c[2] is always 0):
// P(000) = 0.5, P(011) = 0.4, P(001) = 0.1, P(010) = 0.
qubit[3] q;
bit[3] c;

h q[0];
c[0] = measure q[0];
if (c[0]) x q[1];
@noise.amplitude_damping(0.2)
id q[1];
c[1] = measure q[1];
c[2] = measure q[2];
