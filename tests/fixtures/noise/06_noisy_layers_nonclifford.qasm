OPENQASM 3.0;
include "stdgates.inc";
// 6. A small non-Clifford circuit with a noise model on every gate — the
//    typical "device-like" setting, and the case where the trajectory
//    settings matter.
//
// Model: every 1-qubit gate carries 1-qubit depolarizing noise (p = 0.002)
// AND dephasing (two annotations stacked on one gate apply in order, both
// after the gate); every cx carries 2-qubit depolarizing noise (p = 0.01),
// followed by dephasing on each of its qubits; the readout flips with p = 0.02.
//
// A channel must span exactly the qubits of the op it decorates: a 1-qubit
// phase_damping cannot sit on a 2-qubit cx. Per-qubit noise after a 2-qubit
// gate is written as an annotated `id` on each qubit, as below.
//
// The ry angles make the circuit non-Clifford, so it runs as Monte-Carlo
// trajectories on the state vector (dispatch_path = "batched_trajectory":
// a batch of trajectories at a time, on the CPU or on a GPU).
// Two settings control the sampling:
//   --trajectories N        how many noise realisations (0 = auto, 1060: count
//                           frequencies within +-0.05 at 99 % confidence)
//   --sampling-mode average        (default) each of the T trajectories draws
//                                  min(shots, max(1024, ceil(16*shots/T)))
//                                  samples; the summed counts are rescaled
//                                  to `shots`
//   --sampling-mode per_trajectory one trajectory per shot, one sample each —
//                                  Aer's noisy-shot semantics, costs a full
//                                  circuit pass per shot
// There is no closed-form answer here; compare against a noiseless run (delete
// the annotations) or against Qiskit Aer with the same model.
qubit[6] q;
bit[6] c;

@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(0.75) q[0];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.71) q[1];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.16) q[2];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.90) q[3];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.97) q[4];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(0.21) q[5];

@noise.depolarizing(0.01, 2)
cx q[0], q[1];
@noise.phase_damping(0.005) id q[0];
@noise.phase_damping(0.005) id q[1];
@noise.depolarizing(0.01, 2)
cx q[2], q[3];
@noise.phase_damping(0.005) id q[2];
@noise.phase_damping(0.005) id q[3];
@noise.depolarizing(0.01, 2)
cx q[4], q[5];
@noise.phase_damping(0.005) id q[4];
@noise.phase_damping(0.005) id q[5];

@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(0.81) q[0];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(0.74) q[1];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(3.13) q[2];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.48) q[3];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(2.63) q[4];
@noise.depolarizing(0.002, 1) @noise.phase_damping(0.001) ry(1.50) q[5];

@noise.depolarizing(0.01, 2)
cx q[1], q[2];
@noise.phase_damping(0.005) id q[1];
@noise.phase_damping(0.005) id q[2];
@noise.depolarizing(0.01, 2)
cx q[3], q[4];
@noise.phase_damping(0.005) id q[3];
@noise.phase_damping(0.005) id q[4];

@noise.bit_flip(0.02) measure q[0] -> c[0];
@noise.bit_flip(0.02) measure q[1] -> c[1];
@noise.bit_flip(0.02) measure q[2] -> c[2];
@noise.bit_flip(0.02) measure q[3] -> c[3];
@noise.bit_flip(0.02) measure q[4] -> c[4];
@noise.bit_flip(0.02) measure q[5] -> c[5];
