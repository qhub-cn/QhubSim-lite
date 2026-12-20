OPENQASM 3.0;
include "stdgates.inc";
// 1. Two-qubit depolarizing noise on the entangling gate of a Bell pair.
//
// `@noise.<channel>(...)` on the line before a gate attaches the channel to that
// gate; it acts on the gate's qubits right after the gate. `bits` is the
// channel's arity and must equal the gate's qubit count (it is required).
//
// Ideal:  "00" and "11" at 50 % each.
// Noisy:  E(rho) = (1-p) rho + p I/4 with p = 0.1, so
//         P(00) = P(11) = (1-p)/2 + p/4 = 0.475,  P(01) = P(10) = p/4 = 0.025.
//
// Everything here is Clifford and the noise is Pauli, so the simulator runs it
// on the stabilizer tableau (metadata.dispatch_path = "stabilizer") — exact
// sampling, one trajectory per shot, under the default --method auto.
qubit[2] q;
bit[2] c;

h q[0];
@noise.depolarizing(probability=0.1, bits=2)
cx q[0], q[1];
c = measure q;
