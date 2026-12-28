OPENQASM 3.0;
include "stdgates.inc";
// Dynamic (if-feedback) + amplitude damping (not a mixture of unitaries, so not a
// Pauli channel -> NOT tableau-eligible: "auto" and "statevector" both take the dynamic state-vector route).
// q2 idle. h,measure q0 (50/50); if c0 set q1; amplitude_damping(0.2)
// on q1 then measure. key = c2 c1 c0: "000"=0.5, "011"=0.4, "001"=0.1.
qubit[3] q;
bit[3] c;
h q[0];
c[0] = measure q[0];
if (c[0]) x q[1];
@noise.amplitude_damping(0.2) id q[1];
measure q[1] -> c[1];
measure q[2] -> c[2];
