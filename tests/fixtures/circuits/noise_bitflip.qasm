OPENQASM 3.0;
include "stdgates.inc";
// 1q bit_flip on |1>: P(q0=0)=0.2, P(q0=1)=0.8. q1,q2 idle (their clbits read 0).
// Clifford + Pauli noise, so method "auto" runs it on the stabilizer tableau
// (one trajectory per shot) and method "statevector" on the batched
// trajectory route; the two routes agree in distribution, not shot for
// shot.
// key = c2 c1 c0: "000"=0.2, "001"=0.8.
qubit[3] q;
bit[3] c;
x q[0];
@noise.bit_flip(0.2) id q[0];
measure q -> c;
