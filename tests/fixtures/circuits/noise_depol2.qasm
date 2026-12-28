OPENQASM 3.0;
include "stdgates.inc";
// 2q depolarizing (bits=2) on a Bell pair (q0,q1); q2 idle.
// E(rho)=(1-p)rho+p*I/4, p=0.2 -> P(00)=P(11)=0.45, P(01)=P(10)=0.05 over (q1,q0).
// Clifford + Pauli -> the stabilizer tableau under method "auto".
// key = c2 c1 c0: "000"=0.45, "011"=0.45, "001"=0.05, "010"=0.05.
qubit[3] q;
bit[3] c;
h q[0];
@noise.depolarizing(0.2, 2) cx q[0], q[1];
measure q -> c;
