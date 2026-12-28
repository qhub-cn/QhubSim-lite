OPENQASM 3.0;
include "stdgates.inc";
// Custom-gate cross-validation fixture: a PARAMETERISED user gate whose body
// uses the formal parameter in an angle expression. `myrot(theta) q { ry(theta) q; }`
// invoked with pi/3 must substitute the value correctly (a wrong substitution
// changes the populations, so this checks parameter binding against the reference counts).
// q[2] is idle (never touched, so c[2], the leftmost key character, is 0).
// After ry(pi/3) on q0 (P(1)=sin^2(pi/6)=0.25), h on q1, then cx q0->q1, the
// four-outcome distribution over key "c2 q1 q0" is 000:0.375 010:0.375 001:0.125 011:0.125.
gate myrot(theta) q { ry(theta) q; }
qubit[3] q;
bit[3] c;
myrot(pi / 3) q[0];
h q[1];
cx q[0], q[1];
measure q -> c;
