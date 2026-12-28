OPENQASM 3.0;
include "stdgates.inc";
// Custom-gate cross-validation fixture: NESTED user gate defs.
// `bell` prepares a Bell pair; `ent3` reuses it and adds a CX to build a GHZ3.
// The parser inlines both bodies, so the call is the gate sequence
// (h q0; cx q0,q1; cx q1,q2). Every gate in it is Clifford, so method "auto"
// runs the circuit on the stabilizer tableau and method "statevector" on the
// state vector. Deterministic
// support set: all-0 / all-1 ("000"/"111").
gate bell a, b { h a; cx a, b; }
gate ent3 a, b, c { bell a, b; cx b, c; }
qubit[3] q;
bit[3] c;
ent3 q[0], q[1], q[2];
measure q -> c;
