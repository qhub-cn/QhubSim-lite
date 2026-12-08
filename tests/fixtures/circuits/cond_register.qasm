OPENQASM 3.0;
include "stdgates.inc";
// Whole-register comparison: a 2-bit register r is prepared to 0b10 = 2 (x on q1
// only), so `if (r == 2)` fires and flips q2 into the 1-bit output register c.
// Deterministic: clbits are [r0=0, r1=1, c0=2] -> key "110".
qubit[3] q;
bit[2] r;
bit[1] c;
x q[1];
measure q[0] -> r[0];
measure q[1] -> r[1];
if (r == 2) x q[2];
measure q[2] -> c[0];
