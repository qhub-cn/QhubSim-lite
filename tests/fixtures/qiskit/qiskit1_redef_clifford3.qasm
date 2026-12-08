OPENQASM 3.0;
include "stdgates.inc";
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
gate rzx(p0) _gate_q_0, _gate_q_1 {
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
}
gate ecr _gate_q_0, _gate_q_1 {
  rzx(pi/4) _gate_q_0, _gate_q_1;
  x _gate_q_0;
  rzx(-pi/4) _gate_q_0, _gate_q_1;
}
bit[3] c;
qubit[3] q;
h q[0];
sxdg q[1];
ecr q[0], q[1];
s q[2];
ecr q[1], q[2];
sxdg q[2];
cx q[2], q[0];
h q[1];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
