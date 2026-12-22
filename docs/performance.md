# Performance

The state-vector simulator beside Qiskit Aer 0.17.2 on three devices, in single and in
double precision.

![NVIDIA GH200, GPU: compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec, single and double precision](_static/speed-gh200-gpu.svg)

![NVIDIA GH200, CPU: compute time of QhubSim-lite and Qiskit Aer, single and double precision](_static/speed-gh200-cpu.svg)

![AMD MI250X: compute time of QhubSim-lite and Qiskit Aer, single and double precision](_static/speed-mi250x.svg)

## Environment

| Device | QhubSim-lite | Qiskit Aer 0.17.2 |
|---|---|---|
| NVIDIA GH200 GPU, 96 GiB | cupy-cuda13x 14.2.0, CUDA 13.1 | built with CUDA 12.8, without and with cuStateVec 1.13 (cuQuantum 26.03) |
| the GH200's CPU, 70 Neoverse-V2 cores | NumPy 2.4.6 and its OpenBLAS, 70 threads | 70 threads |
| one GCD of an AMD MI250X, 64 GiB | amd-cupy 13.5.1, ROCm 7.0.2 | built for ROCm 7.2.3 |

Python 3.11 throughout. On each device the simulators ran one after the other in one job on
one node. The GH200 ran QhubSim-lite 0.0.1, the MI250X the code with the fusion planner that
followed it.

## Circuits

Random circuits of 50 layers on 10 to 33 qubits. A layer is a `U` gate with random angles on
every qubit, then `cx` on neighbouring pairs, the pairing shifted by one qubit in every other
layer. Every qubit is measured at the end:

```qasm
// not run
U(pi/4, pi, pi/8) q[0];
U(pi/2, 0, pi/3) q[1];
U(pi, pi/4, 3*pi/4) q[2];
U(0, pi/8, pi/2) q[3];
cx q[0], q[1];
cx q[2], q[3];
```

## Parameters

- Both simulators read the same OpenQASM 3 file. Aer runs it as loaded, without
  `qiskit.transpile`; each simulator fuses gates at its own default.
- `method="statevector"`, 1000 shots, seed 0.
- One process per circuit: one run untimed, then three timed. The figures show the median.
- The time covers gates and sampling: `compute_time_s` here, the experiment's `time_taken`
  in Aer.

## Reading the figures

**GH200 GPU.** From 23 qubits on QhubSim-lite is 1.5 to 1.7 times as fast as Aer in both
precisions. cuStateVec gains Aer 8 % in single precision and nothing in double. Up to 20
qubits Aer is level or faster; below 15, where a run takes a few milliseconds, Aer without
cuStateVec needs half the time.

**GH200 CPU.** In single precision QhubSim-lite is 1.1 to 1.3 times as fast from 22 qubits
on, and Aer up to 1.8 times as fast from 15 to 20. In double precision Aer leads from 15 to
26 qubits, by up to 2 times at 17, and the two are within 6 % from 27 qubits on.

**MI250X.** From 22 qubits on QhubSim-lite is 2.7 to 3.8 times as fast in single precision and
1.7 to 2 times in double. Aer takes the same time in both precisions on this device
(19 s and 20 s at 30 qubits), QhubSim-lite twice as long in double (5.0 s and 10.0 s). Up to
14 qubits the two are level in single precision.

**Largest circuit.** QhubSim-lite keeps the state and one temporary of the same size, so it
stops one qubit before Aer on the GH200: at 32 qubits in single and 31 in double precision.
On the MI250X it runs 31 and 30 qubits, Aer 31 in both.
