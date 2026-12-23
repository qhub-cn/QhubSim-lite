# Performance

The state-vector simulator beside Qiskit Aer 0.17.2 on three devices, in single and in
double precision. The last section adds three NVIDIA RTX cards in single precision.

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

## NVIDIA RTX cards

Single precision on three consumer cards, each beside Qiskit Aer 0.18.4 without and with
cuStateVec. The circuits and parameters are those above. Seconds, the mean of the three timed
runs:

![NVIDIA RTX 5090, RTX 4090 D and RTX 4080 SUPER (32 GB): compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec, single precision](_static/speed-rtx.svg)

| Qubits | RTX 5090: QhubSim-lite | Aer | Aer + cuStateVec | RTX 4090 D: QhubSim-lite | Aer | Aer + cuStateVec | RTX 4080 SUPER: QhubSim-lite | Aer | Aer + cuStateVec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.0100 | 0.0049 | 0.0098 | 0.0063 | 0.0040 | 0.0073 | 0.0167 | 0.0052 | 0.0119 |
| 12 | 0.0114 | 0.0070 | 0.0109 | 0.0085 | 0.0069 | 0.0085 | 0.0207 | 0.0084 | 0.0129 |
| 14 | 0.0134 | 0.0079 | 0.0122 | 0.0084 | 0.0078 | 0.0098 | 0.0258 | 0.0085 | 0.0146 |
| 16 | 0.0155 | 0.0181 | 0.0130 | 0.0092 | 0.0183 | 0.0122 | 0.0283 | 0.0212 | 0.0138 |
| 18 | 0.0185 | 0.0208 | 0.0145 | 0.0108 | 0.0211 | 0.0119 | 0.0341 | 0.0250 | 0.0180 |
| 20 | 0.0202 | 0.0344 | 0.0174 | 0.0140 | 0.0478 | 0.0145 | 0.0346 | 0.0629 | 0.0195 |
| 22 | 0.0221 | 0.0991 | 0.0220 | 0.0139 | 0.131 | 0.0228 | 0.0407 | 0.186 | 0.0309 |
| 24 | 0.0553 | 0.351 | 0.115 | 0.0914 | 0.522 | 0.184 | 0.132 | 0.760 | 0.269 |
| 26 | 0.229 | 1.44 | 0.462 | 0.382 | 2.20 | 0.753 | 0.540 | 3.20 | 1.08 |
| 28 | 0.973 | 6.11 | 1.94 | 1.63 | 9.47 | 3.19 | 2.29 | 13.75 | 4.56 |
| 30 | 4.14 | 26.23 | 8.25 | 6.96 | 40.65 | 13.65 | 9.75 | 59.29 | 19.48 |
| 31 | – | 54.20 | 17.04 | – | 84.25 | 28.43 | – | 122.8 | 40.40 |

From 24 qubits on QhubSim-lite takes half the time of Aer with cuStateVec and a sixth of Aer
without it, on all three cards. Up to 22 qubits a run takes at most tens of milliseconds, and
the order depends on the card and on its host CPU. QhubSim-lite runs 30 qubits on each card and
Aer 31.

| | Version |
|---|---|
| Cards | RTX 5090, 32 GB, driver 580.119; RTX 4090 D, 24 GB, driver 580.119; RTX 4080 SUPER modified to 32 GB (the stock card has 16 GB), driver 595.112 |
| QhubSim-lite | the code after the fusion planner and the batched sampling, cupy-cuda13x 14.3.0, CUDA 13.5 libraries, NumPy 2.5.5 |
| Qiskit Aer | the `qiskit-aer-gpu` 0.18.4 wheel with its CUDA 12.9 libraries and cuStateVec 1.6.0, Qiskit 2.6.3 |
| Python | 3.12.13 |
