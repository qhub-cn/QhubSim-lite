# Performance

The compute time of the state-vector simulator against Qiskit Aer on an NVIDIA H200, an Intel
Xeon node and an AMD MI250X, then on three NVIDIA RTX cards.

![NVIDIA H200, GPU: compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec, single and double precision](_static/speed-h200-gpu.svg)

![Intel Xeon Platinum 8558, CPU: compute time of QhubSim-lite and Qiskit Aer, single and double precision](_static/speed-xeon-cpu.svg)

![AMD MI250X: compute time of QhubSim-lite and Qiskit Aer, single and double precision](_static/speed-mi250x.svg)

## Environment

| Device | QhubSim-lite | Qiskit Aer |
|---|---|---|
| NVIDIA H200, 141 GB, driver 620.70 | cupy-cuda13x 14.3.0, CUDA 13.5 libraries | the `qiskit-aer-gpu` 0.18.4 wheel with its CUDA 12.9 libraries, without and with cuStateVec 1.6.0 |
| 2 × Intel Xeon Platinum 8558, 96 cores | NumPy 2.5.5 and its OpenBLAS, 96 threads | the same wheel, 96 threads |
| one GCD of an AMD MI250X, 64 GiB | amd-cupy 13.5.1, ROCm 7.0.2 | 0.17.2 built for ROCm 7.2.3 |

QhubSim-lite is version 0.0.1. Python is 3.12 on the H200 and the Xeon and 3.11 on the MI250X.
On each device the simulators ran one after the other on one node: on the H200 with 12 cores
of the socket the GPU is attached to, on the Xeon with one thread per core and the memory
interleaved over the two sockets.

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

**H200.** From 15 qubits on QhubSim-lite is 1.3 to 1.9 times as fast as Aer. Aer with
cuStateVec is slower than QhubSim-lite at every size. Below 15 qubits, where a run takes about
5 ms, Aer without cuStateVec is the fastest.

**Xeon.** QhubSim-lite is faster up to 16 qubits. Aer is faster from 17 to 22 qubits in single
and from 17 to 26 in double precision, by up to 1.7 times. Above that QhubSim-lite pulls ahead
again, to 2.3 times as fast in single and 1.5 times in double precision at 30 qubits.

**MI250X.** From 15 qubits on QhubSim-lite is 1.8 to 3.8 times as fast in single precision and
1.7 to 2.6 times in double. On smaller circuits the order varies.

**Largest circuit.** QhubSim-lite keeps the state and one temporary of the same size in the
device memory.

| Device | QhubSim-lite, single / double | Aer, single / double |
|---|---|---|
| H200 | 33 / 32 qubits | 33 / 32 qubits |
| MI250X | 31 / 30 qubits | 31 / 31 qubits |

## NVIDIA RTX cards

Single precision on three consumer cards. The circuits and parameters are those above, except
that QhubSim-lite ran at fusion width 3; its default is 4.

![NVIDIA RTX 5090, RTX 4090 D and RTX 4080 SUPER: compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec, single precision](_static/speed-rtx.svg)

Compute time in seconds, the mean of the three timed runs:

| Card | Qubits | QhubSim-lite | Aer | Aer + cuStateVec |
|---|---:|---:|---:|---:|
| RTX 5090 | 20 | 0.0202 | 0.0344 | 0.0174 |
| | 24 | 0.0553 | 0.351 | 0.115 |
| | 30 | 4.14 | 26.23 | 8.25 |
| RTX 4090 D | 20 | 0.0140 | 0.0478 | 0.0145 |
| | 24 | 0.0914 | 0.522 | 0.184 |
| | 30 | 6.96 | 40.65 | 13.65 |
| RTX 4080 SUPER | 20 | 0.0346 | 0.0629 | 0.0195 |
| | 24 | 0.132 | 0.760 | 0.269 |
| | 30 | 9.75 | 59.29 | 19.48 |

From 24 qubits on QhubSim-lite takes half the time of Aer with cuStateVec and a sixth of Aer
without it, on all three cards. Up to 22 qubits the order depends on the card and on its host
CPU. The largest circuit has 30 qubits with QhubSim-lite and 31 with Aer.

| | Version |
|---|---|
| Cards | RTX 5090, 32 GB, driver 580.119; RTX 4090 D, 24 GB, driver 580.119; RTX 4080 SUPER, 32 GB, driver 595.112 |
| QhubSim-lite | 0.0.1, cupy-cuda13x 14.3.0, CUDA 13.5 libraries, NumPy 2.5.5 |
| Qiskit Aer | the `qiskit-aer-gpu` 0.18.4 wheel with its CUDA 12.9 libraries and cuStateVec 1.6.0, Qiskit 2.6.3 |
| Python | 3.12.13 |
