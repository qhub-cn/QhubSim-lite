# Performance

Compute times, start-up costs and the largest circuits that run, on three machines.
[Simulation methods](methods.md) explains the routes and methods named here.

The page holds two rounds of measurement. Everything on it was measured in November 2026 on
version 0.0.1, except two sections on the static state-vector route, which became faster
after that release: [The reworked state vector](#the-reworked-state-vector) sets the current
code beside 0.0.1, and [Against Qiskit Aer](#against-qiskit-aer) beside Qiskit Aer.

## Machines

| Machine | Software | Allocation |
|---|---|---|
| NVIDIA GH200 (Grace Hopper, 96 GiB) | Python 3.11.10, NumPy 2.4.6, cupy-cuda13x 14.2.0 on the CUDA 13.1 of NVIDIA HPC SDK 26.3 | the whole node, 70 of its 72 cores to the job |
| one GCD of an AMD MI250X (64 GiB) | Python 3.11.6, NumPy 2.4.6, amd-cupy 13.5.1 on ROCm 7.0.2 | one GCD and 16 cores of a node shared with 1 to 7 other jobs |
| 2 × AMD EPYC 7763 (128 cores) | Python 3.11.6, NumPy 2.4.6 and the OpenBLAS 0.3.31 of its wheel, which uses at most 64 threads | the whole node |

The tables call them GH200, MI250X and EPYC.

## How it was measured

- **Compute time** is the result's `compute_time_s` ([Metadata](reference.md#metadata)): gate
  application and sampling, the GPU synchronised. Each process ran the circuit once untimed
  before the timed run, so import, kernel compilation and library start-up are not in it
  ([First call](#first-call) gives that cost).
- **Fresh process** is the wall time of a new `python -m qhubsim` process that runs the
  circuit once: start-up, import, device set-up, parsing, fusion, compute and writing the
  result file.
- Every figure is the median of 3 repetitions in a row, in one job on one node, except
  `feedback20r14` at 1000 shots on the EPYC node, whose three repetitions ran in three jobs on
  three nodes. Every result was checked for its route, shots, seed, precision and sampling
  mode.
- Seed 0, 1000 shots and single precision unless a row says otherwise, and the default fusion
  width of 0.0.1: 7 on the GPUs and 3 on the CPU, at most 4 on the density matrix. Noisy
  circuits run in the default `average` mode with 1060 trajectories; a `per_trajectory` row
  runs one trajectory per shot.
- Where the timer starts: the static state-vector route allocates its state before
  `compute_time_s` starts, the trajectory routes inside it. The density-matrix and tableau
  routes build their super-operators or recognise the Clifford gates before it, and record
  that time as `fusion_time_s`.

**Circuits.**

| Circuit | What it is |
|---|---|
| `randNx50` | N qubits, 50 layers of a random `U` on every qubit and a brick of `cx` |
| `qftN` | the quantum Fourier transform of \|0…0⟩ on N qubits |
| `ghz28`, `ghz1000` | a GHZ state of 28 or 1000 qubits |
| `ccx20x20` | 20 qubits, 20 layers of `U` and `ccx` / `cswap` triples |
| `noise20d20` | 20 qubits, 20 layers of `U` with amplitude damping and `cx` with two-qubit depolarizing noise (590 channels) |
| `depol20d20` | 20 qubits, 20 layers, depolarizing noise on every gate |
| `feedback22` | 22 qubits, six rounds of a mid-circuit measurement, an `x` conditioned on it, a `reset` and a random layer (at most 64 outcome histories) |
| `feedback20r14` | the same on 20 qubits with 14 rounds (up to 16 384 histories, more than the shots) |
| `nfeedback20` | 20 qubits, six rounds as in `feedback22`, depolarizing noise on the gates: one trajectory per shot |
| `noise06`, `noiselayers14` | 6 and 14 qubits, layers of noisy `ry` and a noisy `cx` brick, a readout error on every measurement (45 channels on 6 qubits) |
| `cliff1000x20` | 1000 qubits, 20 layers of random one-qubit Clifford gates and `cx` (30 000 gates) |
| `nghz1000`, `ncliff1000x20` | `ghz1000` and `cliff1000x20` with depolarizing noise on every gate |
| `rep50`, `rep500` | repetition codes on 50 and 500 qubits, with Pauli corrections under `if` |
| `hfeed50`, `hfeed500` | chains of mid-circuit measurements on 50 and 500 qubits, each followed by an `h` conditioned on it: one tableau per shot |

## Compute time

Seconds; – not measured.

**State vector, static circuits.** The current code is faster on most of these cells
([The reworked state vector](#the-reworked-state-vector)).

| Circuit | GH200 | MI250X | EPYC |
|---|---|---|---|
| `rand12x50` | 0.00809 | 0.0121 | – |
| `rand16x50` | 0.0123 | 0.0199 | – |
| `rand20x50` | 0.0167 | 0.0265 | 1.28 |
| `rand20x50`, double | – | – | 2.07 |
| `rand24x50` | 0.0524 | 0.117 | 19.2 |
| `rand24x50`, double | 0.0619 | 0.166 | 40.7 |
| `rand26x50` | – | – | 68.0 |
| `rand28x50` | 0.982 | 3.56 | – |
| `rand30x50` | 4.60 | 15.3 | – |
| `rand31x50` | 9.96 | 36.0 | – |
| `rand32x50` | 23.5 | – | – |
| `qft12` | 0.00316 | 0.00400 | – |
| `qft16` | 0.00378 | 0.00488 | – |
| `qft20` | 0.00557 | 0.00792 | 0.224 |
| `qft24` | 0.00990 | 0.0200 | 2.73 |
| `qft26` | – | – | 10.7 |
| `qft28` | 0.132 | 0.362 | – |
| `ghz28` (`method="statevector"`) | 0.0370 | 0.108 | 8.09 |
| `ccx20x20` | 0.00903 | 0.0154 | 0.638 |

**Noise and dynamic circuits on the state vector.**

| Circuit | Route | GH200 | MI250X | EPYC |
|---|---|---|---|---|
| `noise20d20` | `batched_trajectory` | 20.8 | 50.0 | – |
| `noise20d20`, double | `batched_trajectory` | 31.7 | 88.1 | – |
| `noise20d20`, `per_trajectory` | `batched_trajectory` | 16.9 | 44.4 | 57.1 (16 shots) |
| `depol20d20` | `batched_trajectory` | 12.8 | 31.1 | – |
| `nfeedback20` | `batched_trajectory_dynamic` | 4.05 | 11.3 | 14.3 (16 shots) |
| `feedback22` | `shot_branching` | 0.223 | 0.571 | 20.7 |
| `feedback22`, double | `shot_branching` | 0.237 | 0.716 | 42.3 |
| `feedback20r14` | `shot_branching` | 1.06 | 2.35 | 160 |
| `feedback20r14`, 100 shots | `shot_branching` | – | – | 28.3 |

`feedback20r14` ran 897 rows for 1000 shots and 97 for 100.

**Density matrix.**

| Circuit | GH200 | MI250X | EPYC |
|---|---|---|---|
| `noise06` | 0.00840 | 0.0127 | 0.00322 |
| `noise06`, double | 0.00833 | 0.0126 | 0.00338 |
| `noiselayers14` | 0.649 | 1.92 | 117 |

Fusion and building the super-operators, before the timer (`fusion_time_s`), took 2.2 to
4.0 ms on `noise06` and 8 to 9 ms on `noiselayers14`.

## The reworked state vector

After 0.0.1 the static state-vector route was reworked: on a GPU a block of up to 5 qubits
(4 on AMD GPUs) is one in-place device kernel, and on a CPU the passes NumPy runs on one core
are spread over a thread pool ([Design notes, "Thresholds"](design.md#thresholds)). The
tables set 0.0.1 beside the current code, measured in December 2026:

- `compute_time_s` in seconds, the median of 3 runs after a warm-up, 1000 shots, single
  precision unless a row says double.
- Each version at its own default fusion width: 7 on the GPUs and 3 on the CPUs in 0.0.1,
  3 and 6 now.
- On the machines above and, as a second CPU, the 70 Neoverse-V2 cores of the GH200 node
  (NumPy 2.4.6). There the current code ran with `OPENBLAS_THREAD_TIMEOUT=8`, which the
  package sets on Arm ([Reference, "CPU threads"](reference.md#cpu-threads)), and 0.0.1
  without it.
- GPUs: the two versions one after the other in one job on one node. CPUs: the two
  versions in two jobs, on the same EPYC node and on two nodes of the GH200 machine.

**GPUs.**

| Circuit | GH200 0.0.1 | now | MI250X 0.0.1 | now |
|---|---|---|---|---|
| `rand12x50` | 0.00841 | 0.00604 | 0.0115 | 0.0101 |
| `rand16x50` | 0.0128 | 0.00738 | 0.0191 | 0.0130 |
| `rand20x50` | 0.0172 | 0.0103 | 0.0258 | 0.0171 |
| `rand24x50` | 0.0524 | 0.0368 | 0.118 | 0.106 |
| `rand24x50`, double | 0.0618 | 0.0591 | 0.171 | 0.193 |
| `rand28x50` | 0.982 | 0.535 | 3.43 | 1.60 |
| `rand28x50`, double | 1.29 | 0.954 | 4.83 | 3.28 |
| `rand30x50` | 4.59 | 2.25 | 15.4 | 6.52 |
| `rand31x50` | 9.94 | 4.67 | 36.3 | 13.4 |
| `rand32x50` | 23.5 | 9.53 | – | – |
| `qft20` | 0.00578 | 0.00535 | 0.00760 | 0.00668 |
| `qft24` | 0.00997 | 0.00857 | 0.0199 | 0.0170 |
| `qft28` | 0.132 | 0.0941 | 0.363 | 0.247 |
| `ghz28` (`method="statevector"`) | 0.0370 | 0.0255 | 0.109 | 0.101 |
| `ccx20x20` | 0.00928 | 0.00726 | 0.0141 | 0.0114 |

**CPUs.**

| Circuit | Neoverse-V2 0.0.1 | now | EPYC 0.0.1 | now |
|---|---|---|---|---|
| `rand12x50` | 0.00328 | 0.00363 | 0.00428 | 0.00698 |
| `rand16x50` | 0.0497 | 0.0232 | 0.0640 | 0.0437 |
| `rand20x50` | 0.511 | 0.0667 | 1.28 | 0.202 |
| `rand20x50`, double | 0.776 | 0.0856 | 2.16 | 0.268 |
| `rand24x50` | 9.39 | 0.663 | 19.0 | 2.04 |
| `rand24x50`, double | 16.3 | 1.19 | 40.4 | 3.66 |
| `rand26x50` | 45.5 | 2.77 | 68.4 | 6.93 |
| `qft20` | 0.0803 | 0.0186 | 0.205 | 0.0376 |
| `qft24` | 1.63 | 0.165 | 2.75 | 0.434 |
| `ghz28` (`method="statevector"`) | 7.27 | 0.543 | 8.21 | 0.638 |
| `ccx20x20` | 0.284 | 0.0356 | 0.638 | 0.107 |

Three cells are slower than in 0.0.1: `rand24x50` in double precision on the MI250X and the
12-qubit `rand12x50` on both CPUs (by 0.4 and 3 ms).

**Other routes.** The noisy, dynamic and density-matrix routes share the kernels. A few of
their cells on the GH200, same protocol; the 0.0.1 column is the November figure of the
tables above:

| Circuit | Route | 0.0.1 | now |
|---|---|---|---|
| `noise20d20` | `batched_trajectory` | 20.8 | 9.78 |
| `depol20d20` | `batched_trajectory` | 12.8 | 6.15 |
| `nfeedback20` | `batched_trajectory_dynamic` | 4.05 | 1.29 |
| `feedback22` | `shot_branching` | 0.223 | 0.210 |
| `feedback20r14` | `shot_branching` | 1.06 | 0.760 |
| `noiselayers14` | `density_matrix` | 0.649 | 0.305 |

## Against Qiskit Aer

The static state-vector route beside the state-vector simulator of Qiskit Aer 0.17.2, measured
in December 2026 on the current code. The circuits are random: 50 layers, each a `U` gate on
every qubit followed by `cx` on neighbouring pairs, then a measurement of every qubit;
`rand24x50` and the other `rand` rows of this page are members of the family.

- Both simulators read the same OpenQASM 3 file. Aer ran the circuit as loaded, with no
  `qiskit.transpile`, and with its own gate fusion at its default; QhubSim-lite ran at its
  default fusion width.
- Single precision in both, 1000 shots, seed 0.
- A process per circuit and simulator: one run untimed, then three timed, of which the figure
  shows the median. The time is `compute_time_s` here and the experiment's `time_taken` in
  Aer: gates and sampling in both, without parsing.
- On each machine the simulators ran one after the other in one job on one node.

![NVIDIA GH200, GPU: compute time of QhubSim-lite, Qiskit Aer and Qiskit Aer with cuStateVec](_static/speed-gh200-gpu.svg)

**GH200.** Aer built for CUDA, without and with cuStateVec (`cuStateVec_enable`). From 23 to
32 qubits QhubSim-lite takes 0.60 to 0.65 of Aer's time and 0.65 to 0.67 of the cuStateVec
build's (`rand30x50`: 2.26 s, 3.78 s and 3.48 s). From 15 to 21 qubits the three are within
20 % of each other. Below 15 qubits Aer without cuStateVec takes half the time: 2.6 ms
against 5.2 ms at 10 qubits. At 33 qubits Aer runs (33 s) and QhubSim-lite refuses the
circuit, because the state and its one temporary do not fit
([Largest circuits](#largest-circuits)).

![NVIDIA GH200, CPU: compute time of QhubSim-lite and Qiskit Aer](_static/speed-gh200-cpu.svg)

**The GH200 node's CPU**, 70 Neoverse-V2 cores, Aer with 70 threads. QhubSim-lite is faster
from 11 to 14 qubits and from 22 qubits on, there by 1.1 to 1.3 times (`rand30x50`: 48 s
against 59 s). From 15 to 20 qubits Aer is faster, by up to 1.8 times at 18 qubits
(21 ms against 37 ms). Aer's step down at 15 qubits is where it starts to use its threads
(`statevector_parallel_threshold`, 14 by default).

![AMD MI250X: compute time of QhubSim-lite and Qiskit Aer](_static/speed-mi250x.svg)

**MI250X**, one GCD, Aer built from source for ROCm 7.2.3. From 22 qubits QhubSim-lite is
2.2 to 3.0 times as fast (`rand30x50`: 6.5 s against 19.2 s). From 15 to 19 qubits Aer is
faster by 1.1 to 1.3 times, and at 10, 12 and 14 qubits by 2.3 to 2.5 times. Neither ran
32 qubits on the 64 GiB GCD: QhubSim-lite refuses it for memory, and Aer failed with a
device error.

## Shot count: the tableau and shot branching

The stabilizer tableau runs on the CPU, so its cells are the EPYC node's. Compute time in
seconds:

| Circuit | Route | 16 shots | 100 | 1000 | 100 000 |
|---|---|---|---|---|---|
| `ghz1000` | `stabilizer` | 0.134 | 0.135 | 0.147 | 2.22 |
| `cliff1000x20` | `stabilizer` | 1.85 | 1.89 | 1.87 | 2.69 |
| `ncliff1000x20` (noisy) | `stabilizer` | 6.42 | 6.16 | 7.95 | 53.7 |
| `nghz1000` (noisy) | `stabilizer` | – | – | 0.374 | – |
| `rep50` (Pauli feedback) | `stabilizer_dynamic` | 0.0611 | 0.0669 | 0.0885 | 0.393 |
| `rep500` (Pauli feedback) | `stabilizer_dynamic` | – | 0.735 | 1.02 | 8.57 |
| `hfeed50` (a tableau per shot) | `stabilizer_dynamic` | 0.0199 | 0.0362 | 0.176 | 41.9 |
| `hfeed500` (a tableau per shot) | `stabilizer_dynamic` | – | 10.7 | 123 | – |
| `feedback22`, EPYC | `shot_branching` | 8.58 | 13.4 | 20.7 | 21.8 |
| `feedback22`, GH200 | `shot_branching` | 0.105 | 0.148 | 0.223 | 0.344 |
| `feedback22`, MI250X | `shot_branching` | 0.339 | 0.431 | 0.571 | 0.628 |

How each route's time grows with the shots:

- *The static tableau* measures the final tableau once, with symbolic outcomes, and draws every
  shot as one product over GF(2), so its time hardly changes up to 1000 shots. Noise adds a
  Pauli frame per shot.
- *The dynamic tableau* advances a chunk of shots in lockstep, vectorised over the shots. While
  the shots agree on x and z, as under Pauli feedback, they share one tableau with per-shot
  signs (`rep50`). From the first non-Pauli gate, or measurement of an uncertain qubit, under an
  `if`, each shot of the chunk has its own tableau (`hfeed50`, `hfeed500`), and the time grows
  with the shots.
- *Shot branching* keeps one state per distinct outcome history (`feedback22`: 12 rows at 16
  shots, 50 at 1000, at most 64) and reads every measurement that no later instruction touches
  from one joint sample of a row's final state.

The tableau routes parse and recognise the gates before the compute timer. Parsing is the
larger part for big circuits: 1.6 s for `cliff1000x20` and 3.0 s for `ncliff1000x20`, against
0.17 and 0.31 s for the recognition (`fusion_time_s`). The recognition adds up to 35 % to the
compute time of the table, most at the fewest shots (`rep50` at 16 shots: 0.0214 s).

## Fresh processes

On the GPUs a fresh process took 1.1 to 1.6 s (GH200) and 1.2 to 1.9 s (MI250X) longer than
the compute time of its circuit; for the small circuits (N = 12 to 20) that is 1.13 to 1.34 s
and 1.40 to 1.72 s in all. On the GH200 and the EPYC node each process was started through the
job launcher, which took 0.04 s to start `true` on the GH200 and 0.15 to 0.24 s on the EPYC
node, there 1.8 to 2.5 s in 17 of 63 probes; the EPYC node's wall times of short processes
reflect the launcher as much as the simulator. On the MI250X the processes started directly.

## Where the time goes

Profiled runs of 0.0.1, with the device synchronised after every kernel call; a kernel's time
includes the calls it makes. The copies and the one-core passes found here are what the
[rework](#the-reworked-state-vector) removed or spread over threads.

- **Dense blocks.** A dense block first moves its target qubits to the end of the array, one
  copy of the state, then applies one matrix product. On `rand30x50` those copies take 1.81 of
  4.64 s on the GH200 and 11.3 of 15.3 s on the MI250X; on the EPYC node, on `rand24x50`, 17.2
  of 19.4 s. The in-place updates of the controlled blocks take 7.97 of 8.43 s of `ghz28` on the
  EPYC node. On the CPU those are NumPy element-wise operations, which ran on one core in
  0.0.1, while only the matrix products were threaded, by OpenBLAS.
- **Noisy circuits.** On `noise20d20` every gate is noisy, so each of its 590 gates is a block
  of its own; those blocks take 10.1 of 21.1 s on the GH200 and 28.5 of 51.0 s on the MI250X.
  The 400 amplitude-damping channels take 7.60 and 18.1 s, most of it each row's branch
  weights (`norms_after`, 5.07 and 12.2 s) and the in-place row scalings (`scale_rows`, the
  damping's no-jump branch among them; 2.34 and 5.66 s). Sampling takes 2.58 and 3.43 s. On
  `depol20d20` the gate blocks take 9.06 of 13.2 s and 25.7 of 31.6 s, its 590 depolarizing
  channels 0.653 and 1.21 s.
- **Shot branching.** On `feedback22` at 1000 shots on the GH200, of 0.234 s: sampling
  0.0600 s (39 calls), the final measurement of the rows of one shot 0.0559 s and the 28 dense
  blocks 0.0508 s.

## First call

A process's first run is slower than its later runs. On a GPU, with CuPy's kernel cache
filled by earlier processes, it took 0.59 to 0.78 s more on the GH200 and 0.82 to 1.32 s more
on the MI250X. With an empty cache CuPy also compiles its kernels: the first run of
`rand24x50` took 9.33 s more on the GH200 and 24.6 s more on the MI250X. The compiled kernels
are kept in `CUPY_CACHE_DIR` (by default `~/.cupy/kernel_cache`) for later processes. On the
CPU the first run was within 0.12 s of the later ones on every circuit that runs under 10 s.
Importing `qhubsim` took 0.10 to 0.16 s.

## Largest circuits

The largest N measured to run, in single and double precision: a GHZ-N and a 10-layer random
circuit, and a noisy circuit (six depolarizing channels) with one trajectory. On the GPUs, one
size up was refused by the memory check before allocating. In brackets, the random circuit's
`compute_time_s`:

| Device | Free memory | Single | Double | Noisy, single | Noisy, double |
|---|---|---|---|---|---|
| GH200 | 94.6 GiB | N = 32 (5.37 s) | N = 31 (2.94 s) | N = 31 | N = 30 |
| MI250X | 63.8 GiB | N = 31 (8.42 s) | N = 30 (4.71 s) | N = 31 | N = 30 |
| EPYC, NumPy | 229.9 GiB | N = 30 (237 s); larger not run | not run | not run | not run |

Bypassing the memory check, one size past these in single precision makes the allocation itself
fail; CuPy's out-of-memory error is reported as `E_RESOURCE_ALLOC_FAILED` on both GPUs.

With the default 1060 trajectories, a noisy circuit that does not fit at once runs in chunks
of as many trajectories as the free memory holds at three times a row's state. The same noisy
circuit ran so, with correct counts, at N = 22, 24, 26 and 28 in single and N = 26 in double
precision on both GPUs (at N = 28, chunks of 15 trajectories on the GH200, 34.9 s, and of 10
on the MI250X, 87.7 s). Its dynamic version (a mid-circuit measurement and an `if`; one row
per shot) ran at N = 24 in single precision with 1000 shots, in chunks of 252 shots on the
GH200 and 170 on the MI250X.

The density matrix, with a short noisy circuit (in brackets `compute_time_s`); one size up
was refused by the memory check on every device, and on both GPUs N = 16 in single
precision, the check bypassed, fails to allocate:

| Device | Free memory | Density matrix, single | Density matrix, double |
|---|---|---|---|
| GH200 | 94.6 GiB | N = 15 (0.951 s) | N = 15 (1.34 s) |
| MI250X | 63.8 GiB | N = 15 (2.22 s) | N = 15 (3.06 s) |
| EPYC, NumPy | 229.9 GiB | N = 16 (115 s; 64.4 GiB resident) | N = 16 (221 s; 128.3 GiB resident) |

Each GPU time is the only run of a fresh process and includes compiling the kernels CuPy's
cache does not hold yet. Repeated in fresh processes in a later job, N = 15 took 0.233 to
0.242 s in single and 0.400 to 0.430 s in double precision on the GH200, and 0.505 and
0.623 s, 0.704 and 0.719 s on the MI250X.

The stabilizer tableau on the EPYC node, 1000 shots, the circuits built as IR past OpenQASM's
4096 qubits (`compute_time_s`; the process's peak resident set, its circuit included, stayed at
0.3 GiB or less):

| N | GHZ-N | Random Clifford, 20 layers |
|---|---|---|
| 1000 | 0.170 s | 1.89 s (30 000 gates) |
| 5000 | 1.76 s | 30.9 s (150 000 gates) |
| 10 000 | 6.19 s | 187 s (300 000 gates) |

## Limits of these measurements

- **Fewer shots on the EPYC node** for two noisy cells: `noise20d20` in the `per_trajectory`
  mode and `nfeedback20` ran 16 shots there, where the GPUs ran 1000. At 57.1 s and 14.3 s
  for 16, their 1000-shot runs (and the 1060 trajectories of the `average` mode) did not fit a
  30-minute job.
- **The default fusion widths**, those of 0.0.1 (7 on CuPy, 3 on NumPy) and the current
  ones (3 and 6), were chosen on circuits of this set
  ([Design notes, "Thresholds"](design.md#thresholds)), so they may suit these cells better
  than other circuits.
- **Spread between repetitions:** within 14 % on every cell. The MI250X shared its node with 1
  to 7 other jobs; its repetitions agree within 10 %.
- **Threads on the EPYC node:** NumPy's OpenBLAS uses at most 64 of the 128 cores, and in
  0.0.1 NumPy's element-wise operations one.
