# Design notes

How QhubSim-lite works inside, and why. Read it before changing the engine. To use the
package, start at the [home page](index.md).

## Goals

QhubSim-lite is a pure-Python quantum circuit simulator for one machine and one device. It
reads the OpenQASM 3 dialect of [qasm3.md](qasm3.md) and returns Qiskit-compatible counts
with a `metadata` block ([reference.md](reference.md#metadata)).

- **No build step.** NumPy is the only required dependency. CuPy is optional and gives the
  GPU backend, on CUDA and on ROCm.
- **One code structure for both backends.** Array code takes the array module as `xp`.
- **Speed from algorithms**: fusion, few state copies, batched trajectories. The few numbers
  that differ between machines are measured and listed under [Thresholds](#thresholds).
- **Readable.** The code is meant to be read, changed and taught from.

Out of scope: more than one process or device, states larger than the device memory,
tensor-network methods, checkpointing, and bit-identical random streams across backends
(NumPy and CuPy agree in distribution).

The package must never run a per-shot Python loop for a noisy or dynamic state-vector
circuit, sample wrongly at large N in single precision, or have a GPU path with no
array-code equivalent.

## How a circuit runs

1. **Parse** (`qasm3/`, `ir.py`, `gates.py`, `noise.py`). The parser produces a flat IR of
   gates with their matrices, measurements, resets, `if`/`else` and noise channels.
2. **Validate and plan** (`validate.py`, `engine.py`). The engine checks the circuit, picks
   a route from the circuit and the `method` option, and only then starts a backend. A
   route that runs on the host never touches the GPU.
3. **Fuse** (`fusion.py`). Gates are merged into blocks of a few qubits. Each block is
   classified from its matrix as diagonal, controlled or dense.
4. **Apply** (`state.py`). `StateBatch` holds the state and applies each block with the
   kernel of its class.
5. **Sample** (`sampling.py`, `result.py`). Outcomes are drawn from the final
   probabilities, reduced to the measured clbits and counted.

Host-side code uses NumPy in `complex128`. Only `state.py`, `sampling.py` and the density
matrix's probabilities are `xp`-generic, and `backend.py` alone imports CuPy.

### Routes

| Route (`metadata.dispatch_path`) | Circuit | Rows of the state |
|---|---|---|
| `state_vector` | static, noiseless | 1 |
| `batched_trajectory` | static, noisy | one per trajectory |
| `shot_branching` | dynamic, noiseless | one per distinct outcome history |
| `batched_trajectory_dynamic` | dynamic, noisy | one per shot |
| `density_matrix` | static, noisy, on request | 1, of 2N qubits |
| `stabilizer`, `stabilizer_dynamic` | Clifford gates with Pauli noise | a tableau, on the host |

With `method="auto"` an all-Clifford circuit whose channels are all Pauli takes the tableau,
and every other circuit takes one of the four state-vector routes. The density matrix runs
only when asked for. [methods.md](methods.md) describes each route from the user's side.

## The state: a batch of rows

The state is one array of shape `(R, 2^N)`. Each row is a full state vector with a shot
multiplicity, its own classical bits and its own randomness. Every state-vector route is
this one model with a different R, so noisy and dynamic circuits advance all rows in
lockstep through the same kernels.

- **Noisy static circuits.** At a channel each row draws its own operator. The default
  `average` mode runs 1060 trajectories and samples each several times; `per_trajectory`
  takes one sample per row.
- **Dynamic noiseless circuits.** One row starts with all the shots. A mid-circuit
  measurement splits a row's shots binomially into up to two collapsed rows, so the work
  follows the number of distinct outcome histories and is independent of `shots`.
- **Dynamic noisy circuits.** One row per shot.

The dynamic routes (`dynamic.py`) lower the fused circuit to a flat program with forward
jumps. Rows are grouped by program position. An `if` whose condition differs between rows
splits the group, and the halves merge again after the `if`. A measurement that nothing
later depends on is deferred and sampled jointly from the final state, so a circuit
measured only at its end stays one row.

Rows that do not fit in memory run in chunks. A branch that does not fit is parked without
its state and rebuilt later by replaying its recorded outcomes.

## Kernels

How a block is applied decides how many times the state is copied, so each class has its
own kernel (`state.py`):

- **Diagonal**, any width: an in-place broadcast multiply. No copy.
- **Controlled** gates and one-qubit dense gates: slice views on the control axes and an
  in-place update of the sliced part.
- **Dense** blocks: the target axes move to the back and one matrix product applies the
  block. The state is left in the new layout. A map from logical qubits to physical axes
  travels with the state and is resolved when sampling, which saves one state copy per
  block.

Fusion turns a circuit into a few wide dense blocks and diagonal blocks, so most of the
time sits in matrix products, which BLAS, cuBLAS and hipBLAS do well.

Two fast paths sit beside the array code, each added because it measured faster:

- **On a GPU**, a non-diagonal block of up to 5 qubits (4 on ROCm) is one in-place pass of
  a device kernel (`_gpu_kernels.py`) that CuPy compiles on first use. The array path
  remains complete: the tests compare the two, and it runs when the kernel fails its check.
- **On a CPU**, NumPy runs a copy or an element-wise pass on one core. `_threads.py` cuts
  those passes into pieces for a thread pool, one thread per CPU of the process
  ([reference.md](reference.md#cpu-threads)). The matrix products stay on the BLAS's own
  threads.

**Noise channels** (`channel_apply.py`) touch only the rows that drew something other than
the identity, grouped by the operator they drew. A diagonal operator is a per-row scaling,
and an operator with one non-zero per row and column is a set of slice copies. Every
operator of the eight fixed channels is one of these two kinds, so no matrix product runs
for them. A `@noise.kraus` operator with two non-zeros in a row or column takes one
batched product over every row. Which path a channel occurrence takes depends on the
channel alone, so a row's arithmetic never depends on the rows that share its chunk.

## Fusion

Fusion is one greedy pass that takes commutation into account and uses no cost model. A
block grows while its qubits stay within the width cap. Runs of diagonal gates stay
diagonal blocks. Barriers, noise, measurements, resets and `if` boundaries are fences.
`fusion=0` turns it off. The tests compare fused against unfused state vectors.

## Sampling

A plain cumulative sum in single precision loses low-probability outcomes beyond about
2^24 amplitudes. The sampler therefore works in two levels and cumulates **integer
weights** at both:

- **Blocks.** The probabilities are summed in float64 over blocks of 2^16 entries. A
  sample picks its block from the cumulative block weights.
- **Entries.** A second uniform picks the entry inside the block.

Integer sums are exact in any order, so the cumulative weights never decrease on either
backend, and an outcome of probability 0 is never drawn.

## Randomness

The same seed on the same backend gives the same counts. A seeded NumPy generator on the
host makes every per-row decision: the operator a trajectory draws, the binomial split of
a branch. The device draws only the final samples.

Each draw is keyed to what it belongs to: a channel occurrence has its own stream indexed
by row, and a branch's key folds in its outcome history. The counts therefore do not depend
on the chunk size, the merges or the replays.

## Resource guard

Before allocating, the engine compares rows × 2^N × itemsize × F with the backend's free
memory and raises a `ResourceError` that carries the numbers and a hint. F is the route's
factor (`engine.MEMORY_FACTOR`):

| Route | F | What it counts |
|---|---|---|
| `state_vector`, `shot_branching` | 2 | the state and one state-sized temporary |
| `batched_trajectory`, `batched_trajectory_dynamic`; `density_matrix` on CuPy | 3 | the same, and one state for blocks the allocator holds |
| `density_matrix` on NumPy | 2 | the row and one row-sized temporary (`engine.UNPOOLED_MEMORY_FACTOR`) |

The third state exists because of CuPy's memory pool: a small array can pin a cached
state-sized block, and the next state-sized request then needs fresh memory beside it.
Noisy runs sized at F = 2 failed to allocate on both GPUs, and at F = 3 they run.

A chunk holds as many rows as the run can use, at most 4096 and at most what the free
memory holds at F per row. The guard therefore refuses only a run whose single row does
not fit. The sampler's arrays, about 40 bytes per sample, are not counted.

## Density matrix and Clifford tableau

**Density matrix** (`density.py`). ρ of N qubits is one row of a 2N-qubit `StateBatch`:
ket qubit q is batch qubit q and bra qubit q is batch qubit q + N. Every state-vector
kernel then applies unchanged on both backends. A unitary block U is two kernel calls, U
on the ket qubits and conj(U) on the bra qubits. A channel is one superoperator block,
refused above `DM_MAX_CHANNEL_QUBITS` (3). Depolarizing is the exception: it is applied as
the affine mix (1 − p) ρ + p (I/2^k ⊗ Tr ρ) at any width, with no Pauli string built.
Measurements sample the diagonal of ρ with the same sampler.

**Clifford tableau** (`clifford.py`, `clifford_dynamic.py`). An Aaronson–Gottesman tableau
with the x and z bits packed in 64-bit words. It always runs on the host with NumPy.

- A gate is recognised as Clifford from its matrix: conjugating each Pauli generator must
  give a signed Pauli string. Gate names play no part.
- A static circuit takes one tableau pass with symbolic outcomes. The measured bits are an
  affine function of random coins over GF(2), so all shots come from one coin matrix.
  Pauli noise is a Pauli frame per shot, bit-packed across shots.
- A dynamic circuit advances one tableau per shot in lockstep over the flat program of the
  state-vector dynamic routes.

[methods.md](methods.md#the-stabilizer-tableau) gives what the tableau accepts.

## Thresholds

These constants come from measurement on three machines: an NVIDIA GH200 with its 70
Neoverse-V2 cores, one GCD of an AMD MI250X, and a node with 2 × AMD EPYC 7763 (128 cores).
[performance.md](performance.md) sets the simulator beside Qiskit Aer on the first two.

| Constant | Where | Value | What it sets |
|---|---|---|---|
| `DEFAULT_FUSION_WIDTH` | `engine.py` | 6 on NumPy, 3 on CuPy | the default fusion width |
| `RAW_MAX_TARGETS`, `HIP_MAX_TARGETS` | `_gpu_kernels.py` | 5 on CUDA, 4 on ROCm | the widest block the in-place GPU kernel applies |
| `DENSE_SLICE_MAX_WIDTH` | `engine.py` | 1 | the widest dense block the array path applies by slices |
| `STACKED_MIN_SHARE` | `channel_apply.py` | 2.0 | the share of rows at which a channel takes the batched product; above 1, so never by share |
| `MIN_PARALLEL_ELEMENTS`, `piece_count` | `_threads.py` | 2^15 | the smallest array the thread pool cuts, and into how many pieces |
| `OPENBLAS_THREAD_TIMEOUT=8` | `__init__.py` | Arm only | how long OpenBLAS's threads spin after a matrix product |

**Fusion width.** Compute time in seconds, single precision, for a 50-layer random circuit
of 28 qubits on the GPUs and 24 qubits on the CPUs:

| Fusion width | GH200 | MI250X GCD | Neoverse-V2, 70 cores | EPYC, 128 cores |
|---|---|---|---|---|
| 3 | **0.537** | 1.61 | – | – |
| 4 | 0.612 | **1.60** | 0.763 | 3.29 |
| 5 | 0.660 | 4.31 | **0.644** | 2.40 |
| 6 | 0.971 | 4.80 | 0.662 | 2.14 |
| 7 | 0.992 | 3.40 | 0.790 | **1.96** |

On a GPU a narrow block is one in-place pass whose time grows with its width, so narrow
blocks win. On a CPU a block costs a matrix product and at most one copy whatever its
width, so wide blocks win. The `fusion` option overrides the default
([reference.md](reference.md#options)).

On the MI250X the 5-qubit kernel is slower than the copy and matrix product, so ROCm stops
at 4. A generic one-qubit block is faster by slices on every machine and a generic two-qubit
block by the matrix product. The grouped channel path was faster than the batched product
at every share of affected rows, so its threshold is set where no share reaches it. The best
number of pieces for the thread pool grows about as the square root of the array's size,
which `piece_count` follows. On Arm, OpenBLAS's spinning threads kept the pool off the
cores; on x86 the short timeout measured slower and is not set.

## Testing

The suite runs under pytest on every available backend, and again with each fast path
forced on or off. [testing.md](testing.md) gives the commands. The layers:

- **Unit.** Parse errors, gate matrices against closed forms, each kernel against a
  brute-force `kron` reference.
- **Property.** Random circuits of up to 12 qubits, fused against unfused against brute
  force. NumPy against CuPy state vectors, directly.
- **Statistics.** 5σ and χ² bounds on the counts, and bias checks of the sampler and the
  channel draws.
- **Cross-validation.** Counts recorded from an independent reference simulator
  (`tests/golden`), and Qiskit's state vectors for the noiseless convention circuits.
- **Hardware.** The whole suite on the EPYC node (NumPy), the MI250X (amd-cupy) and the
  GH200 (cupy-cuda13x), and at the oldest supported versions.
