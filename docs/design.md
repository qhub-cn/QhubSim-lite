# Design notes

How QhubSim-lite works and why: the execution model, the kernels, fusion, sampling,
randomness and the resource guard, the density-matrix and tableau routes, the alternatives
that were considered, and the measurements behind each threshold. Read it before changing
how the engine works; the [home page](index.md) and the user guide describe how to use it.

## Intent

QhubSim-lite is a pure-Python simulator for one machine and one GPU, with no compilation
step. It runs OpenQASM 3 circuits from a `pip install`, on a laptop CPU, an NVIDIA GPU or an
AMD GPU, at a speed that comes from the algorithms (fusion, few state copies, batched
trajectories) and not from per-platform tuning: the few numbers that differ between
machines are measured thresholds, all listed under ["Thresholds"](#thresholds). The code is
meant to be read, changed and taught from.

Design decisions:

1. GPU through CuPy (CUDA and ROCm), CPU through NumPy, chosen from the user's machine.
2. No fine tuning, but good algorithms and care in the details.
3. Validated on an NVIDIA GH200 (CUDA) and an AMD MI250X (ROCm), CuPy in particular.
4. NumPy and CuPy share **one** code structure — array code takes the module as `xp`:
   ```python
   # not run
   def evolve(state, operator, xp):
       state = xp.asarray(state)
       operator = xp.asarray(operator)
       return operator @ state
   ```
   One exception was added after 0.0.1, by measurement: on a GPU a block of up to 5 qubits
   goes through one device kernel (`_gpu_kernels.py`), C source that CuPy compiles when it
   is first used. The array path stays complete beside it: the tests run both and compare
   them, and the array path is what runs when the kernel does not pass its check.
5. Thorough documentation and tests.
6. No build step: nothing is compiled when the package is installed.
7. Measured performance is reported, with its limits ([performance.md](performance.md)).

## Goals, non-goals, anti-goals

**Goals:**

- Input: the OpenQASM 3 dialect of [qasm3.md](qasm3.md) — stdgates, gate modifiers
  (`ctrl`/`negctrl`/`inv`/`pow`), `gphase`, custom `gate` definitions, `let` aliases, index
  ranges and sets, `measure` (both forms, mid-circuit), `reset`, `barrier`, `if`/`else`
  feedback on bits and registers, and the nine `@noise.*` channels.
- Output: a Qiskit-compatible counts JSON (flat bitstring over clbits, clbit 0 rightmost)
  with a `metadata` block (backend, device, precision, route, fusion width, timings).
- A dense state vector, with an exact density matrix and a stabilizer tableau beside it
  ([below](#density-matrix-and-clifford-tableau)). fp32 (`complex64`) default, fp64 option.
- A Python API (`simulate(qasm_text_or_path, shots=…, seed=…, device=…, precision=…)`
  returning a result object with `counts`, `metadata` and an optional state vector) and a
  CLI (`python -m qhubsim --input … --shots … --seed … --output …`) with the same settings.
- One array code path for both backends, complete on its own.
- Typed errors with stable codes and a fixed exit code per family.

**Non-goals:** more than one process or device, states larger than the device memory
(out-of-core), MPS and tensor-network methods, checkpointing, batch job files, bit-identical
random streams across backends (agreement is distributional), `while`/`for`/`switch` and the
other constructs [qasm3.md](qasm3.md#what-is-refused) lists.

**Anti-goals** (would make it a failure even if it runs):

- A GPU code path with no array-code equivalent. The one device kernel
  (`_gpu_kernels.py`) has the `xp` path beside it, which the tests compare it with and
  which runs when the kernel is unavailable.
- A build step, a compiled extension, or a mandatory dependency beyond NumPy.
- A per-shot Python loop for dynamic or noisy circuits.
- Silently wrong sampling at large N in fp32 (the cumulative-sum precision trap).

## Constraints

- Dependencies: NumPy ≥ 1.26 required. CuPy optional: `cupy-cuda12x`/`cupy-cuda13x` on
  NVIDIA; on AMD the `amd-cupy` wheel from AMD's index (`pypi.amd.com/rocm-<ver>/simple`,
  13.5.1 found for ROCm 7.0.2) — upstream CuPy's ROCm support is experimental and old.
  Python ≥ 3.10. Tests need pytest only.
- Every array operation used must exist in both NumPy and the AMD CuPy 13.x fork; a
  feature only one has (e.g. cuTENSOR-accelerated einsum) may be picked up automatically
  by CuPy but is never required.
- Validation: the tests and benchmarks run on a node with 2 × AMD EPYC 7763 (NumPy), one GCD
  of an AMD MI250X (amd-cupy) and an NVIDIA GH200 (cupy-cuda13x), the machines named under
  "Thresholds".

## Approaches

How a fused gate is applied to the state is the choice that shapes everything else.

1. **tensordot only.** Reshape the state to rank N, `tensordot` each gate, transpose
   back. Simplest; every gate costs two extra full-state copies.
2. **Slice views only.** For each matrix entry combine sliced views of the rank-N state.
   No transposes, in place for structured gates; a dense k-qubit gate costs 2^k passes,
   so only good for 1–2 qubits.
3. **Per-backend kernels.** CuPy RawKernel + separate NumPy code. Fastest on GPU; two
   code paths, CUDA C strings to keep working on ROCm. Rejected as the structure by
   decision 4; one kernel of this kind was added later as a fast path (last item below).

**Picked: a structure-dispatched mix of 1 and 2 in one `xp` path:**

- *Diagonal* gate (any width): in-place broadcast multiply by the diagonal reshaped
  onto the target axes. No copy.
- *Controlled* gates (CX, CCX, CSWAP, controlled-U) and one-qubit dense ones (X, H, …):
  slice views on the control axes, the inner 1–2-qubit update on the sliced sub-tensor. In
  place. An uncontrolled SWAP has no control and is a dense two-qubit block: the GEMM below
  takes it, as it takes every dense block wider than `DENSE_SLICE_MAX_WIDTH` (1; the width
  rule further down).
- *Dense* fused block: move the target axes to the back, one GEMM
  (`state.reshape(-1, 2^k) @ U.T`), and **do not transpose back** — a logical-qubit →
  physical-axis map is carried with the state and resolved at measurement/sampling time.
  One state copy + one GEMM per block instead of two copies + GEMM.
- Circuit-level fusion (below) turns a circuit into few wide dense blocks plus diagonal
  blocks, so the time sits in GEMM, which both NumPy (BLAS) and CuPy (cuBLAS / hipBLAS)
  do well.

Two fast paths were added after 0.0.1, each beside the array code above and measured
under "Thresholds":

- *On a GPU*, a non-diagonal block of up to 5 qubits (4 on ROCm) is one in-place pass of a
  device kernel (`_gpu_kernels.py`): no copy of the state and no GEMM. Wider blocks, and
  every block when the kernel is unavailable, take the array path.
- *On a CPU*, the copies and element-wise passes of the array path, which NumPy runs on one
  core, are cut into pieces for a pool of threads (`_threads.py`), and one transpose-copy
  can place the qubits of two consecutive dense blocks.

### Thresholds

These numbers come from measurement:

| Constant | Where | What it sets |
|---|---|---|
| `DEFAULT_FUSION_WIDTH` | `engine.py` | the default fusion width of each backend |
| `RAW_MAX_TARGETS`, `HIP_MAX_TARGETS` | `_gpu_kernels.py` | the widest block a GPU applies by its in-place kernel, on CUDA and on ROCm |
| `DENSE_SLICE_MAX_WIDTH` | `engine.py` | the widest dense block the array path applies by slices instead of a GEMM |
| `STACKED_MIN_SHARE` | `channel_apply.py` | the share of rows at which a channel occurrence takes the stacked per-row product |
| `MIN_PARALLEL_ELEMENTS`, `piece_count` | `_threads.py` | the smallest array the CPU's thread pool cuts, and into how many pieces |
| `OPENBLAS_THREAD_TIMEOUT=8` | `__init__.py` | on Arm, how long OpenBLAS's threads spin after a matrix product |

All in single precision; each setting in its own process, median of 3 timed runs after one
discarded warm-up run. Machines:
- an NVIDIA GH200 (Grace Hopper, 96 GiB), cupy-cuda13x 14.2.0, and the 70 Neoverse-V2 cores
  of the same node for NumPy 2.4.6;
- one GCD of an AMD MI250X (64 GiB), amd-cupy 13.5.1, ROCm 7.0.2;
- a node with 2 × AMD EPYC 7763 (128 cores), NumPy 2.4.6 with its bundled OpenBLAS 0.3.31,
  which caps itself at 64 threads.

[performance.md](performance.md) has the timings of the benchmark circuits.

**Fusion width and the in-place kernel.** `compute_time_s` in seconds, December 2026:
rand28x50 on the GPUs and rand24x50 on the CPUs.

| fusion width | GH200 | MI250X GCD | Neoverse-V2, 70 cores | EPYC, 128 cores |
|---|---|---|---|---|
| 3 | **0.537** | 1.61 | – | – |
| 4 | 0.612 | **1.60** | 0.763 | 3.29 |
| 5 | 0.660 | 4.31 | **0.644** | 2.40 |
| 6 | 0.971 | 4.80 | 0.662 | 2.14 |
| 7 | 0.992 | 3.40 | 0.790 | **1.96** |

On a GPU a block of up to 5 qubits is one in-place pass (`_gpu_kernels.apply_in_place`),
and a wider one a transpose-copy and a GEMM. The kernel's time grows with the block: on the
GH200 at 30 qubits 5.5, 5.7, 6.2, 7.9 and 12.9 ms for 1 to 5 qubits, and 33.5 ms for 6,
against 21.9 ms for the copy and the GEMM of 6. Hence the kernel up to 5 qubits there. On
the MI250X the 5-qubit kernel is slower than the copy and the GEMM (rand28x50 at width 5:
7.59 s by the kernel, 4.31 s by the GEMM), so ROCm devices take the kernel up to 4.
With narrow blocks that cheap, CuPy's default width is 3: the best on the GH200 and within
1 % of the best on the MI250X. At 20 qubits and below width 4 is faster by about a tenth
(rand20x50 on the GH200: 8.7 ms against 9.8 ms), a few milliseconds per run.

On a CPU a block costs a GEMM and at most one transpose-copy whatever its width, so few,
wide blocks win. When a copy is made, the next dense block's qubits go to the top bits in
the same copy if the two blocks share none, and that block's product (`u @ x` on the top
bits) needs no copy; narrower blocks pair up more often, which moved the best width down
from 7. NumPy's default is 6, from five circuits swept on both CPU nodes (rand20x50,
rand24x50, rand26x50, qft24, ghz28):

- on the Neoverse node 6 is the best width or within 3 % of it (rand24x50 in the table;
  rand26x50 2.75 s against 2.73 s at 5), and 7 is 14 to 23 % slower than the best on the
  random circuits;
- on the EPYC node 6 is the best width or within 9 % of it (rand24x50 in the table;
  rand26x50 6.95 s against 6.58 s at 7), and 7 is as good overall: faster on the random
  circuits, 11 % slower on ghz28.

Widths above 7 were not measured.

The widths were chosen on circuits of the benchmark set, which favours the defaults on those
cells. A cell the default does not suit: on the MI250X rand24x50 in double precision takes
0.192 s at width 3 and 0.167 s at width 7.

A GPU pass that applies two or three blocks on disjoint qubits to each group of amplitudes
at once was tried and dropped: with 2^6 amplitudes in a thread it was slower than one pass
per block on the GH200 (rand30x50 3.20 s against 2.25 s).

**CPU threads.** NumPy runs a copy or an element-wise operation on one core. `StateBatch`
cuts those passes into pieces for a thread pool (`_threads`), one thread per CPU of the
process; the GEMMs stay on the BLAS's threads.

*How many pieces.* A pass over fewer than 2^15 elements stays on the calling thread. From
there the count is 4 at 2^15, 8 at 2^16 and doubles with every factor 4 in size, up to the
thread count. The rule comes from a sweep of the random circuits with every pass cut into
a fixed number of pieces, 1 to 256, at 15 to 27 qubits on the Neoverse node and 15 to 26
on the EPYC node. Handing a piece to a thread has a fixed cost, so the fastest count grows
about as the square root of the state's size: from 2 to 64 pieces between 15 and 24 qubits
on the Neoverse node. The EPYC node's fastest count is two to four times that. The rule
lies between the two and is within 11 % of the fastest count on each node at every size.

*The BLAS and the pool.* A one-pass variant that also called the BLAS from the pool's
threads was tried and dropped: with more calling threads than the OpenBLAS build's limit
(64) it corrupted the heap on both CPU nodes.

*OpenBLAS's spin.* OpenBLAS's threads spin for a while after a GEMM. On the Arm node they
kept the pool's threads off the cores: rand26x50 took 6.7 s at width 7, and 3.6 s with
`OPENBLAS_THREAD_TIMEOUT=8`, which the package therefore sets on Arm when it can
(`qhubsim/__init__.py`). On the EPYC node the short spin was the slower setting (rand24x50
at width 6: 4.83 s against 3.55 s), so x86 keeps OpenBLAS's default. These two
comparisons predate the rule for the number of pieces.

**Narrow dense blocks: slices or GEMM.** These figures are of the array operations alone,
from November 2026, before the in-place kernel and the thread pool: a GPU now applies the
narrow blocks by its kernel, and the CPU cuts the slices over its threads. A
micro-benchmark applies 128 gates on random targets to a 26-qubit (GPU) or 22-qubit (CPU)
state both ways. The table gives the slice path's time over the GEMM path's, with the two
times per gate; below 1 the slices are faster.

| gate | GH200 | MI250X GCD | EPYC (NumPy) |
|---|---|---|---|
| generic 1-qubit | 0.37 (1.34 / 3.58 ms) | 0.25 (3.64 / 14.4 ms) | 0.78 (16.8 / 21.6 ms) |
| X | 0.20 | 0.13 | 0.51 |
| generic 2-qubit | 1.56 (3.24 / 2.07 ms) | 1.13 (9.10 / 8.03 ms) | 1.71 (37.2 / 21.8 ms) |
| SWAP | 0.19 | 0.14 | 0.19 |

End to end the same split holds.
- **Fusion 0.** Every non-diagonal `U` of rand28x50 / rand24x50 is a 1-qubit dense block.
  By slices instead of GEMM the run takes 7.64 s against 18.7 s on the GH200, 20.8 against
  73.8 s on the MI250X, and 89.2 against 92.0 s on the CPU.
- **Fusion 2.** Most blocks are generic 2-qubit. Sending them through the slices as well
  costs 31 % on the GH200 (7.36 against 5.62 s) and 130 % on the CPU (81.1 against
  35.3 s), and saves 7 % on the MI250X (20.8 against 22.3 s).

So `DENSE_SLICE_MAX_WIDTH` is 1 on both backends.

The width rule leaves one gain on the table. A 2-qubit permutation such as a lone `swap`
is 5 to 7 × faster by slices on every machine, but the rule sends it to the GEMM. A rule
on the block's number of non-zero entries would catch it. It is not built: the gain covers
only blocks that are still permutations after fusion.

**Noise channels: grouped or stacked.** A micro-benchmark applies one channel
occurrence to a batch in a scrambled layout, on a qubit away from the bottom of the layout,
with the uniforms chosen so that a given share of the rows draws a non-identity operator,
once by the grouped path and once by the stacked one (the threshold forced to each side),
median of 5 timed calls after one untimed (3 on the CPU). Cases: `x` (bit_flip: the affected
rows draw X), `xyz` (a Pauli channel: X, Y and Z in turn), `damping` (amplitude damping: the
affected rows draw the jump, the others the no-jump branch, so every row is touched; its
weights cost both paths the same). Grouped time over stacked time; below 1 the grouped path
is faster:

| case, share affected | GH200, 2^20 × 1024 | MI250X, 2^20 × 1024 | EPYC, 2^20 × 256 | EPYC, 2^18 × 1024 |
|---|---|---|---|---|
| x, one row | 0.008 | 0.002 | 0.009 | 0.001 |
| x, 10 % | 0.038 | 0.021 | 0.083 | 0.084 |
| x, 50 % | 0.162 | 0.102 | 0.417 | 0.459 |
| x, 75 % | 0.239 | 0.152 | 0.647 | 0.581 |
| x, 100 % | 0.187 | 0.112 | 0.458 | 0.903 |
| xyz, 100 % | 0.314 | 0.203 | 0.877 | 0.813 |
| damping, one row | 0.260 | 0.164 | 0.483 | 0.504 |
| damping, 75 % | 0.429 | 0.290 | 0.798 | 0.909 |
| damping, 100 % | 0.294 | 0.199 | 0.373 | 0.568 |

The stacked occurrence costs the same at every share (GH200 58 ms, 69 to 70 ms with the
damping's weights; MI250X 226 to 263 ms; EPYC 0.80 to 1.61 s on these batches); the grouped
one grows with the rows it moves and drops at 100 %, where every row draws one operator and
the slices go in place without a gather. The GPUs' 2^22 × 256 batches give the same picture
(largest ratio 0.433 on the GH200, 0.296 on the MI250X). The grouped path is faster at every
share on all three machines; its largest ratios on the EPYC, damping at 75 % on 2^18 × 1024
(0.909) and at 50 % on 2^20 × 256 (0.891), lie within the stacked path's own variation (its
medians for the same occurrence range 1.22 to 1.54 s and 1.38 to 1.61 s across the shares). So
`STACKED_MIN_SHARE` is above any share (2.0) on both backends: the stacked product runs only
for a `@noise.kraus` operator with two non-zeros in a row or column.

## Design

### Layout

A self-contained repository.

```
QhubSim-lite/
  pyproject.toml           distribution qhubsim-lite, import name qhubsim; extras [test],
                           [lint], [docs]
  README.md                install, a first run, the main options, and links to the
                           documentation
  CHANGELOG.md             what changed in each version
  docs/conf.py             the documentation site (Sphinx)
  docs/                    the documentation: index.md, install.md, qasm3.md,
                           reference.md (result, options, errors), methods.md,
                           performance.md, design.md (this page), testing.md,
                           contributing.md, changelog.md; api/, the API reference
  LICENSE                  the Apache License 2.0, which covers the whole repository
  NOTICE                   the copyright holder and the licence
  src/qhubsim/
    __init__.py            simulate, Result, RunOptions, __version__
    backend.py             get_backend(device="auto"|"cpu"|"gpu") -> Backend(xp, name,
                           to_host, synchronize, free_memory, is_out_of_memory); the only
                           module that imports cupy or names its exceptions
    errors.py              QhubSimError families, codes and exit codes
    qasm3/                 lexer, const-expression evaluator, parser -> IR
    ir.py                  Circuit, Gate, Measure, Reset, Barrier, IfElse, noise list
    gates.py               stdgate matrices, modifiers (ctrl/negctrl/inv/pow), gphase
    noise.py               the nine channels -> mixed-unitary or Kraus descriptions
    validate.py            circuit checks (index range, arity, noise arity) before any run;
                           a hand-built circuit's gate matrices unitary, its if-nesting bound
    fusion.py              commutation-aware block fusion to a width cap; classifies each
                           block diagonal / controlled / dense. Host-side, complex128.
    state.py               StateBatch: rows × 2^N array + the axis map; kernels as
                           methods taking xp
    _gpu_kernels.py        the device kernels of the CuPy backend: a block of up to 5
                           qubits in place, the rows' squared norms
    _threads.py            the thread pool that runs NumPy's one-core passes in pieces
    sampling.py            two-level sampler (below)
    engine.py              run(circuit, options): plans the route, drives StateBatch
    dynamic.py             the dynamic routes: flat program, row groups, shot branching;
                           the rows' host side (shots, classical bits, outcome history,
                           key) is its _Rows
    channel_apply.py       one @noise channel occurrence on the rows of a StateBatch: the
                           rows that drew an operator, grouped by it, or a per-row
                           product over every row
    _engine_common.py      what the route modules share: Block dispatch, counting, output
    density.py             the density_matrix route: rho as one 2N-qubit row, the
                           superoperators, the depolarizing mix, the diagonal's sampling
    clifford.py            Clifford and Pauli recognition (conjugation tables), the
                           Aaronson-Gottesman tableau, the static stabilizer route
    clifford_dynamic.py    the stabilizer_dynamic route: a tableau per shot in lockstep,
                           shared x/z while the feedback is Pauli
    pauli_draws.py         the tableau routes' Pauli-channel draws, bit-sliced per shot
    result.py              counts assembly, metadata, JSON writer
    api.py, cli.py, __main__.py
  tests/                   unit / property / cross-validation
  .github/workflows/       continuous integration (ci.yml) and releases (release.yml)
```

Host-side code (parser, IR, gate matrices, fusion, planning, the tableau routes) always uses
NumPy (complex128 for matrices); only `state.py`, `sampling.py` and `density.probabilities`
are `xp`-generic, and matrices are cast to the run precision and moved with `xp.asarray`
when applied. `state.py` alone calls `_gpu_kernels.py` (with CuPy as `xp`) and `_threads.py`
(with NumPy).

### One execution model: a batch of rows

The state is an array of shape `(R, 2^N)`: R rows, each a full state vector with a
**shot multiplicity**, its own classical bits, and (for noisy runs) its own trajectory
randomness. Flat-index bit q ↔ qubit q.

- Noiseless static circuit: R = 1, multiplicity = shots. Apply the fused circuit, sample.
- Static noisy circuit: R = the trajectory batch. Rows advance in lockstep; at a noisy
  op each row draws its own operator. Two sampling modes: `average` (default;
  `trajectories` rows, 0 = the 1060 Hoeffding budget, each sampled
  `min(shots, max(1024, ceil(16·shots/T)))` times, counts rescaled to `shots`) and
  `per_trajectory` (one sample per row).
- Dynamic circuit (`if`/`reset`/mid-circuit measure), noiseless: **shot branching**. Start
  with one row holding all shots; a measurement computes p(1) per row, splits the row's
  shots binomially, and turns the row into up to two collapsed rows. `if` blocks apply
  to the rows whose classical bits satisfy the condition. The work is proportional to
  the number of distinct outcome histories, not to shots.
- Dynamic noisy circuit: rows = shots (multiplicity 1), batched.

How the dynamic routes run (`dynamic.py`; the noisy one is the same executor with a
different measurement rule):

- **A flat program.** The fused op tree is lowered to instructions with forward jumps: an `if`
  is a conditional jump to the else body and a jump over it. Rows are grouped by program
  position, a group being one `StateBatch`. A condition that is the same on every row moves the
  group as a whole (no copy); otherwise the group is split by rows (`split_rows`, one gather).
  The group at the smallest position runs next, so the halves of an `if` meet again after it
  and are merged (`extend`, the other half first brought to the larger one's qubit layout).
  This is the row-selection form for row subsets. The per-row stacked form (`apply_per_row`
  with the identity on the rows a body skips) was not taken: the stacked form would turn
  diagonal and controlled in-place kernels into batched GEMMs on every row, cannot change the
  number of rows inside a body, and copies the state at each GEMM, while row selection costs a
  gather and a concatenation per `if` that splits.
- **Terminal measurements are not branched.** A measurement whose qubit no later
  instruction touches and whose clbit no later condition reads (a static scan of the
  program, else bodies included) only records which qubit the clbit reads; the reads are
  sampled when the row ends, jointly, from its final state (`sample_indices` with the
  row's shots, or one `StateBatch.measure` for all rows of one shot). A GHZ or random
  state measured at the end stays one row; teleportation is four.
- **Classical bits** are a host `rows × num_clbits` uint8 matrix, so a condition compares
  registers of any width, bit by bit from the top; a bit never written reads 0, and the
  last write of a clbit wins.
- **Reset** splits like a measurement into an outcome no clbit sees, then moves the kept
  half into the qubit's 0 half (`StateBatch.reset`).
- **Certain outcomes.** On the noiseless route, a p(1) within 1e-6 (single) or 1e-12
  (double) of 0 or 1, taken from the row's own two half-weights so the norm's drift cancels,
  is treated as exact, so rounding never spawns a branch of near-zero weight
  (`dynamic.CERTAIN` gives the estimate behind the threshold). The noisy route draws every
  mid-circuit outcome by its p(1).

When more rows are wanted than fit in memory, the engine processes them in chunks
(trajectories) or depth-first from a pending stack (branches); the chunk size comes from
the backend's free memory. A branch that does not fit is parked without its state: its
shots, outcome history and program position stay on the host, and when the device is
empty the parked rows are rebuilt from `|0…0⟩` by replaying their recorded outcomes up to
where they stopped. Parking a copy of
the state on the host instead was not taken: on the NumPy backend the host is the device,
so it frees nothing, and on a GPU the parked copies could outgrow the host. The price is
the replay of the parked rows' prefix, shared by all the rows replayed together.

A static noisy run's counts do not depend on the chunking: each channel occurrence draws
one uniform per row from a host stream of its own, so row t takes position t of it
whatever chunk holds the row, and the final sampling stream hands out each row's sampler
seed (`average`) or its measurement uniforms (`per_trajectory`) in row order. A
depolarizing channel is never built as its 4^k Pauli strings: the drawn string is applied
one qubit at a time, so `bits` up to 10 run.

Rows that need different operators are handled two ways. An `if` body runs on the rows
selected by splitting their group and merging it again after the `if` ("How the dynamic routes
run", above). A noise channel occurrence touches only the rows that drew something other than
the identity (for a Kraus channel, other than a multiple of it), grouped by the operator they
drew (`channel_apply`, the *grouped* path):

- a diagonal operator (Z, a phase, the no-jump branch of a damping, a projector) is a per-row
  diagonal on its rows, `StateBatch.scale_rows`: one in-place multiply of the whole state by
  per-row factors (1 on the other rows, which changes no amplitude) when those rows are at
  least a third of the batch, else the rows gathered (`take`), scaled and scattered back
  (`a[idx] = b`), a quarter of the batch at a time;
- an operator with one non-zero per row and column (X, Y, a permutation, a Kraus jump such
  as `√γ|0⟩⟨1|`) is slice copies and one multiply per output slice on its rows only,
  `StateBatch.permute_rows`: gathered a quarter of the batch at a time, the new values built
  in a second array and scattered back, or in place (also a quarter of the rows at a time)
  when every row drew it;
- a Kraus branch's `1/√w` per row is folded into those factors: no second pass.

No GEMM runs for these, and the rows that drew the identity are not read. Every operator of
the eight fixed channels is of these two kinds; the ninth, `@noise.kraus`, takes the user's
operators, and one with two non-zeros in a row or column is not: a channel with one takes the
*stacked* path: one
per-row product over every row (`StateBatch.apply_per_row`, a batched GEMM, the identity on
the rows that drew it). The stacked path is also taken when the share of rows a channel
occurrence is expected to move (non-diagonal draws) reaches the backend's
`STACKED_MIN_SHARE` ("Thresholds"). That share comes from the channel alone: its weights for a
mixed-unitary channel, `p/2` per qubit for depolarizing, `tr(K†K)/2^k` (the weight on the
maximally mixed state) for a Kraus branch. So the path of an occurrence never depends on the
rows that share a chunk, and neither does a row's arithmetic. For the eight fixed channels the
two paths give equal values as well (identical up to the sign of a zero): every non-zero
entry is real or imaginary and alone in its row, so each amplitude gets one product either
way (the GEMM's other terms are exact zeros, which can change the sign of a zero result and
nothing else); the tests
check it, and that chunks of 1, 2 and 7 rows give the counts of one chunk
with the threshold set so that the channels of one circuit split between the two paths.

### Fusion

A greedy, commutation-aware pass with no cost model: it grows a block while the qubit union
stays within the width cap, keeps runs of diagonal gates as diagonal blocks (any width up to a
diagonal cap), and treats barriers, noisy ops, measures, resets and `if` boundaries as fences.
Each block is emitted with its class (diagonal / controlled / dense) and matrix. `--fusion 0`
turns it off. Correctness is checked by comparing fused against unfused state vectors.

### Sampling

Probabilities are `|ψ|²` in the state's real dtype, read in logical bit order (one
transpose resolves the axis map); the naive `cumsum` in fp32 loses low-probability outcomes
beyond ~2^24 amplitudes. The sampler is two-level, and both levels cumulate **int64
weights**:

- **Blocks.** The probabilities are viewed as blocks of 2^16 entries, each summed in
  float64. A block's integer weight is its share of the total scaled to 2^62; a sample
  picks its block by `searchsorted` on the cumulative block weights.
- **Entries.** The samples are grouped by block and the selected blocks gathered in chunks
  (at most 1024 blocks, so a chunk's weights sum to about 2^61 at most). An entry's integer weight is
  its share of its block's sum scaled to 2^51, and a **second uniform per sample** picks the
  entry by `searchsorted` on the chunk's cumulative entry weights.

Integer sums are exact in any order, so the cumulative weights never decrease on either
backend (a parallel float scan need not be monotone), an entry or block of probability 0
covers an empty interval and is never drawn, and a draw at the top of its range is clamped
onto the last entry of non-zero weight. The block level resolves about 2^-53 of the total
(its float64 uniform's 53 bits), not the 2^-62 of its weights: a block's probability is off
by up to about 2^-53, and a lighter block may never be drawn. The entry level drops an entry
lighter than 2^-51 of its block. The samples are reduced to the measured clbits and counted
with `unique` on the device. Mid-circuit measurement needs only p(1) for one qubit (a sliced
`sum`) and a collapse (zero one slice, rescale the other).

### Randomness

A seeded NumPy `Generator` on the host drives every decision that is O(rows) (noise
operator picks, binomial shot splits, a `per_trajectory` shot's qubit-by-qubit outcome);
device-side uniforms for final sampling come from `xp.random` seeded from the same seed
(in `average` mode, one seed per trajectory drawn from the host stream: a CuPy generator
costs 0.18 ms to seed on the MI250X against 1.4 ms for the sampling call itself). Same
seed + same backend → same counts. NumPy and CuPy streams differ, so checks across backends
are distributional.

The dynamic routes key every decision to the branch instead of to the processing order: a row's
key folds its outcome history into the seed, and a split of n > 1 shots is `binomial(n, p1)`
from a generator seeded by (key, measurement number); a row of one shot, a trajectory's channel
draws and measurements, and the final reads take uniforms hashed (splitmix64) from the key and
the draw's number. Measurements and channel occurrences are numbered on the program, which
fusion does not change. So the counts do not depend on the chunk size, the merges or the
replays: a run with room for 2 rows gives the counts of one that holds them all, as long as
each row's arithmetic does not depend on which rows share its batch (elementwise kernels never
do; the GEMMs and reductions on both backends have not, in the tests; and a channel occurrence
takes the grouped or the stacked path by its channel alone, "One execution model", above).

### Resource guard

Before allocating, estimate rows × 2^N × itemsize × F against the backend's free memory, F the
route's factor on that backend (`engine.route_memory`: `engine.MEMORY_FACTOR`, or
`engine.UNPOOLED_MEMORY_FACTOR` without an allocator pool), and raise `ResourceError` with the
numbers and a hint (lower precision, fewer rows, CPU). No silent swap death. The rows are one
chunk: 1 for a static noiseless circuit; for the others as many as the run can use
(trajectories, or `shots` for the dynamic routes), at most 4096 and at most what the free memory
holds at F per row, and at least 1, so the guard refuses only a run one row of which does not
fit at F. The dynamic routes keep all their live rows within that chunk. The sampler's arrays
of the samples are not counted: about 40 B per sample (five int64 arrays the length of the
draw: the drawn blocks, their order, the selected blocks' starts and ids, the result), 400 MB
for 10⁷ shots, beside per-pass temporaries of at most 2²¹ samples.

| route | F | what it counts |
|---|---|---|
| `state_vector`, `shot_branching` | 2 | the state and one state-sized temporary (a dense block's transpose-copy or GEMM output, a split or a merge of branches) |
| `batched_trajectory`, `batched_trajectory_dynamic`; `density_matrix` on CuPy | 3 | the same two, and one state for the blocks the allocator holds and cannot give back |
| `density_matrix` on NumPy | 2 | the row and one row-sized temporary (`engine.UNPOOLED_MEMORY_FACTOR`) |

The density matrix's row is its 2N-qubit vector. It first took F = 2, the state-vector
routes' factor, which admits a 16-qubit one in single precision on a GH200 (two 32 GiB states
in 94.6 GiB); that size, run with the check bypassed, fails with `E_RESOURCE_ALLOC_FAILED` on
both GPUs. Traced at N = 15 on the GH200: the pool's live blocks peak at two states and the
pool holds three after the run. Its channels interleave small arrays
(superoperators, the pair-trace mix's sum) with state-sized blocks as the trajectory routes'
do, so it takes their F = 3 on a backend with a pool (`Backend.pools_memory`: CuPy), the
mechanism below. On NumPy, which has none, it takes 2 (`engine.route_memory`): there its
kernels hold the row and one temporary, measured at 64.4 GiB resident for N = 16 in single
precision on the EPYC node (two 32 GiB rows and the process), so the third
state would only refuse density matrices that fit.

The trajectory routes' factors are per route, and the CPU backend takes the same ones, for
simplicity, though NumPy has no such pool: there their third state is headroom it does not
need. It costs a third of the trajectories per chunk when the host's memory limits them, and
a noisy run whose state fits in the RAM twice but not three times is refused; on the
229.9 GiB EPYC node no state size falls in that gap (N = 33 single needs 128 GiB at two and
192 at three, both within it; N = 34 single 256 and 384, neither).

**What the kernels hold.** Each kernel's peak beside the state was measured on 64 rows of 20
qubits (CuPy: a memory hook on the pool counting its live blocks; NumPy: `tracemalloc`; the
same values on the three machines but where noted). The row-subset kernels work a quarter of
the rows at a time: `apply_per_row` 0.25 state, `scale_rows` 0 on every row (in place) and
0.125 on an eighth of them, `permute_rows` 0.25 on every row or an eighth; so every channel
application holds 0.19 to 0.5 (two copies of a pass's rows at most). The Kraus weights
(`norms_after`) hold 0.25 for a diagonal K†K and 1.0 for a dense one (NumPy 0.5). The other
kernels hold up to one
state-sized temporary: a dense block's relayout and GEMM, a take or split of rows, the slice
combinations of a one-qubit gate 1.0; measure, collapse and the outcome weights 0.25; reset
0.5 (NumPy 0.25: CuPy's elementwise kernels copy an input that may overlap their output).
`tests/test_state.py::test_kernels_hold_at_most_two_states` checks each on a 16-row batch of
14 qubits, beside the state: the pass-wise kernels (`apply_per_row`, `scale_rows`,
`permute_rows` and every `apply_channel` case, all with diagonal K†K) against `PASS_SHARE`,
half a state; the others against one state (`LIVE_FACTOR` = 2, the state included); each with
a sixteenth of the state and 256 KiB of slack.

**What the allocator holds.** Yet a default noisy run whose chunk filled the device at F = 2
failed with `E_RESOURCE_ALLOC_FAILED` on both GPUs (GH200 at N = 24 and 26 single and 26
double, MI250X at N = 22, 24, 26 single and 26 double, 1060 trajectories). Traced: the
chunk's state is one block of S; a one-qubit gate's slice combinations take two blocks of
S/2, freed to CuPy's pool; the first channel's per-row product
allocates its small per-row operator array, which the pool carves out of one cached S/2 block
(it best-fits a request into the smallest cached block and splits it), then asks for its
output, S; nothing cached is that large, and `free_all_blocks`, which CuPy calls before it gives
up, frees only blocks that are not split, so the pinned S/2 stays and the request needs fresh
memory beside it: 2.5 S, with 2 S free. The noisy dynamic route failed the same way at its
first split. Since then the channel kernels make no state-sized request on a batch of four
rows or more (they work on a quarter of the rows at a time, "One execution model"; with fewer
rows a pass is one row, and for one row that is the state), with one exception: the Kraus
weights of a channel whose K†K is not diagonal (a custom `@noise.kraus`) take two half-state
temporaries, 1.0 state measured. A dense block between channels also makes state-sized
requests (its transpose-copy and GEMM output), and so do the dynamic route's splits and
merges; a small array can pin a cached block of up to a state there. The third state of the
trajectory routes is that block. Tested end to end: `test_a_chunk_that_fills_the_free_memory_runs_in_it`
and its dynamic twin cap CuPy's pool at the free memory the engine is told (`set_limit`, so
the blocks the pool holds count) and run a circuit of every channel kind (a dense custom
Kraus channel among them, so the stacked path runs too) between slice and GEMM blocks in
chunks sized from it; with chunks sized at F = 2 and the old channel kernels (the per-row
product over every row) both failed on both GPUs, as the large runs did. With this
version's row-subset channel kernels the large runs at F = 2 still fail on both GPUs:
N = 24 and 26 single, 26 double and the noisy dynamic N = 24 (N = 22 runs on the MI250X,
whose second chunk is 40 rows). Each
static run failed on a request of half a chunk state (GH200, N = 24: 25.4 GB, with 101.5 GB
allocated) after the first chunk's six channels had run (six `permute_rows` and six
`scale_rows` calls recorded): by elimination the next chunk's one-qubit block, whose slice
temporary is that size, not a channel kernel; the dynamic run failed before its first
channel. At F = 2.5
every case runs on both GPUs, and so does one trajectory at N = 32 single and 31 double on
the GH200, which F = 3 refuses. The factor stays 3; 2.5 is the least that ran, one run per
case.

Measured at F = 3 (default 1060 trajectories): every case that had failed runs, with
correct counts, on both GPUs: N = 22, 24, 26 single and 26 double, N = 28
single (chunks of 15 rows on the GH200, 10 on the MI250X) and the noisy dynamic circuit at
N = 24 with 1000 shots. Traced at N = 24: a live peak of 2.0 chunk states, the pool holding
2.5 after, no failed request on the static route; on the dynamic route one request at a split
failed once and went through after CuPy freed its unsplit blocks, within the third state.
The third state also leaves room for memory outside the pool (BLAS workspaces, kernel
modules): it came to at most 2 MiB on the GH200 and to 46 and 146 MiB on the MI250X in those
traced runs, and to 66 MiB in the density matrix's N = 15 trace on the GH200. The price: a
one-trajectory noisy circuit on the GH200 now fits up to N = 31 single and 30 double
(96 GiB at N = 32 single is over its 94.6 GiB), one less than a noiseless one; on the
MI250X GCD both stay at 31 and 30.

**One-row runs.** The static and shot-branching routes keep F = 2. A static circuit has one
row, and the one-row sizes are powers of two, which on these devices leave room beside the
state twice over (GH200: 64 of 94.6 GiB at N = 32 single; MI250X GCD: 32 of 63.8 GiB at N = 31
single and 30 double). A one-row noiseless run whose state fits twice but not with a pinned
block beside it would pass the guard and could fail; on these two GPUs no state size falls in
that gap at half a state (2.5 S fits wherever 2 S does), and at a full state the GH200's
N = 32 single (96 of 94.6 GiB) would not fit, though it ran in every measurement (CuPy held
2 S). Shot branching sizes its live rows at F = 2 too; it fills the device only for a circuit
with that many live outcome histories (thousands at the benchmark sizes; `feedback22` has at
most 64), and there the same allocator caveat holds. Shot branching at a device-filling
number of branches keeps F = 2 and has not been run at that size.

### Errors, logging

`QhubSimError` subclasses with `code`, `reason`, `hint`, `loc`; one CLI exit code per family
(usage 2, engine 5, internal 6, circuit 7, resource 8; 3, 4 and 9 reserved). The CLI prints the
same block and writes the error record into `--output`. Narration through `logging`, quiet by
default.

## Testing

All run with pytest, parametrised over the backends available (`numpy` always; `cupy`
when importable and a device exists), each also with its fast path forced on or off: the
thread pool cutting small states, the device kernels switched off. Beyond pytest's exit
status: with `QHUBSIM_REQUIRE_GPU=1` an unusable CuPy fails every CuPy case instead of
skipping it (`conftest.py`), and the continuous-integration run of the whole suite fails
when it ran fewer tests than the committed floor (`tests/test-floor`); assertion counts
inside a test are not counted.
[testing.md](testing.md) gives the commands and what continuous integration checks.

1. **Unit:** lexer/parser IR shapes and every parse error; gate matrices and modifiers
   against closed forms; noise channels are trace-preserving; fusion output equals the
   unfused product; each kernel class against a brute-force `kron` reference on random
   qubit subsets and orders, including after axis-map permutations; sampler statistics
   including a low-probability-tail case in fp32; real CuPy errors (an out-of-memory under
   a capped pool, the library error classes) on the GPUs.
2. **Property:** random circuits (N ≤ 12) — fused vs unfused vs brute force state
   vectors to 1e-5 (fp32) / 1e-12 (fp64); norm preservation; NumPy against CuPy state
   vectors directly (`test_promises.py`), besides each against the reference.
3. **Statistics:** per-key 5σ and χ² bounds at a 1e-6 tail; `test_bias.py` at 10^6 to
   10^7 samples sees a 1 % relative bias of a probability near 0.3 in the sampler, every
   channel per trajectory and the Pauli channels on both tableaus, and in average mode's
   draws. Average mode's channel weights are checked more loosely, each trajectory being one
   draw of a branch: 3.4 % relative in a two-branch weight of 0.3 (`bit_flip`,
   `phase_flip`, `bit_phase_flip`), 7.7 % in the p of `depolarizing(0.4, 1)` and 5 to 22 %
   in one weight of `pauli(0.1, 0.15, 0.2)`.
4. **Cross-validation against outside sources:** reference counts recorded from an independent
   reference simulator (`tests/golden`, TVD 0.03 and χ² fits, run on the state vector, the
   static tableau and both sampling modes) and the convention references
   (`tests/golden/conventions`, every built-in gate, modifier, `cu` with γ, `gphase` in bodies,
   broadcasting, register conditions, a distinct-weight `pauli`, stacked channels in both
   orders, the density matrix), each a χ² fit at 100 000 shots. The fits of `gates1q`,
   `gates2q`, `modifiers` and `gphase_bodies` are shown to reject a transposed or
   operand-reversed convention, that of `pauli_distinct` a permutation of its Pauli weights and
   that of `stack_order` the stacks reversed; `clifford6`, `broadcast_cond`, `noisy_mix`,
   `noisy_mix_dm` and `noise06_dm` have no such check. Qiskit's state vectors of the noiseless
   ones, compared to 1e-12 with the phase; the noise examples of `tests/fixtures/noise/`
   against their documented counts.
5. **On the hardware:** the whole suite on the EPYC node (NumPy), the MI250X (amd-cupy) and
   the GH200 (cupy-cuda13x), and at the oldest supported versions: Python 3.10 and NumPy 1.26
   on the EPYC node, Python 3.10, NumPy 1.26 and cupy-cuda12x 13 on CUDA 12.9 on the GH200.
   The suite's largest state is N = 26; N = 28 to 32 run only in the benchmarks.

## Performance measurements

The benchmarks time a fixed set of circuits on the three machines of "Thresholds", three
repetitions in a row per cell, recording the in-code compute time and, from the harness's own
clock, a fresh process. Every result records the revision it came from, and results of two
revisions are never pooled. The measurements of November 2026 come from one revision, that
of 0.0.1; the static state-vector cells were measured again in December 2026, on 0.0.1
and on the current code. The November cells:

- GPU, the GH200 and the MI250X: `rand` circuits at N = 12 to 32 (depth 50; to 31 on the
  MI250X), QFTs at N = 12 to 28, a GHZ on the state vector, a circuit of 3-qubit gates, two
  noisy circuits (`noise20d20`: amplitude damping and two-qubit depolarizing, also in the
  per-trajectory mode; `depol20d20`: depolarizing on every gate at four times its two-qubit
  rate), the dynamic circuits (`feedback22` at 16 to 100 000 shots, `feedback20r14` with more
  outcome histories than shots, the noisy `nfeedback20`), the density matrix (`noise06`,
  `noiselayers14`), and cells in double precision of the static, noisy, dynamic and
  density-matrix classes.
- CPU: NumPy on the same kinds at N = 20 to 28, the two noisy state-vector cells at 16 shots,
  `feedback22` at 16 to 100 000 shots; the density matrix; the stabilizer tableau on 50 to
  1000 qubits, static and dynamic, noiseless and noisy, at 16 to 100 000 shots.
- The fusion-width sweeps, the micro-benchmarks, the memory probes, the largest sizes and the
  profiles.

[performance.md](performance.md) gives the times, compute and fresh process, with their
limits.

## Decisions on platform, measurement and scope

- **AMD path.** `amd-cupy 13.5.1` from `pypi.amd.com/rocm-7.0.2/simple`, with ROCm 7.0.2
  and `ROCM_HOME` set to its directory, imports on an MI250X GCD (`is_hip` true, 64 GiB
  visible) and ran complex64 `tensordot` at N = 26, sliced in-place multiply, `cumsum`,
  `searchsorted`, `linalg.norm` and seeded `random`. If a later operation turns out missing
  in the fork, the fix is a guarded workaround inside the single `xp` path (e.g. doing that
  step with other array calls), never a source build. The device kernel is the same source
  on CUDA and ROCm, and a device on which it fails its check runs the array path.
- **No performance floor.** The requirement is good algorithms and honestly reported
  measurements: a result that looks unreasonable is investigated and reported, not papered
  over.
- **What is timed.** `metadata` records `parse_time_s`, `fusion_time_s`,
  `compute_time_s` (gate application + sampling, device synchronised at both ends) and
  `total_time_s`. The benchmarks report `compute_time_s` after one discarded warm-up run per
  process, so import, first-call kernel compilation and BLAS handle creation are not in it;
  [performance.md](performance.md#first-call) states the warm-up cost separately.

## Density matrix and Clifford tableau

Two routes beside the state vector, selected by the option `method` (`simulate(..., method=)`,
CLI `--method`): `auto` (default), `statevector`, `density_matrix`, `stabilizer`.

| `method` | what runs |
|---|---|
| `auto` | an all-Clifford circuit whose channels are all Pauli takes the tableau (`stabilizer`, or `stabilizer_dynamic` when the circuit is dynamic); every gate of the circuit is tested, those on qubits that are never measured included; everything else takes the four state-vector routes above. `return_statevector=True` keeps the state-vector routes. The density matrix is never chosen automatically. |
| `statevector` | the four state-vector routes, whatever the circuit |
| `density_matrix` | exact noise: route `density_matrix`. Static circuits only; a dynamic circuit is refused (`ENGINE_FEATURE_UNSUPPORTED`) |
| `stabilizer` | the tableau; a circuit that is not Clifford with Pauli channels is refused (`ENGINE_FEATURE_UNSUPPORTED`, naming the first offending operation) |

The route that ran is `metadata.dispatch_path`.

### Density matrix

rho of N qubits is one row of a 2N-qubit `StateBatch`: ket qubit q is batch qubit q, bra
qubit q is batch qubit q + N, so every existing kernel applies unchanged and both backends
share the code. The initial state is the basis vector |0...0>. A fused unitary block U on
qubits Q is two kernel calls: U on Q and conj(U) on Q + N (diagonal, controlled and dense
blocks keep their kind under conjugation). A channel with Kraus operators K_i on k qubits
is one dense block on the 2k batch qubits (Q, Q + N), the matrix sum_i kron(conj(K_i), K_i)
in the package's bit convention (matrix bit i is `qubits[i]`), built on the host in
complex128 and cast, and classified as a gate's block is (a diagonal superoperator, phase
flip or phase damping, is an in-place multiply; an exact identity is skipped); channels
wider than `DM_MAX_CHANNEL_QUBITS` (3, a 64 x 64 matrix) are refused with a typed error,
except depolarizing. Depolarizing, at every width (1 to 10 qubits), is the affine mix
(1 - p) rho + p (I / 2^k (x) Tr_Q rho), which the 4^k Pauli strings average to: three passes
over the row (`StateBatch.apply_pair_trace_mix`: the partial trace's 2^k slices summed, the
row scaled, the sum spread back), with no string and no superoperator built; it is the only
channel of this package that can be wider than three qubits. No trajectories and no
channel draws: `trajectories` and `sampling_mode` do not apply (`metadata.trajectories` is 1;
`sampling_mode` as given). Terminal measurements sample the diagonal
of rho (real part, clipped at 0, renormalised by its float64 sum, one strided view) with the
existing sampler. Fusion runs on the unitary blocks between channels with the width capped
at 4, given or default. `return_statevector` is refused
(`ENGINE_FEATURE_UNSUPPORTED`). The resource guard counts the row of 2N qubits at the
factor of three states on CuPy, as the trajectory routes, and two on NumPy (measured:
"Resource guard").

### Clifford tableau

`clifford.py`, NumPy only (it runs on the host whatever `device` says; `metadata.device`
records `cpu`). An Aaronson-Gottesman tableau of 2n rows with x and z bits packed in
`uint64` words along the qubit axis and one sign bit per row.

- *Recognition.* A gate is Clifford when conjugating each Pauli generator of its qubits
  gives a signed Pauli string; the test is done on the gate's matrix (1 and 2 qubits,
  controls included in the width; the tolerance is below) and yields the
  conjugation table the tableau update uses, cached per distinct matrix. Wider gates are
  not Clifford, except one that is exactly a phase times the identity, which leaves every
  Pauli as it is (`clifford.IDENTITY_TABLE`). A channel is Pauli when every operator is a scalar multiple of a Pauli
  string (bit flip, phase flip, Pauli, depolarizing of any width, a mixed-unitary or Kraus
  list of Paulis).
- *Static circuits* (`stabilizer`). One tableau pass with symbolic outcomes: each random
  measurement introduces a fresh coin, each deterministic one is an affine function of
  earlier coins, so the measured bits are `A c + b` over GF(2); `shots` outcomes come from
  one random coin matrix. Pauli noise is a Pauli frame per shot, bit-packed across shots,
  propagated through the gates' conjugation tables; a frame's x bit flips the outcome. A
  channel occurrence draws its strings bit-sliced: the shots it hits from a Bernoulli
  comparison done one bit plane at a time over 64 shots per word (resolution 2^-64), then
  one string per hit shot. Cost: O(ops x n) for the gates (a gate touches one word of each
  of the 2n rows) and O(m x n^2 / 64) for the m measurements, once; then per shot
  O((nnz(A) + 3m + g k^2 + c) / 64) word operations, nnz(A) the entries of A's distinct rows,
  g the gates after the first channel, c the channel occurrences, plus O(1) per shot a
  channel hits and O(m + C) byte operations to unpack the outcomes and build the shot's key
  (C the clbits).
- *Dynamic circuits* (`stabilizer_dynamic`). One tableau per shot, advanced in lockstep
  over the flat program of the state-vector dynamic routes; an `if` applies its body
  under a shot mask, measurements and resets draw per shot. While every masked operation
  is a Pauli gate, a channel, or a measurement or reset of a certain qubit, the shots share
  one x/z tableau with per-shot signs bit-packed across shots (x/z never depend on an
  outcome); the first masked non-Pauli gate, or masked measurement of an uncertain qubit,
  switches the chunk to the full batch (shots, 2n, words). Every draw is keyed to its
  shot, so the counts depend on neither the chunk of shots (bounded by memory) nor the
  form.
- Counts keys, clbit order, last-write-wins and the seeded-reproducibility contract are
  those of the other routes. Counts are not bit-identical to the state-vector routes for
  the same seed (different draws); they agree in distribution, which the tests check.

### Decisions the implementation took

Where this section left a choice open, the code took these (their docstrings say more):

- *Recognition is by matrix, not by gate name.* Beside the usual Clifford gates (`id x y z h s
  sdg sx sxdg cx cy cz swap ecr`, rotations at multiples of pi/2) it takes `cp(pi)`, `crx(pi)`,
  `cu` at Clifford angles, Clifford custom gates of one or two qubits, a `u` whose matrix is
  Clifford whatever its angles, and a channel whose operators are Pauli multiples (a Pauli
  Kraus list, `amplitude_damping(0)`, `reset(0, 0)`; the test is relative to the operator's
  norm). The tolerance is an angle test made matrix-wise: an image passes when `2 |c*| r <
  1e-9` (c* its largest Pauli coefficient, r the norm of the rest), which is `|sin 2 theta| <
  1e-9` for a one-parameter rotation; a `u` is judged on its matrix, not angle by angle. A
  dynamic circuit's gates are tested as their fusion Blocks, the matrices the
  `stabilizer_dynamic` lowering reads, a static circuit's by their own matrices, so the planner
  and the lowering cannot disagree near the tolerance (`clifford.gate_table`).
- *Host only, the backend chosen after planning.* `run` validates and plans first and starts
  a backend only for a route that needs one, so the tableau never starts a GPU and
  `device="gpu"` runs a Clifford circuit on a machine without one; the request is recorded as
  `metadata.requested_device` (`"gpu"`, or the GPU backend's device string when `run` was
  handed one). As a consequence `ENGINE_NOT_BUILT` for a non-Clifford circuit comes after
  the parse and validation errors.
- *Metadata on the tableau routes*: `backend` numpy, `device` cpu, `precision` as given,
  `fusion_width` 0, `blocks` the Clifford gates applied (identities dropped; on
  `stabilizer_dynamic` the program's, each body once), `trajectories` 1 for a noiseless static
  circuit and `shots` for a noisy one or a dynamic one, `fusion_time_s` the recognition
  (lowering) time. No new key but `requested_device`.
- *The static sampler.* Every measurement of a static circuit is read on the final tableau,
  in ascending qubit order (no gate touches a measured qubit later). Destabilizer signs are
  not kept exact (no outcome reads them). `A c` is one `reduceat` per block of A's distinct
  rows; chunks of shots bounded by `STABILIZER_CHUNK_BYTES` (64 MiB).
- *The dynamic route* (`clifford_dynamic.py`) reuses the state-vector dynamic routes'
  lowering (`dynamic._lower` at width 0: the same flat program, jumps and deferred terminal
  reads) and their condition code. The switch to the full batch also happens at a masked
  measurement or reset of an *uncertain* qubit, which changes x/z on part of the shots; a
  masked measurement of a certain qubit stays on the shared x/z. On the full batch each
  shot's pivot row is gathered in one step. Chunks of a multiple of 64 shots within
  `STABILIZER_DYNAMIC_CHUNK_BYTES` (256 MiB) and the free memory; the guard counts the shared
  tableau and 64 shots, the full batch included when some masked position could switch.
  Deferred reads are filled an eighth of the clbits at a time.
- *Randomness* is host-side and counter-based: the static route's coins from stream
  `(seed, (2,))`, channel occurrence c's draws from `(seed, (3, c))` (statevector routes use
  0 and 1), the dynamic route's outcomes from `(seed, (4,))` and its channels from
  `(seed, (5, c))`; counter-based hashes indexed by shot (and word, plane or column), so the
  counts do not depend on the chunking, nor, on the dynamic route, on the shared or full form.
  A channel occurrence draws the shots it hits bit-sliced (`pauli_draws.bernoulli_words`: p to
  2^-64, exactly p for p >= 2^-12), then one string per hit shot from a 53-bit uniform; its
  words are `pauli_draws.stream_hash(key, counter)`, splitmix64's finaliser of the key XOR the
  finalised counter (as `dynamic._hash`), so two occurrences' streams are not shifts of one
  sequence, which `key + (counter + 1) golden` keying allows. The dynamic route's outcome
  coins, one stream, are `pauli_draws.splitmix`.
- *Size.* The OpenQASM parser admits 4096 qubits in all; the tableau routes take larger
  circuits built as IR (`engine.run` on an `ir.Circuit`).

### Testing and measurement

Density matrix against `tests/reference.py`'s exact noisy distribution (it already
evolves rho independently) and against the trajectory route within a chi-squared bound;
both backends and precisions. Tableau against the state-vector routes on random Clifford
circuits (n <= 10, static, noisy, dynamic) by exact support/probabilities where the
distribution is uniform on its support and by chi-squared otherwise, plus large-n cases
with known answers (GHZ-1000, repetition-code feedback). Benchmarked with the harness of the
state-vector routes ([performance.md](performance.md)), every result checked for its route
and every key of the noiseless Clifford cells checked against the tableau's affine support.

Measured (November 2026; warm `compute_time_s`, median of three repetitions on one node):

- *Density matrix*, 1000 shots: `noiselayers14` (`noise06`'s noise model on 14 qubits) 0.649 s
  on a GH200, 1.92 s on an MI250X GCD and 117 s on the EPYC node; the 6-qubit `noise06` 8.4,
  12.7 and 3.2 ms. Largest that runs: N = 15 single and double on both GPUs, 16 on the EPYC
  node; one more refused. With the check bypassed, N = 16 single fails to allocate on both
  GPUs: the guard's F = 3 on CuPy, 2 on NumPy ("Resource guard").
- *Static tableau*, CPU: noiseless `ghz1000` 0.134 s at 16 shots and 2.22 s at 100 000,
  `cliff1000x20` 1.85 and 2.69 s; noisy `ncliff1000x20` 6.42 and 53.7 s, `nghz1000` 0.374 s
  at 1000.
- *Dynamic tableau*, CPU: Pauli feedback (`rep50`) 0.0611 s at 16 shots and 0.393 s at
  100 000, `rep500` 0.735 s at 100 and 8.57 s at 100 000; non-Pauli feedback (`hfeed50`, a
  tableau per shot) 0.0199 s at 16 and 41.9 s at 100 000, `hfeed500` 10.7 and 123 s at 100
  and 1000.
- *Size*: the tableau ran GHZ-10 000 in 6.19 s and a 20-layer random Clifford circuit of
  10 000 qubits (300 000 gates) in 187 s, 0.3 GiB resident at the peak, built as IR (the
  parser stops at 4096 qubits).

## Not fixed by this design

File-internal structure, the exact fusion heuristics and thresholds, chunk sizing,
stacked-operator vs row-selection for row subsets and naming of private helpers are
implementation choices; the code and its docstrings record the ones taken.
