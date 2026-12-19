# Methods, routes and backends

How QhubSim-lite simulates a circuit: the methods and their routes, trajectories, dynamic
circuits, the density matrix, the stabilizer tableau, the backends, precision and memory, and
how the engine works. Read it to choose a method for a circuit or to understand what a
route costs; the [home page](index.md#what-it-supports) has the one-table summary. The
examples here run as tests ([testing.md](testing.md#the-examples-in-the-documentation)) and
use `noisy_bell.qasm` and `kraus.qasm` of [qasm3.md](qasm3.md#examples) and `regs.qasm` of
[reference.md](reference.md#counts-keys).

## Methods and routes

`method` (`simulate(..., method=...)`, `--method` on the command line, `RunOptions.method`)
chooses how a circuit is simulated. The route that ran is `metadata.dispatch_path`
([the route table](reference.md#routes)); the method that ran is `metadata.method`.

| `method` | What runs | What it holds | Circuits |
|---|---|---|---|
| `auto` (default) | The stabilizer tableau when every gate is Clifford and every channel Pauli ([below](#the-stabilizer-tableau)): route `stabilizer`, or `stabilizer_dynamic` for a dynamic circuit. Every gate of the circuit is tested, those on qubits that are never measured included. Every other circuit, and any circuit run with `return_statevector=True`, takes the state-vector routes, as `statevector`. | as the route taken | any |
| `statevector` | The state-vector routes, whatever the gates: `state_vector`; trajectories for noise (`batched_trajectory`); shot branching (`shot_branching`) or a trajectory per shot (`batched_trajectory_dynamic`) for a dynamic circuit. | 2^N amplitudes per row ([Memory](#memory)) | any |
| `density_matrix` (or `dm`) | The density matrix ρ, evolved exactly: route `density_matrix`, no trajectories, the outcome distribution exact ([below](#the-density-matrix)). | 4^N amplitudes | static only |
| `stabilizer` | The tableau, as `auto` takes it, or `E_ENGINE_FEATURE_UNSUPPORTED` naming the first gate or channel it cannot run. | 2N Pauli strings of N qubits; one tableau per shot of a chunk when dynamic | Clifford gates and Pauli channels |

`auto` never picks the density matrix: ask for it. To keep a Clifford circuit, which `auto`
sends to the tableau, on the state vector, pass `method="statevector"`. The noisy Bell circuit
on three methods, each within the shot noise of its exact distribution:

```python
# doctest
from qhubsim import simulate

exact = {"00": 0.475, "01": 0.025, "10": 0.025, "11": 0.475}
for method, route in (("auto", "stabilizer"), ("statevector", "batched_trajectory"),
                      ("density_matrix", "density_matrix")):
    result = simulate("noisy_bell.qasm", shots=10000, seed=1, method=method)
    assert result.metadata["dispatch_path"] == route
    for key, p in exact.items():
        # 5 sigma: 10 000 independent shots on the tableau and the density matrix; the
        # state vector's default average mode, 1060 trajectories of a Bell state each
        var = (p * (1 - p) / 10000 if method != "statevector"
               else (p / 2 - p * p) / 1060 + p / 2 / (1060 * 1024))
        assert abs(result.counts.get(key, 0) / 10000 - p) < 5 * var ** 0.5 + 1 / 10000
```

On the command line the method is a flag; the density matrix of `regs.qasm`:

```console
$ python -m qhubsim --input regs.qasm --output regs-dm.json --shots 100 --method density_matrix
```

`regs-dm.json`, on a CPU:

```json
{
  "qhubsim_version": "0.0.1",
  "status": "ok",
  "engine": "numpy",
  "seed": 0,
  "shots": 100,
  "input_file": "regs.qasm",
  "compute_time_s": …,
  "counts": {
    "100": 100
  },
  "metadata": {
    "backend": "numpy",
    "device": "cpu",
    "precision": "complex64",
    "method": "density_matrix",
    "dispatch_path": "density_matrix",
    "fusion_width": 4,
    "blocks": 1,
    "trajectories": 1,
    "noise_present": false,
    "sampling_mode": "average",
    "parse_time_s": …,
    "fusion_time_s": …,
    "compute_time_s": …,
    "total_time_s": …
  }
}
```

## Trajectories and sampling modes

Noise on the state vector is simulated by *trajectories*. A trajectory starts from \|0…0⟩,
runs the circuit on a pure state and, at each channel, applies one operator drawn at random: a
channel of fixed weights (the Pauli channels) draws by those weights, and a Kraus channel draws
operator K with probability ‖K ψ‖², then renormalises. Averaged over many trajectories, the
outcome frequencies converge to those of the noisy circuit. Trajectories run together as the
rows of one batch, up to 4096 at a time, fewer when the free memory holds fewer.

A static noisy circuit is sampled in one of two modes:

- **`average`** (default). T = `trajectories` trajectories run, 1060 when it is 0. Each is
  sampled min(shots, max(1024, ⌈16 · shots / T⌉)) times, and the summed counts are rescaled to
  exactly `shots`. 1060 trajectories keep each outcome frequency within ±0.05 of its exact
  value with 99 % confidence (the Hoeffding bound). More trajectories tighten that; the cost
  grows with T.
- **`per_trajectory`**. One trajectory per shot, one sample each, no rescaling: the shots are
  independent noisy runs, as in Qiskit Aer. `trajectories` is ignored. It costs one circuit run
  per shot.

A dynamic noisy circuit always runs one trajectory per shot, whatever `trajectories` and
`sampling_mode` say ([below](#dynamic-circuits-how-they-run)). Both options are the
state-vector routes': a Clifford circuit with Pauli noise, which `auto` runs on the stabilizer
tableau, draws its noise per shot and ignores them, and the density matrix has no
trajectories.

## Dynamic circuits: how they run

The statements are in [qasm3.md](qasm3.md#dynamic-circuits).

- **Clifford: a tableau per shot** (`stabilizer_dynamic`). A dynamic circuit whose gates are
  all Clifford and whose channels are all Pauli runs under `auto` (or `method="stabilizer"`)
  on a stabilizer tableau per shot, the shots in lockstep, on the CPU; its memory grows with
  N², not 2^N. `method="statevector"` keeps it on the two routes below.
- **Noiseless: shot branching** (`shot_branching`). One row starts with all the shots. At a
  mid-circuit measurement or reset each row splits its shots binomially between the two
  outcomes, and a row whose outcomes both received shots becomes two collapsed rows. An `if`
  applies its body to the rows whose clbits satisfy the condition. The work is proportional to
  the number of distinct outcome histories (`metadata.branches`), not to the shots: a million
  shots of teleportation are four rows.
- **Terminal measurements do not branch.** A measurement whose qubit nothing later touches and
  whose clbit no later condition reads is sampled at the end, jointly, from each row's final
  state. A circuit that only measures at the end stays one row.
- **Memory.** At most 4096 rows are held at once, fewer when the free memory holds fewer. A row
  that does not fit is set aside without its state (its shots and outcome history are kept)
  and rebuilt later from \|0…0⟩ by replaying its recorded outcomes, which costs the replay of
  its prefix. The counts do not depend on how many rows fit.
- **Certain outcomes.** On the noiseless route, an outcome of a mid-circuit measurement or
  `reset` whose probability is at most 1e-6 (single precision) or 1e-12 (double) is treated
  as impossible and never drawn, so rounding cannot create a branch of near-zero weight. On
  the noisy route below, every mid-circuit outcome is drawn by its probability. Terminal
  measurements are sampled without this cut on both routes.
- **With noise** (`batched_trajectory_dynamic`): one trajectory per shot, every row one shot,
  run in batches; the cost grows with the shots.

## The density matrix

`method="density_matrix"` evolves the circuit's density matrix ρ, |0…0⟩⟨0…0| at the start,
exactly through every gate and channel, so its counts are draws from the exact noisy
distribution, with no trajectory error, which makes it the reference for a small noisy
circuit. It holds ρ of N qubits as one state of 2N qubits (ket qubit q is qubit q, bra qubit q
is qubit q + N), so the state-vector kernels run it on both backends:

- a fused gate block U is two passes, U on the ket qubits and its conjugate on the bra
  qubits; fusion is capped at 4 qubits, given or default;
- a channel on k ≤ 3 qubits is one block of its superoperator Σ conj(K) ⊗ K on 2k qubits (a
  diagonal one, phase flip or phase damping, in place); a depolarizing channel of any width
  is (1 − p) ρ + p · I/2^k ⊗ Tr_k ρ, three passes; a wider channel of another kind is
  refused (`@noise.kraus` stops at 3 qubits, so only depolarizing can be wider);
- the terminal measurements sample the diagonal of ρ.

It takes static circuits only: a dynamic one is refused with `E_ENGINE_FEATURE_UNSUPPORTED`,
whose hint names `statevector` and, for a Clifford circuit, `auto`. `trajectories` and
`sampling_mode` do not apply (`metadata.trajectories` is 1); `return_statevector=True` is
refused. Amplitude damping, which the tableau cannot run, on `kraus.qasm`:

```python
# doctest
from qhubsim import simulate

result = simulate("kraus.qasm", shots=10000, seed=2, method="dm")
assert abs(result.counts["1"] / 10000 - 0.7) < 5 * (0.21 / 10000) ** 0.5   # 1 - 0.3, 5 sigma
assert result.metadata["trajectories"] == 1
```

**Memory.** ρ has 4^N amplitudes, the size of a 2N-qubit state: 8 bytes each in single
precision, 16 in double. The resource check asks for three times that on a GPU, as for the
noisy state-vector routes ([Memory](#memory)): ρ, one temporary of its size, and room for
blocks CuPy's memory pool keeps cached and cannot reuse while a noisy circuit's small arrays
pin them. On the CPU, with no such pool, it asks for two times that, ρ and the temporary.

| N | ρ, single | needed on a GPU: single | double | needed on the CPU: single | double |
|---|---|---|---|---|---|
| 10 | 8 MiB | 24 MiB | 48 MiB | 16 MiB | 32 MiB |
| 12 | 128 MiB | 384 MiB | 768 MiB | 256 MiB | 512 MiB |
| 14 | 2 GiB | 6 GiB | 12 GiB | 4 GiB | 8 GiB |
| 15 | 8 GiB | 24 GiB | 48 GiB | 16 GiB | 32 GiB |
| 16 | 32 GiB | 96 GiB | 192 GiB | 64 GiB | 128 GiB |
| 17 | 128 GiB | 384 GiB | 768 GiB | 256 GiB | 512 GiB |

Measured with a short noisy circuit: N = 15 in single and double precision on a GH200 (94.6 GiB
free; 0.951 and 1.34 s) and on an MI250X GCD (63.8 GiB free; 2.22 and 3.06 s; each the first
run of a fresh process, kernel compiling included:
[performance.md](performance.md#largest-circuits)), N = 16 in both on a node with 2 × AMD EPYC
7763 (128 cores; 229.9 GiB available; 115 and 221 s, 64.4 and 128.3 GiB resident at the peak).
One qubit more does not fit those devices and is refused before anything is allocated: on that
CPU node N = 17 asks for 256 GiB in single and 512 GiB in double precision. With the check
bypassed, N = 16 in single precision fails to allocate on both GPUs
(`E_RESOURCE_ALLOC_FAILED`).

## The stabilizer tableau

A *Clifford* circuit, built only from gates such as H, S and CX that map Pauli operators to
Pauli operators, runs on an Aaronson-Gottesman stabilizer tableau, 2N Pauli strings of N
qubits (two bits per qubit), instead of 2^N amplitudes. It runs with NumPy on the CPU whatever
`device` says: no GPU is started, and a GPU asked for is recorded as
`metadata.requested_device`.

- **Clifford gates.** A gate of one or two qubits (controls counted) is Clifford when its
  matrix maps every Pauli operator to a signed Pauli operator, to within 1e-9 for each image
  (for a rotation by θ, |sin 2θ| < 1e-9): `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `sx`, `sxdg`,
  `cx`, `cy`, `cz`, `swap`, `ecr`; `rx`, `ry`, `rz`, `p` and `u1` at multiples of π/2; a `u` or
  `U` whose matrix is Clifford (`U(pi/2, 0, pi)` is `h` up to a phase); `cp(pi)`, `crx(pi)` and
  the like; a custom gate of one or two qubits that is Clifford. A gate of three or more qubits
  counts only as a phase times the identity, so `ccx` and `cswap` are not; nor are `t`, `tdg`,
  `ch` or `cp(pi/2)`.
- **Pauli channels.** A channel is Pauli when every operator is a multiple of a Pauli string:
  `bit_flip`, `phase_flip`, `bit_phase_flip`, `phase_damping`, `pauli`, `depolarizing` of any
  width, and a `@noise.kraus` list of Pauli multiples. `amplitude_damping` and `reset` are
  not (except with zero probabilities).
- **Static circuits** (`stabilizer`): one pass over the gates with symbolic outcomes (each
  random measurement a fresh fair coin, each certain one a parity of earlier coins), then
  `shots` samples at once; noise is a Pauli frame per shot, 64 shots per machine word.
- **Dynamic circuits** (`stabilizer_dynamic`): one tableau per shot, the shots in lockstep, an
  `if` body applied to the shots whose clbits satisfy it. While the feedback is Pauli gates
  (teleportation's corrections, a repetition code's flips), the shots share one tableau and
  differ only in their signs. A non-Pauli gate in a body (`if (c) h q;`), or a body's
  measurement of a qubit in superposition, gives each shot of the chunk its own tableau,
  whose cost grows with the shots. Measured on the EPYC node: a chain of 500 qubits with an
  `h` under every `if` took 11.1 s for 100 shots and 119 s for 1000 (50 qubits: 0.193 s
  for 1000 and 41.6 s for 100 000), where a repetition code of 500 qubits, whose corrections
  are Pauli, takes 1.02 s for 1000 shots and 8.48 s for 100 000. On the shared tableau a gate
  costs O(N) word operations and a measurement O(N²/64), plus O(N S/64) for the signs of S
  shots; on the full batch O(S N) and O(S N²/64).

**Size.** The tableau of N qubits holds about 4N² bits (N = 1000: 0.5 MB; 10 000: 75 MB with
the coin forms its outcomes need), so memory sets no limit near the sizes a state vector
reaches. OpenQASM sets one: the parser admits 4096 qubits in all. A circuit built as IR
(`qhubsim.ir`) and run with `qhubsim.engine.run` can be larger. It is checked as a parsed one
is, and each distinct gate matrix also for being finite and unitary within 10⁻⁶
(`qhubsim.validate.UNITARY_TOL`; a matrix written to 4 digits, `0.7071`, is refused); an
`IfElse` nests at most 256 deep, as the parser allows. Measured on the EPYC node with 1000
shots (the circuits built as IR): GHZ-N in 0.170 s at N = 1000, 1.74 s at 5000 and 6.14 s at
10 000; a random Clifford circuit of 20 layers (N one-qubit gates and N/2 `cx` per layer) in
1.86 s, 30.9 s and 190 s. The process peaked at 0.3 GiB resident for the largest, its
300 000-gate circuit included.

```python
# doctest
from qhubsim import simulate
from qhubsim.errors import EngineError, ResourceError

n = 1000
ghz = "\n".join(["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;",
                 "h q[0];"] + [f"cx q[0], q[{i}];" for i in range(1, n)] + ["c = measure q;"])
result = simulate(ghz, shots=1000, seed=4)
assert set(result.counts) == {"0" * n, "1" * n}
md = result.metadata
assert (md["method"], md["dispatch_path"], md["device"]) == ("stabilizer", "stabilizer", "cpu")

try:                                             # its state vector: about 2^1004 bytes
    simulate(ghz, method="statevector")
except ResourceError as err:
    assert err.code == "RESOURCE_MEMORY_INFEASIBLE"
else:
    raise AssertionError("a 1000-qubit state vector should not fit")

try:                                             # a T gate is not Clifford
    simulate("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nbit[1] c;\nt q[0];\n"
             "c[0] = measure q[0];\n", method="stabilizer")
except EngineError as err:
    assert err.code == "ENGINE_FEATURE_UNSUPPORTED" and "'t'" in err.reason
else:
    raise AssertionError("method='stabilizer' should refuse a T gate")
```

The counts of a seed on the tableau are the same on every backend, and differ from the
state-vector routes' counts for that seed: the routes draw differently and agree in
distribution. On both tableau routes `fusion_width` is 0, `blocks` the Clifford gates applied,
`trajectories` 1 for a noiseless static circuit and `shots` otherwise, and `fusion_time_s`
the time taken to recognise the gates and channels.

## Backends

| `device` | Backend |
|---|---|
| `auto` (default) | CuPy on the GPU when CuPy imports, sees a GPU and runs a test kernel on it; NumPy on the CPU otherwise. |
| `cpu` | NumPy. |
| `gpu` | CuPy; `E_ENGINE_NOT_BUILT` (exit 5), with the reason and a hint, when CuPy cannot run. |

The `stabilizer` and `stabilizer_dynamic` routes run on the CPU whatever `device` says: no GPU
is started for them, and `device="gpu"` is no error there (it is recorded as
`metadata.requested_device`). The backend is chosen after the circuit is parsed, once the route
is known.

CuPy uses its current device, GPU 0 unless you select another; choose one with
`CUDA_VISIBLE_DEVICES` (NVIDIA) or `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` (AMD).
QhubSim-lite narrates through Python's `logging` and is quiet by default;
`logging.basicConfig(level=logging.INFO)` shows the route chosen and, with `auto`, why the GPU
was not taken.

## Precision

`single` (the default) stores each amplitude as complex64, 8 bytes; `double` as complex128,
16 bytes. Gate matrices are built in double precision and cast when applied. Probabilities are
summed in double precision in either mode, so a single-precision state does not lose rare
outcomes when it is sampled.

## Memory

A state of N qubits takes 2^N × 8 bytes in single precision and 2^N × 16 bytes in double.
Before allocating anything, the engine checks that a multiple of it fits in the free memory of
the device (the available RAM, within the process's memory limit (cgroup), on NumPy; the GPU's
free memory on CuPy): twice the state for a noiseless circuit, the state and one state-sized
temporary; three times for a noisy one, whose third share is room for memory the GPU's
allocator holds and cannot give back while a large array is requested
([Design notes, "Resource guard"](design.md#resource-guard)). The CPU backend uses the same
three times for simplicity, though NumPy has no such allocator: on the CPU a noisy run then
holds a third fewer trajectories at once when the RAM limits them, and a noisy run whose state
fits in the RAM twice but not three times is refused.

| N | state, single | noiseless: single | noiseless: double | noisy, per trajectory: single | noisy, per trajectory: double |
|---|---|---|---|---|---|
| 20 | 8 MiB | 16 MiB | 32 MiB | 24 MiB | 48 MiB |
| 24 | 128 MiB | 256 MiB | 512 MiB | 384 MiB | 768 MiB |
| 26 | 512 MiB | 1 GiB | 2 GiB | 1.5 GiB | 3 GiB |
| 28 | 2 GiB | 4 GiB | 8 GiB | 6 GiB | 12 GiB |
| 30 | 8 GiB | 16 GiB | 32 GiB | 24 GiB | 48 GiB |
| 31 | 16 GiB | 32 GiB | 64 GiB | 48 GiB | 96 GiB |
| 32 | 32 GiB | 64 GiB | 128 GiB | 96 GiB | 192 GiB |

Noisy and dynamic circuits hold several rows, each a state: a noisy circuit's trajectories (one
per shot when it is dynamic) as many at once as the free memory holds at three times a row's
state, a noiseless dynamic circuit's outcome histories at twice, at most 4096. They are refused
only when one row does not fit. By this rule a noiseless run is admitted up to N = 32 in single
and 31 in double precision on a GH200 (94.6 GiB free) and a noisy one up to N = 31 and 30; on
an MI250X GCD (63.8 GiB free) both up to N = 31 and 30. Those are also the largest sizes
measured to run ([performance.md](performance.md#largest-circuits)).

A state that does not fit is refused before allocation, with the sizes and a remedy:

```python
# doctest
from qhubsim import simulate
from qhubsim.errors import ResourceError

try:   # the T gates make it non-Clifford, so it needs the state vector
    simulate("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[60] q;\nbit[60] c;\nh q;\n"
             "t q;\nc = measure q;\n")
except ResourceError as err:
    assert (err.code, err.exit_code) == ("RESOURCE_MEMORY_INFEASIBLE", 8)
    assert err.reason.startswith("a 60-qubit state in single precision (1 row(s)) needs "
                                 "18,446,744,073,709,551,616 bytes")
else:
    raise AssertionError("a 60-qubit state should not fit")
```

The reason goes on with the free memory of your device, and the hint names what would help:
single precision when the run is double, the CPU when the GPU is short, fewer qubits. An
allocation that fails anyway is `E_RESOURCE_ALLOC_FAILED` (exit 8).

## How it works

The [design notes](design.md) give the design, the alternatives considered and the
measurements behind each threshold. In short:

- **One batch of rows.** The state is one array of shape (rows, 2^N): each row a full state
  vector, bit q of the flat index being qubit q. A static noiseless circuit has one row; a
  noisy circuit has one row per trajectory; a dynamic circuit one per outcome history or per
  shot. All array code takes its array module (`numpy` or `cupy`) as a parameter, and
  `backend.py` is the only module that imports CuPy, so the CPU and GPU run the same code,
  with one fast path each (below).
- **Kernels chosen by the matrix.** Fusion classifies each block from its matrix. A diagonal
  block, of any width, is an in-place multiply. A controlled block updates only the slices of
  the state where its controls fire, in place. A dense block on k qubits moves its target axes
  to the end of the array (one copy of the state) and applies one matrix product with the
  2^k × 2^k matrix, which NumPy hands to BLAS and CuPy to cuBLAS or hipBLAS. A one-qubit dense
  block goes the slice way, which measured faster on all three machines. Only the dense
  block's move copies the whole state.
- **A lazy axis map.** After a matrix product the target qubits stay at the end of the array.
  Instead of moving them back, the state records which axis holds each qubit and resolves the
  map once, when probabilities or the state vector are read. A dense block costs one copy of
  the state instead of two.
- **One pass per gate on a GPU.** A block of up to 5 qubits (4 on AMD GPUs) is applied by a
  device kernel that reads each group of amplitudes, multiplies it by the block's matrix and
  writes it back: no copy of the state and no temporary. CuPy compiles the kernel on first
  use and keeps it in its kernel cache.
- **Every core on a CPU.** NumPy copies and combines arrays on one core. The state is cut
  into pieces that a pool of threads works on side by side, so those passes use the memory
  bandwidth of the whole machine; the matrix products run on the BLAS library's threads.
- **One copy for two blocks on a CPU.** When a block's qubits have to be moved, the same
  copy moves the next block's qubits to the other end of the array, where its matrix product
  needs no copy of its own.
- **Fusion.** One greedy pass merges neighbouring gates into blocks while their qubits number
  at most the fusion width (6 on NumPy and 3 on CuPy, chosen by measurement), and runs of
  diagonal gates into diagonal blocks of up to 10 qubits. A gate may join an earlier block when
  the blocks after it act on other qubits; it looks at most 32 blocks back. Measurements,
  resets, barriers, `if` statements and noisy gates are not crossed.
- **Two-level sampler.** A running sum over 2^N single-precision probabilities stops growing
  once it is about 2^24 times an entry, so later outcomes would be drawn too rarely. The sampler
  sums blocks of 2^16 probabilities in double precision, picks a block for each sample, then
  the entry inside the block with a second random number. Both levels use integer weights
  (a block's share scaled to 2^62, an entry's share of its block to 2^51), whose sums are exact
  on any backend, so an outcome of probability 0 is never drawn.
- **Batched trajectories.** The trajectories of a static noisy circuit advance together as
  rows; at a channel each row draws its own operator. A depolarizing channel is applied as one
  Pauli per qubit, and a Kraus channel draws by each row's own branch weights. Only the rows
  that drew an operator are touched, grouped by it: a diagonal one (Z, a damping's no-jump
  branch) is an in-place multiply, X, Y and a damping's jump slice copies on those rows
  alone, with no matrix product. Each channel's random numbers come from a stream of their
  own, row t taking the t-th, so the counts do not depend on how many rows fit at once.
- **Shot branching.** A dynamic circuit is lowered to a flat program with forward jumps. Rows
  at the same program position form one batch; an `if` splits a batch only when its rows
  disagree on the condition, and the two parts merge again after it. Each random decision is
  seeded from the row's outcome history.
- **The density matrix** is one row of 2N qubits, ket and bra, so the same kernels apply
  it: each gate block twice (U, then its conjugate on the bra qubits), each channel as a
  block of its superoperator, a depolarizing channel as a mix of ρ with its partial trace.
- **The stabilizer tableau** (`clifford.py`, `clifford_dynamic.py`) is NumPy on the host: x
  and z bits packed 64 qubits to a machine word, a gate applied to every row at once by a
  lookup in the table its matrix gave. A static circuit's outcomes are affine functions of
  fair coins, so its shots are one matrix product over GF(2); its noise, a Pauli frame per
  shot, 64 shots to a word, every channel's draws bit-sliced. A dynamic circuit runs its
  shots in lockstep over the flat program of the state-vector dynamic routes, on one shared
  x/z tableau while its feedback is Pauli. Every draw is tied to its shot, so the counts do not
  depend on how many shots fit in memory at once.
