# Methods, routes and backends

QhubSim-lite has three simulation methods: the state vector, the density matrix and the
stabilizer tableau. This page says how one is chosen, what each costs in memory and where its
limits are. The dialect is in [qasm3.md](qasm3.md), every option in
[reference.md](reference.md#options).

## Methods and routes

`method` (`simulate(..., method=...)`, `--method`) chooses how a circuit is simulated. The
result records the method as `metadata.method` and the route that ran as
`metadata.dispatch_path` ([metadata](reference.md#metadata)).

| `method` | Routes | Holds | Circuits |
|---|---|---|---|
| `auto` (default) | The tableau when every gate is Clifford and every channel Pauli; the state-vector routes otherwise, and whenever `return_statevector=True`. | as the route taken | any |
| `statevector` | `state_vector`; `batched_trajectory` with noise; `shot_branching` when dynamic; `batched_trajectory_dynamic` when dynamic and noisy. | 2^N amplitudes per row | any |
| `density_matrix` (or `dm`) | `density_matrix`: ρ evolved exactly, no trajectories. | 4^N amplitudes | static only |
| `stabilizer` | `stabilizer`; `stabilizer_dynamic` when dynamic. | 2N Pauli strings | Clifford gates, Pauli channels |

`auto` never picks the density matrix: ask for it. `method="statevector"` keeps a Clifford
circuit off the tableau. `method="stabilizer"` fails with `E_ENGINE_FEATURE_UNSUPPORTED` on a
circuit the tableau cannot run, naming the first such gate or channel. One noisy Bell circuit
on three methods:

```python
# doctest
from qhubsim import simulate

bell = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\n'
        "@noise.depolarizing(probability=0.1, bits=2) cx q[0], q[1];\nc = measure q;\n")
for method, route in (("auto", "stabilizer"), ("statevector", "batched_trajectory"),
                      ("density_matrix", "density_matrix")):
    result = simulate(bell, shots=1000, seed=1, method=method)
    assert result.metadata["dispatch_path"] == route
    assert sum(result.counts.values()) == 1000
```

On the command line, with `bell.qasm` of the README:

```console
$ python -m qhubsim --input bell.qasm --output bell-dm.json --shots 100 --method density_matrix
```

## Trajectories and sampling modes

Noise on the state vector is simulated by *trajectories*: each runs the circuit on a pure
state and applies one randomly drawn operator at every channel. Averaged over many
trajectories, the outcome frequencies converge to those of the noisy circuit. Trajectories
run together as the rows of one batch. A static noisy circuit is sampled in one of two modes:

- **`average`** (default). `trajectories` trajectories run, 1060 when it is 0, and their summed
  samples are rescaled to exactly `shots`. 1060 trajectories keep each outcome frequency
  within ±0.05 of its exact value with 99 % confidence (the Hoeffding bound).
- **`per_trajectory`**. One trajectory per shot, one sample each: the shots are independent
  noisy runs, as in Qiskit Aer. `trajectories` is ignored, and the cost is one circuit run per
  shot.

Both options belong to the static state-vector route. A dynamic noisy circuit always runs one
trajectory per shot, the tableau draws its noise per shot, and the density matrix has no
trajectories.

## Dynamic circuits: how they run

A dynamic circuit has an `if`, a `reset`, or a qubit used again after its measurement.

| Circuit | Route | Cost grows with |
|---|---|---|
| Clifford gates, Pauli channels | `stabilizer_dynamic`: the tableau, on the CPU | N² and the shots |
| noiseless | `shot_branching` | the distinct outcome histories |
| noisy | `batched_trajectory_dynamic`: one trajectory per shot | the shots |

Shot branching starts with one row that carries all the shots. At a mid-circuit measurement
or reset each row splits its shots between the two outcomes, and an `if` applies its body to
the rows whose clbits satisfy the condition. The number of rows at the end is
`metadata.branches`: a million shots of teleportation are four rows. A measurement that
nothing later depends on is sampled at the end and creates no branch. A mid-circuit outcome
of probability at most 1e-6 (single precision) or 1e-12 (double) is treated as impossible, so
rounding cannot create a branch.

At most 4096 rows are held at once, fewer when the free memory holds fewer. A row that does
not fit is set aside and rebuilt later by replaying its recorded outcomes, so the counts do
not depend on how many rows fit.

## The density matrix

`method="density_matrix"` evolves ρ exactly through every gate and channel, so the counts are
draws from the exact noisy distribution. It is the reference for a small noisy circuit, and
it runs channels the tableau cannot, amplitude damping among them. ρ of N qubits is stored as
one state of 2N qubits, so it costs what a state vector of 2N qubits costs
([Memory](#memory)). Its limits:

- static circuits only; a dynamic one fails with `E_ENGINE_FEATURE_UNSUPPORTED`;
- fusion is capped at 4 qubits;
- a channel acts on at most 3 qubits, except depolarizing, which may be wider;
- `return_statevector=True` is refused; `trajectories` and `sampling_mode` do not apply.

## The stabilizer tableau

A circuit of Clifford gates and Pauli channels runs on an Aaronson-Gottesman tableau: 2N
Pauli strings of N qubits instead of 2^N amplitudes. It always runs with NumPy on the CPU. A
GPU asked for is no error and is recorded as `metadata.requested_device`.

- **Clifford gates.** `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `sx`, `sxdg`, `cx`, `cy`, `cz`,
  `swap`, `ecr`; rotations at multiples of π/2; `cp(pi)`, `crx(pi)` and the like; any `U` or
  custom gate of one or two qubits whose matrix maps Pauli operators to Pauli operators.
  `t`, `tdg`, `ch`, `cp(pi/2)`, `ccx` and `cswap` are not Clifford.
- **Pauli channels.** `bit_flip`, `phase_flip`, `bit_phase_flip`, `phase_damping`, `pauli`,
  `depolarizing`, and a `@noise.kraus` list of Pauli multiples. `amplitude_damping` and the
  `reset` channel are not.
- **Dynamic circuits** share one tableau across the shots while the feedback is Pauli gates
  (teleportation, a repetition code). A non-Pauli gate under an `if` gives every shot its own
  tableau, and the cost then grows with the shots.

The tableau takes about 4N² bits, so memory is no limit; the parser's limit of 4096 qubits
is. The counts of a seed on the tableau are the same on every backend. They differ from the
state-vector counts of that seed, and agree with them in distribution.

```python
# doctest
from qhubsim import simulate

n = 1000
ghz = "\n".join(["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;",
                 "h q[0];"] + [f"cx q[0], q[{i}];" for i in range(1, n)] + ["c = measure q;"])
result = simulate(ghz, shots=1000, seed=4)
assert set(result.counts) == {"0" * n, "1" * n}
assert result.metadata["dispatch_path"] == "stabilizer"
```

## Backends

| `device` | Backend |
|---|---|
| `auto` (default) | CuPy when it imports, sees a GPU and runs a test kernel on it; NumPy otherwise. |
| `cpu` | NumPy ([CPU threads](reference.md#cpu-threads)). |
| `gpu` | CuPy; `E_ENGINE_NOT_BUILT` (exit 5) when CuPy cannot run. |

CuPy uses GPU 0 unless you select another with `CUDA_VISIBLE_DEVICES` (NVIDIA) or
`ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` (AMD). At log level `INFO` the package says
which route it chose and, with `auto`, why the GPU was not taken.

## Precision

`single` (the default) stores each amplitude as complex64, 8 bytes; `double` as complex128,
16 bytes. Gate matrices are built in double precision and cast when applied. Probabilities
are summed in double precision in either mode, so a single-precision state does not lose rare
outcomes when it is sampled.

## Memory

A state of N qubits takes 2^N × 8 bytes in single precision and twice that in double. A
density matrix of N qubits is a state of 2N qubits.

| State vector N | Density matrix N | One state, single | double |
|---|---|---|---|
| 20 | 10 | 8 MiB | 16 MiB |
| 28 | 14 | 2 GiB | 4 GiB |
| 30 | 15 | 8 GiB | 16 GiB |
| 32 | 16 | 32 GiB | 64 GiB |

Before allocating, the engine checks that a multiple of the state fits in the free memory of
the device: the GPU's free memory on CuPy; on NumPy the available RAM, within the process's
memory limit (cgroup).

| Route | Needs |
|---|---|
| `state_vector`, `shot_branching` | 2 × the state: the state and one temporary |
| `batched_trajectory`, `batched_trajectory_dynamic` | 3 × the state |
| `density_matrix` | 3 × the state on a GPU, 2 × on the CPU |

The routes that hold several rows keep as many as fit, at most 4096, and are refused only
when one row does not fit. A run that does not fit fails before anything is allocated, with
`E_RESOURCE_MEMORY_INFEASIBLE` (exit 8), the sizes and a remedy. An allocation that fails
anyway is `E_RESOURCE_ALLOC_FAILED` (exit 8).

## How it works

The state is one array of shape (rows, 2^N): one row for a static noiseless circuit, one per
trajectory, outcome history or shot otherwise. The same code runs on NumPy and CuPy. Before
the run, neighbouring gates are fused into blocks of at most `fusion_width` qubits (6 on
NumPy, 3 on CuPy by default), and each block is applied by a kernel chosen from its matrix:
diagonal, controlled or dense. The [design notes](design.md) describe the kernels, the
sampler and the measurements behind each [threshold](design.md#thresholds).
