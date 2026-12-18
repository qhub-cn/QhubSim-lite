# QhubSim-lite reference

The exact rules of the interface: what a run returns (the result file and the `Result`
object), every option, what makes a run reproducible, and the errors and exit codes. Start
with the [home page](index.md) if you have not run a circuit yet. The examples here use the
README's `bell.qasm` and the `regs.qasm` below, and run as tests
([testing.md](testing.md#the-examples-in-the-documentation)).

## The result

### Counts keys

A counts key has one character per classical bit (*clbit*), clbit 0 rightmost, as in Qiskit.
Clbits are numbered over all `bit` registers in declaration order, qubits the same way over the
`qubit` registers, and a clbit that no measurement writes reads `0`:

```qasm
// doctest: regs.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[2] a;               // clbits 0 and 1
bit[1] b;               // clbit 2
x q[0];                 // q[0] is |1>; q[1] and q[2] stay |0>
measure q[0] -> b[0];   // clbit 2 reads 1
measure q[1] -> a[0];   // clbit 0 reads 0
```

```python
# doctest
from qhubsim import simulate

result = simulate("regs.qasm", shots=100)
assert result.counts == {"100": 100}               # clbit 2, clbit 1 (never written), clbit 0
assert result.metadata["dispatch_path"] == "stabilizer"
print(result.to_json())                            # what --output holds
```

A failure raises a `qhubsim.errors.QhubSimError`, with a stable `code`, a `reason`, a
`hint` and the place in the input; the command line prints it, writes an error record to
`--output` and exits with the error's code ([Errors](#errors-and-exit-codes)).

### The result file

`regs.qasm` on the command line:

```console
$ python -m qhubsim --input regs.qasm --output regs.json --shots 100
```

`regs.json`, run on a CPU (the five timing values, in seconds, differ from run to run and are
elided as `…`):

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
    "method": "stabilizer",
    "dispatch_path": "stabilizer",
    "fusion_width": 0,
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

This circuit is Clifford, so `auto` ran it on the stabilizer tableau, which runs on the CPU on
any device and does not fuse gates. The keys:

| Key | Meaning |
|---|---|
| `qhubsim_version` | The package version. |
| `status` | `"ok"`. A failed command-line run writes `"error"` and an error record instead ([Errors](#errors-and-exit-codes)). |
| `engine` | The array backend that ran it: `numpy` or `cupy`. |
| `seed`, `shots` | As given. |
| `input_file` | The circuit file as given; absent when the circuit was passed as text. |
| `compute_time_s` | The same value as `metadata.compute_time_s`. |
| `counts` | Key → number of shots (a *shot* is one sample of the measured bits). Only the keys that occurred are listed, in ascending order, and the counts add up to `shots`. `{}` when nothing is measured. |
| `metadata` | How the run executed (next table). |

A circuit on a state-vector route records `statevector` as its `method`, its route as
`dispatch_path` and the backend's fusion width, 7 on NumPy; on a GPU `engine` and `backend`
read `cupy`, `device` names the GPU and `fusion_width` is 3.

### Metadata

| Key | Meaning |
|---|---|
| `backend` | `numpy` or `cupy`. |
| `device` | `cpu`, or the GPU as `cuda:<id> <name>` or `hip:<id> <name>`. |
| `precision` | `complex64` (single, the default) or `complex128` (double). |
| `requested_device` | Only on the `stabilizer` and `stabilizer_dynamic` routes, when a GPU was asked for (the tableau ran on the CPU): `gpu` when it was asked for by name (`device="gpu"`, `--device gpu`), or the GPU backend's device (`cuda:0 …`, `hip:0 …`) when `engine.run` was handed one. |
| `method` | The method that ran: `statevector`, `density_matrix` or `stabilizer`; `auto` is recorded as the one it took ([Options](#options)). |
| `dispatch_path` | The *route*, the way the circuit ran: `state_vector`, `batched_trajectory`, `shot_branching`, `batched_trajectory_dynamic`, `density_matrix`, `stabilizer` or `stabilizer_dynamic` ([Routes](#routes)). |
| `fusion_width` | The most qubits one fused gate block may act on; 0 means no fusion ([How it works](methods.md#how-it-works)). |
| `blocks` | Fused gate blocks applied. For a noisy circuit on `batched_trajectory`, per trajectory; for a dynamic circuit, the blocks of its program, both bodies of every `if` counted; on `density_matrix`, each block is applied twice (to the density matrix's rows and columns); on `stabilizer`, the Clifford gates applied (no fusion); on `stabilizer_dynamic`, the Clifford gates of its program. |
| `trajectories` | `state_vector` and `density_matrix`: 1. `batched_trajectory`: the trajectories run. The dynamic routes: `shots`. `stabilizer`: 1, or `shots` with noise (a Pauli frame per shot). |
| `branches` | `shot_branching` only: the final rows sampled, one per distinct history of mid-circuit outcomes. |
| `rows_per_chunk` | `batched_trajectory`, `shot_branching` and `batched_trajectory_dynamic` only: the most rows held at once (at most 4096, fewer when the free memory holds fewer). |
| `noise_present` | Whether the circuit has a `@noise` annotation. |
| `sampling_mode` | The `sampling_mode` option as given; only the `batched_trajectory` route uses it. |
| `parse_time_s` | Seconds spent parsing the OpenQASM. |
| `fusion_time_s` | Seconds spent on the host before the compute: fusing the gates; on `density_matrix` also building each block's and each channel's super-operator; on the `stabilizer` and `stabilizer_dynamic` routes, which do not fuse, recognising the gates and channels (each gate's Clifford table, each channel's Pauli strings). |
| `compute_time_s` | Seconds spent applying gates and sampling, with the GPU synchronised at both ends. |
| `total_time_s` | Seconds of the whole `simulate` call. |

### Routes

| `dispatch_path` | Circuit | Rows held |
|---|---|---|
| `state_vector` | static, noiseless | 1 |
| `batched_trajectory` | static, with `@noise` | one per trajectory |
| `shot_branching` | dynamic, noiseless | one per distinct outcome history |
| `batched_trajectory_dynamic` | dynamic, with `@noise` | one per shot |
| `density_matrix` | static, with `method="density_matrix"` | 1, of 2N qubits: the density matrix |
| `stabilizer` | static, every gate Clifford and every channel Pauli (`auto` or `method="stabilizer"`) | none: a tableau of 2N Pauli strings of N qubits, on the CPU |
| `stabilizer_dynamic` | dynamic, every gate Clifford and every channel Pauli (`auto` or `method="stabilizer"`) | none: a tableau per shot, on the CPU |

A circuit is *dynamic* when it has an `if`, a `reset`, or uses a qubit (a gate or a second
measurement) after measuring it; otherwise it is *static*. A *row* is one state vector of the
batch the engine works on. [methods.md](methods.md) describes each route.

### The `Result` object

`simulate` returns a `qhubsim.Result`:

| Attribute | Meaning |
|---|---|
| `counts` | `dict[str, int]`, as in the JSON. |
| `metadata` | `dict`, as in the JSON. |
| `statevector` | The final state as a NumPy array when `return_statevector=True`, else `None`. |
| `seed`, `shots` | As run. |
| `input_file` | The file name, or `None` for text. |
| `engine` | `"numpy"` or `"cupy"`. |
| `to_dict()`, `to_json(indent=2)` | The results blob of the JSON file, as a dict or as text. The state vector is not in it. |

### The state vector

`return_statevector=True` also returns the final state: a NumPy array of the run's precision,
in logical order (bit q of the index is qubit q), the global phase included. A circuit run for
its state vector needs no measurement. If it has measurements, they are also sampled, and the
state is the one before them.

```python
# doctest
import numpy as np
from qhubsim import simulate

result = simulate("""
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
x q[0];
h q[2];
""", return_statevector=True)

s = 2 ** -0.5
assert result.statevector.dtype == np.complex64
assert np.allclose(result.statevector, [0, s, 0, 0, 0, s, 0, 0], atol=1e-6)   # |001> and |101>
assert result.counts == {}
```

A noisy or dynamic circuit has no single final state (each trajectory or outcome history ends
in its own), so `return_statevector=True` on one raises `E_ENGINE_FEATURE_UNSUPPORTED`, as it
does with `method="density_matrix"` and `method="stabilizer"`. `auto` keeps a circuit asked
for its state vector on the state-vector routes, Clifford or not.

## Options

### Every option

| Python (`simulate`) | Command line | Default | Accepted values |
|---|---|---|---|
| `source` (first argument) | `--input FILE` (required) | | Python: OpenQASM 3 text, or a file given as an `os.PathLike`, or as a `str` without line breaks that ends in `.qasm` or names an existing file. Command line: a regular file. |
| | `--output FILE` (required) | | The result JSON; a failed run writes its error record there. Not the `--input` file, a directory or a file you may not write ([Errors](#errors-and-exit-codes)). |
| `shots` | `--shots N` | `1024` | 1 to 10 000 000. |
| `seed` | `--seed N` | `0` | 0 to 2^64 − 1. |
| `device` | `--device D` | `auto` | `auto`, `cpu`, `gpu` ([Backends](methods.md#backends)). |
| `method` | `--method M` | `auto` | `statevector`: the state-vector routes, noise by trajectories. `density_matrix` (or `dm`): the exact density matrix of a static circuit, 4^N amplitudes; `trajectories` and `sampling_mode` do not apply, `fusion` (given or default) is at most 4. `stabilizer`: the stabilizer tableau, for a circuit whose gates are all Clifford and whose channels are all Pauli (a tableau per shot when it is dynamic); it runs on the CPU, `fusion`, `trajectories` and `sampling_mode` do not apply. `auto`: `stabilizer` where it applies (unless `return_statevector`), else `statevector` ([Methods and routes](methods.md#methods-and-routes)). |
| `precision` | `--precision P` | `single` | `single` (complex64), `double` (complex128). |
| `fusion` | `--fusion K` | `None`, auto: 7 on NumPy, 3 on CuPy | `0` or `1`: no fusion, each gate applied as written; 2 to 10: the widest fused block, in qubits. |
| `trajectories` | `--trajectories N` | `0`, auto: 1060 | 0 or more. Trajectories of a static noisy circuit in `average` mode on the state-vector routes; every other circuit and mode ignores it, as do the density matrix and the tableau (which `auto` takes for a Clifford circuit with Pauli noise: it draws the noise per shot) ([Trajectories](methods.md#trajectories-and-sampling-modes)). |
| `sampling_mode` | `--sampling-mode M` | `average` | `average`, `per_trajectory`. How a static noisy circuit is sampled on the state-vector routes; every other circuit ignores it, as do the density matrix and the tableau. |
| `return_statevector` | | `False` | `True`, `False` ([The state vector](#the-state-vector)). |

- In Python every option after `source` is keyword-only. `device`, `method`, `precision` and
  `sampling_mode` ignore case and surrounding spaces. An integer option given a `bool`, a
  `float` or a `str` is refused, as is any value outside its range: `E_USAGE_BAD_VALUE`.
- On the command line, a flag is written `--name value` or `--name=value`, spelled in full
  (no abbreviations), and integers are decimal. An unknown flag or a positional argument is
  `E_USAGE_UNKNOWN_FLAG`; a flag without its value, or a missing `--input` or `--output`, is
  `E_USAGE_MISSING_FLAG`. `--help` prints the flags with their defaults.

### CPU threads

On the CPU the passes over the state run on a pool of threads, one per CPU the process may
use. `QHUBSIM_NUM_THREADS` sets another number, from 1 (no pool) to 512. Matrix products are
the BLAS library's and follow its own setting (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`).

On an Arm machine, when `qhubsim` is imported before NumPy, it sets
`OPENBLAS_THREAD_TIMEOUT=8`, unless the variable is already set: OpenBLAS's threads
otherwise keep spinning after each matrix product and take the cores from the pool that
copies the state for the next gate. The command `qhubsim` imports in that order. A program
that imports NumPy first can export the variable itself; without it a 26-qubit random
circuit took twice as long on a 70-core Arm node. On x86 nothing is set: there the short
spin was the slower setting.

### One circuit, many runs

To run one circuit many times, parse it once and call the engine directly:

```python
# doctest
from pathlib import Path

from qhubsim import RunOptions
from qhubsim.backend import get_backend
from qhubsim.engine import run
from qhubsim.qasm3 import parse

circuit = parse(Path("bell.qasm").read_text(), "bell.qasm")
backend = get_backend("cpu")
for seed in range(3):
    result = run(circuit, RunOptions(shots=100, seed=seed), backend)
    assert set(result.counts) <= {"00", "11"} and sum(result.counts.values()) == 100
```

`RunOptions` has the fields `shots`, `seed`, `precision`, `fusion`, `trajectories`,
`sampling_mode`, `return_statevector` and `method`, with the defaults above. `run` leaves
`parse_time_s` at 0.

## Reproducibility

- The same circuit, options and seed on the same backend give the same counts.
- NumPy and CuPy draw different random numbers, so the same seed gives different, equally
  valid counts on the CPU and on a GPU (except on the `stabilizer` and `stabilizer_dynamic`
  routes, which run on the CPU either way).
- The counts do not depend on how many rows fit in memory at once (the tests check this on
  both backends). Every random decision is tied to its trajectory or outcome history and to
  its place in the circuit, not to the order in which rows are processed.
- Bit-identical counts also need the same kind of machine, the same library versions and,
  on the CPU, the same number of threads: another BLAS library, GPU model or split of a sum
  over the threads can change the last bits of an amplitude or a probability and so, rarely,
  a sample.

## Errors and exit codes

Every error a user can cause is a `qhubsim.errors.QhubSimError` with four fields: `code`, a
stable name such as `CIRCUIT_INDEX_RANGE` (printed `E_CIRCUIT_INDEX_RANGE`); `reason`, what went
wrong, naming the offending value; `hint`, what to do; and `loc`, the place in the input
(`file:line:column`) or `None`. A script can branch on the code. `qhubsim.errors.CODES` maps
every code to its family and a one-line title. Each family has a fixed exit code; 3, 4 and 9
are reserved for families that QhubSim-lite does not raise.

| Family | Python class | Exit | Codes QhubSim-lite raises |
|---|---|---|---|
| usage | `UsageError` | 2 | `E_USAGE_UNKNOWN_FLAG`, `E_USAGE_MISSING_FLAG`, `E_USAGE_BAD_VALUE`, `E_USAGE_INPUT_NOT_FOUND`, `E_USAGE_OUTPUT_NOT_WRITABLE` |
| engine | `EngineError` | 5 | `E_ENGINE_NOT_BUILT` (no usable GPU for `device="gpu"`), `E_ENGINE_FEATURE_UNSUPPORTED` (the state vector of a noisy or dynamic circuit, or of a `density_matrix` or `stabilizer` run; `method="density_matrix"` on a dynamic circuit; `method="stabilizer"` on a gate that is not Clifford or a channel that is not Pauli) |
| internal | `InternalError` | 6 | `E_INTERNAL_INVARIANT`: a bug in QhubSim-lite; please report it with the circuit |
| circuit | `CircuitError` | 7 | `E_CIRCUIT_FILE`, `E_CIRCUIT_VERSION`, `E_CIRCUIT_SYNTAX`, `E_CIRCUIT_UNSUPPORTED`, `E_CIRCUIT_UNKNOWN_IDENTIFIER`, `E_CIRCUIT_REDECLARED`, `E_CIRCUIT_INDEX_RANGE`, `E_CIRCUIT_REGISTER_SIZE`, `E_CIRCUIT_ARITY`, `E_CIRCUIT_DUPLICATE_QUBIT`, `E_CIRCUIT_MEASURE`, `E_CIRCUIT_GATE_DEFINITION`, `E_CIRCUIT_CONDITION`, `E_CIRCUIT_EXPRESSION`, `E_CIRCUIT_NOISE`, `E_CIRCUIT_EMPTY` |
| resource | `ResourceError` | 8 | `E_RESOURCE_MEMORY_INFEASIBLE`, `E_RESOURCE_ALLOC_FAILED`, `E_RESOURCE_LIMIT`, `E_RESOURCE_IO_FAILED` |

Exit code 0 is success; 1 is an exception outside this hierarchy, reported as
`E_INTERNAL_UNCAUGHT` with its Python traceback (also a bug); 130 is a run stopped with Ctrl-C,
and 143 a run stopped by SIGTERM (what a batch system such as Slurm sends at a job's time
limit, and `kill` by default). A stopped run leaves no `--output` file, except in the last
case below (a directory where no new file can be made), where it leaves the file empty.

### The `--output` file of a failed run

On the command line, a failure prints an error block to stderr, exits with the family's code
and replaces `--output` with an error record, so a failed run never leaves an earlier run's
counts behind in the `--output` it names.

- **Checked before the run.** `E_USAGE_OUTPUT_NOT_WRITABLE` refuses, without touching the file:
  the `--input` file itself (also through a link), a file you may not write, a directory, and
  a path whose directory does not exist. Such an `--output` receives no error record.
- **Written atomically.** The result is written to a temporary file next to `--output` and
  renamed over it, so the file is complete or absent; a symbolic link is written through to
  the file it points at.
- **A command line argparse refuses.** Which file receives the record follows argparse's
  reading of the tokens: an option that takes a value takes the next token, so
  `--shots --output out.json` gives `--shots` the value `--output`, names no `--output`, and
  leaves an earlier `out.json` as it was; `--output --input c.qasm` names the file `--input`,
  which receives the error record.
- **A directory where no new file can be made.** An existing file you may write there is
  emptied before the run and written in place instead; QhubSim-lite cannot remove it either,
  so a stopped run leaves it empty.

### An example

With this file (the example's first line is kept in the saved file, so the line numbers of
the location count it):

```qasm
// doctest: bad.qasm (fails: E_CIRCUIT_INDEX_RANGE)
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
cx q[0], q[5];
c = measure q;
```

```console
$ python -m qhubsim --input bad.qasm --output bad.json
qhubsim: error E_CIRCUIT_INDEX_RANGE [circuit, exit 7]
  reason: index 5 is out of range for 'q' (size 2; valid 0..1, or -2..-1 from the end)
  where:  bad.qasm:6:12
          cx q[0], q[5];
                     ^
  hint:   declare a larger register or use an index inside it
```

The command exits with status 7, and `bad.json` holds:

```json
{
  "qhubsim_version": "0.0.1",
  "status": "error",
  "error": {
    "code": "E_CIRCUIT_INDEX_RANGE",
    "family": "circuit",
    "exit_code": 7,
    "reason": "index 5 is out of range for 'q' (size 2; valid 0..1, or -2..-1 from the end)",
    "hint": "declare a larger register or use an index inside it",
    "location": {
      "file": "bad.qasm",
      "line": 6,
      "column": 12
    }
  },
  "seed": 0,
  "shots": 1024,
  "input_file": "bad.qasm"
}
```

In Python the same error is raised:

```python
# doctest
from qhubsim import simulate
from qhubsim.errors import CircuitError, QhubSimError

try:
    simulate("bad.qasm")
except CircuitError as err:
    assert isinstance(err, QhubSimError)
    assert (err.code_str, err.family, err.exit_code) == ("E_CIRCUIT_INDEX_RANGE", "circuit", 7)
    assert err.loc == "bad.qasm:6:12"
else:
    raise AssertionError("bad.qasm should not parse")
```

A circuit given as text has the location `<string>:line:column`.
