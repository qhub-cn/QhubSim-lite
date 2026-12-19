# QhubSim-lite reference

What a run returns, every option, what makes a run reproducible, and the errors. The examples
run as tests ([testing.md](testing.md)); `bell.qasm` is the README's circuit.

## The result

### Counts keys

A counts key has one character per classical bit (*clbit*), clbit 0 rightmost, as in Qiskit.
Clbits are numbered over all `bit` registers in declaration order, qubits likewise over the
`qubit` registers. A clbit that no measurement writes reads `0`.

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

### The result file

`simulate` returns a `qhubsim.Result` with the attributes `counts`, `metadata`, `seed`, `shots`,
`engine`, `input_file` and `statevector` ([api/simulate.md](api/simulate.md)). Its `to_dict()`
and `to_json()` give the content of the file that `--output` names; the state vector is not in
it.

```console
$ python -m qhubsim --input regs.qasm --output regs.json --shots 100
```

`regs.json`, run on a CPU, where the key `100` is clbit 2, clbit 1 (never written), clbit 0.
The timings, in seconds, differ from run to run and are shown as `…`.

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

| Key | Meaning |
|---|---|
| `qhubsim_version` | The package version. |
| `status` | `"ok"`; `"error"` in the record of a failed run ([Errors](#errors-and-exit-codes)). |
| `engine` | The array backend that ran it: `numpy` or `cupy`. |
| `seed`, `shots` | As given. |
| `input_file` | The circuit file as given; absent when the circuit was passed as text. |
| `compute_time_s` | The same value as `metadata.compute_time_s`. |
| `counts` | Key → number of shots. Only the keys that occurred, in ascending order; they add up to `shots`. `{}` when nothing is measured. |
| `metadata` | How the run executed (next table). |

### Metadata

| Key | Meaning |
|---|---|
| `backend` | `numpy` or `cupy`. |
| `device` | `cpu`, or the GPU as `cuda:<id> <name>` or `hip:<id> <name>`. |
| `requested_device` | Only when a GPU was asked for and a stabilizer route ran on the CPU: `gpu`, or the device of the GPU backend handed to `engine.run`. |
| `precision` | `complex64` (single) or `complex128` (double). |
| `method` | The method that ran: `statevector`, `density_matrix` or `stabilizer`. |
| `dispatch_path` | The route that ran ([Routes](#routes)). |
| `fusion_width` | The most qubits one fused gate block may act on; 0 means no fusion. |
| `blocks` | Fused gate blocks applied (per trajectory on `batched_trajectory`). A dynamic circuit counts the blocks of its program, both bodies of every `if`. The stabilizer routes count Clifford gates. |
| `trajectories` | `batched_trajectory`: the trajectories run. The dynamic routes: `shots`. `stabilizer`: `shots` with noise, else 1. Otherwise 1. |
| `branches` | `shot_branching` only: the final rows sampled, one per distinct history of mid-circuit outcomes. |
| `rows_per_chunk` | `batched_trajectory`, `shot_branching` and `batched_trajectory_dynamic` only: the most rows held at once, at most 4096. |
| `noise_present` | Whether the circuit has a `@noise` annotation. |
| `sampling_mode` | The option as given. |
| `parse_time_s` | Seconds spent parsing the OpenQASM. |
| `fusion_time_s` | Seconds of host preparation before the compute: fusing gates, building super-operators (`density_matrix`), recognising Clifford gates and Pauli channels (stabilizer routes). |
| `compute_time_s` | Seconds spent applying gates and sampling, with the GPU synchronised at both ends. |
| `total_time_s` | Seconds of the whole `simulate` call. |

### Routes

A circuit is *dynamic* when it has an `if`, a `reset`, or uses a qubit after measuring it;
otherwise it is *static*. A *row* is one state vector of the batch the engine works on.
[methods.md](methods.md) describes each route.

| `dispatch_path` | Circuit | Rows held |
|---|---|---|
| `state_vector` | static, noiseless | 1 |
| `batched_trajectory` | static, with `@noise` | one per trajectory |
| `shot_branching` | dynamic, noiseless | one per distinct outcome history |
| `batched_trajectory_dynamic` | dynamic, with `@noise` | one per shot |
| `density_matrix` | static, `method="density_matrix"` | 1, of 2N qubits |
| `stabilizer` | static, all gates Clifford, all channels Pauli | none: one tableau, on the CPU |
| `stabilizer_dynamic` | dynamic, all gates Clifford, all channels Pauli | none: a tableau per shot, on the CPU |

### The state vector

`return_statevector=True` also returns the final state as a NumPy array of the run's
precision: bit q of the index is qubit q, and the global phase is included. Measurements are
still sampled, and the state is the one before them.

```python
# doctest
import numpy as np
from qhubsim import simulate

result = simulate('OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; x q[0]; h q[2];',
                  return_statevector=True)
s = 2 ** -0.5
assert np.allclose(result.statevector, [0, s, 0, 0, 0, s, 0, 0], atol=1e-6)   # |001>, |101>
assert result.statevector.dtype == np.complex64 and result.counts == {}
```

A noisy or dynamic circuit has no single final state, so the request raises
`E_ENGINE_FEATURE_UNSUPPORTED` there, as it does with `method="density_matrix"` and
`method="stabilizer"`. With `method="auto"` the circuit stays on the state-vector routes.

## Options

| Python (`simulate`) | Command line | Default | Accepted values |
|---|---|---|---|
| `source` (first argument) | `--input FILE` (required) | | Python: OpenQASM 3 text, an `os.PathLike`, or a one-line `str` that ends in `.qasm` or names an existing file. Command line: a file. |
| | `--output FILE` (required) | | The result JSON, or the error record of a failed run. |
| `shots` | `--shots N` | `1024` | 1 to 10 000 000. |
| `seed` | `--seed N` | `0` | 0 to 2^64 − 1. |
| `device` | `--device D` | `auto` | `auto` (the GPU when CuPy can use one, else the CPU), `cpu`, `gpu`. |
| `method` | `--method M` | `auto` | `statevector`; `density_matrix` (or `dm`): static circuits, 4^N amplitudes; `stabilizer`: Clifford gates and Pauli channels only, on the CPU ([the tableau](methods.md#the-stabilizer-tableau)); `auto`: `stabilizer` where it applies, else `statevector`. |
| `precision` | `--precision P` | `single` | `single` (complex64), `double` (complex128). |
| `fusion` | `--fusion K` | auto (`None`): 6 on NumPy, 3 on CuPy | `0` or `1`: no fusion; 2 to 10: the widest fused block, in qubits. `density_matrix` fuses to at most 4; the stabilizer routes do not fuse. |
| `trajectories` | `--trajectories N` | `0`: auto, 1060 | 0 or more. Used by `batched_trajectory` in `average` mode only. |
| `sampling_mode` | `--sampling-mode M` | `average` | `average`, `per_trajectory`. Used by `batched_trajectory` only. |
| `return_statevector` | | `False` | `True`, `False` ([The state vector](#the-state-vector)). |

In Python every option after `source` is keyword-only, and the string options ignore case and
surrounding spaces. An integer option refuses a `bool`, a `float` or a `str`, and any option
refuses a value outside its range: `E_USAGE_BAD_VALUE`.

On the command line a flag is written `--name value` or `--name=value`, in full, and integers
are decimal. `--help` prints the flags with their defaults.

To run one circuit many times, parse it once with `qhubsim.qasm3.parse` and call
`qhubsim.engine.run(circuit, RunOptions(...), backend)` with a backend from
`qhubsim.backend.get_backend`. `RunOptions` has the fields of the table from `shots` on, except
`device`. `run` leaves `parse_time_s` at 0.

### CPU threads

| Variable | Effect |
|---|---|
| `QHUBSIM_NUM_THREADS` | Threads for the passes over the state on the CPU, 1 (no pool) to 512. Unset: one per CPU the process may use. |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | Read by the BLAS library, which runs the matrix products. |
| `OPENBLAS_THREAD_TIMEOUT` | Set to `8` by `import qhubsim` on Arm, unless already set, so that idle OpenBLAS threads release their cores to the pool. It takes effect when `qhubsim` is imported before NumPy, as the command line does; a program that imports NumPy first can export it itself. |

## Reproducibility

- The same circuit, options and seed on the same backend give the same counts.
- NumPy and CuPy draw different random numbers, so one seed gives different, equally valid
  counts on the CPU and on a GPU. The stabilizer routes run on the CPU either way.
- The counts do not depend on how many rows fit in memory at once.
- Bit-identical counts also need the same kind of machine, the same library versions and, on
  the CPU, the same number of threads: the last bits of a probability can differ and so,
  rarely, a sample.

## Errors and exit codes

Every error a user can cause is a `qhubsim.errors.QhubSimError` with the fields `code` (a stable
name, printed with the prefix `E_`), `reason`, `hint` and `loc` (`file:line:column`, with
`<string>` as the file for a circuit given as text, or `None`). Each family is a subclass with a
fixed exit code. `qhubsim.errors.CODES` maps every code to its family and title; it also holds
five reserved codes that are never raised.

| Code | Meaning |
|---|---|
| **usage** | **`UsageError`, exit 2** |
| `E_USAGE_UNKNOWN_FLAG` | An unknown or abbreviated flag, or a positional argument. |
| `E_USAGE_MISSING_FLAG` | A flag without its value, or no `--input` or `--output`. |
| `E_USAGE_BAD_VALUE` | An option value, or `QHUBSIM_NUM_THREADS`, out of range or of the wrong type. |
| `E_USAGE_INPUT_NOT_FOUND` | The `--input` file does not exist or cannot be read. |
| `E_USAGE_OUTPUT_NOT_WRITABLE` | `--output` is the `--input` file, a directory, a file you may not write, or in a directory that does not exist. Checked before the run; the path is not touched. |
| **engine** | **`EngineError`, exit 5** |
| `E_ENGINE_NOT_BUILT` | No usable GPU for `device="gpu"`. |
| `E_ENGINE_FEATURE_UNSUPPORTED` | The method cannot run the request: a state vector that does not exist, `density_matrix` on a dynamic circuit, `stabilizer` on a gate that is not Clifford or a channel that is not Pauli. |
| **internal** | **`InternalError`, exit 6** |
| `E_INTERNAL_INVARIANT` | A bug in QhubSim-lite; please report it with the circuit. |
| `E_INTERNAL_UNCAUGHT` | Exit 1: an exception outside this hierarchy, printed with its traceback. Also a bug. |
| **circuit** | **`CircuitError`, exit 7** |
| `E_CIRCUIT_FILE` | The circuit file cannot be opened or read. |
| `E_CIRCUIT_VERSION` | The file is not OpenQASM 3. |
| `E_CIRCUIT_SYNTAX` | A syntax error. |
| `E_CIRCUIT_UNSUPPORTED` | An OpenQASM 3 feature outside the accepted dialect ([qasm3.md](qasm3.md)). |
| `E_CIRCUIT_UNKNOWN_IDENTIFIER` | An undeclared register, gate, function or name. |
| `E_CIRCUIT_REDECLARED` | A register or gate is declared twice. |
| `E_CIRCUIT_INDEX_RANGE` | A qubit or bit index is outside its register. |
| `E_CIRCUIT_REGISTER_SIZE` | A register size is zero, negative or not an integer. |
| `E_CIRCUIT_ARITY` | Wrong number of qubits, parameters or bits for an operation. |
| `E_CIRCUIT_DUPLICATE_QUBIT` | The same qubit appears twice in one operation. |
| `E_CIRCUIT_MEASURE` | A measurement is missing, repeated or has no target. |
| `E_CIRCUIT_GATE_DEFINITION` | A `gate` definition is invalid. |
| `E_CIRCUIT_CONDITION` | An `if` condition is invalid. |
| `E_CIRCUIT_EXPRESSION` | A numeric literal or constant expression is invalid. |
| `E_CIRCUIT_NOISE` | A `@noise` annotation is invalid. |
| `E_CIRCUIT_EMPTY` | The circuit has no qubits, no bits or no measurement. |
| **resource** | **`ResourceError`, exit 8** |
| `E_RESOURCE_MEMORY_INFEASIBLE` | The state does not fit the memory available ([methods.md](methods.md)). |
| `E_RESOURCE_ALLOC_FAILED` | A memory allocation failed. |
| `E_RESOURCE_LIMIT` | A size limit of the implementation was exceeded. |
| `E_RESOURCE_IO_FAILED` | Writing a file failed after it was opened. |

Exit code 0 is success, 130 a run stopped with Ctrl-C and 143 one stopped by SIGTERM; 3, 4 and
9 are reserved.

On the command line a failure prints an error block to stderr and replaces `--output` with an
error record, so an earlier run's counts never stay behind. The result is written to a
temporary file and renamed over `--output`, so the file is complete or absent, and a stopped
run leaves none. Where the directory allows no new file, an existing writable `--output` is
emptied before the run and written in place; a stopped run then leaves it empty.

### An example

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

The marker comment is the file's first line, so the error is on line 6. `bad.json` holds:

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
from qhubsim.errors import CircuitError

try:
    simulate("bad.qasm")
except CircuitError as err:
    assert (err.code_str, err.exit_code, err.loc) == ("E_CIRCUIT_INDEX_RANGE", 7, "bad.qasm:6:12")
```
