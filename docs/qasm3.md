# OpenQASM 3 in QhubSim-lite

QhubSim-lite reads a subset of OpenQASM 3 with two additions: built-in gates beyond those of
`stdgates.inc`, and `@noise` annotations. The examples on this page run as tests
([testing.md](testing.md)).

## Statements

| Statement | Form |
|---|---|
| Header | `OPENQASM 3.0;` then `include "stdgates.inc";`, both optional, before any other statement. No file is read: the gates below are built in. |
| Registers | `qubit[n] q;`, `bit[n] c;`; `qubit q;` and `bit c;` declare one. |
| Aliases | `let a = q[0:1];`, `let b = q[3] ++ r;` (`++` joins). An alias works wherever a register does. |
| Gate call | `h q[0];`, `rx(pi/4) q[1];`, with modifiers `ctrl @`, `negctrl @`, `inv @`, `pow(k) @`. |
| Custom gate | `gate name(params) a, b { ... }`. |
| Global phase | `gphase(theta);`. |
| Measurement | `measure q[0] -> c[0];` or `c[0] = measure q[0];`, one qubit or whole registers, at the end or mid-circuit. |
| Reset | `reset q[0];`, `reset q;`: the qubit returns to \|0⟩. |
| Barrier | `barrier q;`, `barrier;` (every qubit): no effect on the state; fusion does not merge across it. |
| Feedback | `if (c[0]) x q[1];`, `if (...) { ... } else { ... }`, `else if` ([Dynamic circuits](#dynamic-circuits)). |
| Comments | `// ...` and `/* ... */`. |

A circuit that uses most of them:

```qasm
// doctest: tour.qasm
OPENQASM 3.0;
include "stdgates.inc";

gate bell2 a, b { h a; cx a, b; }                         // a custom gate
gate halves(theta) a { rx(theta / 2) a; rx(theta / 2) a; }

qubit[4] q;
qubit anc;                  // a one-qubit register: qubit 4
bit[4] c;
bit flag;                   // clbit 4
let pair = q[0:1];          // q[0], q[1]
let rest = q[2] ++ q[3];    // q[2], q[3]

bell2 pair[0], pair[1];
halves(pi) rest[0];         // rx(pi) on q[2], in two halves
ctrl @ x q[2], q[3];        // the same as cx q[2], q[3]
negctrl @ h q[0], anc;      // h on anc where q[0] is |0>
inv @ s q[1];               // the same as sdg q[1]
pow(0.5) @ x q[1];          // the same as sx q[1]
gphase(pi / 4);             // a global phase: counts do not change
barrier q;
c = measure q;              // c[i] = measure q[i]
measure anc -> flag;
```

## Built-in gates

| Gates | Qubits | Parameters | Matrix |
|---|---|---|---|
| `id`, `x`, `y`, `z`, `h` | 1 | | identity, Paulis, Hadamard |
| `s`, `sdg`, `t`, `tdg` | 1 | | diag(1, i), diag(1, −i), diag(1, e^{iπ/4}), diag(1, e^{−iπ/4}) |
| `sx`, `sxdg` | 1 | | √X and its inverse |
| `rx`, `ry`, `rz` | 1 | θ | rotations; `rz(λ)` is diag(e^{−iλ/2}, e^{iλ/2}) |
| `p`, `phase`, `u1` | 1 | λ | diag(1, e^{iλ}) |
| `u2` | 1 | φ, λ | U(π/2, φ, λ) |
| `u`, `U`, `u3` | 1 | θ, φ, λ | U(θ, φ, λ) = [[cos θ/2, −e^{iλ} sin θ/2], [e^{iφ} sin θ/2, e^{i(φ+λ)} cos θ/2]] |
| `cx`, `cy`, `cz`, `ch` | 2 | | controlled X, Y, Z, H; the control is the first operand |
| `crx`, `cry`, `crz`, `cp` | 2 | θ | controlled `rx`, `ry`, `rz`, `p` |
| `cu` | 2 | θ, φ, λ, and an optional γ | controlled e^{iγ} U(θ, φ, λ) |
| `swap`, `ecr` | 2 | | swap; echoed cross-resonance (Qiskit's `ECRGate`) |
| `ccx` (also `toffoli`), `cswap` (also `fredkin`) | 3 | | Toffoli, controlled swap |

The matrices are those of Qiskit and OpenQASM 3. `stdgates.inc` also names `CX` and `cphase`;
they are not accepted (`E_CIRCUIT_UNKNOWN_IDENTIFIER`): write `cx` and `cp`. Any gate outside
the table, such as `rzz` or `iswap`, must be defined with `gate`.

## Gate modifiers

- `ctrl @ g` and `ctrl(n) @ g` add 1 or n controls (n from 1 to 10) that fire on \|1⟩;
  `negctrl` controls fire on \|0⟩. The controls come first among the operands, in modifier
  order: `ctrl @ x q[0], q[1];` is `cx q[0], q[1];`.
- `inv @ g` is the inverse; `pow(k) @ g` the power k, for any real k.
- Modifiers chain and apply innermost first, on built-in gates, custom gates and `gphase`
  (`ctrl @ gphase(t) q[0];` is `p(t) q[0];`). The result acts on at most 10 qubits
  (`E_CIRCUIT_UNSUPPORTED` beyond).
- `pow(k)` follows Qiskit's `Gate.power`: `rx`, `ry`, `rz`, `p` and `cp` scale their angle;
  `z`, `s`, `sdg`, `t`, `tdg` become `p(k · angle)`; any other gate with a non-integer k takes
  the principal matrix power, so `pow(0.5) @ x` is `sx`. A controlled phase without a
  built-in name (`ctrl @ s`, `ctrl @ t`) takes the principal power at each `pow` of a chain:
  `pow(a) @ pow(b) @ ctrl @ s` scales the inner phase b·π/2 reduced to (−π, π].
- An integer exponent past 2^16 is taken modulo the gate's order when that order is at most
  24 (`pow(10**15) @ h` is I). An integer past 2^53 is read as a float and loses its low bits.

## Custom gates

`gate name(p0, p1) a, b { body }` defines a gate with parameters `p0`, `p1` and qubits `a`,
`b`. Formal qubit 0 (`a`) is bit 0 of the gate's matrix.

- The body may hold gate calls (with modifiers, and calls of other custom gates), `gphase` and
  `barrier`. A formal qubit cannot be indexed. Put a `@noise` annotation on the call: inside
  a body it is refused (`E_CIRCUIT_NOISE`).
- A gate must be defined before it is called and may not call itself. A call expands through
  at most 64 nested definitions, and composing one call's body may cost at most 2^38 complex
  multiply-adds (`E_CIRCUIT_GATE_DEFINITION`). A custom gate acts on at most 10 qubits
  (`E_CIRCUIT_ARITY`).
- The body is checked when the gate is called: a gate that is never called is never checked.

### Defining a built-in gate

Five built-in gates are missing from `stdgates.inc` and may be defined with `gate`: `sxdg`,
`ecr`, `u`, `toffoli`, `fredkin`. Qiskit's exporter writes such definitions. The definition
holds from its statement on; before it, and inside its own body, the name is the built-in.
A definition without parameters whose matrix is the built-in's times a global phase is the
built-in, with that phase added to the global phase, so a Clifford circuit stays on the
[stabilizer route](methods.md#the-stabilizer-tableau). Any other definition, and every
definition of `u`, is a custom gate. Any other built-in name, and `U`, cannot be defined
(`E_CIRCUIT_REDECLARED`).

## Registers, operands and broadcast

- All `qubit` registers share one index space in declaration order: after `qubit[2] a;
  qubit[3] b;`, `a[0]` is qubit 0 and `b[0]` qubit 2. Bit registers are numbered the same way.
  Qubit 0 is bit 0 of the state index.
- Operands: `q` (the whole register), `q[i]`, `q[-1]` (the last), a range `q[lo:hi]` or
  `q[lo:step:hi]` with both ends included (`q[0:2]` is q[0], q[1], q[2]), a set `q[{0, 3}]`,
  or an alias. Indices are constant integer expressions. An empty range is an error.
- Broadcast: `h q;` applies `h` to every qubit of `q`. `cx a, b;` over two registers of one
  size pairs them element by element, and a single qubit among registers is repeated. One
  register given to a k-qubit gate is cut into k consecutive parts and zipped: `cx q;` on
  `qubit[4] q` is `cx q[0], q[2]; cx q[1], q[3];`.
- At most 4096 qubits and 4096 clbits in all (`E_CIRCUIT_REGISTER_SIZE`); memory sets the
  practical limit far lower ([methods.md](methods.md)).

## Expressions

Angles, indices and noise arguments are constant expressions of integers (`7`, `0x1F`,
`0b101`, `0o17`, `1_000`), floats (`1.5`, `.5`, `2e-3`), `pi`, `+ - * /`, `**`, parentheses,
the functions `sin`, `cos`, `tan`, `exp`, `ln` (also `log`), `sqrt` and, inside a gate body,
the gate's parameters. `**` is right-associative and binds tighter than a unary minus: `-2**2`
is −4. `/` between two integers is integer division, floored: `rx(1/2)` is `rx(0)`, so write
`1.0/2` or `pi/2`. Expressions nest at most 256 levels (`E_CIRCUIT_EXPRESSION`). There are no
classical variables.

## What is refused

Each of these is a circuit error (exit 7). All but the last are found while parsing and point
at the offending token (`file:line:column`):

| Construct | Error code |
|---|---|
| `for`, `while`, `break`, `continue`; `switch` | `E_CIRCUIT_UNSUPPORTED` |
| `def`, `extern`, `return` | `E_CIRCUIT_UNSUPPORTED` |
| `delay`, `duration`, `stretch`, `box`, `defcal`, `defcalgrammar`, `cal` | `E_CIRCUIT_UNSUPPORTED` |
| `int`, `uint`, `float`, `angle`, `bool`, `const`, `input`, `output`, `array`; classical assignment such as `c = 1;` | `E_CIRCUIT_UNSUPPORTED` |
| `#pragma`, physical qubits (`$0`), annotations other than `@noise.*` | `E_CIRCUIT_UNSUPPORTED` |
| `include` of a file other than `"stdgates.inc"` | `E_CIRCUIT_UNSUPPORTED` |
| `OPENQASM` anywhere but as the first statement; `include` after any statement other than `OPENQASM` or another `include` | `E_CIRCUIT_SYNTAX` |
| `&&` or `\|\|` joining bits or registers: `if (c[0] && c[1])` | `E_CIRCUIT_UNSUPPORTED` |
| `&&` or `\|\|` after a comparison: `if (c == 1 && d == 0)` | `E_CIRCUIT_SYNTAX` |
| a declaration inside an `if` body; an `if` nested more than 256 deep | `E_CIRCUIT_UNSUPPORTED` |
| OpenQASM 2: `qreg`, `creg`, `opaque`, `OPENQASM 2.0` | `E_CIRCUIT_VERSION` |
| `@noise` on `reset` or on `gphase`; `@noise` inside a gate body, when the gate is called | `E_CIRCUIT_NOISE` |
| a `gate` definition named as a built-in gate that `stdgates.inc` declares, or `U`; a second definition of one name ([Defining a built-in gate](#defining-a-built-in-gate) has the five built-ins that may be defined) | `E_CIRCUIT_REDECLARED` |
| a gate whose angles overflow its matrix: `U(0, 1e308, 1e308)` holds e^{i·inf} | `E_CIRCUIT_EXPRESSION` |
| no measurement, in a run for counts (found after parsing, without a location) | `E_CIRCUIT_EMPTY` |

Parse in one thread at a time: `parse` raises the process-wide recursion limit while it runs.

## Noise

`@noise.<channel>(arguments)` attaches a noise channel to the gate call or the `measure` that
follows it:

- after a gate, the channel acts on the gate's qubits right after the gate;
- on a `measure`, it acts just before the readout, which models a readout error;
- on an idle qubit, put it on an `id` gate: `@noise.amplitude_damping(0.01) id q[3];`.

A channel spans exactly the qubits of its operation: a two-qubit gate takes a two-qubit
channel, and a `measure` of several qubits a channel over all of them. For noise on each
qubit apart, annotate an `id` or a `measure` per qubit. Several annotations on one operation
apply in the order written. Arguments are constant expressions, given by name
(`probability=0.01`) or by position in the order of the table.

| Annotation | Arguments | Action |
|---|---|---|
| `@noise.depolarizing` | `probability` p, `bits` k (both required; k from 1 to 10, equal to the operation's qubit count) | each of the 4^k − 1 non-identity Pauli strings with probability p / 4^k, else nothing; p from 0 to 4^k / (4^k − 1). The convention of Qiskit Aer's `depolarizing_error(p, k)`. |
| `@noise.bit_flip` | `probability` p | X with probability p |
| `@noise.bit_phase_flip` | `probability` p | Y with probability p |
| `@noise.phase_flip` | `probability` p | Z with probability p |
| `@noise.phase_damping` | `probability` γ | dephasing: Z with probability (1 − √(1 − γ)) / 2 |
| `@noise.pauli` | `p1`, `p2`, `p3` | X, Y, Z with probabilities p1, p2, p3; p1 + p2 + p3 ≤ 1 |
| `@noise.amplitude_damping` | `probability` γ | relaxation: \|1⟩ decays to \|0⟩ with probability γ (Kraus operators [[1, 0], [0, √(1 − γ)]] and [[0, √γ], [0, 0]]) |
| `@noise.reset` | `p1`, `p2` | the qubit is reset to \|0⟩ with probability p1 and to \|1⟩ with probability p2; p1 + p2 ≤ 1 |
| `@noise.kraus` | `krauses=[K0, K1, ...]`, or the list alone | your own Kraus operators on 1 to 3 qubits, with Σ K†K = I to within 1e-6 |

Probabilities other than the depolarizing one lie in [0, 1]. A Kraus operator is a list of
`[re, im]` pairs, flat in row-major order or as nested rows. An argument that is missing, out
of range or of the wrong width is `E_CIRCUIT_NOISE`, located at the annotation. How noise is
simulated is in [methods.md](methods.md).

### Examples

Depolarizing noise on the `cx` of a Bell pair. With p = 0.1, `00` and `11` each have
probability (1 − p/2)/2 = 0.475, and `01` and `10` each p/4 = 0.025:

```qasm
// doctest: noisy_bell.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
@noise.depolarizing(probability=0.1, bits=2)
cx q[0], q[1];
c = measure q;
```

A readout error on each qubit of a four-qubit GHZ state. Each readout flips with probability
0.05, so `0000` and `1111` keep 0.95⁴ + 0.05⁴ = 81.5 % of the shots:

```qasm
// doctest: readout.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
bit[4] c;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
cx q[2], q[3];
@noise.bit_flip(0.05) measure q[0] -> c[0];
@noise.bit_flip(0.05) measure q[1] -> c[1];
@noise.bit_flip(0.05) measure q[2] -> c[2];
@noise.bit_flip(0.05) measure q[3] -> c[3];
```

Amplitude damping with γ = 0.3, written by hand as Kraus operators:

```qasm
// doctest: kraus.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
bit[1] c;
x q[0];
@noise.kraus(krauses=[
  [[1, 0], [0, 0], [0, 0], [sqrt(0.7), 0]],     // K0 = [[1, 0], [0, sqrt(0.7)]]
  [[0, 0], [sqrt(0.3), 0], [0, 0], [0, 0]]      // K1 = [[0, sqrt(0.3)], [0, 0]]
])
id q[0];
c[0] = measure q[0];
```

```python
# doctest
from qhubsim import simulate

counts = simulate("kraus.qasm", shots=10000, seed=2, sampling_mode="per_trajectory").counts
# |1> survives with probability 1 - 0.3; 5 sigma of 10 000 shots is 0.023
assert abs(counts["1"] / 10000 - 0.7) < 5 * (0.7 * 0.3 / 10000) ** 0.5
```

## Dynamic circuits

A circuit is *dynamic* when it has an `if`, a `reset`, or uses a qubit after measuring it. A
mid-circuit `measure` collapses the qubit and writes the clbit; `reset` returns a qubit to
\|0⟩. `if (cond) body` runs the body on the shots whose clbits satisfy the condition, and
`else` on the others. A body is one statement or a `{ ... }` block of gates, `measure`,
`reset`, `barrier` and nested `if`. How each route runs a dynamic circuit is in
[methods.md](methods.md).

| Condition | True when |
|---|---|
| `c[i]` | bit i is 1 |
| `!c[i]` | bit i is 0 |
| `c` | register `c` is not zero |
| `!c` | register `c` is zero |
| `c == 2`, `c[0] != 0`, `c < 3`, with `==`, `!=`, `<`, `<=`, `>`, `>=` | the register, read as an unsigned integer with `c[0]` the least significant bit, satisfies the comparison |
| `c[1:2] == 3`, `c[{0, 2}] == 1`, an alias | the same, on the selected bits; the first one selected is the least significant |

The value is a non-negative integer that fits the bits compared. `!` cannot be combined with a
comparison, and conditions cannot be joined with `&&` or `||`. A clbit not yet written reads 0.

Teleportation of \|1⟩ from q[0] to q[2], with the receiver's corrections under `if`:

```qasm
// doctest: teleport.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
x q[0];                  // the state to send: |1>
h q[1];
cx q[1], q[2];           // q[1] and q[2] share a Bell pair
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) x q[2];        // the receiver's corrections
if (c[0]) z q[2];
c[2] = measure q[2];     // reads the sent |1> on every shot
```

Every gate here is Clifford, so `auto` runs a stabilizer tableau per shot;
`method="statevector"` runs the state vector, one row per outcome of the measurements:

```python
# doctest
from qhubsim import simulate

result = simulate("teleport.qasm", shots=1000, seed=3)
assert all(key[0] == "1" for key in result.counts)    # c[2] reads the sent |1> on every shot
assert result.metadata["dispatch_path"] == "stabilizer_dynamic"
result = simulate("teleport.qasm", shots=1000, seed=3, method="statevector")
assert result.metadata["dispatch_path"] == "shot_branching"
assert result.metadata["branches"] == 4                # one row per (c[0], c[1]) outcome
```
