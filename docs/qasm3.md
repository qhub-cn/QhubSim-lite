# OpenQASM 3 in QhubSim-lite

The language QhubSim-lite accepts: the statements, gates, modifiers and custom gates, what
is refused and with which error code, the `@noise` annotations of [Noise](#noise), and
dynamic circuits. This dialect is a subset of OpenQASM 3 with two additions: built-in gates
beyond those `stdgates.inc` declares, and the `@noise` annotations. The
[home page](index.md#what-it-supports) has the summary; the examples here run as tests
([testing.md](testing.md#the-examples-in-the-documentation)).

## Statements

| Statement | Form |
|---|---|
| Header | `OPENQASM 3.0;` and `include "stdgates.inc";`, both optional. `OPENQASM` may appear only as the first statement of the file. `include` may appear only among the header lines: after `OPENQASM` when there is one, and before any other statement. `stdgates.inc` is the only include accepted. The file is not read: the gates of the table below are built in. |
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

The gates in this table are built in, with the matrices Qiskit and OpenQASM 3 give them.
`crz(λ)` is the controlled `rz`, which differs from `cp(λ)` by a phase on the control.
`stdgates.inc` also names `CX` and `cphase`; they are not accepted
(`E_CIRCUIT_UNKNOWN_IDENTIFIER`): write `cx` and `cp`, or define them with `gate`. Any other
gate not in the table (for example `rzz` or `iswap`) must be defined with `gate` too.

## Gate modifiers

- `ctrl @ g` and `ctrl(n) @ g` add 1 or n controls that fire on \|1⟩; `negctrl` controls fire
  on \|0⟩. The controls are listed first among the operands, in modifier order:
  `ctrl @ x q[0], q[1];` is `cx q[0], q[1];`.
- `inv @ g` is the inverse; `pow(k) @ g` the power k, for any real k.
- Modifiers chain and apply innermost first: in `ctrl @ inv @ rz(0.3) q[0], q[1];` the `inv`
  acts first. They apply to built-in gates, custom gates and `gphase` (`ctrl @ gphase(t) q[0];`
  is `p(t) q[0];`).
- `pow(k)` follows Qiskit's `Gate.power`: `rx`, `ry`, `rz`, `p` and `cp` scale their angle;
  `z`, `s`, `sdg`, `t`, `tdg` become `p(k · angle)`; any other gate with a non-integer k takes
  the principal matrix power, so `pow(0.5) @ x` is `sx`.
- A controlled phase the parser holds as a matrix (`ctrl @ s`, `ctrl @ t`: no built-in name)
  takes the principal matrix power at each `pow` of a chain:
  `pow(a) @ pow(b) @ ctrl @ s` scales the inner phase b·π/2 reduced to (−π, π], where
  Qiskit's `CSGate().power(b).power(a)` scales b·π/2 itself. The two differ once b·π/2 passes
  π.
- A gate built by modifiers acts on at most 10 qubits (`E_CIRCUIT_UNSUPPORTED` beyond), and
  `ctrl(n)` takes n from 1 to 10.
- An integer `pow` exponent past 2^16 is handled as
  [`pow` of a huge integer](#pow-of-a-huge-integer) describes.

```qasm
// doctest: modifiers.qasm
OPENQASM 3.0;
include "stdgates.inc";
gate bell2 a, b { h a; cx a, b; }       // a custom gate
qubit[3] q;
bit[3] c;
bell2 q[0], q[1];
ctrl @ rx(pi / 2) q[1], q[2];           // the same as crx(pi / 2) q[1], q[2]
inv @ s q[2];                           // the same as sdg q[2]
c = measure q;                          // c[i] = measure q[i]
```

### `pow` of a huge integer

An integer exponent up to 2^16 is applied by repeated squaring. Squaring multiplies a matrix's
rounding with the exponent (`h` to the 10^15 by squaring alone comes out near 1.1 I), so past
2^16:

- a gate of finite order n up to 24 takes the exponent modulo n: `pow(10**15) @ h` is I.
  Finite order means `u^n` within rounding of I in its largest entry: 2·n·(w + 1 + L)·ε, w the
  most nonzero entries in a row or column and L the rounded factors the matrix was composed
  of (1 for a built-in; for a custom gate's body, the count of its gates whose entries are not
  all 0, ±1 or ±i, since an `x`, `cx` or `swap` multiplies exactly). That is at most 8·n·ε for
  a one-qubit built-in under any number of controls; a body of 32 `t`, I to 11·ε, is of
  order 1. A dense gate is taken as of finite order within 2·n·(dim + 1 + L)·ε, which a near
  miss spread over all its entries can be inside. The count stops at 2^52 factors (nested
  huge powers), where the bound exceeds any deviation, so such a matrix is taken as of
  order 1 and its power is I, without a warning;
- any other gate, one merely close to a gate of finite order included
  (`negctrl(9) @ U(8e-13, 0, 0)`, 4e-13 from I), is squared with each product brought back
  to unitary, so the result stays unitary.

An integer exponent past 2^53 is read as a float64 and loses its low bits:
`pow(100000000000000001) @ x` is `pow(1e17) @ x`, which is I, not X.

## Custom gates

`gate name(p0, p1) a, b { body }` defines a gate with parameters `p0`, `p1` and qubits `a`,
`b`. Formal qubit 0 (`a`) is bit 0 of the gate's matrix.

- The body may hold gate calls (with modifiers, and calls of other custom gates), `gphase` and
  `barrier`. A formal qubit cannot be indexed. A `@noise` annotation inside a body is refused
  (`E_CIRCUIT_NOISE`); put it on the call instead.
- A gate must be defined before it is called and may not call itself; a call may expand
  through at most 64 nested definitions (`E_CIRCUIT_GATE_DEFINITION`). A custom gate acts on
  at most 10 qubits (`E_CIRCUIT_ARITY`).
- The definition's header is checked where it is written, its body and width when the gate
  is called: the errors above appear at the first call, and a gate that is never called is
  never checked for them.
- An unmodified call without noise is expanded into its body's gates (a call that would
  expand to more than 16 384 gates is composed instead). A modified or noisy call is one gate
  holding the composed matrix. Composing one call's body may cost at most 2^38 complex
  multiply-adds. A call past these limits is `E_CIRCUIT_GATE_DEFINITION`. The modifiers' own
  matrix products are not counted: past 2^16, `pow(k)` of a gate with no finite order up to 24
  takes 24 products in that search, then three per binary digit of k and three per 1 digit, at
  most about 3250 for any float k, each 2^(3n) multiply-adds for an n-qubit gate (about 2^41.7
  at 10 qubits).

### Defining a built-in gate

Five built-in gates are not declared by OpenQASM 3's `stdgates.inc` and may be defined with
`gate`: `sxdg`, `ecr`, `u`, `toffoli`, `fredkin`. Qiskit's exporter writes such a definition
for every gate outside `stdgates.inc`, so `qiskit.qasm3.dumps` of a circuit holding an
`SXdgGate` or an `ECRGate` starts with `gate sxdg …` and `gate ecr …`, and reads as written.
The rules:

- The definition is the gate from its statement on. A call before it is the built-in, and so is
  the name inside the body of a gate defined before it and inside the definition's own body.
  Calls are checked against the definition's qubits and parameters.
- A definition with the built-in's qubits and no parameters whose matrix is the built-in's
  times a global phase e^{iφ} (`M B†` within 10⁻¹² of e^{iφ} I, relative) is the built-in: a
  call is the built-in gate, φ added to the global phase, and under `ctrl @`, `negctrl @`,
  `inv @`, `pow(k) @` or inside another gate's body it is `{ gphase(φ); <built-in> q…; }`.
  Qiskit 2.5.2 writes `ecr` as `s; sx; cx; x` and `sxdg` as `s; h; s`, e^{iπ/4} times the gates;
  Qiskit 1.x writes `ecr` from `rzx(pi/4)` pieces, which are not Clifford one by one: a
  Clifford circuit with it stays on the [stabilizer route](methods.md#the-stabilizer-tableau).
- Any other definition, and every definition of `u` (it takes parameters), is a custom gate.
- Any other built-in name, and `U`, cannot be defined (`E_CIRCUIT_REDECLARED`).

## Registers, operands and broadcast

- All `qubit` registers share one index space in declaration order: after `qubit[2] a; qubit[3]
  b;`, `a[0]` is qubit 0 and `b[0]` qubit 2. Bit registers are numbered the same way. Qubit 0 is
  bit 0 of the state index.
- Operands: `q` (the whole register), `q[i]`, `q[-1]` (the last), a range `q[lo:hi]` or
  `q[lo:step:hi]` with both ends included (`q[0:2]` is q[0], q[1], q[2]), a set `q[{0, 3}]`,
  or an alias. Indices are constant integer expressions. An empty range is an error.
- Broadcast: `h q;` applies `h` to every qubit of `q`; `cx a, b;` over two registers of one size
  pairs them element by element, and a single qubit among registers is repeated. A single
  register given to a k-qubit gate, its size a multiple of k, is cut into k consecutive parts
  and zipped: `cx q;` on `qubit[4] q` is `cx q[0], q[2]; cx q[1], q[3];`.
- At most 4096 qubits and 4096 clbits in all (`E_CIRCUIT_REGISTER_SIZE`); memory sets the
  practical limit far lower ([Memory](methods.md#memory)).

## Expressions

Angles, indices and noise arguments are constant expressions:

- integers (`7`, `0x1F`, `0b101`, `0o17`, `1_000`), floats (`1.5`, `.5`, `2e-3`) and `pi`;
- `+ - * /`, `**` (right-associative, binds tighter than a unary minus: `-2**2` is −4), unary
  `+ -`, parentheses;
- the functions `sin`, `cos`, `tan`, `exp`, `ln` (also `log`), `sqrt`;
- inside a gate body, the gate's parameters.

`/` between two integers is integer division, floored: `1/2` is 0, so `rx(1/2)` is `rx(0)`.
Write `1.0/2` or `pi/2` for a fraction. Expressions nest at most 256 levels
(`E_CIRCUIT_EXPRESSION`). There are no classical variables.

## What is refused

Each of these is a circuit error (exit 7). All but the last are found while parsing and
point at the offending token (`file:line:column`):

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

Parsing is not thread-safe: `parse` raises the interpreter's recursion limit to 10 000 for its
duration (`sys.setrecursionlimit`, which is process-wide) and then puts the old one back, so a
parse in another thread can find the limit lowered under it and fail with
`E_RESOURCE_LIMIT`. Parse in one thread at a time.

## Noise

### Writing a channel

An annotation `@noise.<channel>(arguments)` attaches a noise channel to the gate call or the
`measure` statement that follows it (line breaks between them do not matter):

- after a gate, the channel acts on the gate's qubits right after the gate;
- on a `measure`, it acts on the qubit just before the readout, which models a readout error;
- on an idle qubit, put it on an `id` gate: `@noise.amplitude_damping(0.01) id q[3];`.

A channel spans exactly the qubits of its operation. A two-qubit gate takes a two-qubit
channel (`depolarizing` with `bits=2`, or a 4 × 4 `kraus`); for noise on each of its qubits
apart, annotate an `id` on each. A `measure` of several qubits takes a channel spanning all of
them, so write one `measure` per qubit for per-qubit readout errors. Several annotations stack
on one operation and apply in the order written. Arguments are given by name
(`probability=0.01`) or by position in the order of the table, and are constant expressions.

### The nine channels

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

Probabilities other than the depolarizing one lie in [0, 1]. A Kraus operator is written as a
list of `[re, im]` pairs, either flat in row-major order (`[[re, im], [re, im], [re, im],
[re, im]]` is 2 × 2) or as nested rows (`[[[re, im], [re, im]], [[re, im], [re, im]]]`). An
argument that is missing, out of range or of the wrong width is `E_CIRCUIT_NOISE`, located at
the annotation.

How noise is simulated (trajectories, the density matrix, the tableau's Pauli frames) is in
[methods.md](methods.md#trajectories-and-sampling-modes).

### Examples

**Depolarizing noise on a Bell pair.** `noisy_bell.qasm` puts
`@noise.depolarizing(probability=0.1, bits=2)` on the `cx` of a Bell pair:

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

The channel applies
the identity with weight 1 − 15p/16 and each of the other 15 Pauli strings with weight p/16.
Three of them (XX, YY, ZZ) leave the Bell state Φ+ unchanged; each of the other three Bell
states receives weight p/4: Φ− (outcomes `00` and `11` again), Ψ+ and Ψ− (`01` and `10`). With
p = 0.1, `00` and `11` each have probability (1 − 3p/4 + p/4)/2 = 0.475, and `01` and `10`
each p/4 = 0.025. The run below asks for `method="statevector"`, the trajectories of
[methods.md](methods.md#trajectories-and-sampling-modes): this circuit is Clifford with Pauli
noise, which `auto` runs on the stabilizer tableau instead.

```python
# doctest
from qhubsim import simulate

expected = {"00": 0.475, "01": 0.025, "10": 0.025, "11": 0.475}


def five_sigma(p, mode):
    """5 standard deviations of a key's frequency at 10 000 shots."""
    if mode == "per_trajectory":            # 10 000 independent draws
        return 5 * (p * (1 - p) / 10000) ** 0.5
    # 1060 trajectories, each ending in a Bell state (1/2 on two keys), 1024 draws from each,
    # rescaled to 10 000 shots (under one count of rounding)
    return 5 * ((p / 2 - p * p) / 1060 + p / 2 / (1060 * 1024)) ** 0.5 + 1 / 10000


for mode in ("average", "per_trajectory"):
    result = simulate("noisy_bell.qasm", shots=10000, seed=1, sampling_mode=mode,
                      method="statevector")
    for key, p in expected.items():
        assert abs(result.counts.get(key, 0) / 10000 - p) < five_sigma(p, mode)
    assert result.metadata["dispatch_path"] == "batched_trajectory"
    assert result.metadata["trajectories"] == (1060 if mode == "average" else 10000)
```

**Readout errors.** A readout error on each qubit of a four-qubit GHZ state. Each readout
flips with probability 0.05, so the two ideal strings `0000` and `1111` keep
0.95⁴ + 0.05⁴ = 81.5 % of the shots:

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

**Kraus operators.** Amplitude damping with γ = 0.3, written by hand as Kraus operators:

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

A circuit is *dynamic* when it has an `if`, a `reset`, or uses a qubit (a gate or a second
measurement) after measuring it. A mid-circuit `measure` collapses the qubit onto its outcome
and writes the clbit; the qubit may then be used again. `reset` returns a qubit to \|0⟩
whatever its state. `if (cond) body` runs the body on the shots whose clbits satisfy the
condition, and `else` on the others; a body is one statement or a `{ ... }` block and may hold
gates, `measure`, `reset`, `barrier` and nested `if`; `else if` chains. How each route runs a
dynamic circuit, and what it costs, is in [methods.md](methods.md#dynamic-circuits-how-they-run).

### Conditions

| Condition | True when |
|---|---|
| `c[i]` | bit i is 1 |
| `!c[i]` | bit i is 0 |
| `c` | register `c` is not zero |
| `!c` | register `c` is zero |
| `c == 2`, `c[0] != 0`, `c < 3`, with `==`, `!=`, `<`, `<=`, `>`, `>=` | the register, read as an unsigned integer with `c[0]` the least significant bit, satisfies the comparison |
| `c[1:2] == 3`, `c[{0, 2}] == 1`, an alias | the same, on the selected bits; the first one selected is the least significant |

The value is a non-negative integer that fits the bits compared; `!` cannot be combined with a
comparison, and conditions cannot be joined with `&&` or `||`. A clbit not yet written reads 0,
and the last write of a clbit wins.

### Teleportation

`teleport.qasm` sends \|1⟩ from q[0] to q[2], with the receiver's corrections under `if`:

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

Run on the tableau (`auto`) and on the state vector:

```python
# doctest
from qhubsim import simulate

result = simulate("teleport.qasm", shots=1000, seed=3)
assert all(key[0] == "1" for key in result.counts)    # c[2] reads the sent |1> on every shot
assert sum(result.counts.values()) == 1000
assert result.metadata["dispatch_path"] == "stabilizer_dynamic"

result = simulate("teleport.qasm", shots=1000, seed=3, method="statevector")
assert all(key[0] == "1" for key in result.counts)
assert result.metadata["dispatch_path"] == "shot_branching"
assert result.metadata["branches"] == 4                # one row per (c[0], c[1]) outcome
```

Every gate here is Clifford, so `auto` runs the circuit on a stabilizer tableau per shot
(`stabilizer_dynamic`, on the CPU); `method="statevector"` runs it on the state vector, as
[methods.md](methods.md#dynamic-circuits-how-they-run) describes.

### Reset and else

```qasm
// doctest: reset.qasm
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] m;
bit[1] out;
h q[0];
m[0] = measure q[0];     // 0 or 1, half the shots each
reset q[0];              // q[0] is |0> again, whatever m[0] read
m[1] = measure q[0];     // so m[1] reads 0 on every shot
if (m[0] == 1) {
    x q[1];              // out reads 1
} else {
    h q[1];              // out reads 0 or 1
}
out[0] = measure q[1];
```

Keys read `out m[1] m[0]`: `101` on half the shots, `000` and `100` on a quarter each.
The run below asks for `method="statevector"` to show `branches`; `auto` would run this
Clifford circuit on the tableau.

```python
# doctest
from qhubsim import simulate

result = simulate("reset.qasm", shots=1000, seed=5, method="statevector")
assert set(result.counts) == {"000", "100", "101"}
assert all(key[1] == "0" for key in result.counts)    # m[1], measured after the reset
assert result.metadata["branches"] == 2
```
