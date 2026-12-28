# Noise examples

Seven small circuits that show how noise is written in QhubSim-lite's OpenQASM 3 dialect. The
syntax is `@noise.<channel>(args)` before a gate or a `measure`;
[docs/qasm3.md](../../../docs/qasm3.md#noise) has the rules and the nine channels. The
comments inside each file explain the circuit and work out its expected counts.

With the default `--method auto`, 01, 02 and 04 (Clifford gates, Pauli channels) run on the
`stabilizer` route, 03, 05 and 06 on `batched_trajectory`, and 07 on
`batched_trajectory_dynamic`; with `--method statevector`, 01–06 all run on
`batched_trajectory`. The idle qubits of some examples only add `0` bits to the keys.

| File | Shows | Expected |
|---|---|---|
| `01_bell_depolarizing.qasm` | 2-qubit depolarizing on a `cx`; `bits` is the channel arity | `00`/`11` 47.5 % each, `01`/`10` 2.5 % each |
| `02_readout_bitflip.qasm` | `bit_flip` on `measure` = readout error | ideal GHZ strings keep 81.5 % |
| `03_amplitude_damping_idle.qasm` | T1 on an idle qubit (`id` carries the annotation) | `001` 70 %, `000` 30 % |
| `04_pauli_and_phase_damping.qasm` | `pauli(p1,p2,p3)` and `phase_damping`, read in the X basis | c[0]=1 10 %, c[1]=1 14.6 % |
| `05_kraus_custom.qasm` | a channel given as Kraus matrices (`krauses=[...]`) | same as 03 |
| `06_noisy_layers_nonclifford.qasm` | a gate-level model on a non-Clifford circuit; stacked annotations; per-qubit noise after a 2-qubit gate; `trajectories`, `sampling_mode` | no closed form |
| `07_feedback_with_noise.qasm` | noise inside a dynamic (`if`) circuit | `000` 50 %, `011` 40 %, `001` 10 % |

`tests/test_crossval.py` checks QhubSim-lite's counts against these numbers (its
`README_COUNTS` and `FEEDBACK_COUNTS` write them out) and against the exact distribution of
each circuit.

Run one from the repository root:

```bash
python -m qhubsim --input tests/fixtures/noise/01_bell_depolarizing.qasm \
    --output out.json --shots 20000
```
