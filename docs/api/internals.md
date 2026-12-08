# Engines and kernels

These modules implement route selection and simulation. They are not a stable API.
See [Simulation methods](../methods.md) for how each method works and
[Design notes](../design.md) for implementation choices.

| Module | Contents |
|---|---|
| [`qhubsim.engine`](internals/engine.md) | Engine and route planning |
| [`qhubsim.fusion`](internals/fusion.md) | Gate fusion |
| [`qhubsim.state`](internals/state.md) | State storage and gate kernels |
| [`qhubsim.gates`](internals/gates.md) | Gate matrices |
| [`qhubsim.noise`](internals/noise.md) | Noise channels |
| [`qhubsim.channel_apply`](internals/channel_apply.md) | Applying channels |
| [`qhubsim.pauli_draws`](internals/pauli_draws.md) | Pauli draws |
| [`qhubsim.sampling`](internals/sampling.md) | Sampling |
| [`qhubsim.dynamic`](internals/dynamic.md) | Dynamic circuits |
| [`qhubsim.density`](internals/density.md) | Density matrix |
| [`qhubsim.clifford`](internals/clifford.md) | Stabilizer tableau |
| [`qhubsim.clifford_dynamic`](internals/clifford_dynamic.md) | Dynamic stabilizer tableau |

```{toctree}
:hidden:

internals/engine
internals/fusion
internals/state
internals/gates
internals/noise
internals/channel_apply
internals/pauli_draws
internals/sampling
internals/dynamic
internals/density
internals/clifford
internals/clifford_dynamic
```
