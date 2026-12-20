# Running a circuit

```{eval-rst}
.. automodule:: qhubsim.api
   :exclude-members: read_source
```

```{eval-rst}
.. automodule:: qhubsim.result
   :exclude-members: counts_for_clbits
```

## Running a parsed circuit

To run one circuit several times, parse it once with
[`qhubsim.qasm3.parse`](circuit.md) and pass the circuit to `run`:

```python
from qhubsim import RunOptions
from qhubsim.engine import run
from qhubsim.qasm3 import parse

circuit = parse(text)
for seed in range(10):
    result = run(circuit, RunOptions(shots=1000, seed=seed), "auto")
```

```{eval-rst}
.. autoclass:: qhubsim.engine.RunOptions
```

```{eval-rst}
.. autofunction:: qhubsim.engine.run
```
