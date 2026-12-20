# Running a circuit

```{eval-rst}
.. automodule:: qhubsim.api
   :members: simulate
```

```{eval-rst}
.. automodule:: qhubsim.result
   :members: Result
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
