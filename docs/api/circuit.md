# Parser and circuit IR

[The OpenQASM 3 dialect](../qasm3.md) describes the accepted syntax.

```{eval-rst}
.. automodule:: qhubsim.qasm3
```

```{eval-rst}
.. automodule:: qhubsim.qasm3.parser
   :exclude-members: parse, MAX_IF_NESTING
```

## Circuit IR

```{eval-rst}
.. automodule:: qhubsim.ir
   :no-members:

.. autoclass:: qhubsim.ir.Circuit
.. autoclass:: qhubsim.ir.Gate
.. autoclass:: qhubsim.ir.Measure
.. autoclass:: qhubsim.ir.Reset
.. autoclass:: qhubsim.ir.Barrier
.. autoclass:: qhubsim.ir.IfElse
.. autoclass:: qhubsim.ir.Condition
.. autodata:: qhubsim.ir.Op
.. autodata:: qhubsim.ir.RELATIONS
.. autodata:: qhubsim.ir.MAX_IF_NESTING
.. autofunction:: qhubsim.ir.else_chain
.. autofunction:: qhubsim.ir.frozen_matrix
```

## Validation

```{eval-rst}
.. automodule:: qhubsim.validate
```
