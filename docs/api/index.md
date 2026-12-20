# API reference

These pages are generated from the package docstrings.

| Page | Contents |
|---|---|
| [Running a circuit](simulate.md) | `simulate`, `Result`, `RunOptions` and `run` |
| [Errors](errors.md) | Exception classes, error codes and exit codes |
| [Parser and circuit IR](circuit.md) | `parse`, the circuit classes and `validate` |
| [Backends](backend.md) | Select NumPy or CuPy |
| [MCP server](mcp.md) | Call circuit tools through MCP |
| [Engines and kernels](internals.md) | Route selection and simulation methods |

The top-level package exports ``simulate``, ``Result``, ``RunOptions`` and ``__version__``:

```{eval-rst}
.. automodule:: qhubsim
   :no-members:
```
