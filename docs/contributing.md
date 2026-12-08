# Contributing

How to set up a working copy, the checks a change must pass, and the docstring style.

## Set up

```bash
git clone https://github.com/qhub-cn/QhubSim-lite.git
cd QhubSim-lite
pip install -e ".[test,lint,docs]"
```

## Checks

Continuous integration runs these on every push; run them before you push:

```bash
ruff check .                  # lint and docstring style
mypy                          # strict typing of src/
interrogate src               # every function, class and module has a docstring
pytest -m "not slow"          # the test suite; plain `pytest` adds the slow tests
sphinx-build -W -b html docs docs/_build/html   # the documentation site, warnings as errors
```

The configuration of each tool is in `pyproject.toml`. [Testing](testing.md) describes the
suite; a GPU is not needed, and on a machine without one the CuPy cases are skipped.

## Docstrings

Every module, class, method and function has a docstring, private and nested ones
included, in Google style:

```python
# not run
def expectation(state: Array, pauli: str) -> float:
    """Return the expectation value of a Pauli string.

    The state is not modified. Qubit 0 is the rightmost character of ``pauli``, as in
    a counts key.

    Args:
        state: The amplitudes, shape ``(2**n,)``.
        pauli: One of ``I``, ``X``, ``Y``, ``Z`` per qubit.

    Returns:
        The real expectation value, in ``[-1, 1]``.

    Raises:
        CircuitError: If ``pauli`` does not have one character per qubit.
    """
```

- The summary is one line and one sentence, followed by a blank line when more follows.
- `Args:` names every parameter. Types are in the annotations; the description adds what
  an annotation cannot say: shape, dtype, unit, range, bit order.
- `Returns:` (or `Yields:`) is present unless the function returns `None`.
- `Raises:` lists every exception the function raises itself, with the condition.
- A class documents its constructor arguments and its public fields under `Attributes:`.

ruff enforces the sections (`D`, `D417`, `DOC201`, `DOC402`), and the
[API reference](api/index.md) is built from them.

## Documentation

The pages under `docs/` are Markdown (MyST) that also reads well on GitHub; the
`sphinx-build` command above builds the site into `docs/_build/html`. Every fenced
`python`, `qasm`, `console` and `json` example is run by the test suite or marked `# not run` (`// not run` in OpenQASM):
[Testing](testing.md#the-examples-in-the-documentation) gives the markers.

## Commits

Small commits with a subject line that says what changed. A change in behaviour comes with
a test and an entry in `CHANGELOG.md`.
