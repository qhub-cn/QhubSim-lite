# Contributing

The development set-up, the checks a change must pass, the tests and the docstring style.

## Set up

```bash
git clone https://github.com/qhub-cn/QhubSim-lite.git
cd QhubSim-lite
pip install -e ".[test,lint,docs]"
```

## Checks

Continuous integration runs these; run them before you push:

```bash
ruff check .                  # lint and docstring style
mypy                          # strict typing of src/
interrogate src               # every function, class and module has a docstring
pytest -m "not slow"          # the test suite; plain `pytest` adds the slow tests
sphinx-build -W -b html docs docs/_build/html   # the documentation site, warnings as errors
```

The configuration of each tool is in `pyproject.toml`. A change in behaviour comes with a
test and an entry in `CHANGELOG.md`, in small commits whose subject line says what changed.

## Tests

Every array test runs on four backends: `numpy`, `numpy-pieces` (the thread pool cutting
small states into pieces), `cupy`, and `cupy-arrays` (the device kernels switched off). The
CuPy cases are skipped when CuPy cannot use a GPU.

The suite holds unit tests of the parser, gates, channels, fusion, kernels and sampler,
property tests on random circuits against a brute-force reference, statistical bounds, and
cross-validation against recorded reference counts and Qiskit's state vectors.
`tests/test_promises.py` has one test per documented statement that no other test covers.

### Testing on a GPU

On a machine with a GPU and CuPy:

```bash
QHUBSIM_REQUIRE_GPU=1 pytest
```

Every CuPy case then runs on the GPU, and a CuPy that cannot use it fails the run instead of
skipping.

### The examples in the documentation

The README and the pages under `docs/` are Markdown (MyST) that also reads well on GitHub;
`sphinx-build` turns them into the site, whose home page is the English README.
`tests/test_readme_examples.py` runs every fenced example. The first line of a block
selects the mode:

| Block | Marker | Test |
|---|---|---|
| `python` | `# doctest` | runs it on NumPy, and on CuPy where a GPU is usable |
| `python` | `# doctest: any backend` | runs it on the backend `auto` picks and checks the printed output |
| `qasm` | `// doctest` | parses it and runs 100 shots |
| `qasm` | `// doctest: name.qasm` | also saves it under that name for the other examples; `(fails: E_CODE)` after the name means it must fail with that code |
| `console` | none | runs each `$ python -m qhubsim` command on the CPU and compares the output and the exit status with the block |
| `json` | none | compares it with the file the command before it wrote (`…` stands for a timing) |
| any | `# not run`, `// not run` | skips it |

A `python` or `qasm` block without a marker fails the test. `tests/test_docs.py` checks that
every relative link names a file and a heading that exist, and that every file and section an
error hint names exists.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request, on every push to `main` and once a
week. A job starts when the stage before it has passed, and the job `CI` passes only when
all of them did.

| Stage | Job | Action |
|---|---|---|
| 1 | lint | `ruff check`, `mypy --strict`, `interrogate` |
| 2 | test · Python 3.10 + NumPy 1.26 | the fast tests on the oldest versions `pyproject.toml` allows |
| 2 | test · Python 3.11 | the fast tests on the newest NumPy |
| 2 | coverage · Python 3.12 | the fast tests under coverage.py, lines and branches; fails below `fail_under` in `pyproject.toml` |
| 2 | test · Python 3.13 | the whole suite, slow tests included; fails below the test count in `tests/test-floor` |
| 2 | docs | `sphinx-build -W` |
| 3 | package (`package.yml`) | builds the sdist and the wheel, checks what they hold, installs the wheel into a clean environment and runs the documentation and command-line tests against it |

Every job runs directly on GitHub's Ubuntu machine, in no container. The wheel is pure
Python (`py3-none-any`), so one file serves every platform and there is no per-platform
build. The runners have no GPU: each test job checks that the CuPy cases, and only they,
were skipped (`.github/scripts/check_junit.py`). The coverage is therefore that of the NumPy
run. Each job writes what it ran and found to the run's summary page.

The other workflows:

| Workflow | Runs | Action |
|---|---|---|
| `pages.yml` | push to `main` | builds and publishes the site, with the coverage report |
| `selfhosted.yml` | push to `main`, never a pull request | the whole suite on a maintainer's machine, on its GPU when it has one |
| `security.yml` | daily and every pull request | `pip-audit` on the dependencies, `bandit` and CodeQL on the code |
| `gitee.yml` | push to `main`, after a release, by hand | copies `main`, the tags and the releases to the mirror on Gitee |
| `release.yml` | a tag `v<version>` | checks the version, packages as CI does, creates the GitHub release and publishes to PyPI |

## Releasing

1. Set `__version__` in `src/qhubsim/__init__.py` and rename the `Unreleased` section of
   `CHANGELOG.md` to that version.
2. Run the workflow `Release` by hand on the branch: a dry run that checks the version and
   the changelog entry and builds the packages.
3. Merge, then push the tag `v<version>`.

On the tag, `release.yml` checks that the tag names the version, builds and checks the
packages as CI does, and creates the GitHub release with the sdist, the wheel, their SHA-256
sums and the changelog entry. It also uploads both files to PyPI, by trusted publishing,
while the repository variable `PYPI_PUBLISH` is `true`. PyPI never takes a second upload of a
version, so a correction to a release is a new version.

`README.md` is also the project page on PyPI, where relative links do not work: its links and
images are full URLs.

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
- A property is documented once, by its own docstring, not also under `Attributes:`.
- A constant's docstring says what it holds, since the site leaves the value out. Its first
  line has no colon outside a literal: what precedes one is rendered as a type.

ruff enforces the sections (`D`, `D417`, `DOC201`, `DOC402`), and the API reference of the
site is built from them.
