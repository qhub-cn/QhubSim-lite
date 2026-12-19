# Testing QhubSim-lite

## Running the suite

From the root of a clone:

```bash
pip install -e ".[test]"
pytest                      # everything
pytest -m "not slow"        # without the large sampling and wall-clock tests
```

Every array test runs on four backends: `numpy`, `numpy-pieces` (the thread pool cutting
small states into pieces), `cupy`, and `cupy-arrays` (the device kernels switched off). The
CuPy cases are skipped when CuPy cannot use a GPU.

The suite holds unit tests of the parser, gates, channels, fusion, kernels and sampler,
property tests on random circuits against a brute-force reference, statistical bounds, and
cross-validation against recorded reference counts and Qiskit's state vectors.
`tests/test_promises.py` has one test per documented statement that no other test covers.

## The examples in the documentation

`tests/test_readme_examples.py` runs every fenced example of the README and of `docs/*.md`.
The first line of a block says how:

| Block | Marker | What the test does |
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

`.github/workflows/ci.yml` runs on every pull request and every push to `main`, and once a
week:

- **lint:** `ruff check`, `mypy --strict` and `interrogate` ([contributing.md](contributing.md));
- **docs:** `sphinx-build -W`;
- **tests:** the suite on NumPy, on Python 3.10 with NumPy 1.26 and on Python 3.11 to 3.13
  with the newest NumPy; the slow tests run on the Python 3.13 job. The runners have no GPU,
  and each job checks that the CuPy cases, and only they, were skipped
  (`.github/scripts/check_junit.py`);
- **package:** builds the sdist and the wheel, checks them, and runs the documentation and
  command-line tests against the installed wheel.

On a push to `main`, `pages.yml` builds the site and `selfhosted.yml` runs the whole suite
on a maintainer's machine, on its GPU when it has one. `release.yml` runs on a tag
`v<version>` and creates the GitHub release from the checked sdist and wheel.

## Testing on a GPU

On a machine with a GPU and CuPy ([install.md](install.md)):

```bash
QHUBSIM_REQUIRE_GPU=1 pytest
```

Every CuPy case then runs on the GPU, and a CuPy that cannot use it fails the run instead of
skipping. The suite passes this way on the platforms of
[install.md](install.md#tested-platforms).
