# Testing QhubSim-lite

How to run the test suite, what it checks, how the examples of the documentation are run,
what continuous integration runs on GitHub, and how to run the GPU cases.

## Running the suite

From the root of a clone:

```bash
pip install -e ".[test]"
pytest
```

- Every array test runs four times: `numpy`, `numpy-pieces` (the thread pool cutting the
  small states of the tests into pieces, as it does a large state), `cupy`, and `cupy-arrays`
  (the device kernels switched off, so the array code runs on the GPU). The `cupy` cases
  are skipped when CuPy cannot use a GPU; set `QHUBSIM_REQUIRE_GPU=1` to make them fail
  instead, so that a broken GPU install cannot pass as skips.
- `pytest -m "not slow"` leaves out the tests marked slow: the single-precision
  sampler tail case (2^26 entries and 10^7 samples, about 1 GiB), the bias detectors of
  `tests/test_bias.py` (10^6 to 10^7 samples each) and the tableau routes' wall-clock bounds
  (a 2000-qubit static circuit, the dynamic route at 50 and 1000 qubits).

## What the tests pin

[Design notes, "Testing"](design.md#testing) describes the layers: unit tests of the parser,
gates, channels, fusion, kernels and sampler; property tests on random circuits against a
brute-force reference; statistical bounds and bias detectors; and cross-validation against
reference counts recorded from an independent reference simulator, and Qiskit's state vectors.
`tests/test_promises.py` holds one test per documented statement that no other test covers.
The documentation itself is checked:

- `tests/test_readme_examples.py` runs the examples of the README and of every `docs/*.md`
  file ([below](#the-examples-in-the-documentation));
- `tests/test_docs.py` checks that every relative link of the README, `docs/`, `CHANGELOG.md`
  and the fixture READMEs names a file that exists, and an anchor that is a
  heading there, and that every file an error hint names exists and has the section the hint
  names.

## The examples in the documentation

`tests/test_readme_examples.py` runs the fenced examples of `README.md` and of every
`docs/*.md` file, each marked on its first line:

- a `python` block starting `# doctest` runs on NumPy, and again on CuPy when `auto` picks it
  (on a GPU lane; skipped elsewhere); `# doctest: any backend` (the README's install check)
  runs on the backend `auto` picks, its printed output checked;
- a `qasm` block starting `// doctest` is parsed and run for 100 shots; `// doctest: name.qasm`
  also saves it under that name, for the other examples of every file to read, and
  `(fails: E_CODE)` after the name means it must fail with that code instead. The marker stays
  the first line of the saved file, so the line numbers of an error location count it;
- each `python -m qhubsim` command of a `console` block runs on the CPU (`--device cpu`
  is added when it names no device); its output must equal the lines shown under it, and its
  exit status that of the error block shown, else 0. Each `json` block is compared with the
  file the command before it, in the same document, wrote (`…` stands for a timing).

A block that is not to be run starts with `# not run` (or `// not run` in OpenQASM). A
`python` or `qasm` block with neither marker fails the test. A `console` block needs no
marker: unless its first line is `# not run` it is run, and it fails the test unless it starts
with a `$ ` line and every `$ ` line is a `python -m qhubsim` command. A `# not run`
console block between a command and a JSON block leaves the JSON block nothing to compare
with, and it fails the test.

## Continuous integration

GitHub Actions runs `.github/workflows/ci.yml` on every pull request and every push to `main`:

- **lint:** `ruff check`, `mypy --strict` and `interrogate` (every function has a docstring)
  with the configuration in `pyproject.toml` ([contributing.md](contributing.md));
- **docs:** `sphinx-build -W`, which fails on a broken link or an unresolved
  reference in the API pages;
- **tests:** the suite on NumPy, on Python 3.10 with the oldest supported NumPy (1.26) and
  on Python 3.11, 3.12 and 3.13 with the newest; the slow tests run on the Python 3.13 job
  only. The workflow also runs once a week, so that a new NumPy or pytest that breaks the
  suite shows up without a push. GitHub's runners have no GPU, so the CuPy cases must show
  up as skips for that reason rather than vanish from the count: each job reads pytest's
  JUnit report (`.github/scripts/check_junit.py`) and checks that every skipped test is a
  CuPy case skipped because no GPU is usable, that there are as many of them as the suite
  holds (741, 729 outside the slow tests), and, on the whole-suite job, that at least the
  test count of `tests/test-floor` ran;
- **package:** builds the sdist and the wheel, runs `twine check`, checks the files each one
  holds (`.github/scripts/check_dist.py`), installs the wheel into a clean virtual environment,
  runs `qhubsim --help` and a small circuit from there, and runs the tests of the
  documentation and of the command line against the installed wheel. The two files are kept
  as the run's artifacts.

Two more workflows run on a push to `main`:

- `.github/workflows/pages.yml` builds the site and, once the repository is public, deploys
  it to GitHub Pages;
- `.github/workflows/selfhosted.yml` runs the whole suite on one of the maintainers' own
  machines, on its GPU when it has one. It never runs for a pull request.

`.github/workflows/release.yml` runs on a tag `v<version>`: it checks that the tag names
`qhubsim.__version__`, builds and checks the two files as above, and creates the GitHub
release with them, their SHA-256 sums and the tag's entry of `CHANGELOG.md` as the notes.
Started by hand (`workflow_dispatch`) on a branch, it is a dry run: the same checks for
`v<version>`, and no release.

## Testing on a GPU

On a machine with a GPU and CuPy installed ([install.md](install.md)), run the suite with
`QHUBSIM_REQUIRE_GPU=1`:

```bash
QHUBSIM_REQUIRE_GPU=1 pytest
```

Every CuPy case then runs on the GPU, and a CuPy that cannot use it fails the run instead of
skipping. The whole suite passes this way on an NVIDIA GH200 (cupy-cuda13x
14.2.0 on CUDA 13.1, and cupy-cuda12x 13.6.0 on CUDA 12.9) and on an AMD MI250X (amd-cupy
13.5.1 on ROCm 7.0.2); [install.md](install.md#tested-platforms) lists the versions.
