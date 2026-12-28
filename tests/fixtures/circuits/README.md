# Reference circuits

Thirteen small circuits with recorded reference counts. `tests/test_crossval.py` compares
QhubSim-lite's counts with them, and other tests use the circuits as ready-made inputs.

- `tests/fixtures/circuits/<name>.qasm` are the circuits.
- `tests/golden/<name>.json` are the reference results for them, recorded once from an
  independent reference simulator of the same dialect (seed 0; 10 000 shots, 40 000 for the
  noisy ones). Each holds the
  SHA-256 of its circuit (`input_sha256`), which the tests check against the file here, so a
  circuit cannot change without its reference.

The convention circuits of `tests/fixtures/conventions/` have their references in
`tests/golden/conventions/`; `MANIFEST.json` there lists the settings of each run.
