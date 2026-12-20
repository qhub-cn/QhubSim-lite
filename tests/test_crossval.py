# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-validation against reference counts for the circuits of ``tests/fixtures/circuits``.

``tests/golden/<name>.json`` are reference results recorded from an independent
implementation of the same OpenQASM 3 dialect (seed 0, 10 000 shots) for the fixtures
``tests/fixtures/circuits/<name>.qasm``; each golden's ``input_sha256`` pins its fixture. The
RNG streams differ, so the comparison is distributional:

* narrow fixtures: total variation distance ``½ Σ |p − q|`` over the union of keys
  ≤ 0.03, and exact support (QhubSim-lite's keys within the golden's, both within the
  fixture's stated support);
* ``rand12x20`` spreads over ~4096 outcomes, where two correct 10k-shot samples already sit
  ~0.3 apart in full-joint TVD: its per-clbit marginals and nearest-neighbour pair joints
  must agree within 0.03 instead, and the golden counts must fit QhubSim-lite's exact
  distribution (a binned χ² goodness-of-fit at the 99.9 % bound).

Static noisy circuits (the ``batched_trajectory`` route):

* the noisy goldens ``noise_bitflip``, ``noise_depol2``, ``noise_pauli_clifford`` (seed 0,
  40 000 shots, one trajectory per shot): QhubSim-lite in ``per_trajectory`` mode, the same
  shape, within TVD 0.03 and inside the fixture's support; the golden counts also fit the
  exact distribution of ``reference.noisy_distribution`` (a density-matrix walk, χ² at the
  1e-6 bound);
* the noise examples ``tests/fixtures/noise/01…06``: the numbers their README states are the
  exact distribution, and QhubSim-lite's counts fit it — by χ² and per-key 5σ per
  trajectory, and by per-key 5σ (σ of the trajectory average, as in ``test_noisy.py``) or
  TVD in ``average`` mode. ``07`` is dynamic.

Dynamic circuits (the ``shot_branching`` and ``batched_trajectory_dynamic`` routes):

* the goldens ``cond_register``, ``if_else``, ``teleport`` (seed 0, 10 000 shots) and
  ``noise_dynamic`` (40 000 shots): QhubSim-lite within TVD 0.03 and inside the fixture's
  stated support, and every golden fits the exact distribution of
  ``reference.dynamic_distribution`` (χ² at the 1e-6 bound);
* ``tests/fixtures/noise/07_feedback_with_noise.qasm``: the README's counts are its exact
  distribution, and QhubSim-lite's fit them by χ² and per key within 5σ.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from qhubsim import simulate
from qhubsim.backend import Backend
from qhubsim.engine import _averaged_samples_per_trajectory
from qhubsim.qasm3 import parse

from conftest import device_of
from reference import chi2_bound as chi2_bound_tail
from reference import chi2_fit, dynamic_distribution, noisy_distribution

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "circuits"
NOISE_FIXTURES = HERE / "fixtures" / "noise"
GOLDEN = HERE / "golden"
SHOTS = 10_000
SEED = 0
TVD_MAX = 0.03


def _all_same(key: str) -> bool:
    return set(key) <= {"0"} or set(key) <= {"1"}


# name -> (num_clbits, the support every key must lie in)
NARROW: dict[str, tuple[int, Callable[[str], bool]]] = {
    "bell3": (2, lambda k: k in ("00", "11")),
    "ghz10": (10, _all_same),
    "ghz12": (12, _all_same),
    "custom_ghz": (3, _all_same),
    "custom_param": (3, lambda k: k[0] == "0"),      # idle q[2] -> c[2] (leftmost) is 0
}


def golden(name: str) -> dict:
    blob = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    fixture = (FIXTURES / f"{name}.qasm").read_bytes()
    assert blob["input_sha256"] == hashlib.sha256(fixture).hexdigest(), \
        f"golden {name}.json was not made from tests/fixtures/circuits/{name}.qasm"
    assert (blob["seed"], blob["shots"]) == (SEED, SHOTS)
    assert sum(blob["counts"].values()) == SHOTS
    return blob["counts"]


def tvd(a: dict[str, int], b: dict[str, int]) -> float:
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in set(a) | set(b))


def marginals(counts: dict[str, int], width: int) -> np.ndarray:
    """P(clbit m = 1) for every m (clbit 0 is the rightmost character)."""
    total = sum(counts.values())
    p = np.zeros(width)
    for key, n in counts.items():
        for m in range(width):
            p[m] += n * (key[width - 1 - m] == "1")
    return p / total


def pair_joints(counts: dict[str, int], width: int) -> np.ndarray:
    """For each adjacent clbit pair (m, m+1): the 4 cells P(b_{m+1} b_m)."""
    total = sum(counts.values())
    j = np.zeros((width - 1, 4))
    for key, n in counts.items():
        for m in range(width - 1):
            j[m, 2 * (key[width - 2 - m] == "1") + (key[width - 1 - m] == "1")] += n
    return j / total


def chi2_bound(dof: int, z: float = 3.090232) -> float:
    """The 99.9 % quantile of χ²(dof), by the Wilson–Hilferty approximation."""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + z * math.sqrt(a)) ** 3


NARROW_CLIFFORD = ("bell3", "ghz10", "ghz12", "custom_ghz")
"""The narrow fixtures ``auto`` runs on the static tableau (custom_param has an ry)."""


@pytest.mark.parametrize("method", ["statevector", "auto"])
@pytest.mark.parametrize("name", list(NARROW))
def test_narrow_fixture_matches_golden(backend: Backend, precision: str, name: str,
                                       method: str) -> None:
    """QhubSim-lite's counts against the golden's. These goldens are two-key 50/50 distributions
    but for custom_param: they pin the support of h and cx, not gate conventions (the
    convention goldens of test_conventions.py do); ``auto`` runs the Clifford ones on the
    static tableau."""
    width, in_support = NARROW[name]
    want = golden(name)
    res = simulate(FIXTURES / f"{name}.qasm", shots=SHOTS, seed=SEED,
                   device=device_of(backend), precision=precision, method=method)
    got = res.counts
    route = "stabilizer" if method == "auto" and name in NARROW_CLIFFORD else "state_vector"
    assert res.metadata["dispatch_path"] == route
    assert sum(got.values()) == SHOTS
    assert all(len(k) == width for k in got) and all(len(k) == width for k in want)
    assert all(in_support(k) for k in got), f"result keys outside the support: {sorted(got)}"
    assert all(in_support(k) for k in want), f"golden keys outside the support: {sorted(want)}"
    assert set(got) <= set(want)
    d = tvd(got, want)
    assert d <= TVD_MAX, f"{name}: TVD {d:.4f} > {TVD_MAX}"


@pytest.mark.parametrize("name", list(NARROW))
def test_narrow_golden_fits_the_exact_distribution(name: str) -> None:
    """Each golden is a sample of QhubSim-lite's exact |ψ|² (double precision): χ² at the 1e-6
    bound and every key within 5σ, bounds derived from the sample size rather than the
    ad hoc TVD above."""
    width, _ = NARROW[name]
    res = simulate(FIXTURES / f"{name}.qasm", shots=1, device="cpu", precision="double",
                   method="statevector", return_statevector=True)
    p = np.abs(np.asarray(res.statevector)) ** 2
    circuit = parse((FIXTURES / f"{name}.qasm").read_text(encoding="utf-8"))
    from qhubsim.ir import Measure
    reads = {op.clbit: op.qubit for op in circuit.ops if isinstance(op, Measure)}
    exact: dict[str, float] = {}
    for index in np.flatnonzero(p > 1e-15):
        key = "".join("1" if c in reads and (index >> reads[c]) & 1 else "0"
                      for c in range(width - 1, -1, -1))
        exact[key] = exact.get(key, 0.0) + float(p[index])
    want = golden(name)
    check_fit(want, exact, f"golden {name}")
    for key, pk in exact.items():
        f = want.get(key, 0) / SHOTS
        assert abs(f - pk) <= 5 * math.sqrt(pk * (1 - pk) / SHOTS), (key, f, pk)


def test_rand12x20_matches_golden(backend: Backend, precision: str) -> None:
    want = golden("rand12x20")
    res = simulate(FIXTURES / "rand12x20.qasm", shots=SHOTS, seed=SEED,
                   device=device_of(backend), precision=precision)
    got = res.counts
    assert sum(got.values()) == SHOTS and all(len(k) == 12 for k in got)
    dm = np.max(np.abs(marginals(got, 12) - marginals(want, 12)))
    dj = np.max(np.abs(pair_joints(got, 12) - pair_joints(want, 12)))
    assert dm <= TVD_MAX, f"per-clbit marginal max |dP| {dm:.4f} (full TVD {tvd(got, want):.3f})"
    assert dj <= TVD_MAX, f"nearest-neighbour pair-joint max |dP| {dj:.4f}"


def test_rand12x20_golden_fits_exact_distribution(backend: Backend) -> None:
    """The golden counts are a multinomial sample of the reference's |ψ|²; if
    QhubSim-lite's |ψ|² is the same, a χ² over bins of equal-ish expected count (outcomes in
    descending probability, at least 20 expected per bin) passes. A permuted or wrong distribution
    puts the heavy outcomes' counts in the wrong bins."""
    want = golden("rand12x20")
    circuit = parse((FIXTURES / "rand12x20.qasm").read_text(encoding="utf-8"))
    res = simulate(FIXTURES / "rand12x20.qasm", shots=10, device=device_of(backend),
                   precision="double", return_statevector=True)
    p = np.abs(res.statevector) ** 2
    assert abs(p.sum() - 1) < 1e-12
    # measure q -> c: clbit i is qubit i, so the key of basis index j is j in binary.
    observed = np.zeros(1 << circuit.num_qubits)
    for key, n in want.items():
        observed[int(key, 2)] = n
    order = np.argsort(-p, kind="stable")
    exp_sorted, obs_sorted = SHOTS * p[order], observed[order]
    bins_e, bins_o, e, o = [], [], 0.0, 0.0
    for ei, oi in zip(exp_sorted, obs_sorted):
        e, o = e + ei, o + oi
        if e >= 20.0:
            bins_e.append(e)
            bins_o.append(o)
            e = o = 0.0
    bins_e[-1] += e                              # the light tail joins the last bin
    bins_o[-1] += o
    be, bo = np.array(bins_e), np.array(bins_o)
    assert bo.sum() == SHOTS
    chi2 = float(np.sum((bo - be) ** 2 / be))
    dof = len(be) - 1
    assert dof >= 100
    assert chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof > {chi2_bound(dof):.1f}"


# ---------------------------------------------------------------- static noisy circuits

NOISY_SHOTS = 40_000

# name -> the support every key must lie in (c2 is idle in the first two)
NOISY_GOLDEN: dict[str, Callable[[str], bool]] = {
    "noise_bitflip": lambda k: k in ("000", "001"),
    "noise_depol2": lambda k: k[0] == "0",
    "noise_pauli_clifford": lambda k: len(k) == 3,   # every key: no support check
}
"""noise_pauli_clifford's pauli(0.03, 0.03, 0.03) cannot tell p1, p2, p3 apart, and a fit
here detects a channel error of about 8 % relative; the distinct weights and the hand
values of test_conventions.py (pauli_distinct, 100 000 shots) pin them."""


def noisy_golden(name: str) -> dict[str, int]:
    blob = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    fixture = (FIXTURES / f"{name}.qasm").read_bytes()
    assert blob["input_sha256"] == hashlib.sha256(fixture).hexdigest(), \
        f"golden {name}.json was not made from tests/fixtures/circuits/{name}.qasm"
    assert (blob["seed"], blob["shots"]) == (SEED, NOISY_SHOTS)
    assert blob["metadata"]["noise_present"] is True
    assert sum(blob["counts"].values()) == NOISY_SHOTS
    return blob["counts"]


def check_fit(counts: dict[str, int], exact: dict[str, float], what: str) -> None:
    chi2, dof = chi2_fit(counts, exact)
    bound = chi2_bound_tail(max(dof, 1))
    assert chi2 <= bound, f"{what}: χ² {chi2:.1f} over {dof} dof > {bound:.1f}"


@pytest.mark.parametrize("name", list(NOISY_GOLDEN))
def test_noisy_golden_fits_the_exact_distribution(name: str) -> None:
    check_fit(noisy_golden(name), noisy_distribution(parse((FIXTURES / f"{name}.qasm").read_text(
        encoding="utf-8"))), f"golden {name}")


NOISY_ROUTES = {
    "per_trajectory": ({"sampling_mode": "per_trajectory", "method": "statevector"},
                       "batched_trajectory"),
    "tableau": ({"method": "auto"}, "stabilizer"),
}
"""The routes a noisy golden runs on in both precisions: per-trajectory sampling and, these
circuits being Clifford with Pauli noise, the static tableau. Average mode below."""
AVERAGE_TRAJ = 10_000
"""Average mode's trajectories for the noisy goldens (single precision): 1024 draws each, so
a key's spread is that of 10 000 trajectories (TVD about 0.01); its per-row loop is the
costly part on a GPU, so not 40 000 and not twice."""


@pytest.mark.parametrize("route", list(NOISY_ROUTES))
@pytest.mark.parametrize("name", list(NOISY_GOLDEN))
def test_noisy_fixture_matches_golden(backend: Backend, precision: str, name: str,
                                      route: str) -> None:
    want = noisy_golden(name)
    kw, path = NOISY_ROUTES[route]
    res = simulate(FIXTURES / f"{name}.qasm", shots=NOISY_SHOTS, seed=SEED,
                   device=device_of(backend), precision=precision, **kw)
    got = res.counts
    md = res.metadata
    assert md["dispatch_path"] == path
    if route != "tableau":
        assert md["trajectories"] == NOISY_SHOTS
    check_noisy_counts(name, got, want)


@pytest.mark.parametrize("name", list(NOISY_GOLDEN))
def test_noisy_golden_in_average_mode(backend: Backend, name: str) -> None:
    want = noisy_golden(name)
    res = simulate(FIXTURES / f"{name}.qasm", shots=NOISY_SHOTS, seed=SEED,
                   device=device_of(backend), sampling_mode="average", method="statevector",
                   trajectories=AVERAGE_TRAJ)
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory" and md["trajectories"] == AVERAGE_TRAJ
    check_noisy_counts(name, res.counts, want)


def check_noisy_counts(name: str, got: dict[str, int], want: dict[str, int]) -> None:
    in_support = NOISY_GOLDEN[name]
    assert sum(got.values()) == NOISY_SHOTS
    assert all(in_support(k) for k in got), f"result keys outside the support: {sorted(got)}"
    assert all(in_support(k) for k in want), f"golden keys outside the support: {sorted(want)}"
    d = tvd(got, want)
    assert d <= TVD_MAX, f"{name}: TVD {d:.4f} > {TVD_MAX}"


NOISE_EXAMPLES = ["01_bell_depolarizing", "02_readout_bitflip", "03_amplitude_damping_idle",
                  "04_pauli_and_phase_damping", "05_kraus_custom", "06_noisy_layers_nonclifford"]

_PD = (1 - math.sqrt(0.5)) / 2                       # 04: phase_damping(0.5)'s Z weight
README_COUNTS: dict[str, dict[str, float]] = {
    "01_bell_depolarizing": {"00": 0.475, "11": 0.475, "01": 0.025, "10": 0.025},
    "03_amplitude_damping_idle": {"001": 0.7, "000": 0.3},
    "04_pauli_and_phase_damping": {"00": 0.9 * (1 - _PD), "01": 0.1 * (1 - _PD),
                                   "10": 0.9 * _PD, "11": 0.1 * _PD},
    "05_kraus_custom": {"001": 0.7, "000": 0.3},
}
"""The README's expected counts, written out (04: c[0] = 1 at 10 %, c[1] = 1 at
(1 - √0.5)/2 = 14.6 %, independent)."""

TRAJECTORY_Q = {"01_bell_depolarizing": 0.5, "03_amplitude_damping_idle": 1.0,
                "04_pauli_and_phase_damping": 1.0, "05_kraus_custom": 1.0}
"""In these examples every trajectory gives a key probability q or 0 (a Bell state, or a
basis state), which is what the average-mode σ needs (``test_noisy.py``)."""

AV_TRAJ = 4_000
AV_SHOTS = 1_000
"""Shots of an average-mode run checked per key: the rescale's rounding (under 1/shots)
joins the bound."""
AV_SHOTS_TVD = 20_000
"""Shots of an average-mode run checked by TVD over many keys, so that the rounding of each
key to whole shots stays far below the 0.03 bound."""


def example(name: str):
    return parse((NOISE_FIXTURES / f"{name}.qasm").read_text(encoding="utf-8"))


def test_noise_readme_numbers_are_the_exact_distribution() -> None:
    for name, want in README_COUNTS.items():
        exact = noisy_distribution(example(name))
        assert set(exact) == set(want), name
        for key, p in want.items():
            assert exact[key] == pytest.approx(p, abs=1e-12), f"{name} {key}"
    exact = noisy_distribution(example("02_readout_bitflip"))
    ideal = exact["0000"] + exact["1111"]
    assert ideal == pytest.approx(0.95 ** 4 + 0.05 ** 4, abs=1e-12) and round(ideal, 3) == 0.815
    one_off = sum(p for k, p in exact.items() if k.count("1") in (1, 3))
    # the README's 17.1 % is the one-flip term; three flips of the other string add 0.05 %
    assert one_off == pytest.approx(4 * 0.05 * 0.95 ** 3 + 4 * 0.05 ** 3 * 0.95, abs=1e-12)
    assert round(4 * 0.05 * 0.95 ** 3, 3) == 0.171
    assert len(noisy_distribution(example("06_noisy_layers_nonclifford"))) == 64


@pytest.mark.parametrize("name", NOISE_EXAMPLES)
def test_noise_example_per_trajectory(backend: Backend, name: str) -> None:
    exact = noisy_distribution(example(name))
    res = simulate(NOISE_FIXTURES / f"{name}.qasm", shots=NOISY_SHOTS, seed=SEED,
                   device=device_of(backend), sampling_mode="per_trajectory",
                   method="statevector")
    assert res.metadata["dispatch_path"] == "batched_trajectory"
    assert sum(res.counts.values()) == NOISY_SHOTS
    check_fit(res.counts, exact, name)
    for key, p in README_COUNTS.get(name, {}).items():
        f = res.counts.get(key, 0) / NOISY_SHOTS
        assert abs(f - p) <= 5 * math.sqrt(p * (1 - p) / NOISY_SHOTS), f"{name} {key}: {f:.4f}"
    if name == "02_readout_bitflip":
        ideal = (res.counts.get("0000", 0) + res.counts.get("1111", 0)) / NOISY_SHOTS
        p = 0.95 ** 4 + 0.05 ** 4
        assert abs(ideal - p) <= 5 * math.sqrt(p * (1 - p) / NOISY_SHOTS), f"ideal {ideal:.4f}"


@pytest.mark.parametrize("name", NOISE_EXAMPLES)
def test_noise_example_average(backend: Backend, name: str) -> None:
    exact = noisy_distribution(example(name))
    q = TRAJECTORY_Q.get(name)
    shots = AV_SHOTS if q is not None else AV_SHOTS_TVD
    res = simulate(NOISE_FIXTURES / f"{name}.qasm", shots=shots, seed=SEED,
                   device=device_of(backend), trajectories=AV_TRAJ, method="statevector")
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory" and md["trajectories"] == AV_TRAJ
    assert md["sampling_mode"] == "average" and sum(res.counts.values()) == shots
    assert set(res.counts) <= set(exact)
    if q is None:      # many keys, no simple per-trajectory form: the averaged TVD
        d = tvd(res.counts, exact)
        assert d <= TVD_MAX, f"{name}: TVD {d:.4f} > {TVD_MAX}"
        return
    for key, p in README_COUNTS[name].items():
        m = _averaged_samples_per_trajectory(AV_SHOTS, AV_TRAJ)      # draws per trajectory
        var = (q * p - p * p) / AV_TRAJ + p * (1 - q) / (AV_TRAJ * m)
        f = res.counts.get(key, 0) / AV_SHOTS
        bound = 5 * math.sqrt(var) + 1 / AV_SHOTS
        assert abs(f - p) <= bound, f"{name} {key}: {f:.4f}, expected {p:.4f} ± {bound:.4f}"


# ---------------------------------------------------------------- dynamic circuits

# name -> (route, shots, the support every key must lie in); key = c2 c1 c0
DYNAMIC_GOLDEN: dict[str, tuple[str, int, Callable[[str], bool]]] = {
    "cond_register": ("shot_branching", SHOTS, lambda k: k == "110"),
    "if_else": ("shot_branching", SHOTS, lambda k: k in ("011", "100")),
    "teleport": ("shot_branching", SHOTS, lambda k: k[0] == "1"),
    "noise_dynamic": ("batched_trajectory_dynamic", NOISY_SHOTS,
                      lambda k: k in ("000", "001", "011")),
}


def dynamic_golden(name: str) -> dict[str, int]:
    route, shots, _ = DYNAMIC_GOLDEN[name]
    blob = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    fixture = (FIXTURES / f"{name}.qasm").read_bytes()
    assert blob["input_sha256"] == hashlib.sha256(fixture).hexdigest(), \
        f"golden {name}.json was not made from tests/fixtures/circuits/{name}.qasm"
    assert (blob["seed"], blob["shots"]) == (SEED, shots)
    assert blob["metadata"]["noise_present"] is (route == "batched_trajectory_dynamic")
    assert sum(blob["counts"].values()) == shots
    return blob["counts"]


@pytest.mark.parametrize("name", list(DYNAMIC_GOLDEN))
def test_dynamic_golden_fits_the_exact_distribution(name: str) -> None:
    exact = dynamic_distribution(parse((FIXTURES / f"{name}.qasm").read_text(encoding="utf-8")))
    check_fit(dynamic_golden(name), exact, f"golden {name}")


@pytest.mark.parametrize("method", ["statevector", "auto"])
@pytest.mark.parametrize("name", list(DYNAMIC_GOLDEN))
def test_dynamic_fixture_matches_golden(backend: Backend, precision: str, name: str,
                                        method: str) -> None:
    """``statevector``: the route of DYNAMIC_GOLDEN; ``auto``: the dynamic tableau for the
    three Clifford fixtures, the same route otherwise."""
    route, shots, in_support = DYNAMIC_GOLDEN[name]
    if method == "auto" and route == "shot_branching":
        route = "stabilizer_dynamic"
    want = dynamic_golden(name)
    res = simulate(FIXTURES / f"{name}.qasm", shots=shots, seed=SEED,
                   device=device_of(backend), precision=precision, method=method)
    got = res.counts
    md = res.metadata
    assert md["dispatch_path"] == route and md["trajectories"] == shots
    assert sum(got.values()) == shots
    assert all(in_support(k) for k in got), f"result keys outside the support: {sorted(got)}"
    assert all(in_support(k) for k in want), f"golden keys outside the support: {sorted(want)}"
    d = tvd(got, want)
    assert d <= TVD_MAX, f"{name}: TVD {d:.4f} > {TVD_MAX}"


FEEDBACK_EXAMPLE = "07_feedback_with_noise"
FEEDBACK_COUNTS = {"000": 0.5, "011": 0.4, "001": 0.1}
"""The README's expected counts of the dynamic example."""


def test_feedback_example_readme_numbers_are_the_exact_distribution() -> None:
    exact = dynamic_distribution(example(FEEDBACK_EXAMPLE))
    assert set(exact) == set(FEEDBACK_COUNTS)
    for key, p in FEEDBACK_COUNTS.items():
        assert exact[key] == pytest.approx(p, abs=1e-12), key


def test_feedback_example(backend: Backend, precision: str) -> None:
    res = simulate(NOISE_FIXTURES / f"{FEEDBACK_EXAMPLE}.qasm", shots=NOISY_SHOTS, seed=SEED,
                   device=device_of(backend), precision=precision)
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory_dynamic"
    assert md["trajectories"] == NOISY_SHOTS and sum(res.counts.values()) == NOISY_SHOTS
    check_fit(res.counts, FEEDBACK_COUNTS, FEEDBACK_EXAMPLE)
    for key, p in FEEDBACK_COUNTS.items():
        f = res.counts.get(key, 0) / NOISY_SHOTS
        assert abs(f - p) <= 5 * math.sqrt(p * (1 - p) / NOISY_SHOTS), f"{key}: {f:.4f}"
