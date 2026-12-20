# SPDX-License-Identifier: AGPL-3.0-or-later
"""External pins of the gate, modifier, phase and channel conventions.

``tests/reference.py`` takes every gate matrix and every channel operator from the package
itself, so on its own it cannot catch a convention both share. These checks compare with
two outside sources instead:

* ``tests/golden/conventions/<name>.json``: reference results recorded from an independent
  implementation of the same dialect (a state-vector, tableau or density-matrix run; seed 0,
  100 000 shots, double precision) for the circuits of ``tests/fixtures/conventions/``;
  ``MANIFEST.json`` there records each run's circuit, its SHA-256 and its settings. Every
  built-in gate, every modifier (chains and fractional powers included), ``cu`` with γ,
  ``gphase`` in bodies under ``ctrl``, broadcasting and register conditions, a Clifford
  circuit (a tableau run), a ``pauli`` with distinct weights, stacked channels that do not
  commute and a damped measure, and two density-matrix runs. The circuits start from a
  product of rotations, so their outputs are not symmetric and their amplitudes carry the
  conventions into the counts. A golden must fit the exact distribution QhubSim-lite
  computes (χ² at the 1e-6 bound, and every key within 5σ), and the same check must reject
  the distributions of the plausible wrong conventions (every matrix transposed; every
  gate's operand order reversed), so it has the power to see one. Where the expected
  distribution is known in closed form (the pauli and stacked channels), it is written out
  here, not taken from ``make_channel``.
* ``tests/fixtures/conventions/qiskit_statevectors.json``: Qiskit's state vectors of the
  noiseless static circuits (``tests/tools/gen_qiskit_statevectors.py``, run with the
  goldens), compared with QhubSim-lite's, global phase included, to 1e-12: this pins phases
  and complex conjugation, which counts cannot see.

The goldens also run through QhubSim-lite's static ``stabilizer``, ``density_matrix``,
``batched_trajectory`` (both sampling modes) and the dynamic routes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qhubsim import simulate
from qhubsim.backend import Backend
from qhubsim.ir import Gate, Measure
from qhubsim.qasm3 import parse

from conftest import device_of
from reference import (
    apply_ref,
    chi2_bound,
    chi2_fit,
    dynamic_distribution,
    noisy_distribution,
    two_sample_chi2,
)

HERE = Path(__file__).parent
CIRCUITS = HERE / "fixtures" / "conventions"
GOLDEN = HERE / "golden" / "conventions"
SHOTS = 100_000

STATIC_NOISELESS = ["gates1q", "gates2q", "modifiers", "gphase_bodies", "clifford6"]
GOLDENS = {          # golden -> its circuit file and the route the reference recorded
    "gates1q": ("gates1q.qasm", "state_vector"),
    "gates2q": ("gates2q.qasm", "state_vector"),
    "modifiers": ("modifiers.qasm", "state_vector"),
    "gphase_bodies": ("gphase_bodies.qasm", "state_vector"),
    "broadcast_cond": ("broadcast_cond.qasm", None),          # a dynamic state-vector route
    "clifford6": ("clifford6.qasm", "stabilizer"),
    "pauli_distinct": ("pauli_distinct.qasm", "stabilizer"),
    "stack_order": ("stack_order.qasm", None),                # a trajectory route
    "noisy_mix": ("noisy_mix.qasm", None),
    "noisy_mix_dm": ("noisy_mix.qasm", "density_matrix"),
    "noise06_dm": ("../noise/06_noisy_layers_nonclifford.qasm", "density_matrix"),
}


def circuit_text(name: str) -> str:
    return (CIRCUITS / GOLDENS[name][0]).read_text(encoding="utf-8")


def golden(name: str) -> dict[str, int]:
    """A golden's counts, after checking it is the recorded run of its circuit."""
    blob = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256((CIRCUITS / GOLDENS[name][0]).read_bytes()).hexdigest()
    assert blob["input_sha256"] == sha, f"golden {name}.json is not of {GOLDENS[name][0]}"
    assert (blob["status"], blob["seed"], blob["shots"]) == ("ok", 0, SHOTS)
    route = blob["metadata"]["dispatch_path"]
    want = GOLDENS[name][1]
    if want is not None:
        assert route == want, f"{name}: reference route {route}"
    else:
        assert route not in ("stabilizer", "stabilizer_dynamic"), f"{name}: reference route {route}"
    assert sum(blob["counts"].values()) == SHOTS
    return blob["counts"]


def check_fit(counts: dict[str, int], probs: dict[str, float], what: str) -> None:
    """χ² at the 1e-6 bound, and every key of ``probs`` above 1e-9 within 5σ."""
    chi2, dof = chi2_fit(counts, probs)
    bound = chi2_bound(max(dof, 1))
    assert chi2 <= bound, f"{what}: χ² {chi2:.1f} over {dof} dof > {bound:.1f}"
    total = sum(counts.values())
    for key, p in probs.items():
        if p > 1e-9:
            f = counts.get(key, 0) / total
            sd = math.sqrt(p * (1 - p) / total)
            assert abs(f - p) <= 5 * sd + 1e-12, f"{what}: key {key} {f:.5f}, exact {p:.5f}"


def rejects(counts: dict[str, int], probs: dict[str, float]) -> bool:
    """True when the χ² test of :func:`check_fit` refuses ``counts`` against ``probs``
    (keys outside the support refuse it too)."""
    if set(counts) - {k for k, p in probs.items() if p > 0}:
        return True
    chi2, dof = chi2_fit(counts, probs)
    return chi2 > chi2_bound(max(dof, 1))


def keyed(probs: np.ndarray, circuit) -> dict[str, float]:
    """A state's outcome distribution as counts keys (clbit 0 rightmost) from its
    measures (each clbit written once, as in these static circuits)."""
    width = circuit.num_clbits
    reads = {op.clbit: op.qubit for op in circuit.ops if isinstance(op, Measure)}
    out: dict[str, float] = {}
    for index in np.flatnonzero(probs > 1e-15):
        bits = ["0"] * width
        for c, q in reads.items():
            bits[width - 1 - c] = "1" if (index >> q) & 1 else "0"
        key = "".join(bits)
        out[key] = out.get(key, 0.0) + float(probs[index])
    return out


def exact(name: str, backend: Backend) -> dict[str, float]:
    """QhubSim-lite's exact distribution of a static noiseless circuit: its double-precision
    state vector on ``backend``."""
    text = circuit_text(name)
    res = simulate(text, shots=1, device=device_of(backend), method="statevector",
                   precision="double", return_statevector=True)
    psi = np.asarray(res.statevector)
    assert abs(float(np.sum(np.abs(psi) ** 2)) - 1) < 1e-12
    return keyed(np.abs(psi) ** 2, parse(text))


def perturbed(name: str, how: str) -> dict[str, float]:
    """The distribution under a wrong convention: every gate matrix transposed, or every
    gate's operands in reverse order (the reference's own walk)."""
    circuit = parse(circuit_text(name))
    n = circuit.num_qubits
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1
    for op in circuit.ops:
        if isinstance(op, Gate):
            m, qs = op.matrix, list(op.qubits)
            if how == "transpose":
                m = m.T
            else:
                qs = qs[::-1]
            psi = apply_ref(psi, m, qs, n)
    return keyed(np.abs(psi) ** 2, circuit)


# ---------------------------------------------------------------- the goldens themselves

def test_every_golden_is_present_and_recorded() -> None:
    manifest = json.loads((GOLDEN / "MANIFEST.json").read_text(encoding="utf-8"))
    recorded = {r["golden"]: r for r in manifest["runs"]}
    assert set(recorded) == {f"{name}.json" for name in GOLDENS}
    for name in GOLDENS:
        run = recorded[f"{name}.json"]
        assert run["input_sha256"] == hashlib.sha256(
            (CIRCUITS / GOLDENS[name][0]).read_bytes()).hexdigest()
        assert (run["seed"], run["shots"]) == (0, SHOTS)
        blob = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
        assert blob["reference_run"] == manifest["reference_run"]
        golden(name)


@pytest.mark.parametrize("name", STATIC_NOISELESS)
def test_static_golden_fits_the_exact_distribution(backend: Backend, name: str) -> None:
    check_fit(golden(name), exact(name, backend), f"golden {name}")


@pytest.mark.parametrize("how", ["transpose", "reversed operands"])
@pytest.mark.parametrize("name", ["gates1q", "gates2q", "modifiers", "gphase_bodies"])
def test_the_fit_rejects_a_wrong_convention(name: str, how: str) -> None:
    """The check above has power: the wrong conventions' distributions fail it."""
    assert rejects(golden(name), perturbed(name, how)), f"{name}: {how} not rejected"


def test_broadcast_and_conditions_golden(backend: Backend) -> None:
    """The dynamic golden fits the exact distribution of the IfElse tree, and QhubSim-lite's
    own dynamic run of it agrees with the golden counts (two-sample χ²)."""
    text = circuit_text("broadcast_cond")
    want = golden("broadcast_cond")
    check_fit(want, dynamic_distribution(parse(text)), "golden broadcast_cond")
    res = simulate(text, shots=SHOTS, seed=1, device=device_of(backend), precision="double")
    assert res.metadata["dispatch_path"] in ("shot_branching", "batched_trajectory_dynamic")
    chi2, dof = two_sample_chi2(res.counts, want)
    assert chi2 <= chi2_bound(max(dof, 1)), f"two-sample χ² {chi2:.1f} over {dof} dof"


def test_clifford_golden_on_the_tableau() -> None:
    """The golden's tableau counts against QhubSim-lite's static tableau (route
    stabilizer)."""
    want = golden("clifford6")
    res = simulate(circuit_text("clifford6"), shots=SHOTS, seed=1, device="cpu")
    assert res.metadata["dispatch_path"] == "stabilizer"
    assert set(res.counts) == set(want)
    chi2, dof = two_sample_chi2(res.counts, want)
    assert chi2 <= chi2_bound(max(dof, 1)), f"two-sample χ² {chi2:.1f} over {dof} dof"


# ---------------------------------------------------------------- channels, by hand

def product(marginals: list[float]) -> dict[str, float]:
    """Independent clbits: P(clbit i = 1) = marginals[i]; keys clbit 0 rightmost."""
    n = len(marginals)
    out = {}
    for index in range(1 << n):
        p = 1.0
        for i, m in enumerate(marginals):
            p *= m if (index >> i) & 1 else 1 - m
        out[format(index, f"0{n}b")] = p
    return out


P1, P2, P3 = 0.02, 0.05, 0.11
PAULI = product([P1 + P2, P2 + P3, P1 + P3])
"""pauli(p1, p2, p3) on |0>, |+>, |+i>, each read in its basis: X and Y flip |0>, Y and Z
flip |+>, X and Z flip |+i>."""
STACK = product([0.3, 0.15, 0.6])
"""From |0>: damping(0.5) then bit_flip(0.3) is 0.3, bit_flip then damping 0.15; from |1>,
damping(0.4) on the measure, before the readout, leaves 0.6."""


def test_pauli_golden_fits_the_hand_distribution_and_not_a_permutation() -> None:
    want = golden("pauli_distinct")
    check_fit(want, PAULI, "golden pauli_distinct")
    for perm in ((P3, P2, P1), (P2, P1, P3), (P1, P3, P2)):
        a, b, c = perm
        assert rejects(want, product([a + b, b + c, a + c])), perm


@pytest.mark.parametrize("route", ["stabilizer", "per_trajectory", "density_matrix"])
def test_pauli_distinct_on_every_route(backend: Backend, route: str) -> None:
    kw = {"stabilizer": {"method": "auto"},
          "per_trajectory": {"method": "statevector", "sampling_mode": "per_trajectory"},
          "density_matrix": {"method": "density_matrix"}}[route]
    res = simulate(circuit_text("pauli_distinct"), shots=SHOTS, seed=2,
                   device=device_of(backend), **kw)
    assert res.metadata["dispatch_path"] == {"per_trajectory": "batched_trajectory"}.get(route,
                                                                                         route)
    check_fit(res.counts, PAULI, f"run {route}")


def test_stack_order_golden_fits_the_hand_distribution() -> None:
    """The golden's counts show stacked channels applied in the order written and a
    measure's channel applied before the readout; the other readings are rejected."""
    want = golden("stack_order")
    check_fit(want, STACK, "golden stack_order")
    assert rejects(want, product([0.15, 0.3, 0.6]))      # each stack reversed
    assert rejects(want, product([0.3, 0.15, 1.0]))      # damping after the readout


@pytest.mark.parametrize("route", ["per_trajectory", "average", "density_matrix"])
def test_stack_order_on_every_static_route(backend: Backend, precision: str,
                                           route: str) -> None:
    """QhubSim-lite's static noisy routes against the hand values (and so the golden). In average
    mode every trajectory ends in a basis state, so a key's frequency is a binomial over
    the trajectories: 5σ of 20 000 of them (4000 on CuPy, whose per-row loop costs more),
    plus the rescale's rounding; either way far from the reversed stacks' values."""
    text = circuit_text("stack_order")
    if route == "density_matrix":
        res = simulate(text, shots=SHOTS, seed=3, device=device_of(backend),
                       precision=precision, method="density_matrix")
        assert res.metadata["dispatch_path"] == "density_matrix"
        check_fit(res.counts, STACK, "run density_matrix")
        return
    traj = 20_000 if backend.name == "numpy" or route == "per_trajectory" else 4_000
    res = simulate(text, shots=SHOTS, seed=3, device=device_of(backend), precision=precision,
                   method="statevector", sampling_mode=route, trajectories=traj)
    assert res.metadata["dispatch_path"] == "batched_trajectory"
    if route == "per_trajectory":
        check_fit(res.counts, STACK, "run per_trajectory")
        return
    assert res.metadata["trajectories"] == traj
    for key, p in STACK.items():
        f = res.counts.get(key, 0) / SHOTS
        bound = 5 * math.sqrt(p * (1 - p) / traj) + 1 / SHOTS
        assert abs(f - p) <= bound, f"average: key {key} {f:.5f}, exact {p:.5f} ± {bound:.5f}"


STACK_DYNAMIC = (
    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nbit[3] c;\n'
    "@noise.amplitude_damping(0.5) @noise.bit_flip(0.3) id q[0];\n"
    "c[0] = measure q[0];\n"
    "if (c[0]) x q[1];\n"
    "@noise.bit_flip(0.3) @noise.amplitude_damping(0.5) id q[1];\n"
    "c[1] = measure q[1];\n"
    "x q[2];\n"
    "@noise.amplitude_damping(0.4) measure q[2] -> c[2];\n"
    "x q[2];\n")


def _stack_dynamic(first_flip: float, second_flip: tuple[float, float],
                   damped_measure: float) -> dict[str, float]:
    """P(c[0] = 1) = first_flip; then q[1] is |1> where c[0] is 1, |0> elsewhere, and goes
    through the stack: from |0> P(1) = second_flip[0], from |1> second_flip[1]; c[2], the
    damped measure of a |1> that is used again, reads 1 with damped_measure."""
    p0 = first_flip
    from_zero, from_one = second_flip
    two = {"00": (1 - p0) * (1 - from_zero), "10": (1 - p0) * from_zero,
           "01": p0 * (1 - from_one), "11": p0 * from_one}
    return {b + k: (damped_measure if b == "1" else 1 - damped_measure) * v
            for b in "01" for k, v in two.items()}


def test_stacked_channels_on_the_dynamic_route(backend: Backend) -> None:
    """batched_trajectory_dynamic: written order, by hand. q[0]: damping then flip, 0.3.
    q[1] (flip then damping): from |0> 0.3 * 0.5 = 0.15; from |1> 0.7 * 0.5 = 0.35. The
    reversed stacks would give q[0] 0.15 and q[1] 0.3 / 0.5. q[2]: |1>, damping(0.4) on a
    measure whose qubit is used again: before the readout, 0.6 (after it, 1.0)."""
    res = simulate(STACK_DYNAMIC, shots=SHOTS, seed=4, device=device_of(backend))
    assert res.metadata["dispatch_path"] == "batched_trajectory_dynamic"
    check_fit(res.counts, _stack_dynamic(0.3, (0.15, 0.35), 0.6),
              "run batched_trajectory_dynamic")
    assert rejects(res.counts, _stack_dynamic(0.15, (0.3, 0.5), 0.6))
    assert rejects(res.counts, _stack_dynamic(0.3, (0.15, 0.35), 1.0))


def test_noisy_mix_goldens_fit_the_exact_distribution() -> None:
    """The golden trajectory counts (one trajectory per shot) and density-matrix counts,
    against the exact distribution of ``reference.noisy_distribution``'s density-matrix
    walk."""
    probs = noisy_distribution(parse(circuit_text("noisy_mix")))
    check_fit(golden("noisy_mix"), probs, "golden noisy_mix")
    check_fit(golden("noisy_mix_dm"), probs, "golden noisy_mix_dm")


@pytest.mark.parametrize("name,mode", [("noisy_mix", "per_trajectory"),
                                       ("noisy_mix_dm", "density_matrix"),
                                       ("noise06_dm", "density_matrix")])
def test_noisy_goldens_against_qhubsim(backend: Backend, name: str, mode: str) -> None:
    """QhubSim-lite's per-trajectory and density-matrix runs against the golden counts."""
    text = circuit_text(name)
    kw = ({"method": "density_matrix"} if mode == "density_matrix"
          else {"method": "statevector", "sampling_mode": "per_trajectory"})
    res = simulate(text, shots=SHOTS, seed=5, device=device_of(backend), precision="double",
                   **kw)
    want = golden(name)
    chi2, dof = two_sample_chi2(res.counts, want)
    assert chi2 <= chi2_bound(max(dof, 1)), f"{name}: two-sample χ² {chi2:.1f} over {dof} dof"
    if name == "noise06_dm":
        check_fit(want, noisy_distribution(parse(text)), "golden noise06_dm")


# ---------------------------------------------------------------- Qiskit state vectors

QISKIT = json.loads((CIRCUITS / "qiskit_statevectors.json").read_text(encoding="utf-8"))
QISKIT_VECTORS = sorted(n for n, v in QISKIT["circuits"].items() if "statevector" in v)


def test_qiskit_vectors_are_present() -> None:
    """Every static noiseless circuit has Qiskit's vector, none refused (a refusal would be
    listed with its reason), made from the circuit file as it is now (its SHA-256) in the
    run that made the goldens."""
    assert set(QISKIT["circuits"]) == set(STATIC_NOISELESS)
    refused = {n: v["error"] for n, v in QISKIT["circuits"].items() if "error" in v}
    assert not refused and set(QISKIT_VECTORS) == set(STATIC_NOISELESS), refused
    manifest = json.loads((GOLDEN / "MANIFEST.json").read_text(encoding="utf-8"))
    assert QISKIT["reference_run"] == manifest["reference_run"], QISKIT["reference_run"]
    for name, entry in QISKIT["circuits"].items():
        # the circuit's path when the vectors were made; the SHA-256 pins the file
        assert entry["input"].endswith(f"tests/fixtures/conventions/{name}.qasm"), entry["input"]
        sha = hashlib.sha256((CIRCUITS / f"{name}.qasm").read_bytes()).hexdigest()
        assert entry["input_sha256"] == sha, f"Qiskit's {name} vector is not of {name}.qasm"


@pytest.mark.parametrize("name", QISKIT_VECTORS)
def test_state_vector_equals_qiskit(backend: Backend, name: str) -> None:
    """Amplitudes and global phase: a conjugated or transposed matrix, a different rz or u
    phase convention or a lost body gphase all change the vector."""
    entry = QISKIT["circuits"][name]
    want = np.array([complex(re, im) for re, im in entry["statevector"]])
    text = "\n".join(ln for ln in circuit_text(name).splitlines() if "measure" not in ln) + "\n"
    res = simulate(text, device=device_of(backend), method="statevector", precision="double",
                   return_statevector=True)
    got = np.asarray(res.statevector)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
