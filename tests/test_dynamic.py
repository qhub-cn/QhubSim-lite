# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dynamic circuits: ``shot_branching`` (noiseless) and ``batched_trajectory_dynamic``
(with ``@noise``).

Statistics. Every run fixes its seed. On both routes the counts are a multinomial sample of
the circuit's outcome distribution: shot branching splits a row's shots binomially at each
measurement and samples each final row ``shots[r]`` times, which composes to a multinomial
over the outcome histories, and the noisy route runs one independent trajectory per shot.
So a key of probability p over S shots has frequency variance p (1 - p) / S, and each
frequency is checked within 5σ of its exact value (a correct engine fails one check with
probability about 6e-7; a test's checks together stay below 1e-5). Whole distributions use
the χ² fit of ``reference.chi2_fit`` at its 1e-6 bound against
``reference.dynamic_distribution``, a density-matrix walk of the op tree that follows every
measurement and reset outcome (independent of the engine's flat program). Deterministic
outcomes are checked key by key.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable

import numpy as np
import pytest

import qhubsim.dynamic as dynamic_mod
import qhubsim.engine as engine_mod
from qhubsim import simulate
from qhubsim.backend import Backend
from qhubsim.dynamic import _Defer, _lower, _Measure, _Reset
from qhubsim.errors import EngineError, ResourceError
from qhubsim.qasm3 import parse
from qhubsim.result import Result
from qhubsim.state import StateBatch

from conftest import device_of
from memtrack import device_of_size, peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import chi2_bound, chi2_fit, dynamic_distribution

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
SHOTS = 20_000
ROUTES = ("shot_branching", "batched_trajectory_dynamic")


def run_dyn(text: str, backend: Backend, route: str = "shot_branching", **kw) -> Result:
    """``simulate`` on ``backend``, checking the route, the counts' sum, keys and order.
    ``method="statevector"`` unless given: ``auto`` runs a Clifford circuit on the tableau
    (``stabilizer_dynamic``, test_clifford_dynamic.py)."""
    kw.setdefault("shots", SHOTS)
    kw.setdefault("method", "statevector")
    res = simulate(text, device=device_of(backend), **kw)
    md = res.metadata
    assert md["dispatch_path"] == route
    assert md["trajectories"] == res.shots
    assert ("branches" in md) == (route == "shot_branching")
    assert sum(res.counts.values()) == res.shots
    assert list(res.counts) == sorted(res.counts)
    width = parse(text).num_clbits
    assert all(len(k) == width and set(k) <= {"0", "1"} for k in res.counts)
    assert all(n > 0 for n in res.counts.values())
    return res


def freq(counts: dict[str, int], pred: Callable[[str], bool]) -> float:
    return sum(n for k, n in counts.items() if pred(k)) / sum(counts.values())


def near(f: float, p: float, shots: int) -> bool:
    return abs(f - p) <= 5 * math.sqrt(p * (1 - p) / shots)


def bit(key: str, c: int) -> int:
    """Clbit ``c`` of a counts key (clbit 0 is the rightmost character)."""
    return int(key[len(key) - 1 - c])


def check_fit(counts: dict[str, int], exact: dict[str, float]) -> None:
    chi2, dof = chi2_fit(counts, exact)
    bound = chi2_bound(max(dof, 1))
    assert chi2 <= bound, f"χ² {chi2:.1f} over {dof} dof > {bound:.1f}"


# ---------------------------------------------------------------- teleportation

TELEPORT = HEAD + """qubit[3] q;
bit[3] c;
{prep} q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c[1]) x q[2];
if (c[0]) z q[2];
measure q[2] -> c[2];
"""


def test_teleport_of_one(backend: Backend, precision: str) -> None:
    res = run_dyn(TELEPORT.format(prep="x"), backend, seed=1, precision=precision)
    assert all(bit(k, 2) == 1 for k in res.counts), res.counts       # every shot
    assert len(res.counts) == 4
    for c in (0, 1):
        assert near(freq(res.counts, lambda k, c=c: bit(k, c) == 1), 0.5, SHOTS)
    assert res.metadata["branches"] == 4      # c[0] and c[1] are read later; c[2] is sampled


def test_teleport_of_a_rotated_state(backend: Backend, precision: str) -> None:
    """ry(0.7)|0⟩ arrives on q[2] whatever the two mid-circuit outcomes: P(c2 = 1) =
    sin²(0.35) in each of the four (c0, c1) branches."""
    p1 = math.sin(0.35) ** 2
    res = run_dyn(TELEPORT.format(prep="ry(0.7)"), backend, seed=2, precision=precision)
    for m in range(4):
        sub = {k: n for k, n in res.counts.items() if int(k[1:], 2) == m}
        shots = sum(sub.values())
        assert near(shots / SHOTS, 0.25, SHOTS)
        f = freq(sub, lambda k: bit(k, 2) == 1)
        assert near(f, p1, shots), f"branch c1c0={m:02b}: P(c2=1) {f:.4f}, expected {p1:.4f}"


def test_a_million_shots_of_teleport_take_four_rows(backend: Backend) -> None:
    shots = 1_000_000
    res = run_dyn(TELEPORT.format(prep="x"), backend, seed=3, shots=shots)
    assert res.metadata["branches"] == 4
    assert all(bit(k, 2) == 1 for k in res.counts) and len(res.counts) == 4
    for key in res.counts:
        assert near(res.counts[key] / shots, 0.25, shots)


# ---------------------------------------------------------------- measure, reset, feedback

def test_measure_then_conditional_x_returns_to_zero(backend: Backend, precision: str) -> None:
    for prep, p1 in (("h", 0.5), ("ry(1.1)", math.sin(0.55) ** 2)):
        text = HEAD + f"""qubit[1] q;
bit[2] c;
{prep} q[0];
c[0] = measure q[0];
if (c[0] == 1) x q[0];
c[1] = measure q[0];
"""
        res = run_dyn(text, backend, seed=4, precision=precision)
        assert set(res.counts) <= {"00", "01"}, res.counts
        assert near(freq(res.counts, lambda k: k == "01"), p1, SHOTS)


@pytest.mark.parametrize("prep", ["h q[0];", "x q[0];", "ry(0.3) q[0];", ""])
def test_reset_reads_zero(backend: Backend, precision: str, prep: str) -> None:
    text = HEAD + f"qubit[1] q;\nbit[1] c;\n{prep}\nreset q[0];\nc[0] = measure q[0];\n"
    assert run_dyn(text, backend, seed=5, shots=1000, precision=precision).counts == \
        {"0": 1000}


def test_reset_collapses_its_partner(backend: Backend) -> None:
    """Resetting one half of a Bell pair leaves the other half |0⟩ or |1⟩ at 1/2 each."""
    text = HEAD + """qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
reset q[0];
c[0] = measure q[0];
c[1] = measure q[1];
"""
    res = run_dyn(text, backend, seed=6)
    assert set(res.counts) <= {"00", "10"}
    assert near(freq(res.counts, lambda k: k == "10"), 0.5, SHOTS)


RELATIONS = {"==": lambda x, k: x == k, "!=": lambda x, k: x != k, "<": lambda x, k: x < k,
             "<=": lambda x, k: x <= k, ">": lambda x, k: x > k, ">=": lambda x, k: x >= k}


@pytest.mark.parametrize("k", [0, 3, 5, 7])
def test_register_conditions_with_all_six_relations(backend: Backend, k: int) -> None:
    """A 3-bit register in a uniform superposition is measured mid-circuit (8 branches);
    output qubit 3 + i is flipped when ``r <rel_i> k``. Every key's output bits must be the
    relations of its own r, and every r must occur."""
    flips = "".join(f"if (r {rel} {k}) x q[{3 + i}];\n" for i, rel in enumerate(RELATIONS))
    text = HEAD + f"""qubit[9] q;
bit[3] r;
bit[6] out;
h q[0];
h q[1];
h q[2];
r = measure q[0:2];
{flips}out = measure q[3:8];
"""
    res = run_dyn(text, backend, seed=7, shots=2000)
    seen = set()
    for key in res.counts:
        r = int(key[-3:], 2)
        seen.add(r)
        for i, (rel, holds) in enumerate(RELATIONS.items()):
            assert bit(key, 3 + i) == int(holds(r, k)), f"r={r} {rel} {k}: key {key}"
    assert seen == set(range(8))
    assert res.metadata["branches"] == 8


def test_condition_on_a_register_wider_than_64_bits(backend: Backend) -> None:
    """A 70-bit register r whose bits 3 and 65 are measured mid-circuit; the comparisons
    are against values past 2^64, and the unwritten bits read 0."""
    two65 = 1 << 65
    text = HEAD + f"""qubit[5] q;
bit[70] r;
bit[3] c;
h q[0];
measure q[0] -> r[65];
h q[1];
measure q[1] -> r[3];
if (r == {two65 + 8}) x q[2];
if (r >= {two65}) x q[3];
if (r != 8) x q[4];
measure q[2] -> c[0];
measure q[3] -> c[1];
measure q[4] -> c[2];
"""
    res = run_dyn(text, backend, seed=8, shots=4000)
    assert len(res.counts) == 4
    for key in res.counts:
        hi, lo = bit(key, 65), bit(key, 3)
        assert all(bit(key, b) == 0 for b in range(70) if b not in (3, 65))
        assert bit(key, 70) == (hi & lo) and bit(key, 71) == hi
        assert bit(key, 72) == int(not (lo and not hi))


def test_a_clbit_never_written_reads_zero(backend: Backend) -> None:
    text = HEAD + """qubit[2] q;
bit[3] c;
if (c[2]) x q[0];
if (!c[2]) x q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"""
    assert run_dyn(text, backend, shots=100).counts == {"010": 100}


def test_the_last_write_of_a_clbit_wins(backend: Backend) -> None:
    """c[0] is written twice: first by a terminal measure of q[0] (|1⟩), then by one of
    q[1] (|0⟩), which is what the key shows; c[1] reads the first write, made mid-circuit
    because the if reads it, and is overwritten by q[2] = |1⟩."""
    text = HEAD + """qubit[3] q;
bit[2] c;
x q[0];
c[0] = measure q[0];
c[0] = measure q[1];
h q[2];
c[1] = measure q[2];
if (c[1]) x q[2];
x q[2];
c[1] = measure q[2];
"""
    res = run_dyn(text, backend, seed=9, shots=500)
    assert res.counts == {"10": 500}


@pytest.mark.parametrize("prep, key", [("x q[0];", "0"), ("x q[1];", "1")])
@pytest.mark.parametrize("route", ROUTES)
def test_a_deferred_write_then_an_in_place_one(backend: Backend, route: str, prep: str,
                                               key: str) -> None:
    """c[0] is first written by a terminal measure (deferred to the end) of q[0], then by a
    measure of q[1] read in place (q[1] is used after it): the in-place write is the last
    one and wins, so the key is q[1]'s value at its measurement."""
    noise = "@noise.phase_flip(0.2) id q[1];\n" if route != "shot_branching" else ""
    text = HEAD + f"""qubit[2] q;
bit[1] c;
{prep}
c[0] = measure q[0];
{noise}c[0] = measure q[1];
h q[1];
"""
    prog = _lower(parse(text), 0)
    kinds = [type(i).__name__ for i in prog.instrs if isinstance(i, (_Measure, _Defer))]
    assert kinds == ["_Defer", "_Measure"]
    assert run_dyn(text, backend, route, seed=44, shots=200).counts == {key: 200}


def test_nested_if_inside_else(backend: Backend, precision: str) -> None:
    text = HEAD + """qubit[5] q;
bit[5] c;
h q[0];
c[0] = measure q[0];
h q[1];
c[1] = measure q[1];
if (c[0]) {
  x q[2];
} else {
  if (c[1]) { x q[3]; } else { x q[4]; }
}
c[2] = measure q[2];
c[3] = measure q[3];
c[4] = measure q[4];
"""
    res = run_dyn(text, backend, seed=10, precision=precision)
    want = {"00101": 0.25, "00111": 0.25, "01010": 0.25, "10000": 0.25}
    assert set(res.counts) == set(want), res.counts
    for key, p in want.items():
        assert near(res.counts[key] / SHOTS, p, SHOTS)


def test_a_measurement_inside_a_body_feeds_a_later_condition(backend: Backend) -> None:
    """c[1] is measured only in the then-body and read after it: c0 = 0 leaves it 0."""
    text = HEAD + """qubit[3] q;
bit[3] c;
h q[0];
c[0] = measure q[0];
if (c[0]) {
  h q[1];
  c[1] = measure q[1];
}
if (c[1]) x q[2];
c[2] = measure q[2];
"""
    res = run_dyn(text, backend, seed=11)
    want = {"000": 0.5, "001": 0.25, "111": 0.25}
    assert set(res.counts) == set(want), res.counts
    for key, p in want.items():
        assert near(res.counts[key] / SHOTS, p, SHOTS)


def test_reset_inside_an_if_body(backend: Backend, precision: str) -> None:
    text = HEAD + """qubit[3] q;
bit[3] c;
x q[0];
h q[2];
h q[1];
c[1] = measure q[1];
if (c[1]) {
  reset q[0];
  reset q[2];
}
c[0] = measure q[0];
c[2] = measure q[2];
"""
    res = run_dyn(text, backend, seed=12, precision=precision)
    assert set(res.counts) <= {"001", "101", "010"}, res.counts      # c1 = 1 -> q0 = q2 = 0
    assert near(freq(res.counts, lambda k: k == "010"), 0.5, SHOTS)
    assert near(freq(res.counts, lambda k: k == "101"), 0.25, SHOTS)


def test_a_qubit_measured_into_two_clbits(backend: Backend) -> None:
    text = HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nc[1] = measure q[0];\n"
    res = run_dyn(text, backend, seed=13)
    assert set(res.counts) == {"00", "11"}
    assert near(res.counts["11"] / SHOTS, 0.5, SHOTS)
    assert res.metadata["branches"] == 2


# ---------------------------------------------------------------- terminal measurements

def test_ghz20_terminal_measure_all_is_one_row(backend: Backend) -> None:
    cx = "".join(f"cx q[{i}], q[{i + 1}];\n" for i in range(19))
    text = HEAD + f"qubit[20] q;\nbit[20] c;\nreset q[0];\nh q[0];\n{cx}c = measure q;\n"
    res = run_dyn(text, backend, seed=14, shots=10_000)
    assert set(res.counts) == {"0" * 20, "1" * 20}
    assert near(res.counts["1" * 20] / 10_000, 0.5, 10_000)
    assert res.metadata["branches"] == 1


def test_ghz20_mid_circuit_measure_all_stays_at_two_rows(backend: Backend) -> None:
    """Every qubit is measured and then used again: the first measurement splits the shots
    into two rows, the other 19 are certain in each row and do not split."""
    cx = "".join(f"cx q[{i}], q[{i + 1}];\n" for i in range(19))
    text = HEAD + f"qubit[20] q;\nbit[20] c;\nbit[20] d;\nh q[0];\n{cx}c = measure q;\n" \
        "x q;\nd = measure q;\n"
    res = run_dyn(text, backend, seed=15, shots=10_000)
    assert set(res.counts) == {"0" * 20 + "1" * 20, "1" * 20 + "0" * 20}
    assert res.metadata["branches"] == 2


def _random_layers(n: int, depth: int, rng: np.random.Generator) -> str:
    lines = []
    for _ in range(depth):
        for q in range(n):
            lines.append(f"ry({rng.uniform(0.1, 3.0):.6f}) q[{q}];")
            lines.append(f"rz({rng.uniform(0.1, 3.0):.6f}) q[{q}];")
        for q in range(int(rng.integers(2)), n - 1, 2):
            lines.append(f"cx q[{q}], q[{q + 1}];")
    return "\n".join(lines) + "\n"


def test_random_state_with_terminal_measure_all_is_one_row(backend: Backend) -> None:
    """A random 10-qubit state measured at the end, made dynamic by a reset of a fresh
    qubit and an if on an unwritten bit, neither of which splits the shots: one row,
    10^5 samples of the static circuit's distribution."""
    shots = 100_000
    gates = _random_layers(10, 6, np.random.default_rng(16))
    static = HEAD + f"qubit[10] q;\nbit[10] c;\n{gates}c = measure q;\n"
    dynamic = HEAD + f"qubit[10] q;\nbit[10] c;\nreset q[3];\nif (c[0]) x q[0];\n{gates}" \
        "c = measure q;\n"
    psi = simulate(static, shots=1, device=device_of(backend), precision="double",
                   return_statevector=True).statevector
    exact = {format(i, "010b"): float(p) for i, p in enumerate(np.abs(psi) ** 2) if p > 1e-15}
    res = run_dyn(dynamic, backend, seed=17, shots=shots)
    assert res.metadata["branches"] == 1
    check_fit(res.counts, exact)


def test_terminal_measurements_are_deferred_by_a_static_scan() -> None:
    """A measure is read at the end only when no later instruction (an else body included)
    touches its qubit and no later condition reads its clbit."""
    text = HEAD + """qubit[4] q;
bit[4] c;
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[0]) {
  c[2] = measure q[2];
} else {
  x q[2];
}
c[3] = measure q[3];
reset q[3];
c[1] = measure q[3];
"""
    prog = _lower(parse(text), 0)
    kinds = [(type(i).__name__, getattr(i, "qubit", None)) for i in prog.instrs
             if isinstance(i, (_Measure, _Defer, _Reset))]
    assert kinds == [("_Measure", 0), ("_Defer", 1), ("_Measure", 2), ("_Measure", 3),
                     ("_Reset", 3), ("_Defer", 3)]
    assert prog.columns == 4 and prog.deferred == (1, 3)


def test_a_reset_nothing_later_uses_is_dropped(backend: Backend) -> None:
    """``c = measure q; reset q;`` at the end: the measurements stay terminal, the run one row,
    and the counts those of the circuit without the reset."""
    body = HEAD + "qubit[6] q;\nbit[6] c;\nh q;\nt q;\nc = measure q;\n"
    prog = _lower(parse(body + "reset q;\nreset q[0];\n"), 0)
    assert prog.columns == 0 and prog.deferred == tuple(range(6))
    assert not any(isinstance(i, (_Measure, _Reset)) for i in prog.instrs)
    res = run_dyn(body + "reset q;\n", backend, seed=3)
    assert res.metadata["branches"] == 1
    check_fit(res.counts, {format(i, "06b"): 1 / 64 for i in range(64)})


@pytest.mark.parametrize("route", ROUTES)
def test_a_dropped_reset_keeps_the_jump_targets(backend: Backend, route: str) -> None:
    """Resets in both bodies of an ``if``: those of q[1], never used again, are dropped, the
    one of q[2] stays because q[2] is measured after it, and both bodies still end at the
    instruction after the ``if``. A channel after a reset uses its qubit, so that one stays."""
    noise = "@noise.phase_flip(0.2) id q[3];\n" if route != "shot_branching" else ""
    text = HEAD + f"""qubit[4] q;
bit[4] c;
x q[0];
x q[1];
x q[2];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[0]) {{ reset q[1]; reset q[2]; x q[3]; }} else {{ x q[2]; reset q[1]; }}
c[2] = measure q[2];
c[3] = measure q[3];
reset q[3];
{noise}"""
    resets = [i.qubit for i in _lower(parse(text), 0).instrs if isinstance(i, _Reset)]
    assert resets == ([2] if route == "shot_branching" else [2, 3])
    assert run_dyn(text, backend, route, seed=5, shots=200).counts == {"1011": 200}


# ---------------------------------------------------------------- whole distributions

def _random_dynamic(seed: int, noisy: bool) -> str:
    """4 qubits, a 4-bit mid-circuit register m read by conditions of every form, nested
    ifs, measures and resets inside bodies, every qubit reused after its mid measurement,
    then f = measure q. ``noisy`` adds channels on gates and a readout error."""
    rng = np.random.default_rng(seed)
    n = 4
    rels = list(RELATIONS)

    def rot(q: int | None = None) -> str:
        q = int(rng.integers(n)) if q is None else q
        g = ("rx", "ry", "rz")[int(rng.integers(3))]
        ann = ""
        if noisy and rng.random() < 0.4:
            ann = (f"@noise.depolarizing({rng.uniform(0.05, 0.3):.3f}, 1) ",
                   f"@noise.amplitude_damping({rng.uniform(0.1, 0.4):.3f}) ",
                   f"@noise.phase_flip({rng.uniform(0.1, 0.4):.3f}) ")[int(rng.integers(3))]
        return f"{ann}{g}({rng.uniform(0.3, 2.8):.4f}) q[{q}];"

    def cond() -> str:
        form = int(rng.integers(3))
        j = int(rng.integers(4))
        if form == 0:
            return f"m[{j}]"
        if form == 1:
            return f"!m[{j}]"
        return f"m {rels[int(rng.integers(6))]} {int(rng.integers(16))}"

    a, b, c, d = (int(x) for x in rng.permutation(n))
    readout = f"@noise.bit_flip({rng.uniform(0.05, 0.2):.3f}) " if noisy else ""
    lines = [f"qubit[{n}] q;", "bit[4] m;", f"bit[{n}] f;"]
    lines += [rot(q) for q in range(n)] + [f"cx q[{a}], q[{b}];", f"cx q[{c}], q[{d}];"]
    lines += [f"{readout}m[0] = measure q[{a}];",
              f"if ({cond()}) {{ {rot()} }} else {{ {rot()} cx q[{b}], q[{c}]; }}",
              rot(), f"cx q[{d}], q[{a}];", f"m[1] = measure q[{b}];", f"reset q[{c}];",
              f"if ({cond()}) {{ {rot()} m[2] = measure q[{d}]; "
              f"if ({cond()}) {{ {rot()} }} else {{ reset q[{a}]; }} }}",
              rot(), rot(), f"m[3] = measure q[{c}];",
              f"if ({cond()}) {{ x q[{a}]; }}"]
    lines += [rot(q) for q in range(n)] + ["f = measure q;"]
    return HEAD + "\n".join(lines) + "\n"


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_random_dynamic_circuit_fits_the_exact_distribution(backend: Backend, precision: str,
                                                            seed: int) -> None:
    text = _random_dynamic(seed, noisy=False)
    res = run_dyn(text, backend, seed=seed, precision=precision)
    check_fit(res.counts, dynamic_distribution(parse(text)))


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_random_noisy_dynamic_circuit_fits_the_exact_distribution(backend: Backend,
                                                                  precision: str,
                                                                  seed: int) -> None:
    text = _random_dynamic(seed, noisy=True)
    res = run_dyn(text, backend, "batched_trajectory_dynamic", seed=seed, precision=precision)
    check_fit(res.counts, dynamic_distribution(parse(text)))


# ---------------------------------------------------------------- noise with feedback

NOISE_FEEDBACK = HEAD + """qubit[3] q;
bit[3] c;
h q[0];
c[0] = measure q[0];
if (c[0]) x q[1];
@noise.amplitude_damping(0.2) id q[1];
measure q[1] -> c[1];
measure q[2] -> c[2];
"""
NOISE_FEEDBACK_P = {"000": 0.5, "011": 0.4, "001": 0.1}


def test_noise_with_feedback(backend: Backend, precision: str) -> None:
    """Rows are shots whatever ``trajectories`` and ``sampling_mode`` say."""
    for kw in ({}, {"trajectories": 5}, {"sampling_mode": "per_trajectory"}):
        res = run_dyn(NOISE_FEEDBACK, backend, "batched_trajectory_dynamic", seed=18,
                      precision=precision, **kw)
        md = res.metadata
        assert md["noise_present"] is True and md["trajectories"] == SHOTS
        assert md["sampling_mode"] == kw.get("sampling_mode", "average")
        assert set(res.counts) <= set(NOISE_FEEDBACK_P)
        for key, p in NOISE_FEEDBACK_P.items():
            assert near(res.counts.get(key, 0) / SHOTS, p, SHOTS), (kw, key, res.counts)


def test_noise_inside_a_body_and_on_a_readout(backend: Backend) -> None:
    text = HEAD + """qubit[2] q;
bit[2] c;
h q[0];
c[0] = measure q[0];
if (c[0]) { @noise.bit_flip(0.3) x q[1]; }
@noise.bit_flip(0.1) measure q[1] -> c[1];
"""
    res = run_dyn(text, backend, "batched_trajectory_dynamic", seed=19)
    # c0 = 1: q1 = |1⟩ flipped w.p. 0.3, then read flipped w.p. 0.1; c0 = 0: |0⟩ read w.p. 0.1
    p11 = 0.5 * (0.7 * 0.9 + 0.3 * 0.1)
    want = {"11": p11, "01": 0.5 - p11, "10": 0.05, "00": 0.45}
    check_fit(res.counts, want)
    for key, p in want.items():
        assert near(res.counts.get(key, 0) / SHOTS, p, SHOTS)


# ---------------------------------------------------------------- chunks, seeds, memory

CHUNK_CIRCUIT = HEAD + """qubit[4] q;
bit[4] m;
bit[4] f;
ry(0.9) q[0];
ry(1.7) q[1];
cx q[0], q[2];
ry(2.2) q[3];
m[0] = measure q[0];
if (m[0]) ry(0.4) q[1];
m[1] = measure q[1];
h q[2];
m[2] = measure q[2];
if (m == 5) x q[3]; else ry(0.3) q[3];
m[3] = measure q[3];
reset q[2];
x q;
f = measure q;
"""
"""Four mid-circuit measurements of uncertain qubits, all reused, and a reset of a
certain one: up to 16 final rows."""


def _spy_allocations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The rows of every StateBatch the dynamic routes allocate from |0…0⟩."""
    sizes: list[int] = []
    real = dynamic_mod.StateBatch

    def spy(backend, num_qubits, rows=1, precision="single"):
        sizes.append(rows)
        return real(backend, num_qubits, rows=rows, precision=precision)

    monkeypatch.setattr(dynamic_mod, "StateBatch", spy)
    return sizes


@pytest.mark.parametrize("cap", [2, 1])
def test_a_tiny_chunk_gives_the_same_counts(backend: Backend, monkeypatch: pytest.MonkeyPatch,
                                            cap: int) -> None:
    """With room for ``cap`` rows the branches that do not fit are parked and replayed
    from |0…0⟩ later; every random decision is keyed to its branch's outcome history, so
    the counts are those of the run that held every row."""
    sizes = _spy_allocations(monkeypatch)
    whole = run_dyn(CHUNK_CIRCUIT, backend, seed=24)
    assert sizes == [1] and whole.metadata["branches"] == 16
    check_fit(whole.counts, dynamic_distribution(parse(CHUNK_CIRCUIT)))
    sizes.clear()
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", cap)
    chunked = run_dyn(CHUNK_CIRCUIT, backend, seed=24)
    assert len(sizes) > 1 and max(sizes) <= cap          # parked rows were replayed
    assert chunked.counts == whole.counts
    assert chunked.metadata["branches"] == 16


RESET_CIRCUIT = HEAD + """qubit[3] q;
bit[2] c;
bit[1] f;
h q[0];
cx q[0], q[1];
reset q[0];
h q[2];
c[0] = measure q[2];
if (c[0]) x q[0];
c[1] = measure q[1];
f[0] = measure q[0];
"""
"""A reset of a qubit in superposition: its unobserved outcome is copied on q[1] (read as
c[1]), so it splits the shots like a measurement; then a mid-circuit measure of q[2]."""


def test_a_replay_forces_a_superposed_reset_s_outcome(backend: Backend,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """With room for one row the reset's outcome-1 branch is parked and later rebuilt from
    |0…0⟩; the replay must give the reset the outcome it recorded (a fresh draw would put
    some of those shots on outcome 0), so the counts are those of the run that held every
    row."""
    whole = run_dyn(RESET_CIRCUIT, backend, seed=45)
    assert whole.metadata["branches"] == 4
    check_fit(whole.counts, dynamic_distribution(parse(RESET_CIRCUIT)))
    parked: list[int] = []
    real_park = dynamic_mod._Executor._park

    def spy(self, rows, idx, column, shots, pc):
        parked.append(column)
        return real_park(self, rows, idx, column, shots, pc)

    monkeypatch.setattr(dynamic_mod._Executor, "_park", spy)
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 1)
    capped = run_dyn(RESET_CIRCUIT, backend, seed=45)
    reset_column = next(i.column for i in _lower(parse(RESET_CIRCUIT), 0).instrs
                        if isinstance(i, _Reset))
    assert reset_column in parked                 # the reset's branch was parked, replayed
    assert capped.counts == whole.counts and capped.metadata["branches"] == 4


def test_noisy_chunks_give_the_same_counts(backend: Backend,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    text = _random_dynamic(34, noisy=True)
    sizes = _spy_allocations(monkeypatch)
    whole = run_dyn(text, backend, "batched_trajectory_dynamic", seed=25, shots=61)
    assert sizes == [61]
    sizes.clear()
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 7)
    chunked = run_dyn(text, backend, "batched_trajectory_dynamic", seed=25, shots=61)
    assert sizes == [7] * 8 + [5]
    assert chunked.counts == whole.counts


@pytest.mark.parametrize("route", ROUTES)
def test_seeds(backend: Backend, route: str) -> None:
    text = _random_dynamic(26, noisy=route != "shot_branching")
    a = run_dyn(text, backend, route, seed=5, shots=3000)
    b = run_dyn(text, backend, route, seed=5, shots=3000)
    c = run_dyn(text, backend, route, seed=6, shots=3000)
    assert a.counts == b.counts
    assert a.counts != c.counts


@pytest.mark.parametrize("route", ROUTES)
def test_fusion_does_not_change_the_draws(backend: Backend, route: str) -> None:
    """Draws are keyed to measurement and channel numbers that fusion does not change, so
    in double precision a fused and an unfused run give the same counts."""
    text = _random_dynamic(27, noisy=route != "shot_branching")
    kw = {"seed": 7, "shots": 3000, "precision": "double"}
    fused = run_dyn(text, backend, route, fusion=4, **kw)
    plain = run_dyn(text, backend, route, fusion=0, **kw)
    assert fused.metadata["blocks"] < plain.metadata["blocks"]
    assert fused.counts == plain.counts


def test_a_certain_condition_does_not_split_the_rows(backend: Backend,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = StateBatch.split_rows

    def spy(self, index):
        calls.append(len(index))
        return real(self, index)

    monkeypatch.setattr(StateBatch, "split_rows", spy)
    text = HEAD + """qubit[3] q;
bit[2] r;
bit[1] c;
x q[1];
measure q[0] -> r[0];
measure q[1] -> r[1];
if (r == 2) x q[2];
if (r == 1) x q[0];
measure q[2] -> c[0];
"""
    assert run_dyn(text, backend, shots=100).counts == {"110": 100}
    assert calls == []
    run_dyn(TELEPORT.format(prep="x"), backend, seed=1, shots=100)
    assert calls == [2, 2]                       # each if splits the four rows in two


ONE_SHOT_READS = HEAD + "qubit[10] q;\nbit[8] m;\nbit[2] c;\n" + "".join(
    f"h q[{i}];\nm[{i}] = measure q[{i}];\nreset q[{i}];\nx q[{i}];\n" for i in range(8)) + \
    "h q[8];\ncx q[8], q[9];\nc[0] = measure q[8];\nc[1] = measure q[9];\n"
"""Eight mid-circuit measurements of a fresh ``h`` (each qubit reset and reused): 256 equally
likely outcome histories, so 300 shots leave final rows of one shot and of several; then a
Bell pair read at the end (deferred reads on every row)."""


def test_the_final_one_shot_reads_measure_only_their_rows(backend: Backend,
                                                          monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:
    """A finished group's rows of one shot are read by one joint ``StateBatch.measure``; the
    rows of several shots are sampled one by one before it. Only the one-shot rows go to
    the measure (every qubit it reads costs passes over the rows it is given), and the
    counts do not change with the grouping: with room for 7 rows the parked histories
    finish in other groups and give the same counts."""
    measured: list[int] = []
    finished: list[tuple[int, int]] = []
    real_measure = StateBatch.measure
    real_finish = dynamic_mod._Executor._finish

    def spy_measure(self, qubits, uniforms):
        measured.append(self.rows)
        return real_measure(self, qubits, uniforms)

    def spy_finish(self, g):
        rows = g.rows
        one = ((rows.defer >= 0).any(axis=1) & (rows.shots == 1)).sum()
        finished.append((rows.n, int(one)))
        return real_finish(self, g)

    monkeypatch.setattr(StateBatch, "measure", spy_measure)
    monkeypatch.setattr(dynamic_mod._Executor, "_finish", spy_finish)
    whole = run_dyn(ONE_SHOT_READS, backend, seed=3, shots=300)
    assert all(k[0] == k[1] for k in whole.counts)            # c[1] c[0]: the Bell pair
    assert len(finished) == 1 and whole.metadata["branches"] == finished[0][0]
    rows, one = finished[0]
    assert 0 < one < rows                     # both kinds of row: the subset is exercised
    assert measured == [one]
    measured.clear()
    finished.clear()
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 7)
    chunked = run_dyn(ONE_SHOT_READS, backend, seed=3, shots=300)
    assert len(finished) > 1 and measured == [o for _, o in finished if o]
    assert chunked.counts == whole.counts


def test_metadata(backend: Backend) -> None:
    res = run_dyn(TELEPORT.format(prep="x"), backend, shots=10, fusion=0)
    md = res.metadata
    assert list(md) == ["backend", "device", "precision", "method", "dispatch_path",
                        "fusion_width", "blocks", "trajectories", "branches", "rows_per_chunk",
                        "noise_present", "sampling_mode", "parse_time_s", "fusion_time_s",
                        "compute_time_s", "total_time_s"]
    assert md["fusion_width"] == 0 and md["blocks"] == 7      # x h cx cx h, and x, z
    assert md["noise_present"] is False and md["trajectories"] == 10
    assert md["rows_per_chunk"] == 10                         # at most the shots
    md = run_dyn(NOISE_FEEDBACK, backend, "batched_trajectory_dynamic", shots=33).metadata
    assert "branches" not in md and md["trajectories"] == 33 and md["rows_per_chunk"] == 33


@pytest.mark.parametrize("text", [TELEPORT.format(prep="x"), NOISE_FEEDBACK],
                         ids=["shot_branching", "batched_trajectory_dynamic"])
def test_statevector_of_a_dynamic_circuit_is_refused(backend: Backend, text: str) -> None:
    with pytest.raises(EngineError) as exc:
        simulate(text, device=device_of(backend), return_statevector=True)
    assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED" and exc.value.exit_code == 5
    assert "dynamic" in exc.value.reason and exc.value.hint


def _row_bytes(text: str, route: str) -> int:
    """The guard's bytes per row on ``route``: complex64 amplitudes times the route's factor
    (engine.MEMORY_FACTOR: 2 on shot_branching, 3 on the trajectory routes)."""
    per_row = (1 << parse(text).num_qubits) * 8 * engine_mod.MEMORY_FACTOR[route].factor
    assert per_row == int(per_row)
    return int(per_row)


def test_the_live_rows_follow_free_memory(backend: Backend,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = _spy_allocations(monkeypatch)
    per_row = _row_bytes(CHUNK_CIRCUIT, "shot_branching")
    monkeypatch.setattr(type(backend), "free_memory", lambda self: 3 * per_row + 5)
    res = run_dyn(CHUNK_CIRCUIT, backend, seed=24)
    assert res.metadata["branches"] == 16 and len(sizes) > 1 and max(sizes) <= 3
    sizes.clear()
    per_row = _row_bytes(NOISE_FEEDBACK, "batched_trajectory_dynamic")
    monkeypatch.setattr(type(backend), "free_memory", lambda self: 5 * per_row + 3)
    res = run_dyn(NOISE_FEEDBACK, backend, "batched_trajectory_dynamic", shots=23)
    assert sizes == [5, 5, 5, 5, 3]


@pytest.mark.parametrize("route, text", list(zip(ROUTES, (CHUNK_CIRCUIT, NOISE_FEEDBACK))),
                         ids=list(ROUTES))
def test_the_guard_refuses_a_row_that_does_not_fit(backend: Backend,
                                                   monkeypatch: pytest.MonkeyPatch,
                                                   route: str, text: str) -> None:
    sizes = _spy_allocations(monkeypatch)
    per_row = _row_bytes(text, route)
    monkeypatch.setattr(type(backend), "free_memory", lambda self: per_row - 1)
    with pytest.raises(ResourceError) as exc:
        simulate(text, device=device_of(backend))
    assert exc.value.code == "RESOURCE_MEMORY_INFEASIBLE"
    assert "(1 row(s))" in exc.value.reason and f"{per_row} bytes" in exc.value.reason
    assert sizes == []                             # refused before any allocation


# ---------------------------------------------------------------- certain outcomes

RARE_P = 5e-7
RARE_ROUNDS = 20


def _rare_rounds(noisy: bool) -> str:
    """20 rounds of ``ry(θ)`` with p(1) = 5e-7 on a fresh qubit, measured mid-circuit (the
    qubit is reset and used again). ``noisy`` adds a phase flip, which leaves p(1) as it is
    and sends the circuit to the noisy route."""
    theta = 2 * math.asin(math.sqrt(RARE_P))
    rounds = "".join(f"ry({theta!r}) q[0];\nc[{r}] = measure q[0];\nreset q[0];\n"
                     for r in range(RARE_ROUNDS))
    flip = "@noise.phase_flip(0.3) id q[0];\n" if noisy else ""
    return HEAD + f"qubit[1] q;\nbit[{RARE_ROUNDS}] c;\n{flip}{rounds}x q[0];\n"


def _poisson_interval(lam: float, tail: float) -> tuple[int, int]:
    """The [lo, hi] outside which each tail of a Poisson(lam) count has probability at most
    ``tail``: P(K < lo) <= tail and P(K > hi) <= tail."""
    k, pmf = 0, math.exp(-lam)
    cdf, lo = pmf, None
    while True:
        if lo is None and cdf > tail:
            lo = k
        if cdf >= 1 - tail:
            return lo, k
        k += 1
        pmf *= lam / k
        cdf += pmf


def test_a_rare_outcome_does_not_split_the_noiseless_route(backend: Backend) -> None:
    """p(1) = 5e-7 is within CERTAIN['single']: shot branching reads it as 0, so 2·10^6 shots
    x 20 rounds never split (without the snap about 20 splits would be expected)."""
    shots = 2_000_000
    res = run_dyn(_rare_rounds(False), backend, seed=40, shots=shots, precision="single")
    assert res.metadata["branches"] == 1
    assert res.counts == {"0" * RARE_ROUNDS: shots}


def test_a_rare_outcome_is_drawn_on_the_noisy_route(backend: Backend,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The noisy route draws by p(1) itself, without the snap: 2·10^6 trajectories x 20
    rounds at p(1) = 5e-7 expect 20 reads of 1. Their number is Binomial(4·10^7, 5e-7), so
    it lies in the interval of Poisson(20) whose tails hold 1e-6 each, whose lower end is
    above 0: the outcome is drawn."""
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 1 << 16)    # fewer, larger chunks
    shots = 2_000_000
    res = run_dyn(_rare_rounds(True), backend, "batched_trajectory_dynamic", seed=41,
                  shots=shots, precision="single")
    ones = sum(n * key.count("1") for key, n in res.counts.items())
    lo, hi = _poisson_interval(shots * RARE_ROUNDS * RARE_P, 1e-6)
    assert 0 < lo <= ones <= hi, (ones, lo, hi)


@pytest.mark.parametrize("p1,snapped", [(5e-7, False), (5e-13, True)])
def test_the_double_precision_snap_is_1e_12(backend: Backend, p1: float, snapped: bool,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """CERTAIN['double'] = 1e-12: in double precision a mid-circuit p(1) of 5e-7 (which single
    precision snaps) is drawn by its value, one of 5e-13 is read as 0. The probability the
    engine passes on to the draw is read where it is used."""
    assert dynamic_mod.CERTAIN == {"single": 1e-6, "double": 1e-12}
    seen: list[np.ndarray] = []
    real_ones = dynamic_mod._Executor._ones

    def spy_ones(self, rows, p, column, pc):
        seen.append(np.array(p))
        return real_ones(self, rows, p, column, pc)

    monkeypatch.setattr(dynamic_mod._Executor, "_ones", spy_ones)
    theta = 2 * math.asin(math.sqrt(p1))
    text = HEAD + (f"qubit[1] q;\nbit[2] c;\nry({theta!r}) q[0];\nc[0] = measure q[0];\n"
                   "reset q[0];\nc[1] = measure q[0];\n")
    run_dyn(text, backend, seed=43, shots=1000, precision="double")
    assert seen, "no mid-circuit draw was made"
    first = seen[0]
    if snapped:
        assert (first == 0.0).all(), first
    else:
        assert np.allclose(first, p1, rtol=1e-6, atol=0), first


def test_rounding_residue_spawns_no_branch(backend: Backend,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """Rotations that cancel in exact arithmetic, applied one at a time (fusion 0) in single
    precision, leave the measured qubits a rounding residue on |1⟩, seen in the weights the
    engine reads; the snap takes each p(1) as 0, so the shots never split."""
    residues: list[float] = []
    snapped: list[np.ndarray] = []
    real_weights, real_ones = StateBatch.outcome_weights, dynamic_mod._Executor._ones

    def spy_weights(self, qubit):
        w = real_weights(self, qubit)
        residues.extend((w[:, 1] / (w[:, 0] + w[:, 1])).tolist())
        return w

    def spy_ones(self, rows, p1, column, pc):
        snapped.append(np.array(p1))
        return real_ones(self, rows, p1, column, pc)

    monkeypatch.setattr(StateBatch, "outcome_weights", spy_weights)
    monkeypatch.setattr(dynamic_mod._Executor, "_ones", spy_ones)
    text = HEAD + """qubit[3] q;
bit[3] c;
bit[1] f;
rx(0.7) q[0];
rx(-0.7) q[0];
rx(0.3) q[1];
rx(0.4) q[1];
rx(-0.7) q[1];
rx(0.5) q[2];
ry(0.6) q[2];
ry(-0.6) q[2];
rx(-0.5) q[2];
c = measure q;
if (c == 0) x q[0];
f[0] = measure q[0];
"""
    res = run_dyn(text, backend, seed=42, shots=100_000, precision="single", fusion=0)
    assert res.counts == {"1000": 100_000} and res.metadata["branches"] == 1
    assert len(residues) == 3 and 0.0 < max(residues) <= dynamic_mod.CERTAIN["single"], \
        residues
    assert len(snapped) == 3 and all((p == 0.0).all() for p in snapped), snapped


# ---------------------------------------------------------------- device rows within the cap

class _LiveRows:
    """The rows of every StateBatch array still alive, through a spy on ``StateBatch._data``:
    each assignment records the batch's rows, and its entry goes when it is collected."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows: dict[int, int] = {}
        self.rows = rows

        def get(batch: StateBatch):
            return batch.__dict__["_data"]

        def put(batch: StateBatch, data) -> None:
            batch.__dict__["_data"] = data
            if id(batch) not in rows:
                weakref.finalize(batch, rows.pop, id(batch), None)
            rows[id(batch)] = 0 if data is None else int(data.shape[0])

        monkeypatch.setattr(StateBatch, "_data", property(get, put), raising=False)

    def held(self) -> int:
        return sum(self.rows.values())


MERGED = HEAD + """qubit[5] q;
bit[3] c;
bit[1] g;
h q[0];
h q[1];
h q[2];
c = measure q[0:2];
{noise}if (c == 7) {{ x q[3]; }}
h q[4];
g[0] = measure q[4];
if (g[0]) x q[3];
x q[3];
"""
"""``c == 7`` holds on 1 row in 8: that part runs the body, then merges into the other 7."""

FINISHED = HEAD + """qubit[4] q;
bit[3] c;
h q[0];
h q[1];
h q[2];
c = measure q[0:2];
{noise}if (c == 7) {{ x q[3]; }} else {{ h q[3]; z q[3]; h q[3]; }}
"""
"""The 1-in-8 part runs its body and finishes while the other part runs its else body."""


@pytest.mark.parametrize("shape", ["merged", "finished"])
@pytest.mark.parametrize("route", ROUTES)
def test_released_groups_leave_the_device(backend: Backend, monkeypatch: pytest.MonkeyPatch,
                                          route: str, shape: str) -> None:
    """A condition true on a minority of rows: the minority is the group the run started
    with, and it is merged into the larger group or finishes first. At every step the rows
    of the StateBatch arrays alive are exactly those of the live groups, at most ``cap``."""
    noisy = route != "shot_branching"
    text = (MERGED if shape == "merged" else FINISHED).format(
        noise="@noise.phase_flip(0.1) id q[3];\n" if noisy else "")
    splits: list[tuple[int, int]] = []
    real_split, real_step = StateBatch.split_rows, dynamic_mod._Executor._step

    def spy_split(self, index):
        splits.append((len(index), self.rows))
        return real_split(self, index)

    seen: list[tuple[int, int, int]] = []

    def spy_step(self, g):
        seen.append((live.held(), sum(x.state.rows for x in self.live), self.cap))
        return real_step(self, g)

    monkeypatch.setattr(StateBatch, "split_rows", spy_split)
    monkeypatch.setattr(dynamic_mod._Executor, "_step", spy_step)
    live = _LiveRows(monkeypatch)
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 64 if noisy else 8)
    res = run_dyn(text, backend, route, seed=43, shots=256 if noisy else 2000, fusion=0)
    assert any(2 * moved > rows for moved, rows in splits), splits   # the larger part moved
    bad = [s for s in seen if not s[0] == s[1] <= s[2]]
    assert seen and not bad, bad[:5]
    if not noisy:
        check_fit(res.counts, dynamic_distribution(parse(text)))


# ---------------------------------------------------------------- long else-if chains

def test_a_2000_link_else_if_chain_runs(backend: Backend) -> None:
    """A decoder: c reads k from q, and link j of a 2000-link else-if chain writes j onto q
    with x gates, so only the k-th link returns q to 0. Validation, the noise scan, fusion
    and the flat program walk the chain in loops; one Python frame per link would pass the
    interpreter's recursion limit."""
    import sys

    links, k, nbits = 2000, 1337, 11
    assert sys.getrecursionlimit() < links

    def xs(v: int) -> str:
        return " ".join(f"x q[{b}];" for b in range(nbits) if v >> b & 1)

    chain = " else ".join(f"if (c == {j}) {{ {xs(j)} }}" for j in range(links))
    text = HEAD + (f"qubit[{nbits}] q;\nbit[{nbits}] c;\nbit[{nbits}] o;\n{xs(k)}\n"
                   f"c = measure q;\n{chain}\no = measure q;\n")
    res = run_dyn(text, backend, shots=100)
    assert res.counts == {"0" * nbits + format(k, f"0{nbits}b"): 100}
    assert res.metadata["branches"] == 1


# ---------------------------------------------------------------- deep nesting

def _stack_depth() -> int:
    import sys

    frame, depth = sys._getframe(), 0
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    return depth


@pytest.mark.parametrize("route", ROUTES)
def test_the_deepest_nested_if_runs(backend: Backend, route: str) -> None:
    """An ``if`` nested MAX_IF_NESTING (256) deep runs through simulate on both routes, with
    the recursion limit lowered to the frames already in use + 256 + 200: the run-time walks
    (validation, the noise scan, fusion, the flat program) take one frame per level, and the
    rest of the run a bounded number. (The parser raises the limit for itself.)"""
    import sys

    from qhubsim.qasm3.parser import MAX_IF_NESTING

    # a Z after x q[1] (|1>) changes no count
    noise = "@noise.phase_flip(0.3) " if route != "shot_branching" else ""
    text = HEAD + ("qubit[2] q;\nbit[2] c;\nx q[0];\nc[0] = measure q[0];\n"
                   + "if (c[0]) " * MAX_IF_NESTING + f"{noise}x q[1];\nc[1] = measure q[1];\n")
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + MAX_IF_NESTING + 200)
    try:
        res = run_dyn(text, backend, route, shots=50)
    finally:
        sys.setrecursionlimit(old)
    assert res.counts == {"11": 50}


# ---------------------------------------------------------------- a chunk that fills the device

DYN_FILL = HEAD + """qubit[16] q;
bit[16] c;
bit[1] m;
h q[15];
m[0] = measure q[15];
if (m[0]) { x q[0]; @noise.depolarizing(1.0, 1) id q[1]; }
@noise.amplitude_damping(0.3) h q[2];
cx q[3], q[4];
rz(0.3) q[4];
cx q[4], q[5];
ry(0.2) q[3];
cx q[5], q[3];
@noise.reset(0.2, 0.1) id q[8];
@noise.kraus(krauses=[[[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]],
                      [[0.5, 0], [-0.5, 0], [-0.5, 0], [0.5, 0]]]) id q[9];
h q[15];
c = measure q;
"""
"""The noisy dynamic route's kernels between them: a split by the if and the merge after it,
channels of each kind (the last a custom Kraus channel, the X-basis measurement, which takes
the stacked path), a one-qubit block by slices and a fused three-qubit block by GEMM."""

DYN_FILL_ROWS = 24
DYN_FILL_FREE = int(DYN_FILL_ROWS * (1 << 16) * 8
                    * engine_mod.MEMORY_FACTOR["batched_trajectory_dynamic"].factor) + 4096
"""As test_noisy.FILL_FREE: chunks of DYN_FILL_ROWS single-precision 16-qubit rows at the
route's factor, 4096 bytes off a boundary."""


def test_a_dynamic_chunk_that_fills_the_free_memory_runs_in_it(
        backend: Backend, monkeypatch: pytest.MonkeyPatch, traced: None) -> None:
    """batched_trajectory_dynamic sizes its chunks of shots from the free memory as the static
    trajectories do (the same factor), and the run fits in it (memtrack.device_of_size:
    CuPy's pool capped there; on NumPy the peak the run holds)."""
    sizes = _spy_allocations(monkeypatch)
    shots = DYN_FILL_ROWS * 5 // 2
    with device_of_size(backend, monkeypatch, DYN_FILL_FREE), peak_bytes(backend) as m:
        res = run_dyn(DYN_FILL, backend, "batched_trajectory_dynamic", seed=68, shots=shots)
    assert sizes == [DYN_FILL_ROWS, DYN_FILL_ROWS, DYN_FILL_ROWS // 2]
    assert all(k[0] == k[-1] for k in res.counts)            # c[0] = m[0] on every shot
    assert m["extra"] <= DYN_FILL_FREE, f"{m['extra']} bytes held, {DYN_FILL_FREE} free"
