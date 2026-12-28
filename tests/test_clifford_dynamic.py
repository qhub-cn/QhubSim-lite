# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dynamic Clifford circuits: the ``stabilizer_dynamic`` route
(``qhubsim.clifford_dynamic``).

A dynamic circuit (``if``/``else``, ``reset``, a qubit used after its measurement) whose gates
are all Clifford and whose channels are all Pauli runs one stabilizer tableau per shot, the
shots in lockstep over the flat program the state-vector dynamic routes lower it to.

Distributions are checked with ``reference.chi2_fit`` at its 1e-6 bound against
``reference.dynamic_distribution`` (a density-matrix walk of the op tree, independent of the
flat program), and against the state-vector routes (``method="statevector"``) with the
two-sample χ² of ``test_clifford`` at the same bound: ``shot_branching`` for noiseless
circuits, ``batched_trajectory_dynamic`` with Pauli noise. Deterministic circuits are checked
key by key.

Every draw belongs to one shot and one measurement or channel occurrence, so the counts of a
seed do not depend on the chunk of shots, nor on whether the shots share one x/z tableau
(with their own signs) or each hold a whole tableau: those comparisons are exact.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import qhubsim.backend as backend_mod
import qhubsim.engine as engine_mod
from qhubsim import RunOptions, simulate
from qhubsim.backend import Backend
from qhubsim.engine import _plan_route, run
from qhubsim.errors import EngineError, ResourceError
from qhubsim.qasm3 import parse
from qhubsim.result import Result

from conftest import device_of
from memtrack import peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import chi2_bound, chi2_fit, dynamic_distribution, two_sample_chi2

HERE = Path(__file__).parent
HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
SHOTS = 20_000
ROUTE = "stabilizer_dynamic"
KEYS = ["backend", "device", "precision", "method", "dispatch_path", "fusion_width", "blocks",
        "trajectories", "noise_present", "sampling_mode", "parse_time_s", "fusion_time_s",
        "compute_time_s", "total_time_s"]


def run_stab(text: str, **kw) -> Result:
    """``simulate`` on the CPU (auto), checking the route, the counts' sum, keys and order."""
    kw.setdefault("shots", SHOTS)
    kw.setdefault("device", "cpu")
    res = simulate(text, **kw)
    md = res.metadata
    assert (md["dispatch_path"], md["method"]) == (ROUTE, "stabilizer")
    assert md["trajectories"] == res.shots and "branches" not in md
    assert (md["backend"], md["device"], md["fusion_width"]) == ("numpy", "cpu", 0)
    assert sum(res.counts.values()) == res.shots
    assert list(res.counts) == sorted(res.counts)
    width = parse(text).num_clbits
    assert all(len(k) == width and set(k) <= {"0", "1"} for k in res.counts)
    assert all(n > 0 for n in res.counts.values())
    return res


def run_sv(text: str, route: str, **kw) -> Result:
    kw.setdefault("shots", SHOTS)
    res = simulate(text, device="cpu", method="statevector", **kw)
    assert res.metadata["dispatch_path"] == route
    return res


def check_fit(counts: dict[str, int], exact: dict[str, float]) -> None:
    chi2, dof = chi2_fit(counts, exact)
    bound = chi2_bound(max(dof, 1))
    assert chi2 <= bound, f"χ² {chi2:.1f} over {dof} dof > {bound:.1f}"


def check_same(a: dict[str, int], b: dict[str, int]) -> None:
    chi2, dof = two_sample_chi2(a, b)
    bound = chi2_bound(max(dof, 1))
    assert chi2 <= bound, f"two-sample χ² {chi2:.1f} over {dof} dof > {bound:.1f}"


def check_all(text: str, seed: int, noisy: bool = False, shots: int = SHOTS) -> Result:
    """The tableau's counts against the exact distribution and against the state-vector
    route of the circuit's kind."""
    res = run_stab(text, seed=seed, shots=shots)
    exact = dynamic_distribution(parse(text))
    check_fit(res.counts, exact)
    sv = run_sv(text, "batched_trajectory_dynamic" if noisy else "shot_branching",
                seed=seed + 1000, shots=shots)
    check_fit(sv.counts, exact)
    check_same(res.counts, sv.counts)
    return res


def bit(key: str, c: int) -> int:
    """Clbit ``c`` of a counts key (clbit 0 is the rightmost character)."""
    return int(key[len(key) - 1 - c])


def near(f: float, p: float, shots: int) -> bool:
    return abs(f - p) <= 5 * math.sqrt(p * (1 - p) / shots)


class Spy:
    """Every ``run_dynamic`` call's return (its chunks and how many went to the full
    batch)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.runs: list = []
        real = engine_mod.run_dynamic

        def spy(*args, **kwargs):
            got = real(*args, **kwargs)
            self.runs.append(got)
            return got

        monkeypatch.setattr(engine_mod, "run_dynamic", spy)

    @property
    def last(self):
        return self.runs[-1]


# ---------------------------------------------------------------- circuits

TELEPORT = HEAD + """qubit[3] q;
bit[3] c;
{prep}
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c[1]) x q[2];
if (c[0]) z q[2];
{post}
measure q[2] -> c[2];
"""


def repetition(d: int, rounds: int, *, idle: str = "", cx: str = "", readout: str = "",
               flips: tuple[int, ...] = ()) -> str:
    """A cyclic repetition code holding logical 1: data q[0 .. d-1] (an x on each), ancilla
    q[d + j] checking data j and j + 1 (mod d). ``flips``: data qubits given one more x before
    the first round (errors to correct). Each round: ``idle`` on every data qubit (carried
    by an ``id``), the checks (``cx`` annotates their CNOTs), the ancillas measured into s
    (``readout`` annotates the measures) and reset, and data j flipped when checks j - 1 and
    j both fired (nested ifs). Then f = measure of the data. Keys read f (high) then s."""
    lines = [f"qubit[{2 * d}] q;", f"bit[{d}] s;", f"bit[{d}] f;"]
    lines += [f"x q[{j}];" for j in range(d)] + [f"x q[{j}];" for j in flips]
    for _ in range(rounds):
        if idle:
            lines += [f"{idle} id q[{j}];" for j in range(d)]
        for j in range(d):
            lines += [f"{cx}cx q[{j}], q[{d + j}];", f"{cx}cx q[{(j + 1) % d}], q[{d + j}];"]
        lines += [f"{readout}s[{j}] = measure q[{d + j}];" for j in range(d)]
        lines += [f"reset q[{d + j}];" for j in range(d)]
        lines += [f"if (s[{(j - 1) % d}]) {{ if (s[{j}]) x q[{j}]; }}" for j in range(d)]
    lines += [f"f[{j}] = measure q[{j}];" for j in range(d)]
    return HEAD + "\n".join(lines) + "\n"


def teleport_chain(n: int, cx: str = "") -> str:
    """|1> teleported along q[0], q[2], q[4], ...: hop k uses q[2k + 1] and q[2k + 2] as its
    Bell pair, measures q[2k] and q[2k + 1] into m and corrects q[2k + 2] (an x, a z under
    ifs). ``out`` reads the last receiver: 1 on every shot without noise."""
    hops = (n - 1) // 2
    lines = [f"qubit[{n}] q;", f"bit[{2 * hops}] m;", "bit[1] out;", "x q[0];"]
    for k in range(hops):
        s, a, b = 2 * k, 2 * k + 1, 2 * k + 2
        lines += [f"h q[{a}];", f"{cx}cx q[{a}], q[{b}];", f"{cx}cx q[{s}], q[{a}];",
                  f"h q[{s}];", f"m[{2 * k}] = measure q[{s}];",
                  f"m[{2 * k + 1}] = measure q[{a}];", f"if (m[{2 * k + 1}]) x q[{b}];",
                  f"if (m[{2 * k}]) z q[{b}];"]
    lines.append(f"out[0] = measure q[{2 * hops}];")
    return HEAD + "\n".join(lines) + "\n"


RESET_REUSE = HEAD + """qubit[3] q;
bit[4] c;
h q[0];
cx q[0], q[1];
c[0] = measure q[0];
reset q[0];
h q[0];
cx q[0], q[2];
c[1] = measure q[0];
reset q[1];
c[2] = measure q[1];
c[3] = measure q[2];
"""
"""c[0] random and copied on q[1]; q[0] reset and paired with q[2]; q[1] reset: keys
c3 c2 c1 c0 = (c1, 0, c1, c0), four keys."""

RESET_SUPERPOSED = HEAD + """qubit[3] q;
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
"""A reset of a qubit in superposition (its partner keeps the outcome), then feedback."""

NESTED = HEAD + """qubit[5] q;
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
NESTED_P = {"00101": 0.25, "00111": 0.25, "01010": 0.25, "10000": 0.25}

ELSE_IF = HEAD + """qubit[6] q;
bit[3] r;
bit[3] o;
h q[0];
h q[1];
h q[2];
r = measure q[0:2];
if (r == 0) { x q[3]; } else if (r == 1) { x q[4]; } else if (r < 4) { h q[5]; }
else if (r == 5) { x q[3]; x q[4]; } else { s q[5]; y q[5]; }
o = measure q[3:5];
"""
"""An else-if chain on a 3-bit register; one link holds an h (non-Pauli feedback)."""

MASKED_H = HEAD + """qubit[2] q;
bit[2] c;
h q[0];
c[0] = measure q[0];
if (c[0]) h q[1];
c[1] = measure q[1];
"""
MASKED_H_P = {"00": 0.5, "01": 0.25, "11": 0.25}

MASKED_MIXED = HEAD + """qubit[4] q;
bit[2] c;
bit[3] o;
h q[0];
c[0] = measure q[0];
h q[1];
cx q[1], q[2];
if (c[0]) { s q[1]; h q[1]; cx q[1], q[3]; } else { sdg q[2]; h q[2]; }
if (c[0]) { c[1] = measure q[2]; }
x q[2];
o = measure q[1:3];
"""
"""Non-Pauli gates in both bodies, then a measurement of an uncertain qubit under a mask."""

MASKED_CERTAIN = HEAD + """qubit[3] q;
bit[3] c;
h q[0];
c[0] = measure q[0];
x q[1];
if (c[0]) { c[1] = measure q[1]; x q[2]; }
c[2] = measure q[2];
"""
"""A masked measurement of a certain qubit and a masked x: Pauli-only feedback."""

FEEDBACK = HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nif (c[0]) x q[1];\n" \
    "c[1] = measure q[1];\n"

NOISY_BODY = HEAD + """qubit[2] q;
bit[2] c;
h q[0];
c[0] = measure q[0];
if (c[0]) { @noise.bit_flip(0.3) x q[1]; }
@noise.bit_flip(0.1) measure q[1] -> c[1];
"""
_P11 = 0.5 * (0.7 * 0.9 + 0.3 * 0.1)
NOISY_BODY_P = {"11": _P11, "01": 0.5 - _P11, "10": 0.05, "00": 0.45}

RELATIONS = {"==": lambda x, k: x == k, "!=": lambda x, k: x != k, "<": lambda x, k: x < k,
             "<=": lambda x, k: x <= k, ">": lambda x, k: x > k, ">=": lambda x, k: x >= k}

CLIFF_1 = ("h", "s", "sdg", "sx", "sxdg", "x", "y", "z")
PAULI_1 = ("x", "y", "z", "id")


def random_clifford_dynamic(seed: int, noisy: bool, paulis_in_bodies: bool = False,
                            measures_in_bodies: bool = True) -> str:
    """4 qubits: random Clifford gates, a 4-bit mid-circuit register m read by conditions of
    every form, nested ifs with measures and resets inside bodies, every qubit reused, then
    f = measure q. ``noisy`` adds Pauli channels on gates, a two-qubit depolarizing CNOT and
    a readout error; ``paulis_in_bodies`` keeps the if bodies to Pauli gates, measures and
    resets; ``measures_in_bodies`` False moves the measure and the reset out of the bodies
    (the measure before its ``if``, the reset replaced by a gate)."""
    rng = np.random.default_rng(seed)
    n = 4
    rels = list(RELATIONS)

    def g(q: int | None = None, body: bool = False) -> str:
        q = int(rng.integers(n)) if q is None else q
        pool = PAULI_1 if body and paulis_in_bodies else CLIFF_1
        name = pool[int(rng.integers(len(pool)))]
        ann = ""
        if noisy and rng.random() < 0.4:
            p = rng.uniform(0.05, 0.3)
            ann = (f"@noise.depolarizing({p:.3f}, 1) ", f"@noise.bit_flip({p:.3f}) ",
                   f"@noise.phase_flip({p:.3f}) ", f"@noise.phase_damping({p:.3f}) ",
                   f"@noise.pauli({p / 3:.3f}, {p / 4:.3f}, {p / 5:.3f}) ")[
                       int(rng.integers(5))]
        return f"{ann}{name} q[{q}];"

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
    two = f"@noise.depolarizing({rng.uniform(0.05, 0.2):.3f}, 2) " if noisy else ""
    else_cx = "" if paulis_in_bodies else f" cx q[{b}], q[{c}];"
    lines = [f"qubit[{n}] q;", "bit[4] m;", f"bit[{n}] f;"]
    lines += [g(q) for q in range(n)] + ["h q[0];", f"{two}cx q[{a}], q[{b}];",
                                         f"cz q[{c}], q[{d}];"]
    lines += [f"{readout}m[0] = measure q[{a}];",
              f"if ({cond()}) {{ {g(body=True)} }} else {{ {g(body=True)}{else_cx} }}",
              g(), f"cx q[{d}], q[{a}];", f"m[1] = measure q[{b}];", f"reset q[{c}];"]
    if measures_in_bodies:
        lines += [f"if ({cond()}) {{ {g(body=True)} m[2] = measure q[{d}]; "
                  f"if ({cond()}) {{ {g(body=True)} }} else {{ reset q[{a}]; }} }}"]
    else:
        lines += [f"m[2] = measure q[{d}];",
                  f"if ({cond()}) {{ {g(body=True)} "
                  f"if ({cond()}) {{ {g(body=True)} }} else {{ {g(a, body=True)} }} }}"]
    lines += [g(), g(), f"m[3] = measure q[{c}];", f"if ({cond()}) {{ x q[{a}]; }}"]
    lines += [g(q) for q in range(n)] + ["f = measure q;"]
    return HEAD + "\n".join(lines) + "\n"


# ---------------------------------------------------------------- distributions

@pytest.mark.parametrize("prep, post", [("x q[0];", ""), ("h q[0];", ""),
                                        ("h q[0];\ns q[0];", "sdg q[2];\nh q[2];"),
                                        ("", "")], ids=["one", "plus", "plus_i", "zero"])
def test_teleportation(prep: str, post: str) -> None:
    check_all(TELEPORT.format(prep=prep, post=post), seed=1)


def test_teleport_of_one_is_always_one() -> None:
    res = run_stab(TELEPORT.format(prep="x q[0];", post=""), seed=2)
    assert all(bit(k, 2) == 1 for k in res.counts) and len(res.counts) == 4
    for key in res.counts:
        assert near(res.counts[key] / SHOTS, 0.25, SHOTS), res.counts
    res = run_stab(TELEPORT.format(prep="h q[0];\ns q[0];", post="sdg q[2];\nh q[2];"), seed=3)
    assert all(bit(k, 2) == 0 for k in res.counts) and len(res.counts) == 4


@pytest.mark.parametrize("noise", [False, True], ids=["noiseless", "noisy"])
def test_repetition_code_syndrome_and_correction(noise: bool) -> None:
    """d = 3 (6 qubits), two rounds; noisy: bit flips on the data each round and on the
    syndrome readout."""
    kw = {"idle": "@noise.bit_flip(0.08)", "readout": "@noise.bit_flip(0.05) "} if noise else {}
    text = repetition(3, 2, flips=(1,), **kw)
    res = check_all(text, seed=4, noisy=noise)
    if not noise:
        assert res.counts == {"111000": SHOTS}


def test_repetition_code_with_depolarizing_checks() -> None:
    """Two-qubit depolarizing noise on every check CNOT: the tableau against the noisy
    state-vector route (the density-matrix walk of 2^9 branches with 16-term channels is too
    slow for the exact distribution)."""
    text = repetition(3, 2, cx="@noise.depolarizing(0.05, 2) ", idle="@noise.phase_flip(0.1)")
    res = run_stab(text, seed=5)
    sv = run_sv(text, "batched_trajectory_dynamic", seed=6)
    check_same(res.counts, sv.counts)


def test_reset_reuse() -> None:
    res = check_all(RESET_REUSE, seed=7)
    assert all(bit(k, 2) == 0 and bit(k, 3) == bit(k, 1) for k in res.counts)
    check_all(RESET_SUPERPOSED, seed=8)


@pytest.mark.parametrize("prep", ["h q[0];", "x q[0];", "sx q[0];", ""])
def test_reset_reads_zero(prep: str) -> None:
    text = HEAD + f"qubit[1] q;\nbit[1] c;\n{prep}\nreset q[0];\nc[0] = measure q[0];\n"
    assert run_stab(text, seed=9, shots=1000).counts == {"0": 1000}


def test_a_reset_nothing_later_uses_is_dropped() -> None:
    """A trailing reset, one in an ``if`` body included, leaves no column, and the chunk stays
    on the shared tableau; a reset followed by a channel or a measure stays."""
    from qhubsim import clifford_dynamic as cd

    text = HEAD + ("qubit[3] q;\nbit[3] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\n"
                   "c[1] = measure q[1];\nif (c[2]) { reset q[1]; } else { reset q[0]; x q[2]; }\n"
                   "c[2] = measure q[2];\n")
    program = cd.lower_dynamic(parse(text + "reset q;\n"))
    assert program.columns == 0 and not program.may_split
    res = run_stab(text + "reset q;\n", seed=6)
    assert set(res.counts) == {"100", "111"} and near(res.counts["111"] / SHOTS, 0.5, SHOTS)
    noisy = HEAD + ("qubit[1] q;\nbit[2] c;\nx q[0];\nc[0] = measure q[0];\nreset q[0];\n"
                    "@noise.bit_flip(1.0) id q[0];\n")
    assert cd.lower_dynamic(parse(noisy)).columns == 2
    assert run_stab(noisy, shots=64).counts == {"01": 64}
    assert run_stab(noisy + "c[1] = measure q[0];\n", shots=64).counts == {"11": 64}


def test_nested_if_else() -> None:
    res = check_all(NESTED, seed=10)
    assert set(res.counts) == set(NESTED_P)


def test_else_if_chain() -> None:
    res = check_all(ELSE_IF, seed=11)
    for key in res.counts:
        r, o = int(key[-3:], 2), key[:3]
        if r == 0:
            assert o == "001"
        elif r == 1:
            assert o == "010"
        elif r == 5:
            assert o == "011"
        elif r >= 4:
            assert o == "100"                               # s y on |0>: |1>


@pytest.mark.parametrize("k", [0, 3, 5, 7])
def test_register_conditions_with_all_six_relations(k: int) -> None:
    """A 3-bit register in a uniform superposition (8 histories); output qubit 3 + i is
    flipped when ``r <rel_i> k``: every key's output bits are the relations of its own r."""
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
    res = run_stab(text, seed=12, shots=2000)
    seen = set()
    for key in res.counts:
        r = int(key[-3:], 2)
        seen.add(r)
        for i, (rel, holds) in enumerate(RELATIONS.items()):
            assert bit(key, 3 + i) == int(holds(r, k)), f"r={r} {rel} {k}: key {key}"
    assert seen == set(range(8))


def test_condition_on_a_register_wider_than_64_bits() -> None:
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
    res = run_stab(text, seed=13, shots=4000)
    assert len(res.counts) == 4
    for key in res.counts:
        hi, lo = bit(key, 65), bit(key, 3)
        assert all(bit(key, b) == 0 for b in range(70) if b not in (3, 65))
        assert bit(key, 70) == (hi & lo) and bit(key, 71) == hi
        assert bit(key, 72) == int(not (lo and not hi))


@pytest.mark.parametrize("text, exact", [(MASKED_H, MASKED_H_P), (MASKED_MIXED, None),
                                         (MASKED_CERTAIN, {"000": 0.5, "111": 0.5})],
                         ids=["masked_h", "masked_mixed", "masked_certain"])
def test_masked_feedback(monkeypatch: pytest.MonkeyPatch, text: str, exact) -> None:
    """A non-Pauli gate under a mask (``if (c) h q;``), or a measurement of an uncertain
    qubit under one, sends the shots to the full batch (each its own x/z); Pauli feedback
    and a masked measurement of a certain qubit keep the shared x/z."""
    spy = Spy(monkeypatch)
    res = check_all(text, seed=14)
    if exact is not None:
        assert set(res.counts) == set(exact)
        for key, p in exact.items():
            assert near(res.counts[key] / SHOTS, p, SHOTS)
    full = text is not MASKED_CERTAIN
    assert spy.last.chunks >= 1 and spy.last.full_chunks == (spy.last.chunks if full else 0)


@pytest.mark.parametrize("seed", [51, 52, 53])
def test_random_dynamic_clifford_circuit(seed: int) -> None:
    check_all(random_clifford_dynamic(seed, noisy=False), seed=seed)


@pytest.mark.parametrize("seed", [61, 62, 63])
def test_random_noisy_dynamic_clifford_circuit(seed: int) -> None:
    check_all(random_clifford_dynamic(seed, noisy=True), seed=seed, noisy=True)


@pytest.mark.parametrize("seed, measures", [(71, True), (72, True), (73, False), (74, False)])
def test_random_pauli_feedback(monkeypatch: pytest.MonkeyPatch, seed: int,
                               measures: bool) -> None:
    """Bodies of Pauli gates, with a measure and a reset in them or not: the distribution is
    exact either way. With them a chunk leaves the shared x/z when a measure or reset in a
    body meets an uncertain qubit; without them nothing under a mask can change x/z, so the
    one chunk keeps the shared tableau (``full_chunks`` 0, and ``may_split`` is false)."""
    from qhubsim import clifford_dynamic as cd

    text = random_clifford_dynamic(seed, noisy=True, paulis_in_bodies=True,
                                   measures_in_bodies=measures)
    spy = Spy(monkeypatch)
    check_all(text, seed=seed, noisy=True)
    assert spy.last.chunks == 1
    assert cd.lower_dynamic(parse(text)).may_split == measures
    if not measures:
        assert spy.last.full_chunks == 0


def test_noise_inside_a_body_and_on_a_readout() -> None:
    res = run_stab(NOISY_BODY, seed=15)
    check_fit(res.counts, NOISY_BODY_P)
    for key, p in NOISY_BODY_P.items():
        assert near(res.counts.get(key, 0) / SHOTS, p, SHOTS)
    check_fit(res.counts, dynamic_distribution(parse(NOISY_BODY)))
    check_same(res.counts, run_sv(NOISY_BODY, "batched_trajectory_dynamic", seed=16).counts)


def placed(text: str, mapping: dict[int, int], n: int) -> str:
    """``text`` (HEAD, then its ``qubit[k] q;`` line) with qubit i moved to ``mapping[i]`` of
    an ``n``-qubit register; single indices only (a slice ``q[a:b]`` is left as written)."""
    import re

    body = text.split("\n", 2)[2]
    head, rest = body.split("\n", 1)
    assert head.startswith("qubit[")
    return HEAD + f"qubit[{n}] q;\n" + re.sub(
        r"q\[(\d+)\]", lambda m: f"q[{mapping[int(m.group(1))]}]", rest)


def test_across_word_boundaries() -> None:
    """Teleportation and a distance-3 repetition code placed on qubits that straddle the
    64-bit word boundaries of a 130-qubit register: the compact circuits' distributions."""
    tele = TELEPORT.format(prep="h q[0];", post="")
    for mapping in ({0: 62, 1: 63, 2: 64}, {0: 127, 1: 64, 2: 129}):
        text = placed(tele, mapping, 130)
        res = run_stab(text, seed=17)
        check_fit(res.counts, dynamic_distribution(parse(tele)))
    rep = repetition(3, 2, flips=(2,), idle="@noise.bit_flip(0.1)")
    mapping = {0: 63, 1: 64, 2: 127, 3: 0, 4: 128, 5: 65}
    res = run_stab(placed(rep, mapping, 130), seed=18)
    check_fit(res.counts, dynamic_distribution(parse(rep)))


def test_the_per_shot_tableau_across_word_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full batch (a tableau per shot) above 64 qubits: MASKED_MIXED (non-Pauli gates in
    both bodies, then a masked measurement of an uncertain qubit) on qubits 62, 64, 127 and 129
    of a 130-qubit register, three words, run with the shared x/z first (it switches) and as
    the full batch from the start: both fit the compact circuit's exact distribution, with
    the same counts."""
    from qhubsim import clifford_dynamic as cd

    compact = MASKED_MIXED.replace("o = measure q[1:3];",
                                   "o[0] = measure q[1];\no[1] = measure q[2];\n"
                                   "o[2] = measure q[3];")
    assert "q[1:3]" not in compact
    exact = dynamic_distribution(parse(compact))
    text = placed(compact, {0: 62, 1: 64, 2: 127, 3: 129}, 130)
    spy = Spy(monkeypatch)
    shared = run_stab(text, seed=31, shots=4000)
    assert spy.last.chunks >= 1 and spy.last.full_chunks == spy.last.chunks
    check_fit(shared.counts, exact)
    with monkeypatch.context() as m:
        m.setattr(cd, "_SHARED_XZ", False)
        full = run_stab(text, seed=31, shots=4000)
    check_fit(full.counts, exact)
    assert full.counts == shared.counts


# ---------------------------------------------------------------- deterministic

def test_deterministic_cases() -> None:
    """Exact keys: last write wins, an unwritten clbit reads 0, a qubit measured into two
    clbits, noise order, a 2000-link else-if chain and the deepest nested if."""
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
    assert run_stab(text, seed=19, shots=500).counts == {"10": 500}
    text = HEAD + "qubit[2] q;\nbit[3] c;\nreset q[1];\nif (c[2]) x q[0];\nif (!c[2]) x q[1];\n" \
        "c[0] = measure q[0];\nc[1] = measure q[1];\n"
    assert run_stab(text, shots=100).counts == {"010": 100}
    text = HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nc[1] = measure q[0];\n"
    res = run_stab(text, seed=20)
    assert set(res.counts) == {"00", "11"} and near(res.counts["11"] / SHOTS, 0.5, SHOTS)
    text = HEAD + ("qubit[1] q;\nbit[2] c;\n@noise.phase_flip(1.0) h q[0];\nh q[0];\n"
                   "c[0] = measure q[0];\nreset q[0];\n@noise.bit_flip(1.0) c[1] = measure q[0];\n")
    assert run_stab(text, shots=64).counts == {"11": 64}

    links, k, nbits = 2000, 1337, 11

    def xs(v: int) -> str:
        return " ".join(f"x q[{b}];" for b in range(nbits) if v >> b & 1)

    chain = " else ".join(f"if (c == {j}) {{ {xs(j)} }}" for j in range(links))
    text = HEAD + (f"qubit[{nbits}] q;\nbit[{nbits}] c;\nbit[{nbits}] o;\n{xs(k)}\n"
                   f"c = measure q;\n{chain}\no = measure q;\n")
    assert run_stab(text, shots=100).counts == {"0" * nbits + format(k, f"0{nbits}b"): 100}

    from qhubsim.qasm3.parser import MAX_IF_NESTING

    text = HEAD + ("qubit[2] q;\nbit[2] c;\nx q[0];\nc[0] = measure q[0];\n"
                   + "if (c[0]) " * MAX_IF_NESTING + "@noise.phase_flip(0.3) x q[1];\n"
                   "c[1] = measure q[1];\n")
    assert run_stab(text, shots=50).counts == {"11": 50}


# qiskit.qasm3.dumps' definitions (qiskit 2.5.2, and 1.4.6 with ecr from rzx(pi/4) pieces):
# each the built-in up to a global phase.
_SXDG_DEF = "gate sxdg _gate_q_0 {\n  s _gate_q_0;\n  h _gate_q_0;\n  s _gate_q_0;\n}\n"
ECR_REDEFS = {
    "builtin": "",
    "qiskit2": _SXDG_DEF + ("gate ecr _gate_q_0, _gate_q_1 {\n  s _gate_q_0;\n  sx _gate_q_1;\n"
                            "  cx _gate_q_0, _gate_q_1;\n  x _gate_q_0;\n}\n"),
    "qiskit1": _SXDG_DEF + ("gate rzx(p0) _gate_q_0, _gate_q_1 {\n  h _gate_q_1;\n"
                            "  cx _gate_q_0, _gate_q_1;\n  rz(p0) _gate_q_1;\n"
                            "  cx _gate_q_0, _gate_q_1;\n  h _gate_q_1;\n}\n"
                            "gate ecr _gate_q_0, _gate_q_1 {\n  rzx(pi/4) _gate_q_0, _gate_q_1;\n"
                            "  x _gate_q_0;\n  rzx(-pi/4) _gate_q_0, _gate_q_1;\n}\n"),
}
# Each if body runs only on the outcome ECR's operand order gives (ECR(a, b) maps Z_a -> -Z_a
# and X_b -> X_b), so every shot reads 1101111 (f[4] ... f[0] m[1] m[0]).
ECR_SX_DYNAMIC = ("qubit[5] q;\nbit[2] m;\nbit[5] f;\nh q[1];\necr q[0], q[1];\nh q[1];\n"
                  "m[0] = measure q[0];\nif (m[0]) { h q[2]; ecr q[3], q[2]; h q[2]; }\n"
                  "m[1] = measure q[3];\n"
                  "if (m[1]) { sxdg q[1]; s q[1]; h q[1]; sx q[4]; sdg q[4]; h q[4]; }\n"
                  "f = measure q;\n")


@pytest.mark.parametrize("defs", list(ECR_REDEFS.values()), ids=list(ECR_REDEFS))
def test_ecr_sx_and_sxdg_in_if_bodies_match_the_state_vector(defs: str) -> None:
    text = HEAD + defs + ECR_SX_DYNAMIC
    assert _plan_route(parse(text)) == ROUTE
    assert run_stab(text, seed=8, shots=400).counts == {"1101111": 400}
    assert run_sv(text, "shot_branching", seed=8, shots=400).counts == {"1101111": 400}


def test_pauli_noise_on_ecr_and_sxdg_with_feedback() -> None:
    """depolarizing(0.2, 2) on ECR(0, 1), feedback on its outcome, a bit flip on an sxdg in
    the body: the tableau against the exact distribution and the trajectory route."""
    text = HEAD + ("qubit[3] q;\nbit[1] m;\nbit[3] f;\nh q[1];\n"
                   "@noise.depolarizing(0.2, 2) ecr q[0], q[1];\nh q[1];\nm[0] = measure q[0];\n"
                   "if (m[0]) { @noise.bit_flip(0.1) sxdg q[2]; s q[2]; h q[2]; }\n"
                   "f = measure q;\n")
    assert _plan_route(parse(text)) == ROUTE
    check_all(text, seed=21, noisy=True)


def test_repetition_code_corrects_isolated_errors() -> None:
    """Errors whose fired checks touch no other error's (data 2 of d = 5; 1 and 4 of d = 7;
    every third of d = 25): every shot ends in logical 1 with an all-zero last syndrome.
    Errors on data 1 and 3 of d = 5 fire checks 0 to 3, so the decoder also flips data 2
    (checks 1 and 2 both fired) and the second round corrects it: the last syndrome reads
    checks 1 and 2, on every shot."""
    for d, flips in ((5, (2,)), (7, (1, 4)), (25, tuple(range(0, 24, 3)))):
        res = run_stab(repetition(d, 2, flips=flips), seed=21, shots=300)
        assert res.counts == {"1" * d + "0" * d: 300}, (d, flips)
    res = run_stab(repetition(5, 2, flips=(1, 3)), seed=21, shots=300)
    assert res.counts == {"11111" + "00110": 300}


def test_ghz_with_a_reset_at_1000_qubits() -> None:
    n = 1000
    text = HEAD + f"qubit[{n}] q;\nbit[{n}] c;\nreset q[0];\nh q[0];\n" + "".join(
        f"cx q[{q}], q[{q + 1}];\n" for q in range(n - 1)) + "c = measure q;\n"
    res = run_stab(text, seed=22, shots=2000)
    assert set(res.counts) == {"0" * n, "1" * n}
    assert all(near(v / 2000, 0.5, 2000) for v in res.counts.values()), res.counts
    assert res.metadata["blocks"] == n


# ---------------------------------------------------------------- chunks, the full batch, seeds

CHUNK_CASES = {"repetition_noisy": repetition(3, 2, idle="@noise.depolarizing(0.2, 1)",
                                              readout="@noise.bit_flip(0.1) "),
               "masked_mixed": MASKED_MIXED,
               "random_noisy": random_clifford_dynamic(81, noisy=True)}


@pytest.mark.parametrize("name", list(CHUNK_CASES))
def test_chunks_and_the_full_batch_give_the_same_counts(monkeypatch: pytest.MonkeyPatch,
                                                        name: str) -> None:
    """999 shots in one chunk, in chunks of 64 (a byte budget of 1), and with the shots
    each holding their own tableau from the start: the same counts, bit for bit."""
    from qhubsim import clifford_dynamic as cd

    text = CHUNK_CASES[name]
    spy = Spy(monkeypatch)
    whole = run_stab(text, seed=23, shots=999)
    assert spy.last.chunks == 1
    with monkeypatch.context() as m:
        m.setattr(cd, "STABILIZER_DYNAMIC_CHUNK_BYTES", 1)
        chunked = run_stab(text, seed=23, shots=999)
    assert spy.last.chunk == 64 and spy.last.chunks == 16
    assert chunked.counts == whole.counts
    with monkeypatch.context() as m:
        m.setattr(cd, "_SHARED_XZ", False)
        full = run_stab(text, seed=23, shots=999)
    assert spy.last.full_chunks == spy.last.chunks == 1
    assert full.counts == whole.counts
    with monkeypatch.context() as m:
        m.setattr(cd, "_SHARED_XZ", False)
        m.setattr(cd, "STABILIZER_DYNAMIC_CHUNK_BYTES", 1)
        assert run_stab(text, seed=23, shots=999).counts == whole.counts


def test_the_shared_and_the_full_batch_fit_the_same_distribution(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Pauli feedback with noise on the shared x/z, and forced onto the full batch: both fit
    the exact distribution."""
    from qhubsim import clifford_dynamic as cd

    text = repetition(3, 2, idle="@noise.bit_flip(0.1)", readout="@noise.bit_flip(0.05) ")
    exact = dynamic_distribution(parse(text))
    spy = Spy(monkeypatch)
    shared = run_stab(text, seed=24)
    assert spy.last.full_chunks == 0
    check_fit(shared.counts, exact)
    monkeypatch.setattr(cd, "_SHARED_XZ", False)
    full = run_stab(text, seed=25)
    assert spy.last.full_chunks == spy.last.chunks
    check_fit(full.counts, exact)


def test_seeds() -> None:
    text = random_clifford_dynamic(82, noisy=True)
    a, b, c = (run_stab(text, seed=s, shots=3000).counts for s in (5, 5, 6))
    assert a == b and a != c
    top = run_stab(FEEDBACK, seed=(1 << 64) - 1, shots=100)
    assert set(top.counts) <= {"00", "11"}


def test_fusion_does_not_apply() -> None:
    a = run_stab(random_clifford_dynamic(83, noisy=False), seed=3, shots=2000, fusion=5)
    b = run_stab(random_clifford_dynamic(83, noisy=False), seed=3, shots=2000)
    assert a.counts == b.counts and a.metadata["fusion_width"] == 0


# ---------------------------------------------------------------- routing and metadata

def test_routing() -> None:
    noisy = FEEDBACK.replace("if (c[0]) x q[1];",
                             "if (c[0]) { @noise.depolarizing(0.1, 1) x q[1]; }")
    reuse = HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nh q[0];\n" \
        "c[1] = measure q[0];\n"
    t_body = FEEDBACK.replace("x q[1];", "{ x q[1]; t q[1]; }")
    damped = FEEDBACK.replace("x q[1];", "{ @noise.amplitude_damping(0.1) x q[1]; }")
    for text, sv in ((FEEDBACK, "shot_branching"), (noisy, "batched_trajectory_dynamic"),
                     (reuse, "shot_branching")):
        circuit = parse(text)
        assert circuit.is_dynamic
        assert _plan_route(circuit) == _plan_route(circuit, "auto") == ROUTE
        assert _plan_route(circuit, "stabilizer") == ROUTE
        assert _plan_route(circuit, "statevector") == sv
        assert _plan_route(circuit, return_statevector=True) == sv
        a = run_stab(text, seed=3, shots=500)
        b = run_stab(text, seed=3, shots=500, method="stabilizer")
        assert a.counts == b.counts
        assert run_sv(text, sv, shots=50).metadata["method"] == "statevector"
    assert _plan_route(parse(t_body)) == "shot_branching"
    assert _plan_route(parse(damped)) == "batched_trajectory_dynamic"
    assert ROUTE in engine_mod.ROUTES and engine_mod.ROUTE_METHOD[ROUTE] == "stabilizer"
    assert engine_mod.HOST_ROUTES == ("stabilizer", ROUTE)


def _gates_in_order(ops):
    """The Gates of ``ops`` in the order the dynamic lowering emits them: each ``if`` body
    in turn (an else-if chain link by link, then its final else body)."""
    from qhubsim.ir import Gate, IfElse, else_chain

    for op in ops:
        if isinstance(op, IfElse):
            chain = else_chain(op)
            for body in [link.then_ops for link in chain] + [chain[-1].else_ops]:
                yield from _gates_in_order(body)
        elif isinstance(op, Gate):
            yield op


def test_the_planner_reads_the_matrix_the_lowering_reads(monkeypatch: pytest.MonkeyPatch
                                                         ) -> None:
    """On a dynamic circuit the route planner tests each gate's fusion Block (which reads an
    entry within ``fusion.STRUCTURE_TOL`` of its structural value as that value), the very
    matrix ``lower_dynamic`` reads: both get one cached table object, so they cannot fall on
    two sides of ``CLIFFORD_TOL``. A static circuit's planner and lowering both read the
    gate's own matrix. Made visible with the structure tolerance widened to 1e-3:
    ``U(1e-4, 0, pi/2)`` is not Clifford by its matrix (an off-diagonal share of 5e-5), but
    as a Block it is S."""
    from qhubsim import clifford, fusion
    from qhubsim import clifford_dynamic as cd

    near_s = (HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\n"
              "if (c[0]) U(1e-4, 0, pi/2) q[1];\nc[1] = measure q[1];\n")
    static = HEAD + "qubit[1] q;\nbit[1] c;\nU(1e-4, 0, pi/2) q[0];\nc[0] = measure q[0];\n"
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "STRUCTURE_TOL", 1e-3)
        assert _plan_route(parse(near_s)) == ROUTE                 # the lowering's verdict
        g = next(op for op in _gates_in_order(parse(near_s).ops) if op.name == "U")
        assert clifford.clifford_table(g.matrix) is None           # by its matrix: no
        assert clifford.gate_table(g) is None
        block, s = clifford.gate_table(g, as_block=True), clifford.clifford_table(
            np.diag([1, 1j]))                                      # as its Block: S
        assert np.array_equal(block.image, s.image) and np.array_equal(block.sign, s.sign)
        cd.lower_dynamic(parse(near_s))
        assert sum(run_stab(near_s, seed=4, shots=200).counts.values()) == 200
        assert _plan_route(parse(static)) == "state_vector"         # static: by the matrix
    for text in (MASKED_MIXED, random_clifford_dynamic(52, noisy=True)):
        circuit = parse(text)
        steps = [ins for ins in cd.lower_dynamic(circuit).instrs
                 if isinstance(ins, clifford._GateStep)]
        gates = [g for g in _gates_in_order(circuit.ops)
                 if not (g.noise and np.array_equal(g.matrix, np.eye(len(g.matrix))))]
        assert len(steps) == len(gates) > 5
        for g, step in zip(gates, steps):
            assert step.qubits == g.qubits
            assert clifford.gate_table(g, as_block=True) is step.table


def test_refusals() -> None:
    t_body = FEEDBACK.replace("x q[1];", "{ x q[1]; t q[1]; }")
    with pytest.raises(EngineError) as exc:
        simulate(t_body, device="cpu", method="stabilizer")
    err = exc.value
    assert (err.code, err.exit_code) == ("ENGINE_FEATURE_UNSUPPORTED", 5)
    assert "gate 't' on qubit(s) 1" in err.reason and "shot_branching" in err.hint
    with pytest.raises(EngineError) as exc:
        simulate(FEEDBACK, device="cpu", method="stabilizer", return_statevector=True)
    assert "tableau" in exc.value.reason and "method stabilizer" in exc.value.reason
    with pytest.raises(EngineError) as exc:
        simulate(FEEDBACK, device="cpu", return_statevector=True)
    assert "dynamic" in exc.value.reason and "shot_branching" in exc.value.reason
    with pytest.raises(EngineError) as exc:
        simulate(FEEDBACK, device="cpu", method="density_matrix")
    hint = exc.value.hint
    assert "statevector" in hint and "shot_branching" in hint and ROUTE in hint


@pytest.mark.parametrize("precision", ["single", "double"])
def test_metadata(precision: str) -> None:
    res = run_stab(TELEPORT.format(prep="x q[0];", post=""), shots=10, precision=precision)
    md = res.metadata
    assert list(md) == KEYS
    assert md["precision"] == {"single": "complex64", "double": "complex128"}[precision]
    assert md["blocks"] == 7                                  # x h cx cx h, and x, z
    assert md["noise_present"] is False and md["sampling_mode"] == "average"
    for key in ("parse_time_s", "fusion_time_s", "compute_time_s", "total_time_s"):
        assert isinstance(md[key], float) and md[key] >= 0.0
    md = run_stab(NOISY_BODY, shots=33, sampling_mode="per_trajectory").metadata
    assert md["noise_present"] is True and md["trajectories"] == 33
    assert md["sampling_mode"] == "per_trajectory" and md["blocks"] == 2      # h, x


def test_any_device_runs_on_the_host(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """``device="gpu"`` is recorded and no GPU is started; a GPU backend handed to ``run`` is
    recorded by its device name."""
    if backend.name == "cupy":
        md = run(parse(FEEDBACK), RunOptions(shots=10), backend).metadata
        assert md["dispatch_path"] == ROUTE and md["requested_device"] == backend.device
    md = simulate(FEEDBACK, shots=10, device=device_of(backend)).metadata
    assert (md["backend"], md["device"], md["dispatch_path"]) == ("numpy", "cpu", ROUTE)
    assert md.get("requested_device") == ("gpu" if backend.name == "cupy" else None)

    def no_gpu():
        raise AssertionError("a GPU backend was started")

    monkeypatch.setattr(backend_mod, "_cupy_backend", no_gpu)
    md = simulate(FEEDBACK, shots=10, device="gpu").metadata
    assert md["dispatch_path"] == ROUTE and md["requested_device"] == "gpu"


def test_the_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refused one byte below the counted need (the shared tableau and one chunk of 64
    shots, the full batch counted when a body holds a non-Pauli gate or a measure), before
    any shot runs; at the need it runs in chunks of 64."""
    from qhubsim import clifford_dynamic as cd

    for text in (repetition(25, 2, idle="@noise.bit_flip(0.01)"), MASKED_MIXED):
        circuit = parse(text)
        program = cd.lower_dynamic(circuit)
        need = cd.dynamic_bytes(program, circuit.num_clbits, 1000)
        assert need > min(1000, 1 << circuit.num_clbits) * circuit.num_clbits      # the counts
        assert need > cd.dynamic_bytes(program, circuit.num_clbits, 10)    # chunks of 10
        spy = Spy(monkeypatch)
        monkeypatch.setattr(Backend, "free_memory", lambda self, need=need: need - 1)
        with pytest.raises(ResourceError) as exc:
            simulate(text, shots=1000, device="cpu")
        err = exc.value
        assert err.code == "RESOURCE_MEMORY_INFEASIBLE" and f"{need:,} bytes" in err.reason
        assert f"stabilizer tableau of {circuit.num_qubits} qubits" in err.reason
        assert "fewer shots, fewer measured bits" in err.hint
        assert spy.runs == []
        monkeypatch.setattr(Backend, "free_memory", lambda self, need=need: need)
        assert sum(run_stab(text, shots=1000).counts.values()) == 1000
        assert spy.last.chunk == 64
        monkeypatch.undo()
    assert cd.lower_dynamic(parse(MASKED_MIXED)).may_split
    assert not cd.lower_dynamic(parse(repetition(3, 1))).may_split


def test_the_final_fill_holds_what_the_guard_counts(traced: None) -> None:
    """A wide terminal register on the dynamic route (601 clbits, 600 of them read at the
    end, 4096 shots in one chunk): filling in the deferred reads (``_Chunk.keys``) holds no
    more than ``_shot_bytes`` counts per shot for that step (three bytes of work per clbit,
    one per final read, the signs' row products), and gives the keys of the plain fill."""
    from qhubsim import clifford_dynamic as cd

    n, shots = 600, 4096
    text = (HEAD + f"qubit[{n}] q;\nbit[1] m;\nbit[{n}] c;\nh q[0];\nm[0] = measure q[0];\n"
            "if (m[0]) x q[1];\n" + "".join(f"h q[{q}];\n" for q in range(2, n, 2))
            + "".join(f"cx q[{q}], q[{q + 1}];\n" for q in range(2, n - 1, 2))
            + "c = measure q;\n")
    circuit = parse(text)
    program = cd.lower_dynamic(circuit)
    assert len(program.deferred) == n and circuit.num_clbits == n + 1
    key = engine_mod._stream_keys(5, 4)[0]

    def walked() -> cd._Chunk:
        chunk = cd._Chunk(program, circuit.num_clbits, 0, shots, key, True)
        chunk.walk([])
        return chunk

    ref = walked()
    finals = np.stack([ref.measure(q, program.columns + j, None)
                       for j, q in enumerate(program.deferred)])
    at = np.full(n, -1, dtype=np.int64)
    at[list(program.deferred)] = np.arange(n)
    ri, ci = np.nonzero(ref.defer >= 0)
    assert ri.size == shots * n
    want = ref.clbits.copy()
    want[ri, ci] = finals[at[ref.defer[ri, ci]], ri]
    del ref, finals, ri, ci
    chunk = walked()
    with peak_bytes(backend_mod.get_backend("cpu")) as mem:
        got = chunk.keys()
    assert np.array_equal(got, want)
    assert np.unique(want[:, 1:], axis=0).shape[0] > shots // 2      # random keys, read late
    budget = shots * (3 * circuit.num_clbits + n + 2 * 2 * n // 8) + (1 << 16)
    assert mem["extra"] <= budget, (mem["extra"], budget)


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "qhubsim", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=600)


def test_cli(tmp_path: Path) -> None:
    (tmp_path / "tele.qasm").write_text(TELEPORT.format(prep="x q[0];", post=""),
                                        encoding="utf-8")
    out = tmp_path / "out.json"
    for extra in ((), ("--method", "stabilizer")):
        proc = run_cli("--input", "tele.qasm", "--output", str(out), "--shots", "300",
                       "--device", "cpu", *extra, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        blob = json.loads(out.read_text(encoding="utf-8"))
        assert (blob["metadata"]["method"], blob["metadata"]["dispatch_path"]) == (
            "stabilizer", ROUTE)
        assert sum(blob["counts"].values()) == 300 and all(k[0] == "1" for k in blob["counts"])


# ---------------------------------------------------------------- the performance floor

def _floor_case(kind: str, n: int) -> tuple[str, Callable[[str], bool]]:
    if kind == "teleport_chain":
        return teleport_chain(n), lambda key: key[0] == "1"
    d = n // 2
    text = repetition(d, 3, idle="@noise.bit_flip(0.01)", cx="@noise.depolarizing(0.002, 2) ",
                      readout="@noise.bit_flip(0.01) ")
    return text, lambda key: key[:d].count("1") > d // 2           # logical 1 kept


@pytest.mark.slow            # a wall-clock bound (generous: 10 s, measured 0.1 to 0.3 s)
@pytest.mark.parametrize("kind", ["teleport_chain", "repetition_code"])
def test_performance_floor_50_qubits(kind: str) -> None:
    """n = 50, 10 000 shots, under 10 s (measured on an AMD EPYC 7763)."""
    text, ok = _floor_case(kind, 50)
    t = time.perf_counter()
    res = run_stab(text, seed=26, shots=10_000)
    elapsed = time.perf_counter() - t
    assert all(ok(k) for k in res.counts)
    md = res.metadata
    print(f"PERF {kind} n=50 shots=10000: total {elapsed:.2f} s, compute "
          f"{md['compute_time_s']:.2f} s, lowering {md['fusion_time_s']:.2f} s, "
          f"{md['blocks']} gates")
    assert elapsed < 10, elapsed


@pytest.mark.slow            # a wall-clock bound (generous: 900 s, measured 1 to 5 s)
@pytest.mark.parametrize("kind", ["teleport_chain", "repetition_code"])
def test_performance_1000_qubits(kind: str) -> None:
    """n = 1000, 1000 shots: completes (the lane's limit is 30 minutes)."""
    text, ok = _floor_case(kind, 1000)
    t = time.perf_counter()
    res = run_stab(text, seed=27, shots=1000)
    elapsed = time.perf_counter() - t
    assert all(ok(k) for k in res.counts)
    md = res.metadata
    print(f"PERF {kind} n=1000 shots=1000: total {elapsed:.2f} s, compute "
          f"{md['compute_time_s']:.2f} s, lowering {md['fusion_time_s']:.2f} s, "
          f"{md['blocks']} gates")
    assert elapsed < 900, elapsed
