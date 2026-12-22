# SPDX-License-Identifier: AGPL-3.0-or-later
"""The batched_trajectory route: static noisy circuits as row batches of trajectories.

Statistics. Every run fixes its seed. A frequency is checked against its exact value with a
5σ bound, σ from the binomial formula computed here:

* ``per_trajectory`` mode: every shot is an independent draw from the noisy distribution,
  so a key of probability p over S shots has frequency variance p (1 - p) / S.
* ``average`` mode: T trajectories, m samples each (m = ``min(S, max(1024, ceil(16 S /
  T)))``), the summed counts rescaled to S. In the circuits checked
  this way every trajectory gives a key probability q or 0 (q = 1: the trajectory ends in a
  basis state; q = 1/2: in a Bell state), so the key's frequency has variance
  (q p - p²) / T + p (1 - q) / (T m); the rescale's rounding moves a key by less than one
  count, 1/S, which the bound adds.

The sizes keep a correct engine's chance of failing one check near 1e-6 (the binomial tail
at these sizes is a little heavier than the normal 5.7e-7) and a test's checks together
below 1e-5. Distributions over many keys use the χ² fit of ``reference.chi2_fit`` at its
1e-6 bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

import qhubsim.channel_apply as channel_mod
import qhubsim.engine as engine_mod
import qhubsim.noise as noise_mod
from qhubsim import _threads, simulate
from qhubsim.backend import Backend
from qhubsim.channel_apply import apply_channel, apply_channel_with
from qhubsim.engine import AUTO_TRAJECTORIES, _averaged_samples_per_trajectory, _rescale_counts
from qhubsim.errors import EngineError, InternalError, ResourceError
from qhubsim.noise import Channel, depolarizing_weights, make_channel
from qhubsim.qasm3 import parse
from qhubsim.result import Result
from qhubsim.state import StateBatch

from conftest import device_of
from memtrack import device_of_size, peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import (
    MIXED_NOISE,
    apply_ref,
    chi2_bound,
    chi2_fit,
    noisy_distribution,
    random_unitary,
)

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
PT_SHOTS = 20_000          # per_trajectory shots of the frequency tests
AV_TRAJ, AV_SHOTS = 2_000, 400


def qasm(n: int, body: str, clbits: int | None = None) -> str:
    return HEAD + f"qubit[{n}] q;\nbit[{n if clbits is None else clbits}] c;\n" + body


def run_noisy(text: str, backend: Backend, **kw) -> Result:
    res = simulate(text, device=device_of(backend), method="statevector", **kw)
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory" and md["noise_present"] is True
    assert sum(res.counts.values()) == res.shots
    assert list(res.counts) == sorted(res.counts)
    return res


def freq(counts: dict[str, int], key: str) -> float:
    return counts.get(key, 0) / sum(counts.values())


MODES = ["per_trajectory", "average"]


def mode_run(mode: str) -> dict:
    if mode == "per_trajectory":
        return {"sampling_mode": mode, "shots": PT_SHOTS}
    return {"sampling_mode": mode, "trajectories": AV_TRAJ, "shots": AV_SHOTS}


def sigma(mode: str, p: float, q: float) -> float:
    """σ of a key's frequency (module docstring); q as there, ignored per trajectory."""
    if mode == "per_trajectory":
        return math.sqrt(p * (1 - p) / PT_SHOTS)
    m = _averaged_samples_per_trajectory(AV_SHOTS, AV_TRAJ)    # draws per trajectory
    var = (q * p - p * p) / AV_TRAJ + p * (1 - q) / (AV_TRAJ * m)
    return math.sqrt(max(var, 0.0))


def slack(mode: str) -> float:
    """The rescale's rounding: under one count of the ``average`` mode's shots."""
    return 1.0 / AV_SHOTS if mode == "average" else 0.0


def check_keys(counts: dict[str, int], want: dict[str, float], sd: Callable[[float], float],
               extra: float = 0.0) -> None:
    """Every key of ``want`` within 5σ (plus ``extra``), and no key outside ``want``."""
    assert set(counts) <= set(want), f"unexpected keys {sorted(set(counts) - set(want))}"
    for key, p in want.items():
        f = freq(counts, key)
        bound = 5 * sd(p) + extra
        assert abs(f - p) <= bound, f"key {key}: frequency {f:.5f}, expected {p:.5f} ± {bound:.5f}"


# ---------------------------------------------------------------- frequencies, both modes

BIT_FLIP = {
    "gate": qasm(1, "@noise.bit_flip(0.1) id q[0];\nc[0] = measure q[0];\n"),
    "measure": qasm(1, "@noise.bit_flip(0.1) measure q[0] -> c[0];\n"),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("form", list(BIT_FLIP))
def test_bit_flip_on_zero(backend: Backend, mode: str, form: str) -> None:
    res = run_noisy(BIT_FLIP[form], backend, seed=1, **mode_run(mode))
    check_keys(res.counts, {"0": 0.9, "1": 0.1}, lambda p: sigma(mode, p, 1.0), slack(mode))


@pytest.mark.parametrize("mode", MODES)
def test_depolarizing_on_a_bell_pair(backend: Backend, mode: str) -> None:
    # E(ρ) = (1-p) ρ + p I/4: P(00) = P(11) = (1-p)/2 + p/4, the others p/4
    p = 0.3
    text = qasm(2, f"h q[0];\n@noise.depolarizing({p}, 2) cx q[0], q[1];\nc = measure q;\n")
    res = run_noisy(text, backend, seed=2, **mode_run(mode))
    even, odd = (1 - p) / 2 + p / 4, p / 4
    check_keys(res.counts, {"00": even, "11": even, "01": odd, "10": odd},
               lambda pk: sigma(mode, pk, 0.5), slack(mode))


@pytest.mark.parametrize("mode", MODES)
def test_amplitude_damping_on_one(backend: Backend, mode: str) -> None:
    g = 0.3
    text = qasm(1, f"x q[0];\n@noise.amplitude_damping({g}) id q[0];\nc[0] = measure q[0];\n")
    res = run_noisy(text, backend, seed=3, **mode_run(mode))
    check_keys(res.counts, {"0": g, "1": 1 - g}, lambda p: sigma(mode, p, 1.0), slack(mode))


def test_custom_kraus_equal_to_bit_flip_matches_the_built_in(backend: Backend) -> None:
    p, theta = 0.2, 1.1
    a, b = f"sqrt({1 - p})", f"sqrt({p})"
    kraus = (f"@noise.kraus(krauses=[[[{a}, 0], [0, 0], [0, 0], [{a}, 0]], "
             f"[[0, 0], [{b}, 0], [{b}, 0], [0, 0]]])")
    built_in = f"@noise.bit_flip({p})"
    want = (1 - p) * math.sin(theta / 2) ** 2 + p * math.cos(theta / 2) ** 2
    sd = math.sqrt(want * (1 - want) / PT_SHOTS)
    got = []
    for ann, seed in ((kraus, 4), (built_in, 5)):
        text = qasm(1, f"ry({theta}) q[0];\n{ann} id q[0];\nc[0] = measure q[0];\n")
        res = run_noisy(text, backend, seed=seed, shots=PT_SHOTS, sampling_mode="per_trajectory")
        got.append(freq(res.counts, "1"))
        assert abs(got[-1] - want) <= 5 * sd, f"{ann}: P(1) {got[-1]:.5f}, expected {want:.5f}"
    assert abs(got[0] - got[1]) <= 5 * math.sqrt(2) * sd


# ---------------------------------------------------------------- counts, metadata, seeds

MIXED = MIXED_NOISE       # reference.py: every channel kind, a non-commuting stack


def test_mixed_circuit_fits_the_exact_distribution(backend: Backend) -> None:
    """Kraus weights that depend on the state: amplitude damping on a superposition after
    depolarizing noise has made the rows differ, reset, a custom Kraus, stacked annotations.
    One shot per trajectory against the density-matrix distribution (χ², 1e-6 bound)."""
    exact = noisy_distribution(parse(MIXED))
    res = run_noisy(MIXED, backend, seed=13, shots=40_000, sampling_mode="per_trajectory")
    chi2, dof = chi2_fit(res.counts, exact)
    assert dof >= 5 and chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof"


@pytest.mark.parametrize("mode", MODES)
def test_counts_sum_to_shots(backend: Backend, mode: str) -> None:
    res = run_noisy(MIXED, backend, seed=6, shots=997, trajectories=13, sampling_mode=mode)
    assert sum(res.counts.values()) == 997
    assert all(len(k) == 3 and set(k) <= {"0", "1"} for k in res.counts)
    assert all(n > 0 for n in res.counts.values())
    assert len(res.counts) > 2


def test_metadata(backend: Backend) -> None:
    res = run_noisy(BIT_FLIP["gate"], backend, shots=10, seed=0)
    md = res.metadata
    assert md["trajectories"] == AUTO_TRAJECTORIES == 1060
    assert md["sampling_mode"] == "average"
    res = run_noisy(BIT_FLIP["gate"], backend, shots=10, trajectories=7)
    assert res.metadata["trajectories"] == 7
    res = run_noisy(BIT_FLIP["gate"], backend, shots=33, trajectories=7,
                    sampling_mode="per_trajectory")
    assert res.metadata["trajectories"] == 33              # one trajectory per shot
    assert res.metadata["sampling_mode"] == "per_trajectory"
    assert res.statevector is None


def test_averaged_samples_per_trajectory_rule() -> None:
    """``_averaged_samples_per_trajectory``: min(shots, max(1024, ceil(16 shots / T))), and
    shots for T <= 1."""
    rule = _averaged_samples_per_trajectory
    assert (engine_mod.AVERAGED_OVERSAMPLE, engine_mod.AVERAGED_SAMPLE_FLOOR) == (16, 1024)
    assert rule(20_000, 1060) == 1024              # ceil(301.9) under the floor
    assert rule(200_000, 1060) == 3019             # ceil(3018.9)
    assert rule(300, 1) == 300 and rule(5, 0) == 5
    assert rule(500, 4) == 500                     # the floor is capped at shots
    assert rule(1_000_000, 16) == 1_000_000 and rule(1_000_000, 17) == 941_177
    assert rule(64_000, 1000) == 1024 and rule(64_001, 1000) == 1025


@pytest.mark.parametrize("shots, trajectories, per_row, groups", [
    (20_000, 1060, 1024, [530, 530]), (200_000, 1060, 3019, [530, 530]),
    (1_100_000, 4, 1_100_000, [1] * 4), (300, 1, 300, [1]), (500, 5, 500, [2, 2, 1])])
def test_average_mode_draws_that_many_samples_per_trajectory(
        backend: Backend, monkeypatch: pytest.MonkeyPatch, shots: int, trajectories: int,
        per_row: int, groups: list[int]) -> None:
    """One ``sample_rows`` call per group: half the rows, or as many as draw 2^21 samples."""
    drawn: list[tuple[int, int]] = []
    real = engine_mod.sample_rows

    def spy(backend, probs, n, draw):
        drawn.append((len(probs), n))
        return real(backend, probs, n, draw)

    monkeypatch.setattr(engine_mod, "sample_rows", spy)
    res = run_noisy(BIT_FLIP["gate"], backend, seed=2, shots=shots, trajectories=trajectories)
    assert drawn == [(rows, per_row) for rows in groups]
    assert res.metadata["trajectories"] == trajectories and sum(res.counts.values()) == shots


def test_average_mode_samples_a_state_wider_than_a_block_row_by_row(
        backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[int] = []
    real = engine_mod.sample_indices

    def spy(backend, probs, n, seed):
        drawn.append(n)
        return real(backend, probs, n, seed)

    monkeypatch.setattr(engine_mod, "sample_indices", spy)
    text = qasm(17, "@noise.bit_flip(1.0) id q[16];\nc = measure q;\n")
    res = run_noisy(text, backend, seed=2, shots=10, trajectories=3)
    assert drawn == [10] * 3 and res.counts == {"1" + "0" * 16: 10}


def test_noiseless_stretches_are_fused(backend: Backend) -> None:
    """The gates between noisy ops fuse; the noisy gate is a block of its own; a measure's
    noise carrier ``id`` is no block at all. Fused and unfused runs draw the same streams,
    so in double precision they give the same counts."""
    text = qasm(2, """h q[0];
h q[1];
cx q[0], q[1];
@noise.bit_flip(0.2) x q[0];
h q[0];
@noise.depolarizing(0.3, 2) c = measure q;
""")
    kw = {"seed": 8, "shots": 2000, "sampling_mode": "per_trajectory", "precision": "double"}
    fused = run_noisy(text, backend, fusion=2, **kw)
    plain = run_noisy(text, backend, fusion=0, **kw)
    assert fused.metadata["blocks"] == 3 and plain.metadata["blocks"] == 5
    assert fused.counts == plain.counts


@pytest.mark.parametrize("mode", MODES)
def test_seeds(backend: Backend, mode: str) -> None:
    kw = {"shots": 301, "trajectories": 40, "sampling_mode": mode}
    a = run_noisy(MIXED, backend, seed=11, **kw)
    b = run_noisy(MIXED, backend, seed=11, **kw)
    c = run_noisy(MIXED, backend, seed=12, **kw)
    assert a.counts == b.counts
    assert a.counts != c.counts


def _spy_rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    sizes: list[int] = []
    real = engine_mod.StateBatch

    def spy(backend, num_qubits, rows=1, precision="single"):
        sizes.append(rows)
        return real(backend, num_qubits, rows=rows, precision=precision)

    monkeypatch.setattr(engine_mod, "StateBatch", spy)
    return sizes


@pytest.mark.parametrize("mode, kw, chunks", [
    ("average", {"trajectories": 50, "shots": 101}, [7] * 7 + [1]),
    ("per_trajectory", {"shots": 61}, [7] * 8 + [5])])
def test_chunked_run_equals_unchunked(backend: Backend, monkeypatch: pytest.MonkeyPatch,
                                      mode: str, kw: dict, chunks: list[int]) -> None:
    sizes = _spy_rows(monkeypatch)
    whole = run_noisy(MIXED, backend, seed=21, sampling_mode=mode, **kw)
    assert sizes == [sum(chunks)]
    sizes.clear()
    monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", 7)
    chunked = run_noisy(MIXED, backend, seed=21, sampling_mode=mode, **kw)
    assert sizes == chunks
    assert chunked.counts == whole.counts
    assert chunked.metadata["trajectories"] == whole.metadata["trajectories"] == sum(chunks)


def test_chunk_rows_follow_free_memory(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    # 3 qubits, complex64, times the route's factor (the state, a temporary, the allocator's)
    per_row = (1 << 3) * 8 * engine_mod.MEMORY_FACTOR["batched_trajectory"].factor
    assert per_row == int(per_row)
    per_row = int(per_row)
    sizes = _spy_rows(monkeypatch)
    monkeypatch.setattr(type(backend), "free_memory", lambda self: 5 * per_row + 3)
    res = run_noisy(MIXED, backend, shots=23, sampling_mode="per_trajectory")
    assert sizes == [5, 5, 5, 5, 3]
    assert res.metadata["trajectories"] == 23
    monkeypatch.setattr(type(backend), "free_memory", lambda self: per_row - 1)
    with pytest.raises(ResourceError) as exc:
        run_noisy(MIXED, backend, shots=23, sampling_mode="per_trajectory")
    assert exc.value.code == "RESOURCE_MEMORY_INFEASIBLE"
    assert "(1 row(s))" in exc.value.reason and f"{per_row} bytes" in exc.value.reason
    assert sizes == [5, 5, 5, 5, 3]                # refused before any allocation


def test_the_chunk_and_the_guard_share_one_reading_of_the_free_memory(
        backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """The free memory is read once, for the chunk sizing and the guard: a reading that drops
    between two calls (another process allocating) cannot refuse a chunk sized on the
    first."""
    per_row = int((1 << 3) * 8 * engine_mod.MEMORY_FACTOR["batched_trajectory"].factor)
    calls: list[int] = []

    def dropping(self: Backend) -> int:
        calls.append(1)
        return 5 * per_row if len(calls) == 1 else per_row - 1

    monkeypatch.setattr(type(backend), "free_memory", dropping)
    sizes = _spy_rows(monkeypatch)
    res = run_noisy(MIXED, backend, shots=23, sampling_mode="per_trajectory")
    assert calls == [1] and sizes == [5, 5, 5, 5, 3]
    assert res.metadata["trajectories"] == 23


def test_statevector_of_a_noisy_circuit_is_refused(backend: Backend) -> None:
    with pytest.raises(EngineError) as exc:
        simulate(BIT_FLIP["gate"], device=device_of(backend), return_statevector=True)
    assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED" and exc.value.exit_code == 5
    assert exc.value.hint


# ---------------------------------------------------------------- depolarizing as Pauli strings

def _no_strings(*args, **kwargs):
    raise AssertionError("the engine built a depolarizing channel's Pauli strings")


@pytest.mark.parametrize("k, p, rows", [(1, 0.6, 4000), (2, 0.8, 8000)])
def test_depolarizing_pauli_strings_match_the_dense_channel(backend: Backend, k: int, p: float,
                                                            rows: int) -> None:
    """The engine's depolarizing path (one uniform → a Pauli string, applied qubit by qubit)
    against the generic mixed-unitary path on the explicit 4^k strings: each row's branch is
    read off its final state, and both branch tallies fit the weights and each other."""
    args = {"probability": p, "bits": k}
    dense = make_channel("depolarizing", args, k)
    strings = make_channel("depolarizing", args, k, pauli_strings=False)
    assert strings.ops is None and strings.probs is None and strings.probability == p
    generic = Channel("pauli_strings", k, "mixed_unitary", dense.probs, dense.ops)
    u = random_unitary(1 << k, np.random.default_rng(40 + k))
    images = dense.ops @ u[:, 0]                    # P_i ψ
    gram = np.abs(images.conj() @ images.T)
    assert np.max(gram - np.eye(len(gram))) < 0.999, "the images must be told apart"
    qubits = list(range(k))
    tallies = []
    for channel, seed in ((strings, 1), (generic, 2)):
        sb = StateBatch(backend, k, rows=rows, precision="double")
        sb.apply_dense(u, qubits)
        apply_channel(sb, channel, qubits, np.random.default_rng(seed))
        out = np.stack([sb.statevector(r) for r in range(rows)])
        overlap = np.abs(out @ images.conj().T)
        np.testing.assert_allclose(overlap.max(axis=1), 1.0, atol=1e-9)
        tallies.append(np.bincount(overlap.argmax(axis=1), minlength=4 ** k))
    weights = {str(i): float(w) for i, w in enumerate(dense.probs)}
    first, each = depolarizing_weights(k, p)
    assert weights["0"] == pytest.approx(first) and weights["1"] == pytest.approx(each)
    for tally in tallies:
        chi2, dof = chi2_fit({str(i): int(n) for i, n in enumerate(tally)}, weights)
        assert dof == 4 ** k - 1 and chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof"
    a, b = tallies                                   # two-sample homogeneity, equal sizes
    both = (a + b) > 0
    chi2 = float(np.sum((a[both] - b[both]) ** 2 / (a[both] + b[both])))
    assert chi2 <= chi2_bound(int(both.sum()) - 1), f"paths differ: χ² {chi2:.1f}"


def test_engine_never_builds_pauli_strings(backend: Backend,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(noise_mod, "_pauli_strings", _no_strings)
    text = qasm(2, "h q[0];\n@noise.depolarizing(0.2, 2) cx q[0], q[1];\nc = measure q;\n")
    res = run_noisy(text, backend, shots=200, trajectories=20)
    assert set(res.counts) <= {"00", "01", "10", "11"}


@pytest.mark.parametrize("k", [8, 10])
def test_wide_depolarizing(backend: Backend, monkeypatch: pytest.MonkeyPatch, k: int) -> None:
    """bits up to 10. From |0…0⟩, a qubit reads 1 when its Pauli digit is X or
    Y: 2·4^(k-1) of the non-identity strings, so P(1) = p/2 per qubit; the 2^k strings of I
    and Z only leave |0…0⟩."""
    monkeypatch.setattr(noise_mod, "_pauli_strings", _no_strings)
    p, shots = 0.5, 4000
    text = qasm(k, f"@noise.depolarizing({p}, {k}) c = measure q;\n")
    res = run_noisy(text, backend, seed=k, shots=shots, sampling_mode="per_trajectory")
    first, each = depolarizing_weights(k, p)
    p0 = first + each * ((1 << k) - 1)
    f0 = freq(res.counts, "0" * k)
    assert abs(f0 - p0) <= 5 * math.sqrt(p0 * (1 - p0) / shots), f"P(0…0) {f0:.4f} vs {p0:.4f}"
    sd = math.sqrt(0.25 * 0.75 / shots)
    for m in range(k):
        f1 = sum(n for key, n in res.counts.items() if key[k - 1 - m] == "1") / shots
        assert abs(f1 - p / 2) <= 5 * sd, f"qubit {m}: P(1) {f1:.4f}"
    avg = run_noisy(text, backend, seed=k, shots=50, trajectories=20)
    assert avg.metadata["trajectories"] == 20


# ---------------------------------------------------------------- apply_channel on its own

CHANNELS = [
    ("depolarizing", {"probability": 0.5, "bits": 1}),
    ("bit_flip", {"probability": 0.5}),
    ("pauli", {"p1": 0.2, "p2": 0.3, "p3": 0.1}),
    ("amplitude_damping", {"probability": 0.6}),
    ("reset", {"p1": 0.3, "p2": 0.3}),
]


@pytest.mark.parametrize("name, args", CHANNELS, ids=[c[0] for c in CHANNELS])
def test_apply_channel_takes_one_uniform_per_row_and_a_branch(backend: Backend, name: str,
                                                               args: dict) -> None:
    """One uniform per row whatever the channel (so a stream position is a row), and every
    row ends as one of its channel's normalised branches K_i ψ / ‖K_i ψ‖."""
    rows, n = 40, 2
    rng0 = np.random.default_rng(9)
    sb = StateBatch(backend, n, rows=rows, precision="double")
    sb.apply_per_row(np.stack([random_unitary(4, rng0) for _ in range(rows)]), [0, 1])
    before = np.stack([sb.statevector(r) for r in range(rows)])
    channel = make_channel(name, args, 1, pauli_strings=False)
    rng, twin = np.random.default_rng(3), np.random.default_rng(3)
    apply_channel(sb, channel, [1], rng)
    twin.random(rows)
    assert rng.random() == twin.random()
    ops = noise_mod.PAULIS if name == "depolarizing" else channel.ops
    after = np.stack([sb.statevector(r) for r in range(rows)])
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1.0, atol=1e-12)
    for r in range(rows):
        branches = [apply_ref(before[r], op, [1], n) for op in ops]
        fits = [np.linalg.norm(b) > 1e-6 and
                abs(abs(np.vdot(b / np.linalg.norm(b), after[r])) - 1) < 1e-9 for b in branches]
        assert any(fits), f"row {r} is not a branch of {name}"
    with pytest.raises(InternalError):
        apply_channel(sb, channel, [0, 1], rng)


@pytest.mark.parametrize("name, args", CHANNELS, ids=[c[0] for c in CHANNELS])
def test_apply_channel_with_given_uniforms(backend: Backend, name: str, args: dict) -> None:
    """``apply_channel_with`` takes row r's uniform as given: the same uniforms the
    generator would draw give the same rows; uniforms outside [0, 1) are refused."""
    rows = 30
    rng0 = np.random.default_rng(19)
    us = np.stack([random_unitary(4, rng0) for _ in range(rows)])
    channel = make_channel(name, args, 1, pauli_strings=False)
    a, b = (StateBatch(backend, 2, rows=rows, precision="double") for _ in range(2))
    for sb in (a, b):
        sb.apply_per_row(us, [0, 1])
    apply_channel(a, channel, [0], np.random.default_rng(6))
    apply_channel_with(b, channel, [0], np.random.default_rng(6).random(rows))
    np.testing.assert_array_equal(np.stack([a.statevector(r) for r in range(rows)]),
                                  np.stack([b.statevector(r) for r in range(rows)]))
    for bad in (np.full(rows, 1.0), np.full(rows, -0.1), np.zeros(rows - 1)):
        with pytest.raises(InternalError):
            apply_channel_with(b, channel, [0], bad)


def test_a_row_that_draws_a_scalar_kraus_branch_keeps_its_bits(backend: Backend) -> None:
    """reset's first branch is sqrt(1-p1-p2) I: a row that draws it is left bit for bit as it
    was, while the other rows of the same call draw a projection; so a row's result does not
    depend on its chunk-mates (single precision, where a rescale would show)."""
    rows = 40
    rng0 = np.random.default_rng(17)
    sb = StateBatch(backend, 2, rows=rows, precision="single")
    sb.apply_per_row(np.stack([random_unitary(4, rng0) for _ in range(rows)]), [0, 1])
    before = np.stack([sb.statevector(r) for r in range(rows)])
    apply_channel(sb, make_channel("reset", {"p1": 0.3, "p2": 0.3}, 1), [1],
                  np.random.default_rng(4))
    after = np.stack([sb.statevector(r) for r in range(rows)])
    overlap = np.abs(np.sum(before.conj() * after, axis=1))
    kept = overlap > 1 - 1e-4                  # drew the scalar branch (the others project)
    assert 0 < kept.sum() < rows
    np.testing.assert_array_equal(after[kept], before[kept])


# ---------------------------------------------------------------- the rescale

def _float_rescale(counts: dict[str, int], shots: int, trajectories: int,
                   per_traj: int) -> dict[str, int]:
    """The rescale written in floating point, both of its branches: ``count / T`` when each
    trajectory drew ``shots``, else ``count * shots / (T * per_traj)``."""
    out, tail = {}, 0.0
    for key in sorted(counts):
        if per_traj == shots:
            precise = counts[key] / trajectories + tail
        else:
            precise = counts[key] * shots / (trajectories * per_traj) + tail
        rounded = math.floor(precise + 0.5)
        tail = precise - rounded
        if rounded:
            out[key] = rounded
    return out


def test_rescale_is_the_float_pass() -> None:
    """The first carry ``drawn // 2`` (an empty remainder, rounded half up)."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        t = 1 << int(rng.integers(0, 11))          # a power of two: the float pass is exact
        shots = int(rng.integers(1, 2000))
        keys = [format(i, "05b") for i in rng.choice(32, size=int(rng.integers(1, 33)),
                                                      replace=False)]
        drawn = rng.multinomial(t * shots, np.full(len(keys), 1 / len(keys)))
        counts = {k: int(c) for k, c in zip(keys, drawn) if c}
        got = _rescale_counts(counts, shots, t * shots, t * shots // 2)
        assert got == _float_rescale(counts, shots, t, shots)
        assert sum(got.values()) == shots and all(v > 0 for v in got.values())
    for _ in range(300):                             # per_traj != shots (average mode's m)
        t = 1 << int(rng.integers(0, 11))
        per_traj = 1 << int(rng.integers(0, 13))     # T x per_traj a power of two: exact
        shots = int(rng.integers(1, 5000))
        if per_traj == shots:
            continue
        keys = [format(i, "05b") for i in rng.choice(32, size=int(rng.integers(1, 33)),
                                                      replace=False)]
        drawn = rng.multinomial(t * per_traj, rng.dirichlet(np.ones(len(keys))))
        counts = {k: int(c) for k, c in zip(keys, drawn) if c}
        got = _rescale_counts(counts, shots, t * per_traj, t * per_traj // 2)
        assert got == _float_rescale(counts, shots, t, per_traj)
        assert sum(got.values()) == shots
    for _ in range(300):                             # any divisor: the sum is exact
        t, shots = int(rng.integers(1, 3000)), int(rng.integers(1, 5000))
        drawn = rng.multinomial(t * shots, rng.dirichlet(np.ones(20)))
        counts = {format(i, "05b"): int(c) for i, c in enumerate(drawn) if c}
        got = _rescale_counts(counts, shots, t * shots, t * shots // 2)
        assert sum(got.values()) == shots
        assert all(abs(got.get(k, 0) - c / t) < 1 for k, c in counts.items())
    assert _rescale_counts({"a": 1, "b": 1, "c": 1}, 1, 3, 1) == {"b": 1}


@pytest.mark.parametrize("counts, shots", [
    ({"a": 1, "b": 1, "c": 1}, 1), ({"a": 1, "b": 11}, 5), ({"a": 7, "b": 2, "c": 4}, 6),
    ({"a": 3, "b": 5}, 8), ({"a": 1}, 1)])
def test_rescale_has_the_exact_mean_over_its_carries(counts: dict[str, int],
                                                     shots: int) -> None:
    """Every first carry gives positive counts that sum to ``shots``, and over all ``drawn``
    of them (odd and even) each key's total is exactly ``count * shots``."""
    drawn = sum(counts.values())
    total = dict.fromkeys(counts, 0)
    for carry in range(drawn):
        got = _rescale_counts(counts, shots, drawn, carry)
        assert sum(got.values()) == shots and all(v > 0 for v in got.values())
        for key, n in got.items():
            total[key] += n
    assert total == {key: n * shots for key, n in counts.items()}


def test_the_seed_draws_the_carry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run's first carry comes from its seed: in range, repeated by the same seed and
    different across seeds."""
    seen: list[int] = []
    real = _rescale_counts

    def spy(counts: dict[str, int], shots: int, drawn: int, carry: int) -> dict[str, int]:
        assert 0 <= carry < drawn
        seen.append(carry)
        return real(counts, shots, drawn, carry)

    monkeypatch.setattr(engine_mod, "_rescale_counts", spy)
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nbit[1] c;\n'
            "@noise.bit_flip(0.1) t q[0];\nc = measure q;\n")
    for seed in (1, 1, 2, 3):
        simulate(text, shots=50, seed=seed, trajectories=20, device="cpu")
    assert seen[0] == seen[1] and len(set(seen)) > 1


# ---------------------------------------------------------------- the rows a channel touches

def _per_row_states(backend: Backend, n: int, rows: int, precision: str, seed: int) -> StateBatch:
    """A batch whose rows are different random states (on every qubit up to 4 qubits, else on
    qubits 2, 7 and 4), in a permuted layout."""
    rng = np.random.default_rng(seed)
    sb = StateBatch(backend, n, rows=rows, precision=precision)
    qs = list(range(n)) if n <= 4 else [2, 7, 4]
    sb.apply_per_row(np.stack([random_unitary(1 << len(qs), rng) for _ in range(rows)]), qs)
    sb.apply_dense(random_unitary(4, rng), [n - 1, 0])
    return sb


def _states(sb: StateBatch) -> np.ndarray:
    return np.stack([sb.statevector(r) for r in range(sb.rows)])


TOUCH_ROWS = 64
TOUCHED = np.array([3, 17, 40])
"""The rows whose uniforms draw a non-identity operator in the touch tests."""


def _touch_uniforms(name: str) -> np.ndarray:
    """Uniforms that send exactly the rows TOUCHED to a non-identity branch: 0.05 is the
    identity (the no-jump branch for amplitude damping, the scalar one for reset)."""
    u = np.full(TOUCH_ROWS, 0.05)
    u[TOUCHED] = {"amplitude_damping": 1 - 1e-12}.get(name, 0.9)
    return u


TOUCH_CHANNELS = [
    ("bit_flip", {"probability": 0.5}, 1), ("phase_flip", {"probability": 0.5}, 1),
    ("pauli", {"p1": 0.3, "p2": 0.3, "p3": 0.3}, 1),
    ("depolarizing", {"probability": 0.9, "bits": 1}, 1),
    ("depolarizing", {"probability": 0.9, "bits": 2}, 2),
    ("amplitude_damping", {"probability": 0.3}, 1), ("reset", {"p1": 0.3, "p2": 0.3}, 1)]


@pytest.mark.parametrize("name, args, k", TOUCH_CHANNELS,
                         ids=[f"{c[0]}-{c[2]}q" for c in TOUCH_CHANNELS])
def test_a_channel_touches_only_the_rows_that_drew_an_operator(
        backend: Backend, monkeypatch: pytest.MonkeyPatch, traced: None, name: str,
        args: dict, k: int) -> None:
    """64 rows, 3 of which draw a non-identity operator. The grouped path gives the row-subset
    kernels only those rows (for amplitude damping, whose no-jump branch is not a multiple of
    the identity, every row is scaled and only the 3 jumps are moved), no per-row product
    runs, every other row keeps its bits, and the memory the call takes is that of a few rows
    (plus the Kraus weights' quarter state), not of the batch."""
    monkeypatch.setattr(channel_mod, "STACKED_MIN_SHARE",      # grouped whatever the default
                        {**channel_mod.STACKED_MIN_SHARE, backend.name: 2.0})
    sb = _per_row_states(backend, 11, TOUCH_ROWS, "double", 61)
    before = _states(sb)
    calls: dict[str, list[np.ndarray]] = {"permute_rows": [], "scale_rows": [],
                                          "apply_per_row": []}
    for method in calls:
        real = getattr(StateBatch, method)

        def spy(self, *a, _m=method, _real=real, **kw):
            calls[_m].append(np.asarray(a[-1]) if _m != "apply_per_row" else np.arange(self.rows))
            return _real(self, *a, **kw)

        monkeypatch.setattr(StateBatch, method, spy)
    channel = make_channel(name, args, k, pauli_strings=False)
    qubits = [2, 7][:k]
    with peak_bytes(backend) as m:
        apply_channel_with(sb, channel, qubits, _touch_uniforms(name))
    assert calls["apply_per_row"] == [], "the stacked per-row product ran"
    moved = np.unique(np.concatenate(calls["permute_rows"] or [np.zeros(0, int)]))
    scaled = np.unique(np.concatenate(calls["scale_rows"] or [np.zeros(0, int)]))
    if name == "amplitude_damping":
        assert set(moved.tolist()) == set(TOUCHED.tolist())
        assert set(scaled.tolist()) == set(range(TOUCH_ROWS)) - set(TOUCHED.tolist())
    else:
        assert set(moved.tolist()) | set(scaled.tolist()) <= set(TOUCHED.tolist())
        assert moved.size + scaled.size > 0
    after = _states(sb)
    rest = np.setdiff1d(np.arange(TOUCH_ROWS), np.union1d(moved, scaled))
    np.testing.assert_array_equal(after[rest], before[rest])
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1.0, atol=1e-12)
    row_bytes = (1 << 11) * 16
    # + NumPy's fixed ufunc buffers, one set per piece the thread pool works on at a time
    budget = 8 * row_bytes + (256 << 10) * (
        _threads.piece_count(TOUCH_ROWS << 11) if backend.name == "numpy" else 1)
    if channel.kind == "kraus":
        budget += TOUCH_ROWS * row_bytes // 4              # norms_after's |ψ|² of a half
    assert m["extra"] <= budget, f"{m['extra']} bytes, more than {budget}"


BUILT_IN = [("depolarizing", {"probability": 0.6, "bits": 1}, 1),
            ("depolarizing", {"probability": 0.6, "bits": 2}, 2),
            ("bit_flip", {"probability": 0.3}, 1), ("bit_phase_flip", {"probability": 0.3}, 1),
            ("phase_flip", {"probability": 0.3}, 1), ("phase_damping", {"probability": 0.4}, 1),
            ("pauli", {"p1": 0.2, "p2": 0.3, "p3": 0.1}, 1),
            ("amplitude_damping", {"probability": 0.4}, 1),
            ("reset", {"p1": 0.3, "p2": 0.2}, 1)]


@pytest.mark.parametrize("name, args, k", BUILT_IN, ids=[f"{c[0]}-{c[2]}q" for c in BUILT_IN])
def test_grouped_and_stacked_paths_give_equal_values(backend: Backend, precision: str,
                                                     monkeypatch: pytest.MonkeyPatch,
                                                     name: str, args: dict, k: int) -> None:
    """Every operator of the eight fixed channels (all but ``@noise.kraus``) has one entry per
    row and column, each real or imaginary: the grouped path's one product per amplitude is
    the stacked GEMM's, whose other terms are exact zeros, so the two paths leave every row
    with equal values to within rounding. Not always bit for bit: under NumPy 1.26's OpenBLAS
    on aarch64 the GEMM gave one ulp more on some double-precision amplitude-damping rows in
    one run and none in another (on an NVIDIA GH200, 1.2e-16), so the check allows
    4 ulps of the largest amplitude."""
    channel = make_channel(name, args, k, pauli_strings=False)
    out = []
    for share in (0.0, 2.0):                         # stacked, then grouped
        monkeypatch.setattr(channel_mod, "STACKED_MIN_SHARE",
                            {**channel_mod.STACKED_MIN_SHARE, backend.name: share})
        sb = _per_row_states(backend, 4, 40, precision, 62)
        apply_channel(sb, channel, [3, 0][:k], np.random.default_rng(63))
        out.append(_states(sb))
    eps = float(np.finfo(np.float32 if precision == "single" else np.float64).eps)
    np.testing.assert_allclose(out[0], out[1], rtol=0,
                               atol=4 * eps * float(np.abs(out[0]).max()))


def test_the_path_is_chosen_from_the_channel(backend: Backend,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The stacked product is taken for a channel whose share of rows drawing a non-diagonal
    operator reaches STACKED_MIN_SHARE (its weights; a Kraus branch's taken on the maximally
    mixed state, tr(K†K) / 2^k), and always for a Kraus channel with an operator of two
    non-zeros in a row; never for a diagonal one. What the rows at hand drew plays no part."""
    assert set(channel_mod.STACKED_MIN_SHARE) == {"numpy", "cupy"}
    used: list[str] = []
    real_per_row, real_perm, real_scale = (StateBatch.apply_per_row, StateBatch.permute_rows,
                                           StateBatch.scale_rows)
    monkeypatch.setattr(StateBatch, "apply_per_row",
                        lambda self, *a: (used.append("stacked"), real_per_row(self, *a))[1])
    monkeypatch.setattr(StateBatch, "permute_rows",
                        lambda self, *a: (used.append("grouped"), real_perm(self, *a))[1])
    monkeypatch.setattr(StateBatch, "scale_rows",
                        lambda self, *a: (used.append("grouped"), real_scale(self, *a))[1])
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    dense = Channel("kraus", 1, "kraus", None, np.stack([math.sqrt(0.7) * h,
                                                         math.sqrt(0.3) * np.eye(2)]))
    cases = [  # (channel, share of non-diagonal draws, threshold, path)
        (make_channel("bit_flip", {"probability": 0.3}, 1), 0.3, 0.31, "grouped"),
        (make_channel("bit_flip", {"probability": 0.3}, 1), 0.3, 0.3, "stacked"),
        (make_channel("depolarizing", {"probability": 0.4, "bits": 2}, 2,
                      pauli_strings=False), 0.2, 0.2, "stacked"),
        (make_channel("depolarizing", {"probability": 0.4, "bits": 2}, 2,
                      pauli_strings=False), 0.2, 0.21, "grouped"),
        (make_channel("amplitude_damping", {"probability": 0.4}, 1), 0.2, 0.2, "stacked"),
        (make_channel("amplitude_damping", {"probability": 0.4}, 1), 0.2, 0.21, "grouped"),
        (make_channel("phase_flip", {"probability": 0.9}, 1), 0.0, 0.01, "grouped"),
        (dense, 0.7, 2.0, "stacked")]
    for channel, share, threshold, path in cases:
        monkeypatch.setattr(channel_mod, "STACKED_MIN_SHARE",
                            {**channel_mod.STACKED_MIN_SHARE, backend.name: threshold})
        for rows in (1, 30):
            sb = _per_row_states(backend, 2, rows, "double", 64)
            used.clear()                         # the set-up's own per-row product is not counted
            u = np.full(rows, 0.05 if channel is dense else 0.95)   # a non-identity draw
            apply_channel_with(sb, channel, [1, 0][:channel.num_qubits], u)
            assert used and set(used) == {path}, (channel.name, share, threshold, rows, used)


@pytest.mark.parametrize("mode, kw", [("average", {"trajectories": 30, "shots": 101}),
                                      ("per_trajectory", {"shots": 31})])
def test_tiny_chunks_give_the_same_counts_whatever_the_path(
        backend: Backend, monkeypatch: pytest.MonkeyPatch, mode: str, kw: dict) -> None:
    """With the threshold at 0.2, MIXED's channels split between the grouped and the stacked
    path (a spy sees both run in every chunking); chunks of 1, 2 and 7 rows give the counts
    of one chunk: the path of an occurrence is fixed by its channel, and a row's arithmetic
    does not depend on its chunk-mates."""
    monkeypatch.setattr(channel_mod, "STACKED_MIN_SHARE",
                        {**channel_mod.STACKED_MIN_SHARE, backend.name: 0.2})
    paths: list[str] = []
    for method, path in (("apply_per_row", "stacked"), ("permute_rows", "grouped"),
                         ("scale_rows", "grouped")):
        real = getattr(StateBatch, method)

        def spy(self, *a, _real=real, _path=path):
            paths.append(_path)
            return _real(self, *a)

        monkeypatch.setattr(StateBatch, method, spy)
    whole = run_noisy(MIXED, backend, seed=66, sampling_mode=mode, **kw)
    assert set(paths) == {"stacked", "grouped"}, paths
    for cap in (1, 2, 7):
        monkeypatch.setattr(engine_mod, "_MAX_ROWS_PER_CHUNK", cap)
        paths.clear()
        chunked = run_noisy(MIXED, backend, seed=66, sampling_mode=mode, **kw)
        assert set(paths) == {"stacked", "grouped"}, (cap, paths)
        assert chunked.counts == whole.counts, cap


FILL = qasm(16, """h q[15];
@noise.depolarizing(1.0, 1) id q[0];
@noise.depolarizing(1.0, 1) id q[1];
@noise.amplitude_damping(0.3) h q[2];
cx q[3], q[4];
rz(0.3) q[4];
cx q[4], q[5];
ry(0.2) q[3];
cx q[5], q[3];
@noise.depolarizing(0.5, 2) cx q[6], q[7];
@noise.reset(0.2, 0.1) id q[8];
@noise.pauli(0.1, 0.1, 0.1) ry(0.4) q[0];
@noise.kraus(krauses={X_PROJECTORS}) id q[9];
c = measure q;
""".replace("{X_PROJECTORS}", "[[[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]], "
                              "[[0.5, 0], [-0.5, 0], [-0.5, 0], [0.5, 0]]]"))
"""Channels of every kind between noiseless blocks: a one-qubit block applied by slices (two
half-state temporaries), a fused three-qubit block applied by a GEMM; the last channel is the
measurement in the X basis as a custom Kraus channel (|+⟩⟨+| and |−⟩⟨−|: two non-zeros in a row
and K†K not diagonal), so the stacked path's pass-wise product and the dense Kraus weights run
too."""

FILL_ROWS = 24
FILL_STATE = (1 << 16) * 8
"""Rows per chunk the fill tests size for, and the bytes of one single-precision 16-qubit row."""

FILL_FREE = int(FILL_ROWS * FILL_STATE
                * engine_mod.MEMORY_FACTOR["batched_trajectory"].factor) + 4096
"""Free memory for chunks of FILL_ROWS rows at the trajectory routes' factor; the 4096 bytes
keep the sizing's integer division off a boundary. Sampling holds at most 5/4 of the chunk's
state (20 bytes per entry for half the rows) when only that state is live, within the share the
factor leaves beside it."""


def test_a_chunk_that_fills_the_free_memory_runs_in_it(backend: Backend, traced: None,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine sees FILL_FREE bytes and sizes its chunks from them; the run must fit in
    them. CuPy: the pool is capped there (memtrack.device_of_size), so the blocks it holds and
    cannot give back count; NumPy: the peak the run holds. 2.5 x FILL_ROWS trajectories, so
    two full chunks and a half one."""
    sizes = _spy_rows(monkeypatch)
    with device_of_size(backend, monkeypatch, FILL_FREE), peak_bytes(backend) as m:
        res = run_noisy(FILL, backend, seed=67, shots=300, trajectories=FILL_ROWS * 5 // 2)
    assert sizes == [FILL_ROWS, FILL_ROWS, FILL_ROWS // 2]
    assert res.metadata["trajectories"] == FILL_ROWS * 5 // 2
    assert m["extra"] <= FILL_FREE, f"{m['extra']} bytes held, {FILL_FREE} free"
