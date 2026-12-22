# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Clifford tableau and the static ``stabilizer`` route (``qhubsim.clifford``).

Recognition is checked against a brute force written here: conjugate every Pauli string of
the gate's qubits by the matrix and look for a signed Pauli string among all of them. The
tableau is checked against the state vector exactly: its terminal outcomes are an affine
map ``A c + b`` of uniform coins, whose image (every coin vector enumerated) must be the
support of ``|ψ|²`` computed by ``reference.apply_ref``, a stabilizer state's distribution
being uniform on its support. Sampled counts are then checked against the exact
distribution with ``reference.chi2_fit`` at its 1e-6 bound, noisy ones against
``reference.noisy_distribution`` (the density matrix, brute force) and against the
trajectory route (``method="statevector"``) with a two-sample χ² at the same bound.
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import qhubsim.backend as backend_mod
import qhubsim.clifford as clifford
import qhubsim.engine as engine_mod
import qhubsim.noise as noise_mod
from qhubsim import RunOptions, simulate
from qhubsim.backend import Backend
from qhubsim.clifford import (
    CLIFFORD_TOL,
    IDENTITY_TABLE,
    Tableau,
    circuit_is_clifford,
    clifford_table,
    lower_static,
    pauli_channel,
    tableau_bytes,
    terminal_forms,
)
from qhubsim.engine import METHODS, _plan_route, check_options, run
from qhubsim.errors import EngineError, InternalError, ResourceError, UsageError
from qhubsim.gates import STDGATES, controlled, gate_matrix
from qhubsim.ir import Circuit, Gate, Measure
from qhubsim.noise import make_channel
from qhubsim.pauli_draws import bernoulli_words, pauli_words
from qhubsim.qasm3 import parse
from qhubsim.qasm3.parser import MAX_REGISTER_TOTAL

from conftest import device_of
from memtrack import peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import (
    apply_ref,
    chi2_bound,
    chi2_fit,
    kraus_text,
    noisy_distribution,
    random_kraus,
    two_sample_chi2,
)

HERE = Path(__file__).parent
HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
STAB_KEYS = ["backend", "device", "precision", "method", "dispatch_path", "fusion_width",
             "blocks", "trajectories", "noise_present", "sampling_mode", "parse_time_s",
             "fusion_time_s", "compute_time_s", "total_time_s"]
PI = math.pi


def qasm(n: int, body: str, clbits: int | None = None) -> str:
    return HEAD + f"qubit[{n}] q;\nbit[{n if clbits is None else clbits}] c;\n" + body


BELL = qasm(2, "h q[0];\ncx q[0], q[1];\nc = measure q;\n")
BELL_T = qasm(2, "h q[0];\nt q[0];\ncx q[0], q[1];\nc = measure q;\n")
FEEDBACK = qasm(2, "h q[0];\nc[0] = measure q[0];\nif (c[0]) x q[1];\nc[1] = measure q[1];\n")


# ---------------------------------------------------------------- brute force

_P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
       np.array([[1, 0], [0, -1]])]                         # I X Y Z


def pauli_of(idx: int, k: int) -> np.ndarray:
    """The Hermitian Pauli string of local index ``x | z << k`` (bit j on matrix bit j)."""
    m = np.ones((1, 1), dtype=np.complex128)
    for j in reversed(range(k)):
        x, z = (idx >> j) & 1, (idx >> (k + j)) & 1
        m = np.kron(m, _P1[{(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(x, z)]])
    return m


def brute_table(u: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray] | None:
    """``(image, sign)`` with ``u P_l u† = (-1)^sign[l] P_image[l]`` for every l, or None."""
    k = u.shape[0].bit_length() - 1
    paulis = [pauli_of(i, k) for i in range(4 ** k)]
    image, sign = [], []
    for p in paulis:
        m = u @ p @ u.conj().T
        found = [(j, s) for j, q in enumerate(paulis) for s in (0, 1)
                 if np.abs(m - (-1) ** s * q).max() < tol]
        if len(found) != 1:
            return None
        image.append(found[0][0])
        sign.append(found[0][1])
    return np.array(image), np.array(sign)


def embed2(u: np.ndarray, q: int) -> np.ndarray:
    """A one-qubit matrix on qubit q of two (matrix bit q)."""
    return np.kron(np.eye(2), u) if q == 0 else np.kron(u, np.eye(2))


# ---------------------------------------------------------------- recognition

CLIFFORD_FIXED = {"id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap",
                  "ecr"}
ANGLES = [0.0, PI / 2, PI, 3 * PI / 2, -PI / 2, 5 * PI, PI / 4, 0.3]


def named_cases() -> list[tuple[str, tuple[float, ...]]]:
    cases = []
    for name, (n_params, _k) in STDGATES.items():
        if n_params == 0:
            cases.append((name, ()))
        elif n_params == 1:
            cases += [(name, (a,)) for a in ANGLES]
        elif n_params == 2:
            cases += [(name, p) for p in ((0.0, PI), (PI / 2, -PI / 2), (PI / 4, 0.0))]
        else:
            cases += [(name, p) for p in ((PI / 2, 0.0, PI), (PI, PI / 2, -PI / 2),
                                          (PI / 4, 0.0, 0.0), (0.3, 0.2, 0.1))]
    cases += [("cu", (PI, 0.0, PI, PI / 2)), ("cu", (PI, 0.0, PI, 0.3))]
    return cases


@pytest.mark.parametrize("name, params", named_cases(),
                         ids=[f"{n}{p}" for n, p in named_cases()])
def test_every_named_gate_against_brute_force(name: str, params: tuple[float, ...]) -> None:
    u = gate_matrix(name, params)
    table = clifford_table(u)
    k = u.shape[0].bit_length() - 1
    if k >= 3:
        assert table is None, name                     # ccx, cswap: not the identity
        return
    brute = brute_table(u)
    assert (table is None) == (brute is None), (name, params)
    if not params:
        assert (table is not None) == (name in CLIFFORD_FIXED), name
    if table is not None:
        np.testing.assert_array_equal(table.image, brute[0])
        np.testing.assert_array_equal(table.sign, brute[1])
        assert table.num_qubits == k


@pytest.mark.parametrize("name", ["rx", "ry", "rz", "p"])
def test_rotations_at_multiples_of_pi_half(name: str) -> None:
    for kk in range(-8, 9):
        assert clifford_table(gate_matrix(name, (kk * PI / 2,))) is not None, (name, kk)
    for theta in (PI / 4, -PI / 4, 3 * PI / 4, PI / 8, 1.0):
        assert clifford_table(gate_matrix(name, (theta,))) is None, (name, theta)


@pytest.mark.parametrize("name", ["rx", "ry", "rz"])
def test_the_clifford_angle_tolerance(name: str) -> None:
    """``rz(π/2 + δ)`` is Clifford iff ``|sin 2θ| < 1e-9``: δ below about 5e-10."""
    assert CLIFFORD_TOL == 1e-9
    for base in (0.0, PI / 2, PI, -PI / 2):
        for delta in (1e-10, 3e-10, 4e-10, -4e-10, 6e-10, -6e-10, 1e-9, 1e-6):
            theta = base + delta
            want = abs(math.sin(2 * theta)) < 1e-9
            got = clifford_table(gate_matrix(name, (theta,))) is not None
            assert got == want, (name, base, delta)


def random_two_qubit_clifford(rng: np.random.Generator, length: int) -> np.ndarray:
    h, s = gate_matrix("h", ()), gate_matrix("s", ())
    cx01 = controlled(gate_matrix("x", ()), 1)                  # control qubit 0
    swap = gate_matrix("swap", ())
    cx10 = swap @ cx01 @ swap
    choices = [embed2(h, 0), embed2(h, 1), embed2(s, 0), embed2(s, 1), cx01, cx10]
    u = np.eye(4, dtype=np.complex128)
    for i in rng.integers(len(choices), size=length):
        u = choices[i] @ u
    return u * np.exp(1j * rng.uniform(0, 2 * PI))             # a global phase changes nothing


def test_random_two_qubit_cliffords() -> None:
    rng = np.random.default_rng(7)
    for _ in range(60):
        u = random_two_qubit_clifford(rng, int(rng.integers(1, 25)))
        table = clifford_table(u)
        brute = brute_table(u)
        assert table is not None and brute is not None
        np.testing.assert_array_equal(table.image, brute[0])
        np.testing.assert_array_equal(table.sign, brute[1])
        # the symplectic matrix is the sign-free map of the generators
        for i in range(4):
            assert all(((table.image[1 << i] >> o) & 1) == table.symplectic[o, i]
                       for o in range(4))


def test_controlled_s_and_friends_are_not_clifford() -> None:
    s, t = gate_matrix("s", ()), gate_matrix("t", ())
    assert clifford_table(controlled(s, 1)) is None              # cs
    assert clifford_table(controlled(gate_matrix("sx", ()), 1)) is None
    assert clifford_table(gate_matrix("cp", (PI / 2,))) is None
    assert clifford_table(gate_matrix("cp", (PI,))) is not None  # = cz
    assert clifford_table(np.kron(t, np.eye(2))) is None
    rng = np.random.default_rng(3)
    u = random_two_qubit_clifford(rng, 12)
    assert clifford_table(u @ embed2(t, 1)) is None


def test_wide_gates_are_clifford_only_as_the_identity() -> None:
    for k in (3, 5):
        d = 1 << k
        assert clifford_table(np.exp(0.7j) * np.eye(d)) is IDENTITY_TABLE
        assert clifford_table(np.eye(d)) is IDENTITY_TABLE
        off = np.eye(d, dtype=np.complex128)
        off[1, 1] = 1 + 1e-15                                   # exactly, not within a tolerance
        assert clifford_table(off) is None
    assert clifford_table(gate_matrix("ccx", ())) is None
    ccz = np.eye(8, dtype=np.complex128)
    ccz[7, 7] = -1
    assert clifford_table(ccz) is None
    assert IDENTITY_TABLE.is_identity and IDENTITY_TABLE.num_qubits == 0


def test_tables_are_cached_per_matrix() -> None:
    h = gate_matrix("h", ())
    a = clifford_table(h)
    assert clifford_table(np.array(h)) is a                     # an equal matrix, another array
    assert clifford_table(gate_matrix("s", ())) is not a
    assert clifford_table(np.eye(2)).is_identity
    assert clifford_table(gate_matrix("z", ())).is_pauli and not clifford_table(h).is_pauli


def test_pauli_channel_recognition(monkeypatch: pytest.MonkeyPatch) -> None:
    def ch(name, k=1, **args):
        return pauli_channel(make_channel(name, args, k, pauli_strings=False))

    pc = ch("bit_flip", probability=0.2)
    np.testing.assert_array_equal(pc.strings, [[0], [1]])
    np.testing.assert_allclose(pc.probabilities, [0.8, 0.2])
    assert ch("phase_flip", probability=0.3).strings[1, 0] == 3
    assert ch("bit_phase_flip", probability=0.3).strings[1, 0] == 2
    q = (1 - math.sqrt(1 - 0.4)) / 2
    np.testing.assert_allclose(ch("phase_damping", probability=0.4).probabilities, [1 - q, q])
    pc = ch("pauli", p1=0.1, p2=0.2, p3=0.15)
    np.testing.assert_array_equal(pc.strings[:, 0], [0, 1, 2, 3])
    np.testing.assert_allclose(pc.probabilities, [0.55, 0.1, 0.2, 0.15])
    # depolarizing at any width, its 4^k strings never built
    def no_strings(*args):
        raise AssertionError("a depolarizing channel's 4^k strings were built")

    monkeypatch.setattr(noise_mod, "_pauli_strings", no_strings)
    for k in (1, 2, 6, 10):
        pc = ch("depolarizing", k, probability=0.3, bits=k)
        assert pc.strings is None and pc.depolarizing == 0.3 and pc.num_qubits == k
    monkeypatch.undo()
    built = pauli_channel(make_channel("depolarizing", {"probability": 0.3, "bits": 2}, 2))
    assert built.depolarizing == 0.3                 # with its strings built: the same form
    # damping, reset and generic Kraus lists are not Pauli; their trivial cases are
    assert ch("amplitude_damping", probability=0.3) is None
    assert ch("reset", p1=0.2, p2=0.1) is None
    assert ch("amplitude_damping", probability=0.0).strings.tolist() == [[0]]
    pc = ch("reset", p1=0.0, p2=0.0)
    assert pc is not None and pc.probabilities[0] == 1.0
    rng = np.random.default_rng(5)
    assert pauli_channel(make_channel("kraus", {"krauses": tuple(random_kraus(2, 2, rng))},
                                      1)) is None
    # a Kraus list of Pauli multiples, complex factors included
    y = np.array([[0, -1j], [1j, 0]])
    ops = (math.sqrt(0.7) * np.eye(2), math.sqrt(0.3) * 1j * y)
    pc = pauli_channel(make_channel("kraus", {"krauses": ops}, 1))
    np.testing.assert_array_equal(pc.strings[:, 0], [0, 2])
    np.testing.assert_allclose(pc.probabilities, [0.7, 0.3])
    xz = np.kron(np.array([[1, 0], [0, -1]]), np.array([[0, 1], [1, 0]]))   # X on 0, Z on 1
    pc = pauli_channel(make_channel("kraus", {"krauses": (math.sqrt(0.5) * np.eye(4),
                                                          -math.sqrt(0.5) * xz)}, 2))
    np.testing.assert_array_equal(pc.strings, [[0, 0], [1, 3]])


def _code_counts(x: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    """Histogram of drawn strings by base-4 index (digit j: 0 I 1 X 2 Y 3 Z on qubit j)."""
    code = np.where(x & z, 2, np.where(x, 1, np.where(z, 3, 0)))
    idx = (code * (4 ** np.arange(k))[:, None]).sum(axis=0)
    return np.bincount(idx, minlength=4 ** k)


def lanes(words: np.ndarray, count: int) -> np.ndarray:
    """The first ``count`` lanes of uint64 words (lane t of word w: bit t of word w) as bool,
    over the last axis."""
    b = np.ascontiguousarray(words, dtype="<u8").view(np.uint8)
    return np.unpackbits(b, axis=-1, count=count, bitorder="little").astype(bool)


def keys_of(seed: int) -> np.ndarray:
    return np.random.SeedSequence(seed).generate_state(2, np.uint64)


@pytest.mark.parametrize("p", [1e-3, 0.1, 0.5, 0.0, 1.0, 0.9999, 2.0 ** -70])
def test_bernoulli_words_rate(p: float) -> None:
    """Each lane is set with probability p: the number set among 2^22 lanes lies within the
    5σ binomial bound (p = 0 and 1 exactly none and all; p = 2^-70, below the 2^-64
    resolution, none). Two calls at word offsets draw what one call draws."""
    words = 1 << 16
    got = bernoulli_words(p, keys_of(17)[0], 0, words)
    assert got.shape == (words,) and got.dtype == np.uint64
    hits = int(np.bitwise_count(got).sum()) if hasattr(np, "bitwise_count") else \
        int(lanes(got, 64 * words).sum())
    total = 64 * words
    if p in (0.0, 2.0 ** -70):
        assert hits == 0
    elif p == 1.0:
        assert hits == total
    else:
        assert abs(hits - total * p) <= 5 * math.sqrt(total * p * (1 - p)) + 1, (p, hits)
    if 0 < p < 1 and int(p * 2.0 ** 64) > 0:
        split = np.concatenate([bernoulli_words(p, keys_of(17)[0], 0, 1000),
                                bernoulli_words(p, keys_of(17)[0], 1000, words - 1000)])
        assert np.array_equal(split, got)
        assert not np.array_equal(bernoulli_words(p, keys_of(18)[0], 0, words), got)


def test_the_swar_popcount_equals_bitwise_count() -> None:
    """The NumPy < 2 fallback (``clifford._popcount_swar``) counts as ``np.bitwise_count``
    does on NumPy 2 and as Python's ``int.bit_count``: random words over the whole 64-bit
    range, zero, all ones, the top and bottom bits, alternating bits; summed over the last
    axis, leading axes kept, as the callers use it."""
    from qhubsim import clifford

    rng = np.random.default_rng(5)
    a = np.concatenate([rng.integers(0, 1 << 64, size=(40, 5), dtype=np.uint64),
                        np.array([[0, (1 << 64) - 1, 1, 1 << 63, 0x5555_5555_5555_5555]],
                                 dtype=np.uint64)])
    want = np.array([sum(int(v).bit_count() for v in row) for row in a], dtype=np.int64)
    got = clifford._popcount_swar(a)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(clifford._popcount_swar(a[:40].reshape(2, 20, 5)),
                                  want[:40].reshape(2, 20))
    if hasattr(np, "bitwise_count"):
        assert clifford._popcount is clifford._popcount_native
        np.testing.assert_array_equal(clifford._popcount_native(a), want)
    else:                                                   # pragma: no cover - NumPy 1.26
        assert clifford._popcount is clifford._popcount_swar


@pytest.mark.parametrize("cached", [False, True], ids=["fresh", "counter_mix"])
def test_a_wide_dense_channel_draw_holds_what_hit_bytes_counts(traced: None,
                                                               cached: bool) -> None:
    """``HIT_BYTES`` per shot covers a channel draw's working arrays in its worst case: a
    10-qubit depolarizing channel at its largest probability, 4^10 / (4^10 - 1), whose strings
    are all non-identity, so every shot is hit and draws ten codes (before, its codes went
    through two (hits, k) int64 arrays: 160 bytes per hit); with the chunk's
    ``CounterMix``, made during the call, plus ``MIX_CACHE_BYTES``."""
    from qhubsim import pauli_draws as pd

    k, count = 10, 8192
    four = 4 ** k
    pc = pauli_channel(make_channel("depolarizing", {"probability": four / (four - 1), "bits": k},
                                    k, pauli_strings=False))
    assert pd.hit_law(pc)[0] > 1 - 1e-12
    words = count // 64
    mix = pd.CounterMix(0, count) if cached else None
    with peak_bytes(backend_mod.get_backend("cpu")) as m:
        x, z = pd.pauli_words(pc, keys_of(21), 0, count, mix)
    assert np.all(np.bitwise_or.reduce(x | z, axis=0) == np.uint64(0xFFFF_FFFF_FFFF_FFFF))
    budget = (pd.HIT_BYTES + (pd.MIX_CACHE_BYTES if cached else 0)) * count \
        + 2 * k * words * 8 + 8 * words * 8 + (1 << 14)
    assert m["extra"] <= budget, (m["extra"], budget)


def test_the_counter_mix_gives_the_stream_hash_draws() -> None:
    """A chunk's ``CounterMix`` keeps ``mix(counter)``, the key-independent half of
    ``stream_hash``: with it the draws are exactly those without it, for one cache shared by
    several occurrences (other keys and channels) in turn, on chunks that start past 0 and end
    inside a word; it holds at most ``MIX_CACHE_BYTES`` per shot once every plane and shot was
    asked for; a cache of other shots is refused."""
    from qhubsim import pauli_draws as pd

    channels = [pauli_channel(make_channel(name, args, kq, pauli_strings=False))
                for name, args, kq in (("depolarizing", {"probability": 0.3, "bits": 2}, 2),
                                       ("bit_flip", {"probability": 1e-3}, 1),
                                       ("pauli", {"p1": 0.2, "p2": 0.1, "p3": 0.05}, 1),
                                       ("depolarizing", {"probability": 0.9, "bits": 5}, 5))]
    for first, count in ((0, 1000), (640, 4096), (64 * 37, 65)):
        mix = pd.CounterMix(first, count)
        for i, pc in enumerate(channels):
            keys = keys_of(100 + i)
            want = pd.pauli_words(pc, keys, first, count)
            got = pd.pauli_words(pc, keys, first, count, mix)
            assert np.array_equal(want[0], got[0]) and np.array_equal(want[1], got[1])
            for p in (0.5, 1e-4, 0.123456789):
                assert np.array_equal(pd.bernoulli_words(p, keys[0], first // 64, mix.words),
                                      pd.bernoulli_words(p, keys[0], first // 64, mix.words,
                                                         mix))
        for plane in range(64):
            mix.plane(plane)
        mix.shots()
        assert mix.nbytes <= pd.MIX_CACHE_BYTES * count + 8 * 64, (mix.nbytes, count)
        c = np.arange(first, first + count, dtype=np.uint64)
        assert np.array_equal(pd.stream_hash(77, c), pd._keyed(77, mix.shots().copy()))
    with pytest.raises(InternalError):
        pd.pauli_words(channels[0], keys_of(1), 64, 100, pd.CounterMix(0, 100))


def test_two_occurrences_streams_are_not_shifted_copies() -> None:
    """``splitmix(key, c)`` finalises ``key + (c + 1) golden``, so two keys m golden steps
    apart give one sequence m counters apart; the channel draws key ``stream_hash(key, c) =
    mix(key ^ mix(c))`` instead, under which two such keys share nothing: neither the 64-bit
    values nor occurrence 2's hit words for shots 0.. and occurrence 1's for shots 64 000.., which
    the old keying made equal."""
    from qhubsim import pauli_draws as pd

    k1 = 0x1234_5678_9ABC_DEF0
    m = 64 * 1000
    k2 = (k1 + m * int(pd._GOLDEN)) % (1 << 64)
    c = np.arange(5000, dtype=np.uint64)
    assert np.array_equal(pd.splitmix(k2, c), pd.splitmix(k1, c + np.uint64(m)))
    assert not np.intersect1d(pd.stream_hash(k2, c), pd.stream_hash(k1, c + np.uint64(m))).size
    assert not np.intersect1d(pd.stream_hash(k2, c), pd.stream_hash(k1, c)).size
    for p in (0.3, 0.001):
        a = pd.bernoulli_words(p, np.uint64(k2), 0, 400)
        b = pd.bernoulli_words(p, np.uint64(k1), 1000, 400)        # shots 64 000 ..
        assert a.any() and b.any() and not np.array_equal(a, b)
    pc = pauli_channel(make_channel("depolarizing", {"probability": 0.5, "bits": 2}, 2,
                                    pauli_strings=False))
    x2, z2 = pauli_words(pc, np.array([k2, k2], dtype=np.uint64), 0, 4096)
    x1, z1 = pauli_words(pc, np.array([k1, k1], dtype=np.uint64), m, 4096)
    assert not (np.array_equal(x1, x2) and np.array_equal(z1, z2))


def test_bernoulli_words_lanes_are_independent() -> None:
    """p = 0.3: every lane position and every word carries the rate (5σ), and pairs of
    adjacent lanes are set together at p² (the planes' bits are not shared across lanes)."""
    p, words = 0.3, 1 << 15
    bits = lanes(bernoulli_words(p, keys_of(3)[0], 7, words), 64 * words).reshape(words, 64)
    per_lane = bits.mean(axis=0)
    assert np.all(np.abs(per_lane - p) <= 5 * math.sqrt(p * (1 - p) / words)), per_lane
    both = (bits[:, :-1] & bits[:, 1:]).mean()
    n = words * 63
    assert abs(both - p * p) <= 5 * math.sqrt(p * p * (1 - p * p) / n) * 2, both


def test_pauli_words_distribution() -> None:
    """The strings drawn bit-sliced fit the channel's weights (χ²): a 1-qubit Pauli channel
    and a 2-qubit depolarizing one; 7-qubit depolarizing by its marginals."""
    n = 200_000
    pc = pauli_channel(make_channel("pauli", {"p1": 0.1, "p2": 0.2, "p3": 0.3}, 1))
    x, z = pauli_words(pc, keys_of(11), 0, n)
    assert x.shape == (1, -(-n // 64))
    got = _code_counts(lanes(x, n), lanes(z, n), 1)
    chi2, dof = chi2_fit({str(i): int(c) for i, c in enumerate(got)},
                         {"0": 0.4, "1": 0.1, "2": 0.2, "3": 0.3})
    assert chi2 <= chi2_bound(dof), chi2
    k, p = 2, 0.6
    pc = pauli_channel(make_channel("depolarizing", {"probability": p, "bits": k}, k,
                                    pauli_strings=False))
    x, z = pauli_words(pc, keys_of(12), 0, n)
    got = _code_counts(lanes(x, n), lanes(z, n), k)
    probs = {"0": 1 - 15 * p / 16} | {str(i): p / 16 for i in range(1, 16)}
    chi2, dof = chi2_fit({str(i): int(c) for i, c in enumerate(got)}, probs)
    assert chi2 <= chi2_bound(dof), chi2
    k, p = 7, 0.9                                   # 4^7 strings: their marginals
    pc = pauli_channel(make_channel("depolarizing", {"probability": p, "bits": k}, k,
                                    pauli_strings=False))
    xw, zw = pauli_words(pc, keys_of(13), 0, n)
    x, z = lanes(xw, n), lanes(zw, n)
    assert x.shape == (k, n) and z.shape == (k, n)
    none = ~(x | z).any(axis=0)
    p_id = 1 - (4 ** k - 1) * p / 4 ** k
    assert abs(none.mean() - p_id) <= 5 * math.sqrt(p_id * (1 - p_id) / n)
    hit = ~none
    for j in (0, 6):
        frac_x = (x[j] & ~z[j])[hit].mean()           # X on qubit j, given a non-identity draw
        want = 4 ** (k - 1) / (4 ** k - 1)
        assert abs(frac_x - want) <= 5 * math.sqrt(want * (1 - want) / hit.sum())


@pytest.mark.parametrize("name, args, k", [
    ("pauli", {"p1": 0.2, "p2": 0.3, "p3": 0.1}, 1),
    ("depolarizing", {"probability": 0.8, "bits": 2}, 2),
    ("bit_flip", {"probability": 0.0}, 1), ("bit_phase_flip", {"probability": 1.0}, 1)])
def test_pauli_words_do_not_depend_on_the_chunk(name: str, args: dict, k: int) -> None:
    """Shot s draws its string by its number: chunks of 640 and 360 shots (and of 64) give
    the lanes one call of 1000 gives; lanes past the count are 0; p = 0 draws the identity
    on every shot and p = 1 bit_phase_flip a Y on every shot."""
    pc = pauli_channel(make_channel(name, args, k, pauli_strings=False))
    keys = keys_of(5)
    x, z = pauli_words(pc, keys, 0, 1000)
    for parts in ((640, 360), (64,) * 15 + (40,)):
        first, xs, zs = 0, [], []
        for count in parts:
            a, b = pauli_words(pc, keys, first, count)
            xs.append(a)
            zs.append(b)
            first += count
        assert np.array_equal(np.concatenate(xs, axis=1), x)
        assert np.array_equal(np.concatenate(zs, axis=1), z)
    assert not (x[:, -1] >> np.uint64(1000 - 64 * 15)).any()          # lanes past 1000
    if name == "bit_flip":
        assert not x.any() and not z.any()
    if name == "bit_phase_flip":
        assert lanes(x, 1000).all() and lanes(z, 1000).all()
    with pytest.raises(InternalError):
        pauli_words(pc, keys, 10, 5)                                  # not a word boundary


def test_circuit_is_clifford_returns_the_first_offender() -> None:
    c = parse(qasm(3, "h q[0];\nt q[1];\ncx q[0], q[2];\nt q[0];\nc = measure q;\n"))
    assert circuit_is_clifford(c) is c.ops[1]
    assert clifford.clifford_offence(c).startswith("gate 't' on qubit(s) 1 ")
    c = parse(qasm(2, "h q[0];\n@noise.amplitude_damping(0.1) h q[1];\n"
                      "c = measure q;\n"))
    assert circuit_is_clifford(c) is c.ops[1]
    assert "@noise.amplitude_damping" in clifford.clifford_offence(c)
    c = parse(qasm(2, "h q[0];\n@noise.reset(0.1, 0.1) measure q[0] -> c[0];\n"))
    assert isinstance(circuit_is_clifford(c), Measure)
    c = parse(qasm(2, "h q[0];\nc[0] = measure q[0];\nif (c[0]) { s q[1]; t q[1]; }\n"))
    off = circuit_is_clifford(c)
    assert isinstance(off, Gate) and off.name == "t"           # found inside the if body
    for text in (BELL, FEEDBACK, qasm(1, "@noise.depolarizing(0.2, 1) sx q[0];\n"
                                         "@noise.pauli(0.1, 0, 0.1) measure q[0] -> c[0];\n")):
        assert circuit_is_clifford(parse(text)) is None


# ---------------------------------------------------------------- the tableau, exactly

GATE_POOL_1 = ["h", "s", "sdg", "x", "y", "z", "sx", "rz(pi/2)", "rz(pi)", "rz(-pi/2)",
               "rz(3*pi/2)"]
GATE_POOL_2 = ["cx", "cz", "swap"]


def random_clifford_body(n: int, ops: int, rng: np.random.Generator,
                         noise: list[str] | None = None, noise2: list[str] | None = None) -> str:
    lines = []
    for _ in range(ops):
        if n >= 2 and rng.random() < 0.4:
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            ann = str(rng.choice(noise2)) + " " if noise2 and rng.random() < 0.5 else ""
            lines.append(f"{ann}{rng.choice(GATE_POOL_2)} q[{a}], q[{b}];\n")
        else:
            ann = str(rng.choice(noise)) + " " if noise and rng.random() < 0.5 else ""
            lines.append(f"{ann}{rng.choice(GATE_POOL_1)} q[{int(rng.integers(n))}];\n")
    return "".join(lines)


def statevector_probs(circuit: Circuit) -> np.ndarray:
    n = circuit.num_qubits
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1
    for op in circuit.ops:
        if isinstance(op, Gate):
            psi = apply_ref(psi, op.matrix, op.qubits, n)
    return np.abs(psi) ** 2


def tableau_of(circuit: Circuit) -> Tableau:
    tab = Tableau(circuit.num_qubits, circuit.num_qubits)
    for step in lower_static(circuit).steps:
        tab.apply(step.table, step.qubits)
    return tab


def affine_image(forms) -> set[int]:
    """Every outcome ``A c + b`` over all coin vectors, as basis indices (bit q = qubit q)."""
    a, b, qs = forms.coins.astype(np.int64), forms.constant.astype(np.int64), forms.qubits
    out = set()
    for c in itertools.product((0, 1), repeat=a.shape[1]):
        bits = (a @ np.array(c, dtype=np.int64) + b) % 2 if a.shape[1] else b
        out.add(sum(int(v) << q for v, q in zip(bits, qs, strict=True)))
    return out


@pytest.mark.parametrize("n", range(2, 11))
def test_tableau_support_is_the_state_vectors(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    for trial in range(4):
        text = qasm(n, random_clifford_body(n, 6 * n, rng) + "c = measure q;\n")
        circuit = parse(text)
        probs = statevector_probs(circuit)
        support = set(np.flatnonzero(probs > 1e-9).tolist())
        size = len(support)
        assert size & (size - 1) == 0                      # a stabilizer state's support
        np.testing.assert_allclose(probs[sorted(support)], 1 / size, atol=1e-9)
        forms = terminal_forms(tableau_of(circuit), range(n))
        assert 2 ** forms.coins.shape[1] == size, (n, trial)
        assert affine_image(forms) == support, (n, trial)
        if trial == 0:
            shots = max(4000, 40 * size)
            res = simulate(text, shots=shots, seed=trial, device="cpu")
            assert res.metadata["dispatch_path"] == "stabilizer"
            exact = {format(i, f"0{n}b"): 1 / size for i in support}
            assert set(res.counts) <= set(exact)
            chi2, dof = chi2_fit(res.counts, exact)
            assert chi2 <= chi2_bound(max(dof, 1)), (n, chi2, dof)


BOUNDARY_POOL_1 = ["h", "s", "sdg", "y"]
BOUNDARY_POOL_2 = ["cx", "cz"]


def placed_body(width: int, ops: int, rng: np.random.Generator) -> list[tuple[str, tuple]]:
    """A random circuit of ``ops`` gates from h, s, sdg, y, cx, cz on ``width`` qubits, as
    (name, local qubits)."""
    out = []
    for _ in range(ops):
        if rng.random() < 0.45:
            a, b = (int(v) for v in rng.choice(width, size=2, replace=False))
            out.append((str(rng.choice(BOUNDARY_POOL_2)), (a, b)))
        else:
            out.append((str(rng.choice(BOUNDARY_POOL_1)), (int(rng.integers(width)),)))
    return out


@pytest.mark.parametrize("n, offset", [(63, 53), (64, 54), (65, 55), (130, 60), (130, 120),
                                       (130, 0)])
def test_tableau_across_word_boundaries(n: int, offset: int) -> None:
    """A random 10-qubit circuit placed on qubits ``offset .. offset + 9`` of an n-qubit
    register (across the 64-bit word boundary at 64 for (65, 55) and (130, 60), at 128 for
    (130, 120); ending at the last bit of a word for (64, 54)): the tableau's affine image is
    the compact circuit's state-vector support moved up by ``offset``, and a run's counts are
    uniform on it."""
    width = 10
    rng = np.random.default_rng(400 + n + offset)
    for trial in range(4):
        gates = placed_body(width, 60, rng)
        compact = "".join(f"{g} " + ", ".join(f"q[{q}]" for q in qs) + ";\n" for g, qs in gates)
        placed = "".join(f"{g} " + ", ".join(f"q[{q + offset}]" for q in qs) + ";\n"
                         for g, qs in gates)
        probs = statevector_probs(parse(qasm(width, compact + "c = measure q;\n")))
        support = set(np.flatnonzero(probs > 1e-9).tolist())
        forms = terminal_forms(tableau_of(parse(qasm(n, placed, clbits=width))),
                               range(offset, offset + width))
        assert forms.qubits == tuple(range(offset, offset + width))
        assert affine_image(forms) == {s << offset for s in support}, (n, offset, trial)
        assert 2 ** forms.num_coins == len(support)
        if trial == 0:
            text = qasm(n, placed + "".join(f"c[{j}] = measure q[{offset + j}];\n"
                                            for j in range(width)), clbits=width)
            res = simulate(text, shots=max(4000, 40 * len(support)), seed=trial, device="cpu")
            assert res.metadata["dispatch_path"] == "stabilizer"
            exact = {format(i, f"0{width}b"): 1 / len(support) for i in support}
            chi2, dof = chi2_fit(res.counts, exact)
            assert chi2 <= chi2_bound(max(dof, 1)), (n, offset, chi2, dof)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_partial_measurement_repeated_and_unmeasured_clbits(n: int) -> None:
    """Some qubits measured into scattered clbits of a wider register, one clbit written
    twice (the last write wins), others never written (they read 0)."""
    rng = np.random.default_rng(200 + n)
    for trial in range(3):
        measured = [int(q) for q in rng.choice(n, size=n - 1, replace=False)]
        width = n + 2
        clbits = [int(c) for c in rng.choice(width, size=len(measured), replace=False)]
        body = random_clifford_body(n, 5 * n, rng)
        body += "".join(f"c[{c}] = measure q[{q}];\n" for q, c in zip(measured, clbits))
        last = [q for q in range(n) if q not in measured][0]
        body += f"c[{clbits[0]}] = measure q[{last}];\n"        # overwrites clbit clbits[0]
        text = qasm(n, body, clbits=width)
        circuit = parse(text)
        exact = noisy_distribution(circuit)
        res = simulate(text, shots=6000, seed=trial, device="cpu")
        assert res.metadata["dispatch_path"] == "stabilizer"
        assert set(res.counts) <= set(exact) and sum(res.counts.values()) == 6000
        unmeasured = set(range(width)) - set(clbits)
        assert all(key[width - 1 - c] == "0" for key in res.counts for c in unmeasured)
        chi2, dof = chi2_fit(res.counts, exact)
        assert chi2 <= chi2_bound(max(dof, 1)), (n, trial, chi2, dof)


def test_deterministic_keys() -> None:
    """Exact keys: the clbit order, partial measurement, last write wins, idle clbits."""
    text = HEAD + ("qubit[4] q;\nbit[5] c;\nx q[0];\nx q[2];\nmeasure q[2] -> c[0];\n"
                   "measure q[3] -> c[3];\n")
    assert simulate(text, shots=50, device="cpu").counts == {"00001": 50}
    text = HEAD + ("qubit[3] q;\nbit[2] a;\nbit[3] b;\nx q[0];\nx q[2];\n"
                   "measure q[0] -> a[1];\nmeasure q[1] -> a[0];\nmeasure q[2] -> b[2];\n")
    assert simulate(text, shots=30, device="cpu").counts == {"10010": 30}
    for first, second, key in (("q[0]", "q[1]", "1"), ("q[1]", "q[0]", "0")):
        text = qasm(2, f"x q[1];\nc[0] = measure {first};\nc[0] = measure {second};\n")
        res = simulate(text, shots=40, device="cpu")
        assert res.counts == {"0" + key: 40}
        assert res.metadata["dispatch_path"] == "stabilizer"
    text = qasm(3, "h q[0];\ncx q[0], q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[2];\n")
    res = simulate(text, shots=3000, seed=1, device="cpu")
    assert set(res.counts) == {"000", "101"}


def test_noise_follows_its_gate_and_precedes_its_measure() -> None:
    """``@noise`` acts after its gate's matrix (Z after h, then h: |1>; before it would give
    |0>) and a measure's channel before the readout."""
    text = qasm(1, "@noise.phase_flip(1.0) h q[0];\nh q[0];\nc = measure q;\n")
    assert simulate(text, shots=64, device="cpu").counts == {"1": 64}
    text = qasm(2, "x q[1];\n@noise.bit_flip(1.0) measure q[0] -> c[0];\n"
                   "measure q[1] -> c[1];\n")
    assert simulate(text, shots=70, device="cpu").counts == {"11": 70}
    text = qasm(2, "@noise.bit_flip(1.0) x q[0];\nh q[1];\n@noise.phase_flip(1.0) h q[1];\n"
                   "c = measure q;\n")
    assert simulate(text, shots=30, device="cpu").counts == {"00": 30}


NOISE_1Q = ["@noise.bit_flip(0.1)", "@noise.phase_flip(0.15)", "@noise.bit_phase_flip(0.1)",
            "@noise.pauli(0.05, 0.1, 0.08)", "@noise.depolarizing(0.2, 1)",
            "@noise.phase_damping(0.3)"]
NOISE_2Q = ["@noise.depolarizing(0.3, 2)"]


@pytest.mark.parametrize("n, seed", [(3, 1), (4, 2), (5, 3)])
def test_noisy_circuits_fit_the_exact_distribution_and_the_trajectory_route(n: int,
                                                                           seed: int) -> None:
    rng = np.random.default_rng(300 + n)
    body = random_clifford_body(n, 6 * n, rng, NOISE_1Q, NOISE_2Q)
    body += "".join(f"{rng.choice(NOISE_1Q) if q % 2 else ''} measure q[{q}] -> c[{q}];\n"
                    for q in range(n))
    text = qasm(n, body)
    circuit = parse(text)
    exact = noisy_distribution(circuit)
    shots = 30_000
    stab = simulate(text, shots=shots, seed=seed, device="cpu")
    md = stab.metadata
    assert (md["dispatch_path"], md["method"], md["noise_present"]) == (
        "stabilizer", "stabilizer", True)
    assert md["trajectories"] == shots
    traj = simulate(text, shots=shots, seed=seed, device="cpu", method="statevector",
                    sampling_mode="per_trajectory")
    assert traj.metadata["dispatch_path"] == "batched_trajectory"
    for res in (stab, traj):
        chi2, dof = chi2_fit(res.counts, exact)
        assert chi2 <= chi2_bound(max(dof, 1)), (res.metadata["dispatch_path"], chi2, dof)
    chi2, dof = two_sample_chi2(stab.counts, traj.counts)
    assert chi2 <= chi2_bound(max(dof, 1)), (chi2, dof)


def test_a_kraus_list_of_paulis_and_a_noisy_multi_qubit_measure() -> None:
    y = np.array([[0, -1j], [1j, 0]])
    ann = kraus_text([math.sqrt(0.6) * np.eye(2), math.sqrt(0.4) * 1j * y])
    text = qasm(3, f"h q[0];\ncx q[0], q[1];\n{ann} x q[2];\n"
                   "@noise.depolarizing(0.4, 3) c = measure q;\n")
    circuit = parse(text)
    assert _plan_route(circuit) == "stabilizer"
    exact = noisy_distribution(circuit)
    res = simulate(text, shots=30_000, seed=4, device="cpu")
    chi2, dof = chi2_fit(res.counts, exact)
    assert dof >= 5 and chi2 <= chi2_bound(dof), (chi2, dof)


# ---------------------------------------------------------------- large and reproducible

def test_ghz_1000() -> None:
    n = 1000
    text = HEAD + f"qubit[{n}] q;\nbit[{n}] c;\nh q[0];\n" + "".join(
        f"cx q[{q}], q[{q + 1}];\n" for q in range(n - 1)) + "c = measure q;\n"
    res = simulate(text, shots=2000, seed=5, device="cpu")
    assert res.metadata["dispatch_path"] == "stabilizer"
    assert set(res.counts) == {"0" * n, "1" * n}
    bound = 5 * math.sqrt(0.25 / 2000)                   # 5 sigma of a 50/50 key, 0.056
    assert all(abs(v / 2000 - 0.5) <= bound for v in res.counts.values()), res.counts
    assert res.metadata["blocks"] == n                   # h and the n - 1 cx


@pytest.mark.slow            # a wall-clock bound (generous: 300 s, measured about 3 s)
def test_random_layers_on_2000_qubits() -> None:
    n, layers, shots = 2000, 8, 200
    rng = np.random.default_rng(17)
    lines = []
    for _ in range(layers):
        lines += [f"h q[{q}];\n" for q in np.flatnonzero(rng.random(n) < 0.5)]
        perm = rng.permutation(n)
        lines += [f"cx q[{a}], q[{b}];\n" for a, b in zip(perm[0::2], perm[1::2])]
    text = HEAD + f"qubit[{n}] q;\nbit[{n}] c;\n" + "".join(lines) + "c = measure q;\n"
    t = time.perf_counter()
    res = simulate(text, shots=shots, seed=2, device="cpu")
    elapsed = time.perf_counter() - t
    md = res.metadata
    assert md["dispatch_path"] == "stabilizer" and md["blocks"] == len(lines)
    assert sum(res.counts.values()) == shots
    assert all(len(k) == n for k in res.counts)
    assert elapsed < 300, elapsed
    print(f"2000-qubit random layers: {len(lines)} gates, {elapsed:.1f} s "
          f"(compute {md['compute_time_s']:.1f} s)")
    with pytest.raises(ResourceError) as exc:               # the state vector: refused, sized
        simulate(text, shots=shots, device="cpu", method="statevector")
    assert "about 2^2004 bytes" in exc.value.reason          # 2^2000 x 8 bytes x 2


def test_a_10000_qubit_tableau_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tableau the route builds for 10 000 qubits all measured, Tableau(n, n): x and z
    (2n rows of n/64 words each) and room for n coins, 75.4 MB; then the route itself at the
    parser's register limit, 4096 qubits, on a GHZ pair across qubits 0 and 4095, every qubit
    measured (the route builds Tableau(4096, 4096))."""
    n = 10_000
    tab = Tableau(n, n)
    assert tab.nbytes == tableau_bytes(n, n) == 2 * n * (24 * 157 + 1) <= 80 * 10 ** 6
    tab.apply(clifford_table(gate_matrix("h", ())), [0])
    tab.apply(clifford_table(gate_matrix("cx", ())), [0, n - 1])
    forms = terminal_forms(tab, range(n))
    assert forms.num_coins == 1 and forms.constant.sum() == 0
    np.testing.assert_array_equal(np.flatnonzero(forms.coins[:, 0]), [0, n - 1])
    del tab, forms
    made = []
    real = clifford.Tableau

    def spy(*args, **kwargs):
        made.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(clifford, "Tableau", spy)
    n = MAX_REGISTER_TOTAL
    text = HEAD + f"qubit[{n}] q;\nbit[{n}] c;\nh q[0];\ncx q[0], q[{n - 1}];\nc = measure q;\n"
    res = simulate(text, shots=200, seed=1, device="cpu")
    assert made == [(n, n)] and res.metadata["dispatch_path"] == "stabilizer"
    zero, one = "0" * n, "1" + "0" * (n - 2) + "1"
    assert set(res.counts) == {zero, one}


NOISY_GHZ = qasm(12, "h q[0];\n" + "".join(
    f"@noise.depolarizing(0.05, 2) cx q[{q}], q[{q + 1}];\n" for q in range(11))
    + "".join(f"@noise.bit_flip(0.02) measure q[{q}] -> c[{q}];\n" for q in range(12)))


def test_seeds_and_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same seed repeats the counts, another changes them, and the chunk of shots the
    sampler works in (64 here, against all 1000 or 999 at once) changes nothing."""
    a, b, c = (simulate(NOISY_GHZ, shots=1000, seed=s, device="cpu").counts
               for s in (9, 9, 10))
    assert a == b and a != c
    bell = simulate(BELL, shots=999, seed=3, device="cpu").counts
    assert clifford.chunk_shots(12, 12, 12, 1000, True) == 1024
    monkeypatch.setattr(clifford, "STABILIZER_CHUNK_BYTES", 1)
    assert clifford.chunk_shots(12, 12, 12, 1000, True) == 64
    assert simulate(NOISY_GHZ, shots=1000, seed=9, device="cpu").counts == a
    assert simulate(BELL, shots=999, seed=3, device="cpu").counts == bell
    top = simulate(BELL, shots=100, seed=(1 << 64) - 1, device="cpu")       # the largest seed
    assert set(top.counts) <= {"00", "11"} and sum(top.counts.values()) == 100


# ---------------------------------------------------------------- routing and metadata

def test_auto_routing() -> None:
    noisy_clifford = qasm(2, "h q[0];\n@noise.depolarizing(0.1, 2) cx q[0], q[1];\n"
                             "c = measure q;\n")
    damped = qasm(2, "h q[0];\n@noise.amplitude_damping(0.1) id q[0];\ncx q[0], q[1];\n"
                     "c = measure q;\n")
    cases = [(BELL, "stabilizer"), (BELL_T, "state_vector"), (noisy_clifford, "stabilizer"),
             (damped, "batched_trajectory"), (FEEDBACK, "stabilizer_dynamic"),
             ((HERE / "fixtures" / "noise" / "07_feedback_with_noise.qasm").read_text(
                 encoding="utf-8"), "batched_trajectory_dynamic")]
    for text, route in cases:
        circuit = parse(text)
        assert _plan_route(circuit) == route, text
        assert _plan_route(circuit, "auto") == route
        if route in ("stabilizer", "stabilizer_dynamic"):
            assert _plan_route(circuit, "statevector") == engine_mod._statevector_route(circuit)
            assert _plan_route(circuit, "stabilizer") == route
            assert _plan_route(circuit, return_statevector=True) == \
                engine_mod._statevector_route(circuit)
        res = simulate(text, shots=200, seed=1, device="cpu")
        assert res.metadata["dispatch_path"] == route
        assert res.metadata["method"] == engine_mod.ROUTE_METHOD[route]
    assert engine_mod.ROUTE_METHOD["stabilizer"] == "stabilizer"
    assert "stabilizer" in engine_mod.ROUTES
    assert engine_mod.HOST_ROUTES == ("stabilizer", "stabilizer_dynamic")


def test_qiskit_exported_ecr_and_sxdg_keep_the_stabilizer_route() -> None:
    """qiskit.qasm3.dumps writes a `gate ecr` and a `gate sxdg` definition for ECRGate and
    SXdgGate (tests/fixtures/qiskit). Both equal the built-ins up to a global phase, so the
    calls are the built-in Cliffords and the circuit stays on the tableau, with the counts
    of the same circuit calling the built-ins; also for qiskit 1.4.6's ecr, whose body is
    built from rzx(pi/4) pieces that are not Clifford one by one."""
    folder = HERE / "fixtures" / "qiskit"
    names = ("qiskit_redef_clifford3_builtin.qasm", "qiskit_redef_clifford3.qasm",
             "qiskit1_redef_clifford3.qasm")
    runs = {name: simulate((folder / name).read_text(encoding="utf-8"), shots=2000, seed=7,
                           device="cpu") for name in names}
    for name, res in runs.items():
        assert _plan_route(parse((folder / name).read_text(encoding="utf-8"))) == "stabilizer"
        assert res.metadata["dispatch_path"] == "stabilizer", name
        assert res.counts == runs[names[0]].counts, name
    chi2, dof = chi2_fit(runs[names[0]].counts, dict.fromkeys(("001", "011", "101", "111"), 0.25))
    assert chi2 <= chi2_bound(max(dof, 1))


# ---------------------------------------------------------------- ecr, sx and sxdg

# qiskit.qasm3.dumps' definitions of ECRGate and SXdgGate (tests/fixtures/qiskit): qiskit 2.5.2's
# and qiskit 1.4.6's, whose ecr is built from rzx(pi/4) pieces. Each equals the built-in up to
# a global phase, so its calls are the built-in gate.
QISKIT_DEFS = ("gate sxdg _gate_q_0 {\n  s _gate_q_0;\n  h _gate_q_0;\n  s _gate_q_0;\n}\n"
               "gate ecr _gate_q_0, _gate_q_1 {\n  s _gate_q_0;\n  sx _gate_q_1;\n"
               "  cx _gate_q_0, _gate_q_1;\n  x _gate_q_0;\n}\n")
QISKIT1_DEFS = ("gate sxdg _gate_q_0 {\n  s _gate_q_0;\n  h _gate_q_0;\n  s _gate_q_0;\n}\n"
                "gate rzx(p0) _gate_q_0, _gate_q_1 {\n  h _gate_q_1;\n  cx _gate_q_0, _gate_q_1;\n"
                "  rz(p0) _gate_q_1;\n  cx _gate_q_0, _gate_q_1;\n  h _gate_q_1;\n}\n"
                "gate ecr _gate_q_0, _gate_q_1 {\n  rzx(pi/4) _gate_q_0, _gate_q_1;\n"
                "  x _gate_q_0;\n  rzx(-pi/4) _gate_q_0, _gate_q_1;\n}\n")
REDEFS = [("builtin", ""), ("qiskit2", QISKIT_DEFS), ("qiskit1", QISKIT1_DEFS)]
# ecr's operand order, and sx told from sxdg: ECR(a, b) maps Z_a -> -Z_a and X_b -> X_b, so
# |0>_a |+>_b goes to |1>_a |+>_b, and sx; sdg; h and sxdg; s; h both read 1. Every shot reads
# 111001 only with ECR's first operand the matrix's low bit and sx told from sxdg; ECR(1, 0)
# in the first pair makes q[0], q[1] read 00 or 11.
ECR_SX_ORDER = ("qubit[6] q;\nbit[6] c;\nh q[1];\necr q[0], q[1];\nh q[1];\nh q[2];\n"
                "ecr q[3], q[2];\nh q[2];\nsx q[4];\nsdg q[4];\nh q[4];\nsxdg q[5];\ns q[5];\n"
                "h q[5];\nc = measure q;\n")
# ECR's images of X_a and Z_b, which the circuit above does not bring to the readout. Each
# pair runs ECR on a state stabilized by +-X_a and +-Z_b, then ECR's inverse from other gates;
# every shot reads 1100 only with both images' signs right.
ECR_IMAGES = ("qubit[4] q;\nbit[4] c;\nh q[0];\necr q[0], q[1];\nx q[0];\ncx q[0], q[1];\n"
              "sxdg q[1];\nsdg q[0];\nh q[0];\nx q[3];\nh q[3];\nx q[2];\necr q[3], q[2];\n"
              "x q[3];\ncx q[3], q[2];\nsxdg q[2];\nsdg q[3];\nh q[3];\nc = measure q;\n")


def test_ecr_sx_and_sxdg_conjugation_tables() -> None:
    """The tables the tableau applies, signs included, written out (local index x | z << k,
    bit j on qubits[j]). ECR = (X_a - X_b Y_a)/√2 with a = qubits[0], the matrix's low bit:
    X_a -> -Y_a X_b, Z_a -> -Z_a, X_b -> X_b, Z_b -> Z_a Y_b. sx: X -> X, Z -> -Y; sxdg:
    X -> X, Z -> Y. The brute force of test_every_named_gate_against_brute_force checks the
    same tables against the matrices; this pins the convention."""
    ecr = clifford_table(gate_matrix("ecr", ()))
    assert ecr is not None and ecr.num_qubits == 2
    #        X_0 -> -Y_0 X_1   X_1 -> X_1     Z_0 -> -Z_0    Z_1 -> Z_0 Y_1
    want = {0b0001: (0b0111, 1), 0b0010: (0b0010, 0), 0b0100: (0b0100, 1), 0b1000: (0b1110, 0)}
    for idx, (image, sign) in want.items():
        assert (int(ecr.image[idx]), int(ecr.sign[idx])) == (image, sign), idx
    for name, z_sign in (("sx", 1), ("sxdg", 0)):
        t = clifford_table(gate_matrix(name, ()))
        assert t is not None and t.num_qubits == 1
        assert (int(t.image[0b01]), int(t.sign[0b01])) == (0b01, 0), name      # X -> X
        assert (int(t.image[0b10]), int(t.sign[0b10])) == (0b11, z_sign), name  # Z -> -+Y


@pytest.mark.parametrize("defs", [d for _, d in REDEFS], ids=[n for n, _ in REDEFS])
def test_ecr_operand_order_and_sx_signs_match_the_state_vector(defs: str) -> None:
    """method=auto takes the tableau and gives the state vector's one outcome, on the order
    circuit and on the images one; with ECR's operands exchanged both routes split the pair
    between 00 and 11."""
    text = HEAD + defs + ECR_SX_ORDER
    assert _plan_route(parse(text)) == "stabilizer"
    stab = simulate(text, shots=500, seed=2, device="cpu")
    sv = simulate(text, shots=500, seed=2, device="cpu", method="statevector")
    assert stab.metadata["dispatch_path"] == "stabilizer"
    assert sv.metadata["dispatch_path"] == "state_vector"
    assert stab.counts == sv.counts == {"111001": 500}
    images = HEAD + defs + ECR_IMAGES
    assert _plan_route(parse(images)) == "stabilizer"
    stab = simulate(images, shots=500, seed=2, device="cpu")
    sv = simulate(images, shots=500, seed=2, device="cpu", method="statevector")
    assert (stab.metadata["dispatch_path"], sv.metadata["dispatch_path"]) == ("stabilizer",
                                                                              "state_vector")
    assert stab.counts == sv.counts == {"1100": 500}
    swapped = text.replace("ecr q[0], q[1];", "ecr q[1], q[0];")
    assert swapped != text
    stab = simulate(swapped, shots=4000, seed=3, device="cpu")
    sv = simulate(swapped, shots=4000, seed=3, device="cpu", method="statevector")
    assert stab.metadata["dispatch_path"] == "stabilizer"
    for res in (stab, sv):
        assert set(res.counts) == {"111000", "111011"}, res.metadata["dispatch_path"]
        chi2, dof = chi2_fit(res.counts, {"111000": 0.5, "111011": 0.5})
        assert chi2 <= chi2_bound(max(dof, 1))


@pytest.mark.parametrize("defs", [d for _, d in REDEFS[:2]], ids=[n for n, _ in REDEFS[:2]])
def test_pauli_noise_on_ecr_and_sxdg_keeps_the_stabilizer_route(defs: str) -> None:
    """depolarizing(0.3, 2) on ECR(0, 1) and a bit flip on sxdg: the tableau, against the
    exact distribution and the trajectory route."""
    text = HEAD + defs + ("qubit[3] q;\nbit[3] c;\nh q[1];\n@noise.depolarizing(0.3, 2) "
                          "ecr q[0], q[1];\nh q[1];\n@noise.bit_flip(0.25) sxdg q[2];\ns q[2];\n"
                          "h q[2];\nc = measure q;\n")
    circuit = parse(text)
    assert _plan_route(circuit) == "stabilizer"
    exact = noisy_distribution(circuit)
    # q[0] flips with X or Y on it (0.15), q[1] with Z or Y (0.15), both 0.075; q[2] 0.25.
    pair = {"01": 0.775, "00": 0.075, "11": 0.075, "10": 0.075}
    for key, p in pair.items():
        assert exact.get("1" + key, 0.0) == pytest.approx(0.75 * p, abs=1e-9)
        assert exact.get("0" + key, 0.0) == pytest.approx(0.25 * p, abs=1e-9)
    shots = 30_000
    stab = simulate(text, shots=shots, seed=5, device="cpu")
    assert (stab.metadata["dispatch_path"], stab.metadata["noise_present"]) == ("stabilizer", True)
    traj = simulate(text, shots=shots, seed=5, device="cpu", method="statevector",
                    sampling_mode="per_trajectory")
    assert traj.metadata["dispatch_path"] == "batched_trajectory"
    for res in (stab, traj):
        chi2, dof = chi2_fit(res.counts, exact)
        assert chi2 <= chi2_bound(max(dof, 1)), (res.metadata["dispatch_path"], chi2, dof)
    chi2, dof = two_sample_chi2(stab.counts, traj.counts)
    assert chi2 <= chi2_bound(max(dof, 1)), (chi2, dof)


def test_return_statevector_keeps_the_state_vector() -> None:
    res = simulate(BELL, device="cpu", return_statevector=True, shots=100)
    assert res.metadata["dispatch_path"] == "state_vector"
    np.testing.assert_allclose(np.abs(res.statevector) ** 2, [0.5, 0, 0, 0.5], atol=1e-6)
    with pytest.raises(EngineError) as exc:
        simulate(BELL, device="cpu", return_statevector=True, method="stabilizer")
    assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED" and "statevector" in exc.value.hint
    assert "tableau" in exc.value.reason


@pytest.mark.parametrize("text, words", [
    (BELL_T, ["gate 't' on qubit(s) 0", "not a Clifford gate"]),
    (qasm(2, "h q[0];\n@noise.amplitude_damping(0.2) measure q[0] -> c[0];\n"),
     ["@noise.amplitude_damping", "measure of qubit 0", "not a Pauli channel"]),
    (qasm(3, "h q[0];\nccx q[0], q[1], q[2];\nc = measure q;\n"),
     ["gate 'ccx'", "3 qubits"])], ids=["t", "damping", "ccx"])
def test_method_stabilizer_refuses_a_non_clifford_circuit(text: str, words: list[str]) -> None:
    with pytest.raises(EngineError) as exc:
        simulate(text, device="cpu", method="stabilizer")
    err = exc.value
    assert (err.code, err.exit_code) == ("ENGINE_FEATURE_UNSUPPORTED", 5)
    for w in words:
        assert w in err.reason, (w, err.reason)
    assert "statevector" in err.hint


def test_method_stabilizer_takes_a_dynamic_circuit() -> None:
    """A dynamic Clifford circuit runs on the dynamic tableau (test_clifford_dynamic.py)."""
    res = simulate(FEEDBACK, device="cpu", method="stabilizer", shots=200)
    assert (res.metadata["method"], res.metadata["dispatch_path"]) == (
        "stabilizer", "stabilizer_dynamic")
    assert set(res.counts) <= {"00", "11"}
    assert _plan_route(parse(FEEDBACK), "auto") == "stabilizer_dynamic"


@pytest.mark.parametrize("precision", ["single", "double"])
def test_metadata(precision: str) -> None:
    res = simulate(BELL, shots=500, seed=2, precision=precision, device="cpu")
    md = res.metadata
    assert list(md) == STAB_KEYS
    assert (md["backend"], md["device"], md["method"], md["dispatch_path"]) == (
        "numpy", "cpu", "stabilizer", "stabilizer")
    assert md["precision"] == {"single": "complex64", "double": "complex128"}[precision]
    assert (md["fusion_width"], md["blocks"], md["trajectories"]) == (0, 2, 1)
    assert md["noise_present"] is False and md["sampling_mode"] == "average"
    for key in ("parse_time_s", "fusion_time_s", "compute_time_s", "total_time_s"):
        assert isinstance(md[key], float) and md[key] >= 0.0
    assert set(res.counts) == {"00", "11"} and res.statevector is None
    assert simulate(BELL, shots=500, seed=2, fusion=5, device="cpu").metadata[
        "fusion_width"] == 0


def test_any_device_runs_the_tableau_on_the_host(backend: Backend) -> None:
    """``device="gpu"`` on the tableau: the host runs it and the request is recorded; a GPU
    backend handed to ``run`` is recorded by its device name."""
    res = simulate(BELL, shots=100, device=device_of(backend))
    md = res.metadata
    assert (md["backend"], md["device"], md["dispatch_path"]) == ("numpy", "cpu", "stabilizer")
    if backend.name == "cupy":
        assert list(md)[:3] == ["backend", "device", "requested_device"]
        assert md["requested_device"] == "gpu"
        assert run(parse(BELL), RunOptions(shots=10), backend).metadata[
            "requested_device"] == backend.device
    else:
        assert "requested_device" not in md
    assert run(parse(BELL), RunOptions(shots=10), "cpu").metadata["device"] == "cpu"


def test_no_gpu_is_started_for_the_tableau(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gpu():
        raise AssertionError("a GPU backend was started")

    monkeypatch.setattr(backend_mod, "_cupy_backend", no_gpu)
    for device in ("gpu", "auto", " GPU "):
        md = simulate(BELL, shots=10, device=device).metadata
        assert md["dispatch_path"] == "stabilizer" and md["device"] == "cpu"
        assert md.get("requested_device") == ("gpu" if "gpu" in device.lower() else None)
    with pytest.raises(AssertionError, match="GPU backend was started"):
        simulate(BELL_T, shots=10, device="gpu")
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "cupy", None)              # CuPy cannot be imported
    assert simulate(BELL, shots=10, device="gpu").metadata["dispatch_path"] == "stabilizer"
    with pytest.raises(EngineError) as exc:
        simulate(BELL_T, shots=10, device="gpu")
    assert exc.value.code == "ENGINE_NOT_BUILT"
    with pytest.raises(UsageError):
        simulate(BELL, device="tpu")


def test_the_guard_counts_the_tableau(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 50
    text = qasm(n, "h q[0];\n" + "".join(f"cx q[0], q[{q}];\n" for q in range(1, n))
                + "c = measure q;\n")
    need = clifford.static_bytes(n, n, n, 100, False, 0)
    whole = clifford.static_bytes(n, n, n, 100, False, 1)       # a GHZ state has one coin
    assert whole == need + clifford.counts_bytes(0, n, 100)
    assert need >= tableau_bytes(n, n)
    made = []
    real = clifford.Tableau

    def spy(*args, **kwargs):
        made.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(clifford, "Tableau", spy)
    monkeypatch.setattr(Backend, "free_memory", lambda self: need - 1)
    with pytest.raises(ResourceError) as exc:
        simulate(text, shots=100, device="cpu")
    err = exc.value
    assert err.code == "RESOURCE_MEMORY_INFEASIBLE"
    assert f"stabilizer tableau of {n} qubits" in err.reason and f"{need:,} bytes" in err.reason
    assert made == []
    monkeypatch.setattr(Backend, "free_memory", lambda self: whole)
    assert sum(simulate(text, shots=100, device="cpu").counts.values()) == 100
    assert made == [(n, n)]


def test_the_guard_counts_the_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The counts: each distinct outcome a packed key and a string. With 100 MB free, 10^6
    shots of 60 random bits are refused, by the coins once the tableau has run or, with noise,
    by the measured bits before it; 60 bits of a GHZ state, two outcomes, are not."""
    n, shots = 60, 1_000_000
    assert clifford.counts_bytes(n, n, shots) > shots * (n + n // 8)
    assert clifford.counts_bytes(1, n, shots) == clifford.counts_bytes(n, n, 2) < 1000
    monkeypatch.setattr(Backend, "free_memory", lambda self: 100_000_000)
    ghz = "h q[0];\n" + "".join(f"cx q[0], q[{q}];\n" for q in range(1, n))
    for body in ("h q;\n", ghz + "@noise.bit_flip(0.1) id q[0];\n"):
        with pytest.raises(ResourceError) as exc:
            simulate(qasm(n, body + "c = measure q;\n"), shots=shots, device="cpu")
        assert exc.value.code == "RESOURCE_MEMORY_INFEASIBLE"
        assert "fewer shots, fewer measured bits" in exc.value.hint
    options = RunOptions(shots=shots)
    engine_mod._check_tableau_memory(backend_mod.get_backend("cpu"),
                                     parse(qasm(n, ghz + "c = measure q;\n")), options, 1)


def dense_coin_circuit(half: int, seed: int) -> str:
    """2 x ``half`` qubits, every one measured: the first half in |+>, each qubit of the
    second half the parity of a random half of the first (CNOTs). A is ``half`` unit rows
    (the first half's coins) and ``half`` rows of about ``half / 2`` coins each."""
    rng = np.random.default_rng(seed)
    lines = [f"h q[{i}];\n" for i in range(half)]
    for j in range(half, 2 * half):
        lines += [f"cx q[{i}], q[{j}];\n" for i in np.flatnonzero(rng.random(half) < 0.5)]
    return qasm(2 * half, "".join(lines) + "c = measure q;\n")


def test_the_guard_counts_the_coin_matrix(monkeypatch: pytest.MonkeyPatch,
                                          traced: None) -> None:
    """A dense A (240 qubits, 120 coins, about 7200 entries): the guard refuses one byte
    below ``static_bytes`` and runs at it; ``static_bytes`` holds A bit-packed three times
    and one block of the coin evaluation; and the coin evaluation alone (``_coin_lanes`` on
    4096 shots, where one pass over all rows would gather 3.7 MB of coin words) equals the
    plain XOR loop and peaks within its output plus one block."""
    n, shots = 240, 4096
    text = dense_coin_circuit(n // 2, 31)
    need = clifford.static_bytes(n, n, n, shots, False, n // 2)
    chunk = clifford.chunk_shots(n, n, n, shots, False)
    forms_bytes = n * 8 * 4 + 8 * n
    assert need >= tableau_bytes(n, n) + 3 * forms_bytes + clifford._coin_block_bytes(
        n, chunk // 64)
    monkeypatch.setattr(Backend, "free_memory", lambda self: need - 1)
    with pytest.raises(ResourceError) as exc:
        simulate(text, shots=shots, device="cpu")
    assert exc.value.code == "RESOURCE_MEMORY_INFEASIBLE" and f"{need:,} bytes" in \
        exc.value.reason
    monkeypatch.setattr(Backend, "free_memory", lambda self: need)
    res = simulate(text, shots=shots, seed=4, device="cpu")
    assert sum(res.counts.values()) == shots
    forms = terminal_forms(tableau_of(parse(text)), range(n))
    rows = np.unique(forms.words, axis=0)
    k, words = forms.num_coins, 64
    assert k == n // 2 and rows.shape[0] > n // 2 + n // 4
    a = lanes(rows, k)
    gathered = int(a.sum()) * words * 8
    assert gathered > 3_000_000                                      # a dense A
    coins = np.random.default_rng(2).integers(0, 1 << 63, size=(k, words), dtype=np.int64
                                              ).astype(np.uint64)
    want = np.zeros((rows.shape[0], words), dtype=np.uint64)
    for i, row in enumerate(a):                                      # the plain loop
        for j in np.flatnonzero(row):
            want[i] ^= coins[j]
    with peak_bytes(backend_mod.get_backend("cpu")) as m:
        got = clifford._coin_lanes(rows, coins)
    assert np.array_equal(got, want)
    budget = got.nbytes + clifford._coin_block_bytes(k, words) + 64 * rows.shape[0] + 8192
    assert m["extra"] <= budget, (m["extra"], budget)


def test_method_option() -> None:
    assert METHODS["stabilizer"] == "stabilizer"
    for given in ("stabilizer", " Stabilizer ", "STABILIZER\n"):
        assert check_options(RunOptions(method=given)).method == "stabilizer"


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "qhubsim", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=600)


def test_cli_method_stabilizer(tmp_path: Path) -> None:
    (tmp_path / "bell.qasm").write_text(BELL, encoding="utf-8")
    (tmp_path / "t.qasm").write_text(BELL_T, encoding="utf-8")
    out = tmp_path / "out.json"
    proc = run_cli("--input", "bell.qasm", "--output", str(out), "--shots", "300",
                   "--method", "stabilizer", "--device", "cpu", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    blob = json.loads(out.read_text(encoding="utf-8"))
    assert (blob["metadata"]["method"], blob["metadata"]["dispatch_path"]) == (
        "stabilizer", "stabilizer")
    assert set(blob["counts"]) == {"00", "11"} and sum(blob["counts"].values()) == 300
    proc = run_cli("--input", "t.qasm", "--output", str(out), "--method", "stabilizer",
                   "--device", "cpu", cwd=tmp_path)
    assert proc.returncode == 5 and "E_ENGINE_FEATURE_UNSUPPORTED" in proc.stderr
    proc = run_cli("--help", cwd=tmp_path)
    assert proc.returncode == 0 and "stabilizer" in proc.stdout


def test_measure_beyond_the_coins_leaves_the_tableau_as_it_was():
    # The coin limit is checked before a row is rewritten: a refused measurement must not
    # leave a half-collapsed tableau behind.
    tab = Tableau(2, 0)
    tab.apply(clifford.clifford_table(gate_matrix("h", [])), [0])
    tab.apply(clifford.clifford_table(gate_matrix("cx", [])), [0, 1])
    before = [a.copy() for a in (tab.x, tab.z, tab.r, tab.coins)]
    with pytest.raises(InternalError, match="coin 0 beyond the 0"):
        tab.measure(0)
    for old, new in zip(before, (tab.x, tab.z, tab.r, tab.coins)):
        assert np.array_equal(old, new)
    assert tab.num_coins == 0
