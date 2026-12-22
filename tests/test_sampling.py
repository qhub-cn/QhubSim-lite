# SPDX-License-Identifier: AGPL-3.0-or-later
"""The two-level sampler and the counts keys (``qhubsim.sampling``).

Statistical checks use fixed seeds, so every case is deterministic on a given backend. Their
bounds (99.9 % chi-square, 5 sigma binomial) let a correct sampler pass for all but a small
share of seeds, and a lost or misplaced outcome fails them. The exact checks go through
``sampling._sample_with`` with scripted uniforms: zero-probability entries are never drawn,
draws at the ends of [0, 1) land on the first and last non-zero entries, and chunking does
not change the samples.

The fp32 tail case is marked ``slow``: 2^26 float32 entries and 10^7
samples, about 1 GB and a few seconds. It runs by default.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from qhubsim import sampling
from qhubsim.errors import InternalError
from qhubsim.sampling import BLOCK, counts_from_indices, sample_indices, sample_rows

DTYPES = (np.float32, np.float64)
Z_999 = 3.090232306167813
"""Standard-normal quantile at 99.9 %."""


# ---------------------------------------------------------------- helpers

def chi2_bound(dof: int, z: float = Z_999) -> float:
    """Upper chi-square quantile by the Wilson-Hilferty approximation (within 2 % for
    dof >= 3; 16.55 against the exact 16.27 at dof = 3, z = Z_999)."""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + z * math.sqrt(a)) ** 3


def chi2_stat(counts, expected) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    return float(((counts - expected) ** 2 / expected).sum())


def scripted(backend, values):
    """A uniform source for ``_sample_with`` that hands out ``values`` in order."""
    vals = np.asarray(values, dtype=np.float64)
    pos = [0]

    def draw(m: int):
        a = pos[0]
        assert a + m <= vals.size, "the sampler asked for more uniforms than were scripted"
        pos[0] = a + m
        return backend.xp.asarray(vals[a:a + m])

    return draw


def constant(backend, u: float):
    """A uniform source for ``_sample_with`` whose every draw is ``u``."""
    def draw(m: int):
        return backend.xp.full(m, u, dtype=backend.xp.float64)

    return draw


def sparse_distribution(dtype) -> tuple[np.ndarray, np.ndarray]:
    """2^20 entries (16 blocks) that are non-zero only at about 300 positions in blocks 1, 2,
    7, 8, 13 and 14: leading and trailing zero blocks, zero blocks between the others, zeros
    around every non-zero entry, and non-zero entries on block edges. Not normalised."""
    size = 1 << 20
    rng = np.random.default_rng(11)
    picks = [b * BLOCK + rng.choice(BLOCK, 50, replace=False) for b in (1, 2, 7, 8, 13, 14)]
    edges = np.array([BLOCK, 3 * BLOCK - 1, 7 * BLOCK, 15 * BLOCK - 1])
    support = np.unique(np.concatenate(picks + [edges]))
    p = np.zeros(size, dtype)
    p[support] = rng.uniform(0.25, 1.75, support.size)
    return p, support


def ref_key(index: int, cmap, width: int) -> str:
    """The counts key of one index, written bit by bit: clbit c is character width-1-c."""
    bits = ["0"] * width
    for q, c in enumerate(cmap):
        if c is not None and (index >> q) & 1:
            bits[width - 1 - c] = "1"
    return "".join(bits)


def ref_counts(indices, cmap, width: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in indices:
        k = ref_key(int(i), cmap, width)
        out[k] = out.get(k, 0) + 1
    return out


# ---------------------------------------------------------------- sample_indices

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size, where", [
    (1, 0), (1 << 10, 0), (1 << 10, 517), (1 << 10, (1 << 10) - 1),
    (1 << 18, 0), (1 << 18, 3 * BLOCK + 12345), (1 << 18, (1 << 18) - 1)])
def test_delta_distribution_draws_only_that_index(backend, dtype, size, where):
    p = np.zeros(size, dtype)
    p[where] = 0.375                      # not normalised: the sampler divides by the total
    idx = sample_indices(backend, backend.xp.asarray(p), 4000, seed=5)
    assert isinstance(idx, backend.xp.ndarray)
    assert idx.dtype == np.int64 and idx.shape == (4000,)
    assert (backend.to_host(idx) == where).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_uniform_over_2_10_passes_chi_square(backend, dtype):
    size, n = 1 << 10, 10 ** 5
    p = np.full(size, 1.0 / size, dtype)
    idx = backend.to_host(sample_indices(backend, backend.xp.asarray(p), n, seed=2026))
    assert idx.min() >= 0 and idx.max() < size
    counts = np.bincount(idx, minlength=size)
    assert chi2_stat(counts, n / size) < chi2_bound(size - 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sparse_multiblock_never_draws_a_zero_and_passes_chi_square(backend, dtype):
    p, support = sparse_distribution(dtype)
    n = 2 * 10 ** 5
    idx = backend.to_host(sample_indices(backend, backend.xp.asarray(p), n, seed=99))
    counts = np.bincount(idx, minlength=p.size)
    assert counts.size == p.size and counts.sum() == n
    assert counts[p == 0].sum() == 0
    w = p[support].astype(np.float64)
    assert chi2_stat(counts[support], n * w / w.sum()) < chi2_bound(support.size - 1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [1 << 10, 1 << 18])
def test_extreme_uniforms_land_on_the_first_and_last_nonzero_entries(backend, dtype, size):
    if size > BLOCK:   # blocks 0 and 3 are zero; block 1 holds the first non-zero, block 2 the last
        first, mid, before_last, last = BLOCK + 3, 2 * BLOCK - 1, 2 * BLOCK + 5, 3 * BLOCK - 7
    else:              # one block, zeros at both ends
        first, mid, before_last, last = 3, size // 2, size - 20, size - 7
    p = np.zeros(size, dtype)
    p[[first, mid, before_last, last]] = [0.1, 0.7, 0.3, 0.2]
    probs = backend.xp.asarray(p)
    top = float(np.nextafter(1.0, 0.0))
    # 1.0 lies past [0, 1): it must still be clamped onto the last non-zero entry
    for u, want in ((0.0, first), (top, last), (1.0, last)):
        idx = backend.to_host(sampling._sample_with(backend, probs, 6, constant(backend, u)))
        assert (idx == want).all(), (u, idx)


def test_chunking_does_not_change_the_samples(backend, monkeypatch):
    p, _ = sparse_distribution(np.float32)
    probs = backend.xp.asarray(p)
    n = 5000
    u = np.random.default_rng(3).random(2 * n)
    whole = backend.to_host(sampling._sample_with(backend, probs, n, scripted(backend, u)))
    monkeypatch.setattr(sampling, "_MAX_CHUNK_BLOCKS", 1)
    monkeypatch.setattr(sampling, "_SAMPLES_PER_PASS", 37)
    pieces = backend.to_host(sampling._sample_with(backend, probs, n, scripted(backend, u)))
    np.testing.assert_array_equal(pieces, whole)
    assert (p[whole] > 0).all()


def test_same_seed_repeats_and_another_seed_differs(backend):
    p = np.random.default_rng(4).random(1 << 17).astype(np.float32)   # two blocks
    probs = backend.xp.asarray(p)
    a = backend.to_host(sample_indices(backend, probs, 3000, seed=7))
    b = backend.to_host(sample_indices(backend, probs, 3000, seed=7))
    c = backend.to_host(sample_indices(backend, probs, 3000, seed=8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert (np.diff(a) < 0).any()   # draw order, not grouped by block


def test_zero_samples(backend):
    idx = sample_indices(backend, backend.xp.ones(8, dtype=backend.xp.float32), 0, seed=1)
    assert idx.shape == (0,) and idx.dtype == np.int64


@pytest.mark.parametrize("case", [
    "negative n", "fractional n", "negative seed", "empty", "all zero",
    "all zero, several blocks", "2-D", "complex", "integer", "nan", "negative block sum",
    "length not a multiple of the block"])
def test_bad_arguments_raise_internal_error(backend, case):
    xp = backend.xp
    probs, n, seed = xp.ones(16, dtype=xp.float32), 10, 0
    if case == "negative n":
        n = -1
    elif case == "fractional n":
        n = 2.5
    elif case == "negative seed":
        seed = -3
    elif case == "empty":
        probs = xp.zeros(0, dtype=xp.float32)
    elif case == "all zero":
        probs = xp.zeros(16, dtype=xp.float32)
    elif case == "all zero, several blocks":
        probs = xp.zeros(4 * BLOCK, dtype=xp.float64)
    elif case == "2-D":
        probs = xp.ones((4, 4), dtype=xp.float32)
    elif case == "complex":
        probs = xp.ones(16, dtype=xp.complex64)
    elif case == "integer":
        probs = xp.ones(16, dtype=xp.int64)
    elif case == "nan":
        probs[3] = float("nan")
    elif case == "negative block sum":   # block 0 sums to -1, the total to BLOCK - 1 > 0
        probs = xp.ones(2 * BLOCK, dtype=xp.float32)
        probs[3] = -float(BLOCK)
    elif case == "length not a multiple of the block":
        probs = xp.ones(BLOCK + 8, dtype=xp.float32)
    with pytest.raises(InternalError) as ei:
        sample_indices(backend, probs, n, seed)
    assert ei.value.code == "INTERNAL_INVARIANT"


@pytest.mark.slow
def test_fp32_tail_outcome_keeps_its_frequency(backend):
    """An outcome of probability 1e-6 among 2^26 float32 entries, at an index
    past 2^25 where a float32 running sum has long stopped growing, is drawn n·p ± 5σ times
    in n = 10^7 samples, and the mass of each quarter of the index range is right.

    Entries are 2^-26 (exact in float32) except 108930 leading zeros (block 0 and part of
    block 1) and the special entry 67·2^-26, so the special entry is exactly 1e-6 of the
    total: 67 / (999999·67 + 67). The total is about 0.998, not 1.
    """
    size, n = 1 << 26, 10 ** 7
    rest = 999_999 * 67                   # entries of weight one unit
    zeros = size - 1 - rest               # 108930 leading zeros
    special = size - 4321
    unit = 2.0 ** -26
    p = np.full(size, unit, np.float32)
    p[:zeros] = 0.0
    p[special] = 67 * unit
    prob = Fraction(67, rest + 67)
    assert prob == Fraction(1, 10 ** 6)

    idx = backend.to_host(sample_indices(backend, backend.xp.asarray(p), n, seed=20261127))
    assert idx.shape == (n,) and idx.min() >= zeros and idx.max() < size

    hits = int((idx == special).sum())
    mean = n * float(prob)
    sigma = math.sqrt(n * float(prob) * (1.0 - float(prob)))
    assert abs(hits - mean) <= 5 * sigma, (hits, mean, sigma)
    # The 5σ band reaches below 0; a correct sampler misses the outcome with probability
    # (1 - 1e-6)^(10^7) = e^-10 = 4.5e-5, a lost one always.
    assert hits >= 1, "the 1e-6 outcome was never drawn"

    quarters = np.bincount(idx >> 24, minlength=4)
    weight = np.array([(1 << 24) - zeros, 1 << 24, 1 << 24, (1 << 24) - 1 + 67],
                      dtype=np.float64)
    assert weight.sum() == rest + 67
    assert chi2_stat(quarters, n * weight / weight.sum()) < chi2_bound(3)


def test_samples_feed_counts(backend):
    p = np.zeros(1 << 5, np.float32)
    p[0] = p[-1] = 0.5
    n = 20000
    idx = sample_indices(backend, backend.xp.asarray(p), n, seed=31)
    got = counts_from_indices(backend, idx, list(range(5)), 5)
    assert set(got) == {"00000", "11111"} and sum(got.values()) == n
    assert abs(got["11111"] - n / 2) <= 5 * math.sqrt(n / 4)


# ---------------------------------------------------------------- sample_rows

def sparse_rows(dtype) -> np.ndarray:
    """Four rows of 64 weights, about half of them zero (both ends always), whose totals
    differ by up to 18 orders of magnitude."""
    rng = np.random.default_rng(12)
    p = rng.uniform(0.25, 1.75, (4, 64)) * (rng.random((4, 64)) < 0.5)
    p[:, [0, -1]] = 0.0
    return (p * [[1e-9], [1.0], [1e9], [3.0]]).astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sample_rows_follows_each_row_and_never_draws_a_zero(backend, dtype):
    p, n = sparse_rows(dtype), 50_000
    u = np.random.default_rng(13).random(len(p) * n)
    idx = sample_rows(backend, backend.xp.asarray(p), n, scripted(backend, u))
    assert isinstance(idx, backend.xp.ndarray) and idx.dtype == np.int64
    for row, got in zip(p.astype(np.float64), backend.to_host(idx).reshape(len(p), n)):
        counts, some = np.bincount(got, minlength=row.size), row > 0
        assert counts.size == row.size and counts[~some].sum() == 0
        want = n * row[some] / row.sum()
        assert chi2_stat(counts[some], want) < chi2_bound(some.sum() - 1, z=5.0)


@pytest.mark.parametrize("u, end", [(0.0, 0), (1.0, -1)])
def test_extreme_uniforms_stay_inside_their_row(backend, u, end):
    p = sparse_rows(np.float32)
    idx = backend.to_host(sample_rows(backend, backend.xp.asarray(p), 2, constant(backend, u)))
    assert idx.tolist() == [i for row in p for i in [np.flatnonzero(row)[end]] * 2]


def test_grouping_the_rows_does_not_change_the_samples(backend, monkeypatch):
    p, n = sparse_rows(np.float32), 500
    probs = backend.xp.asarray(p)
    u = np.random.default_rng(14).random(len(p) * n)
    whole = backend.to_host(sample_rows(backend, probs, n, scripted(backend, u)))
    monkeypatch.setattr(sampling, "_SAMPLES_PER_PASS", 37)
    draw = scripted(backend, u)
    parts = [backend.to_host(sample_rows(backend, probs[a:b], n, draw))
             for a, b in ((0, 1), (1, 4))]
    np.testing.assert_array_equal(np.concatenate(parts), whole)


@pytest.mark.parametrize("weight", [0.0, float("nan"), float("inf")])
def test_a_row_without_a_finite_positive_total_raises_internal_error(backend, weight):
    p = np.ones((3, 8), np.float32)
    p[1] = weight
    with pytest.raises(InternalError) as ei:
        sample_rows(backend, backend.xp.asarray(p), 5, constant(backend, 0.5))
    assert ei.value.code == "INTERNAL_INVARIANT"


# ---------------------------------------------------------------- counts_from_indices

def test_counts_with_a_partial_map(backend):
    # 3 qubits into 4 clbits: q0 -> c2, q1 unmeasured, q2 -> c0; c1 and c3 are never written
    idx = [0b101] * 3 + [0b011] * 2 + [0b110] + [0b010] * 4 + [0b111]
    got = counts_from_indices(backend, backend.xp.asarray(idx, dtype=backend.xp.int64),
                              [2, None, 0], 4)
    assert got == {"0101": 4, "0100": 2, "0001": 1, "0000": 4}
    assert type(got) is dict
    assert all(type(k) is str and type(v) is int for k, v in got.items())


def test_counts_with_two_qubits_on_crossed_clbits(backend):
    idx = backend.xp.asarray([0b01] * 5 + [0b10] * 3 + [0b11], dtype=backend.xp.int64)
    assert counts_from_indices(backend, idx, [1, 0], 2) == {"10": 5, "01": 3, "11": 1}
    assert counts_from_indices(backend, idx, [0, 1], 2) == {"01": 5, "10": 3, "11": 1}
    assert counts_from_indices(backend, idx, [3, 2], 5) == {"01000": 5, "00100": 3, "01100": 1}


@pytest.mark.parametrize("width", [1, 5, 12, 63, 64, 70])
def test_counts_match_the_reference_on_random_maps(backend, width):
    rng = np.random.default_rng(width)
    nq = 12
    cmap: list[int | None] = [None] * nq
    k = min(width, nq)
    for q, c in zip(rng.choice(nq, size=k, replace=False), rng.choice(width, size=k,
                                                                      replace=False)):
        cmap[int(q)] = int(c)
    cmap[int(rng.integers(nq))] = None    # at least one unmeasured qubit
    idx = rng.integers(0, 1 << nq, size=3000)
    got = counts_from_indices(backend, backend.xp.asarray(idx), cmap, width)
    assert got == ref_counts(idx, cmap, width)
    assert all(len(key) == width for key in got)


def test_counts_wider_than_63_clbits(backend):
    cmap = [69, None, 0, 64]
    idx = backend.xp.asarray([0b1101] * 2 + [0b0010] * 3 + [0b1000], dtype=backend.xp.int64)
    got = counts_from_indices(backend, idx, cmap, 70)

    def key(*clbits: int) -> str:
        return "".join("1" if c in clbits else "0" for c in range(69, -1, -1))

    assert got == {key(69, 64, 0): 2, key(): 3, key(64): 1}


def test_counts_without_clbits_or_without_samples(backend):
    xp = backend.xp
    assert counts_from_indices(backend, xp.arange(7, dtype=xp.int64), [None] * 3, 0) == {"": 7}
    assert counts_from_indices(backend, xp.zeros(0, dtype=xp.int64), [0, 1], 2) == {}
    assert counts_from_indices(backend, xp.arange(4, dtype=xp.int64), [None, None], 3) == {
        "000": 4}


@pytest.mark.parametrize("cmap, width, shape, dtype", [
    ([0, 2], 2, (4,), np.int64),          # clbit outside [0, num_clbits)
    ([0, -1], 2, (4,), np.int64),
    ([1, 1], 2, (4,), np.int64),          # two qubits on one clbit
    ([0, 1.5], 2, (4,), np.int64),        # clbit not an integer
    ([0, 1], -1, (4,), np.int64),         # negative num_clbits
    ([0, 1], 2, (2, 2), np.int64),        # indices not 1-D
    ([0, 1], 2, (4,), np.float64),        # indices not integers
    ([None] * 63 + [0], 1, (4,), np.int64),   # qubit 63: no bit of an int64 index
])
def test_counts_bad_arguments_raise_internal_error(backend, cmap, width, shape, dtype):
    idx = backend.xp.zeros(shape, dtype=dtype)
    with pytest.raises(InternalError) as ei:
        counts_from_indices(backend, idx, cmap, width)
    assert ei.value.code == "INTERNAL_INVARIANT"
