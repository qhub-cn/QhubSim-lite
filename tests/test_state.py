# SPDX-License-Identifier: AGPL-3.0-or-later
"""StateBatch kernels against the brute-force references of ``tests/reference.py``.

Every array test runs on both backends (the ``backend`` fixture) and both precisions, with
tolerance 1e-5 (single) / 1e-12 (double). Starting states are built by earlier dense
applies on qubits in random and descending order, so the kernels under test meet a
permuted axis map, never only the identity layout.
"""

from __future__ import annotations

import numpy as np
import pytest

import qhubsim.channel_apply as channel_mod
import qhubsim.state as state_mod
from qhubsim import _threads
from qhubsim.errors import InternalError, UsageError
from qhubsim.noise import make_channel
from qhubsim.state import StateBatch, _bottom_layout, _transpose_plan

from memtrack import peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import (
    apply_ref,
    chi2_bound,
    chi2_fit,
    controlled_matrix,
    embed,
    random_kraus,
    random_unitary,
)

TOL = {"single": 1e-5, "double": 1e-12}
NS = (1, 2, 5, 9)
ORDERS = ("random", "descending", "ascending")


# ---------------------------------------------------------------- helpers

def pick(rng: np.random.Generator, n: int, k: int, order: str = "random") -> list[int]:
    """k distinct qubits of n, in random, descending or ascending order."""
    qs = [int(q) for q in rng.choice(n, size=k, replace=False)]
    if order == "descending":
        qs.sort(reverse=True)
    elif order == "ascending":
        qs.sort()
    return qs


def identity_axes(n: int) -> tuple[int, ...]:
    return tuple(1 + (n - 1 - q) for q in range(n))


def scrambled(backend, n: int, precision: str, rng: np.random.Generator, rows: int = 1,
              per_row: bool = False):
    """A StateBatch in a random state reached by dense applies, and its reference rows;
    ``per_row`` makes the rows differ. The last apply is on >= 2 qubits in descending order,
    which always leaves a non-identity axis map (n >= 2)."""
    sb = StateBatch(backend, n, rows=rows, precision=precision)
    ref = np.zeros((rows, 1 << n), dtype=np.complex128)
    ref[:, 0] = 1

    last: list[int] = []

    def dense(k: int, order: str) -> None:
        nonlocal ref, last
        qs = last = pick(rng, n, k, order)
        u = random_unitary(1 << k, rng)
        sb.apply_dense(u, qs)
        ref = np.stack([apply_ref(r, u, qs, n) for r in ref])

    for _ in range(2):
        dense(int(rng.integers(1, min(n, 3) + 1)), "random")
    if per_row:
        k = min(n, 2)
        qs = pick(rng, n, k)
        us = np.stack([random_unitary(1 << k, rng) for _ in range(rows)])
        sb.apply_per_row(us, qs)
        ref = np.stack([apply_ref(r, us[i], qs, n) for i, r in enumerate(ref)])
    dense(int(rng.integers(min(n, 2), min(n, 3) + 1)), "descending")
    if n >= 2:
        # the in-place device kernel leaves the layout as it was: permute it as the GEMM does
        sb._to_bottom(last)
        assert sb.axis_map != identity_axes(n), "the scramble left the identity layout"
    return sb, ref


def states(sb: StateBatch) -> np.ndarray:
    return np.stack([sb.statevector(r) for r in range(sb.rows)])


def assert_states(sb: StateBatch, ref: np.ndarray, precision: str) -> None:
    np.testing.assert_allclose(states(sb), ref, rtol=0, atol=TOL[precision])


def host(backend, a) -> np.ndarray:
    return backend.to_host(a)


# ---------------------------------------------------------------- the reference itself

def test_reference_embed_matches_kron():
    rng = np.random.default_rng(1)
    n = 4
    eye = np.eye(2)
    for q in range(n):
        u = random_unitary(2, rng)
        want = np.kron(np.eye(1 << (n - 1 - q)), np.kron(u, np.eye(1 << q)))
        np.testing.assert_allclose(embed(u, [q], n), want, atol=1e-14)
    u = random_unitary(4, rng)
    # qubits [1, 2]: index bit 0 of u is qubit 1, so u sits between I(q3) and I(q0)
    np.testing.assert_allclose(embed(u, [1, 2], n), np.kron(eye, np.kron(u, eye)), atol=1e-14)
    swap = np.eye(4)[[0, 2, 1, 3]]
    # qubits [2, 1] is u with its two index bits exchanged
    np.testing.assert_allclose(embed(u, [2, 1], n),
                               np.kron(eye, np.kron(swap @ u @ swap, eye)), atol=1e-14)
    psi = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
    for qs in ([3, 0], [0, 2, 1], [2]):
        v = random_unitary(1 << len(qs), rng)
        np.testing.assert_allclose(apply_ref(psi, v, qs, n), embed(v, qs, n) @ psi, atol=1e-13)


def test_reference_controlled_matrix():
    x = np.array([[0, 1], [1, 0]])
    cx = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    np.testing.assert_array_equal(controlled_matrix(x, 1, 1), cx)
    neg = controlled_matrix(x, 1, 0)       # fires on control |0>: swaps |00> and |10>
    np.testing.assert_array_equal(neg, np.eye(4)[[2, 1, 0, 3]])


# ---------------------------------------------------------------- construction, layout

def test_initial_state(backend, precision):
    sb = StateBatch(backend, 3, rows=2, precision=precision)
    assert (sb.rows, sb.num_qubits) == (2, 3)
    assert sb.dtype == np.dtype(np.complex64 if precision == "single" else np.complex128)
    assert sb.axis_map == identity_axes(3)
    for r in range(2):
        psi = sb.statevector(r)
        assert isinstance(psi, np.ndarray) and psi.dtype == sb.dtype
        np.testing.assert_array_equal(psi, np.eye(8)[0])


def test_bad_precision_is_a_usage_error(backend):
    with pytest.raises(UsageError) as ei:
        StateBatch(backend, 2, precision="half")
    assert ei.value.code == "USAGE_BAD_VALUE"


def test_statevector_is_a_copy(backend):
    sb = StateBatch(backend, 2)
    psi = sb.statevector()
    psi[:] = 7
    np.testing.assert_array_equal(sb.statevector(), np.eye(4)[0])


def test_bad_qubits_are_internal_errors(backend):
    sb = StateBatch(backend, 3)
    h = random_unitary(2, np.random.default_rng(0))
    with pytest.raises(InternalError) as ei:
        sb.apply_dense(np.eye(4), [1, 1])
    assert ei.value.code == "INTERNAL_INVARIANT"
    with pytest.raises(InternalError, match=r"apply_dense: qubits \[3\] must be distinct"):
        sb.apply_dense(h, [3])
    with pytest.raises(InternalError, match=r"apply_dense: a matrix of shape \(4, 4\) does "
                                            r"not act on 1 qubits"):
        sb.apply_dense(np.eye(4), [0])             # matrix of the wrong width
    with pytest.raises(InternalError, match=r"controls \[0\] and targets \[0\] overlap"):
        sb.apply_controlled(h, [0], 1, [0])        # control is also a target
    with pytest.raises(InternalError, match="ctrl_state 2 does not fit 1 controls"):
        sb.apply_controlled(h, [0], 2, [1])        # ctrl_state wider than the controls
    with pytest.raises(InternalError, match="apply_diagonal: 2 diagonal entries for 2 qubits"):
        sb.apply_diagonal(np.ones(2), [0, 1])


def test_layout_plans_stay_low_rank_at_any_width():
    """The layouts apply_dense picks keep every transpose far below the 32-axis limit of
    NumPy 1.26 / CuPy 13, even for N = 60 (checked on the layout alone, no state)."""
    rng = np.random.default_rng(7)
    n = 60
    ident = tuple(range(n))
    pos, width = ident, 0              # the layout and the width of its bottom block
    for _ in range(200):
        k = int(rng.integers(1, 7))
        qs = pick(rng, n, k)
        if all(pos[q] == i for i, q in enumerate(qs)):
            continue
        new = _bottom_layout(n, qs)
        assert sorted(new) == list(range(n)) and all(new[q] == i for i, q in enumerate(qs))
        for src, dst, bound in ((pos, new, 2 * (k + width) + 1), (new, ident, 2 * k + 1)):
            plan = _transpose_plan(src, dst)
            if plan is None:                 # only the read-out, when new is the identity
                assert (src, dst) == (new, ident) == (ident, ident)
                continue
            shape, perm = plan
            assert len(shape) == len(perm) <= bound
            assert sorted(perm) == list(range(len(perm)))
            assert int(np.prod(shape, dtype=object)) == 1 << n
        pos, width = new, k
    assert _transpose_plan(ident, ident) is None


def test_two_step_relayout_releases_each_source(backend, precision, monkeypatch,
                                                array_kernels):
    """With the rank limit lowered to 8, a change between two 3-qubit bottom blocks that
    needs more than 7 axes goes through the logical order in two transposes of at most 7.
    The state still matches the reference, and every step copies from the state array
    itself, i.e. the array before it was already released (two arrays at most, not three).
    """
    limit = 8
    monkeypatch.setattr(state_mod, "_MAX_RANK", limit)
    steps_taken: list[int] = []
    from_state: list[bool] = []
    real_steps, real_transposed = state_mod._layout_steps, StateBatch._transposed

    def spy_steps(src, dst):
        steps = real_steps(src, dst)
        steps_taken.append(len(steps))
        return steps

    def spy_transposed(self, a, shape, perm, out=None):
        assert len(shape) + 1 <= limit
        from_state.append(a is self._data)
        return real_transposed(self, a, shape, perm, out)

    monkeypatch.setattr(state_mod, "_layout_steps", spy_steps)
    monkeypatch.setattr(StateBatch, "_transposed", spy_transposed)
    rng = np.random.default_rng(14)
    n = 9
    sb = StateBatch(backend, n, precision=precision)
    ref = np.eye(1 << n, dtype=np.complex128)[:1]
    for _ in range(12):
        qs = pick(rng, n, 3, rng.choice(ORDERS))
        u = random_unitary(8, rng)
        sb.apply_dense(u, qs)
        ref = np.stack([apply_ref(ref[0], u, qs, n)])
    assert 2 in steps_taken, f"no two-step relayout among {steps_taken}"
    assert from_state and all(from_state), from_state
    assert_states(sb, ref, precision)


def test_a_failed_second_relayout_step_keeps_the_map(backend, precision, monkeypatch,
                                                     array_kernels):
    """With the rank limit at 8, a two-step relayout whose second copy fails (a MemoryError,
    as an allocation failure would raise) leaves the data in the logical order and the axis
    map saying so: the state reads back as it was before the failed apply."""
    monkeypatch.setattr(state_mod, "_MAX_RANK", 8)
    rng = np.random.default_rng(14)
    n = 9
    sb = StateBatch(backend, n, precision=precision)
    ref = np.eye(1 << n, dtype=np.complex128)[:1]
    for _ in range(60):
        qs = pick(rng, n, 3, rng.choice(ORDERS))
        if len(state_mod._layout_steps(sb._pos, _bottom_layout(n, qs))) == 2:
            break
        u = random_unitary(8, rng)
        sb.apply_dense(u, qs)
        ref = np.stack([apply_ref(ref[0], u, qs, n)])
    else:
        pytest.fail("no two-step relayout came up")
    real = StateBatch._transposed
    calls: list[int] = []

    def second_fails(self, a, shape, perm, out=None):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError("the second copy")
        return real(self, a, shape, perm, out)

    monkeypatch.setattr(StateBatch, "_transposed", second_fails)
    with pytest.raises(MemoryError):
        sb.apply_dense(random_unitary(8, rng), qs)
    monkeypatch.setattr(StateBatch, "_transposed", real)
    assert len(calls) == 2 and sb._pos == tuple(range(n))
    assert_states(sb, ref, precision)


def test_non_contiguous_data_is_refused(backend):
    """The in-place kernels write through reshaped views; data that is not C-contiguous would
    reshape to a copy and lose the writes, so it is an internal error, not a silent no-op."""
    sb = StateBatch(backend, 3, rows=2)
    sb._data = sb.xp.asfortranarray(sb._data)
    assert not sb._data.flags.c_contiguous
    with pytest.raises(InternalError) as ei:
        sb.apply_diagonal(np.array([1, -1]), [0])
    assert ei.value.code == "INTERNAL_INVARIANT" and "C-contiguous" in ei.value.reason


def test_a_split_batch_is_built_like_a_new_one(backend, precision):
    """split_rows' batch comes from the same constructor path as __init__: the same
    attributes, of the same values."""
    sb = StateBatch(backend, 4, rows=3, precision=precision)
    moved = sb.split_rows(np.array([1]))
    assert vars(moved).keys() == vars(sb).keys()
    for name in ("backend", "xp", "num_qubits", "precision", "dtype", "real_dtype", "_pos"):
        assert getattr(moved, name) == getattr(sb, name), name


@pytest.mark.parametrize("order", ORDERS)
def test_apply_dense_places_the_upcoming_qubits(backend, precision, monkeypatch, order):
    """Given the next dense apply's qubits, NumPy moves them to the top bits in the copy it
    makes anyway, and the next apply runs without one: at most one transpose-copy per pair of
    applies on disjoint qubits, whatever the order of the qubits, and the states match the
    reference. A hint that overlaps the targets, repeats a qubit or is out of range is
    ignored. CuPy ignores the hint."""
    copies: list[int] = []
    real = StateBatch._transposed

    def spy(self, a, shape, perm, out=None):
        copies.append(1)
        return real(self, a, shape, perm, out)

    monkeypatch.setattr(StateBatch, "_transposed", spy)
    rng = np.random.default_rng(77)
    n, rows, k = 9, 2, 3
    sb = StateBatch(backend, n, rows=rows, precision=precision)
    ref = np.zeros((rows, 1 << n), dtype=np.complex128)
    ref[:, 0] = 1
    blocks = []
    for _ in range(6):
        first = pick(rng, n, k, order)
        rest = [q for q in range(n) if q not in first]
        second = [rest[i] for i in rng.permutation(len(rest))[:k]]
        blocks += [first, second]
    for i, qs in enumerate(blocks):
        u = random_unitary(1 << k, rng)
        sb.apply_dense(u, qs, blocks[i + 1] if i + 1 < len(blocks) else ())
        ref = np.stack([apply_ref(r, u, qs, n) for r in ref])
    made = len(copies)                    # reading the states back copies too
    assert_states(sb, ref, precision)
    if backend.name == "numpy":
        assert 1 <= made <= len(blocks) // 2, made
    for hint in ([blocks[0][0], 8], [4, 4, 5], [n, 0, 1], ["x"], list(range(n))):
        qs = pick(rng, n, k, order)
        u = random_unitary(1 << k, rng)
        sb.apply_dense(u, qs, hint)
        ref = np.stack([apply_ref(r, u, qs, n) for r in ref])
    assert_states(sb, ref, precision)


def test_tall_products_split_into_chunks(backend, precision, monkeypatch, array_kernels):
    """With the GEMM row cap lowered to 5, every product of apply_dense, apply_per_row and the
    wide controlled GEMM is split into chunks written into one output array, the last chunk
    short (no row count here is a multiple of 5); the states still match the reference."""
    monkeypatch.setattr(state_mod, "_MAX_GEMM_ROWS", 5)
    tall: list[bool] = []
    into: list[bool] = []
    real, real_into = state_mod._matmul, state_mod._matmul_into

    def spy(xp, x, u, out=None):
        m = x.shape[-2]
        tall.append(m > state_mod._MAX_GEMM_ROWS and m % state_mod._MAX_GEMM_ROWS != 0)
        return real(xp, x, u, out)

    def spy_into(xp, x, u, out):          # apply_per_row's products, written over its rows
        m = x.shape[-2]
        into.append(m > state_mod._MAX_GEMM_ROWS and m % state_mod._MAX_GEMM_ROWS != 0)
        return real_into(xp, x, u, out)

    monkeypatch.setattr(state_mod, "_matmul", spy)
    monkeypatch.setattr(state_mod, "_matmul_into", spy_into)
    rng = np.random.default_rng(810)
    n, rows = 6, 3
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    for k in (1, 2, 3):
        qs = pick(rng, n, k)
        u = random_unitary(1 << k, rng)
        sb.apply_dense(u, qs)
        ref = np.stack([apply_ref(r, u, qs, n) for r in ref])
        us = np.stack([random_unitary(1 << k, rng) for _ in range(rows)])
        sb.apply_per_row(us, qs)
        ref = np.stack([apply_ref(r, us[i], qs, n) for i, r in enumerate(ref)])
    qs = pick(rng, n, 4)
    v = random_unitary(8, rng)
    sb.apply_controlled(v, qs[:1], 1, qs[1:])
    ref = np.stack([apply_ref(r, controlled_matrix(v, 1, 1), qs, n) for r in ref])
    assert_states(sb, ref, precision)
    assert tall and all(tall), tall
    assert into and all(into), into


# ---------------------------------------------------------------- the three apply kernels

@pytest.mark.parametrize("n", NS)
def test_apply_dense(backend, precision, n):
    rng = np.random.default_rng(100 + n)
    sb, ref = scrambled(backend, n, precision, rng)
    for k in range(1, min(n, 5) + 1):
        for order in ORDERS:
            qs = pick(rng, n, k, order)
            u = random_unitary(1 << k, rng)
            sb.apply_dense(u, qs)
            ref = np.stack([apply_ref(r, u, qs, n) for r in ref])
            assert_states(sb, ref, precision)


def test_dense_skips_the_relayout_when_targets_are_at_the_bottom(backend, precision):
    """Targets already the trailing axes in matrix order: no transpose, the map is kept
    (here the other qubits are not in order, which a relayout would have changed)."""
    rng = np.random.default_rng(5)
    n = 5
    sb = StateBatch(backend, n, precision=precision)
    ref = np.eye(1 << n, dtype=np.complex128)[:1]
    for qs in ([4, 1, 3], [4, 1], [4]):
        u = random_unitary(1 << len(qs), rng)
        sb.apply_dense(u, qs)
        ref = np.stack([apply_ref(ref[0], u, qs, n)])
        if qs == [4, 1, 3]:
            after_first = sb.axis_map
        assert sb.axis_map == after_first
    assert_states(sb, ref, precision)


@pytest.mark.parametrize("n", NS)
def test_apply_diagonal(backend, precision, n):
    rng = np.random.default_rng(200 + n)
    sb, ref = scrambled(backend, n, precision, rng)
    for k in range(1, min(n, 4) + 1):
        for order in ORDERS:
            qs = pick(rng, n, k, order)
            diag = np.exp(1j * rng.uniform(-np.pi, np.pi, 1 << k))
            sb.apply_diagonal(diag, qs)
            ref = np.stack([apply_ref(r, np.diag(diag), qs, n) for r in ref])
            assert_states(sb, ref, precision)
    phase = np.exp(0.3j)
    sb.apply_diagonal(np.array([phase]), [])          # a global phase: no qubits
    assert_states(sb, ref * phase, precision)


def _target_matrices(t: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A random unitary plus the structured ones the slice path special-cases."""
    if t == 1:
        return {"random": random_unitary(2, rng), "x": np.array([[0, 1], [1, 0]]),
                "y": np.array([[0, -1j], [1j, 0]]), "z": np.diag([1, -1])}
    if t == 2:
        return {"random": random_unitary(4, rng), "swap": np.eye(4)[[0, 2, 1, 3]],
                "diag": np.diag(np.exp(1j * rng.uniform(-3, 3, 4)))}
    return {"random": random_unitary(1 << t, rng)}


@pytest.mark.parametrize("n", NS)
def test_apply_controlled(backend, precision, n):
    rng = np.random.default_rng(300 + n)
    sb, ref = scrambled(backend, n, precision, rng)
    for c in (0, 1, 2):
        for t in (1, 2, 3):
            if c + t > n:
                continue
            states_c = sorted({0, (1 << c) - 1, 1 & ((1 << c) - 1)})   # 0, all-ones, mixed
            for ctrl_state in states_c:
                for kind, u in _target_matrices(t, rng).items():
                    qs = pick(rng, n, c + t, "descending" if kind == "random" else "random")
                    controls, targets = qs[:c], qs[c:]
                    sb.apply_controlled(u, controls, ctrl_state, targets)
                    full = controlled_matrix(u, c, ctrl_state)
                    ref = np.stack([apply_ref(r, full, controls + targets, n) for r in ref])
                    assert_states(sb, ref, precision)


@pytest.mark.parametrize("n", (5, 9))
def test_thirty_mixed_applies(backend, precision, n):
    rng = np.random.default_rng(400 + n)
    sb, ref = scrambled(backend, n, precision, rng)
    for _ in range(30):
        kind = rng.choice(["dense", "diagonal", "controlled", "per_row"])
        if kind == "dense":
            qs = pick(rng, n, int(rng.integers(1, 6)), rng.choice(ORDERS))
            u = random_unitary(1 << len(qs), rng)
            sb.apply_dense(u, qs)
        elif kind == "diagonal":
            qs = pick(rng, n, int(rng.integers(1, 4)), rng.choice(ORDERS))
            d = np.exp(1j * rng.uniform(-np.pi, np.pi, 1 << len(qs)))
            sb.apply_diagonal(d, qs)
            u = np.diag(d)
        elif kind == "controlled":
            c, t = int(rng.integers(1, 3)), int(rng.integers(1, 3))
            qs = pick(rng, n, c + t, rng.choice(ORDERS))
            ctrl_state = int(rng.integers(0, 1 << c))
            v = random_unitary(1 << t, rng)
            sb.apply_controlled(v, qs[:c], ctrl_state, qs[c:])
            u = controlled_matrix(v, c, ctrl_state)
        else:
            qs = pick(rng, n, int(rng.integers(1, 4)), rng.choice(ORDERS))
            u = random_unitary(1 << len(qs), rng)
            sb.apply_per_row(u[None], qs)
        ref = np.stack([apply_ref(r, u, qs, n) for r in ref])
    assert_states(sb, ref, precision)
    np.testing.assert_allclose(np.linalg.norm(states(sb), axis=1), 1, atol=TOL[precision])


@pytest.mark.parametrize("n", NS)
def test_apply_per_row(backend, precision, n):
    rng = np.random.default_rng(500 + n)
    rows = 3
    sb, ref = scrambled(backend, n, precision, rng, rows=rows)
    for k in range(1, min(n, 3) + 1):
        for order in ORDERS:
            qs = pick(rng, n, k, order)
            us = np.stack([random_unitary(1 << k, rng) for _ in range(rows)])
            sb.apply_per_row(us, qs)
            ref = np.stack([apply_ref(r, us[i], qs, n) for i, r in enumerate(ref)])
            assert_states(sb, ref, precision)
    assert not np.allclose(ref[0], ref[1]), "the rows should differ by now"


# ---------------------------------------------------------------- measurement-side kernels

def marginal_one(psi: np.ndarray, q: int) -> float:
    idx = np.arange(psi.size)
    return float(np.sum(np.abs(psi[(idx >> q) & 1 == 1]) ** 2))


@pytest.mark.parametrize("n", NS)
def test_prob_one(backend, precision, n):
    rng = np.random.default_rng(600 + n)
    sb, ref = scrambled(backend, n, precision, rng, rows=3, per_row=True)
    for q in range(n):
        p = sb.prob_one(q)
        assert p.dtype == np.float64 and p.shape == (3,)
        want = [marginal_one(r, q) for r in ref]
        np.testing.assert_allclose(host(backend, p), want, rtol=0, atol=TOL[precision])


@pytest.mark.parametrize("n", NS)
def test_collapse(backend, precision, n):
    rng = np.random.default_rng(700 + n)
    rows = 4
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    q = int(rng.integers(n))
    outcomes = np.array([0, 1, 1, 0])
    sb.collapse(q, outcomes)
    idx = np.arange(1 << n)
    for r in range(rows):
        keep = ((idx >> q) & 1) == outcomes[r]
        want = np.where(keep, ref[r], 0) / np.sqrt(np.sum(np.abs(ref[r][keep]) ** 2))
        got = sb.statevector(r)
        np.testing.assert_array_equal(got[~keep], 0)
        np.testing.assert_allclose(got, want, rtol=0, atol=TOL[precision])
        assert abs(np.linalg.norm(got) - 1) < TOL[precision]
    np.testing.assert_allclose(host(backend, sb.prob_one(q)), outcomes, atol=TOL[precision])


@pytest.mark.parametrize("n", NS)
def test_outcome_weights(backend, precision, n):
    rng = np.random.default_rng(650 + n)
    sb, ref = scrambled(backend, n, precision, rng, rows=3, per_row=True)
    for q in range(n):
        w = sb.outcome_weights(q)
        assert isinstance(w, np.ndarray) and w.dtype == np.float64 and w.shape == (3, 2)
        one = [marginal_one(r, q) for r in ref]
        np.testing.assert_allclose(w[:, 1], one, rtol=0, atol=TOL[precision])
        np.testing.assert_allclose(w[:, 0], 1 - np.array(one), rtol=0, atol=TOL[precision])
    sb.take_rows(np.array([0]))
    sb.collapse(0, np.array([1]))
    sb.apply_diagonal(np.full(1 << n, 0.5), list(range(n)))     # a row of norm 1/2
    np.testing.assert_allclose(sb.outcome_weights(0), [[0.0, 0.25]], rtol=0,
                               atol=TOL[precision])


@pytest.mark.parametrize("n", NS)
def test_reset(backend, precision, n):
    rng = np.random.default_rng(680 + n)
    rows = 4
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    q = int(rng.integers(n))
    u = random_unitary(2, rng)          # the scramble may leave q at |0>; keeps the layout
    sb.apply_controlled(u, [], 0, [q])
    ref = np.stack([apply_ref(r, u, [q], n) for r in ref])
    outcomes = np.array([0, 1, 1, 0])
    sb.reset(q, outcomes)
    idx = np.arange(1 << n)
    x = np.array([[0, 1], [1, 0]])
    for r in range(rows):
        keep = ((idx >> q) & 1) == outcomes[r]
        proj = np.where(keep, ref[r], 0) / np.sqrt(np.sum(np.abs(ref[r][keep]) ** 2))
        want = apply_ref(proj, x, [q], n) if outcomes[r] else proj
        got = sb.statevector(r)
        np.testing.assert_array_equal(got[((idx >> q) & 1) == 1], 0)
        np.testing.assert_allclose(got, want, rtol=0, atol=TOL[precision])
    np.testing.assert_allclose(host(backend, sb.prob_one(q)), 0, atol=TOL[precision])
    with pytest.raises(InternalError) as ei:      # the qubit is |0> now: outcome 1 has p = 0
        sb.reset(q, np.array([0, 0, 1, 0]))
    assert "row 2" in ei.value.reason
    with pytest.raises(InternalError, match="reset: outcomes must be 4 values of 0 or 1"):
        sb.reset(q, np.array([0, 2, 0, 0]))


def test_collapse_and_reset_take_the_weights_they_are_given(backend, precision):
    n, q = 5, 3
    outcomes = np.array([1, 0, 1])
    u = random_unitary(2, np.random.default_rng(685))
    for method in ("collapse", "reset"):
        a, b = (scrambled(backend, n, precision, np.random.default_rng(686), rows=3,
                          per_row=True)[0] for _ in range(2))
        for sb in (a, b):
            sb.apply_controlled(u, [], 0, [q])      # q in a superposition in every row
        getattr(a, method)(q, outcomes)
        getattr(b, method)(q, outcomes, b.outcome_weights(q))
        np.testing.assert_array_equal(states(a), states(b))
        with pytest.raises(InternalError, match=f"{method}: weights must be 3 x 2, got "
                                                r"shape \(2, 2\)"):
            getattr(b, method)(q, outcomes, np.ones((2, 2)))


def test_split_rows_and_extend(backend, precision, array_kernels):
    """Rows moved out keep their states and layout; the two batches then diverge in layout,
    and extend brings the other one to this one's before appending its rows."""
    rng = np.random.default_rng(690)
    n = 6
    sb, ref = scrambled(backend, n, precision, rng, rows=5, per_row=True)
    moved = sb.split_rows(np.array([3, 1]))
    assert (moved.rows, sb.rows) == (2, 3)
    assert moved.axis_map == sb.axis_map
    assert (moved.precision, moved.num_qubits, moved.dtype) == (precision, n, sb.dtype)
    assert_states(moved, ref[[3, 1]], precision)
    assert_states(sb, ref[[0, 2, 4]], precision)
    u, v = random_unitary(4, rng), random_unitary(8, rng)
    moved.apply_dense(u, [0, 4])
    sb.apply_dense(v, [2, 5, 3])
    ref_m = np.stack([apply_ref(r, u, [0, 4], n) for r in ref[[3, 1]]])
    ref_s = np.stack([apply_ref(r, v, [2, 5, 3], n) for r in ref[[0, 2, 4]]])
    assert moved.axis_map != sb.axis_map
    third = sb.split_rows(np.array([2]))
    t = random_unitary(2, rng)
    third.apply_dense(t, [1])                      # a third layout
    ref_t = apply_ref(ref_s[2], t, [1], n)[None]
    assert len({sb.axis_map, moved.axis_map, third.axis_map}) == 3
    sb.extend([moved, third])
    assert sb.rows == 5
    assert_states(sb, np.concatenate([ref_s[:2], ref_m, ref_t]), precision)
    assert_states(moved, ref_m, precision)        # the others stay usable batches
    assert moved.axis_map == sb.axis_map
    w = random_unitary(4, rng)
    sb.apply_dense(w, [1, 5])
    want = np.stack([apply_ref(r, w, [1, 5], n)
                     for r in np.concatenate([ref_s[:2], ref_m, ref_t])])
    assert_states(sb, want, precision)


def test_split_rows_and_extend_refuse_bad_input(backend):
    sb = StateBatch(backend, 3, rows=3)
    for index in (np.array([], dtype=np.int64), np.array([0, 1, 2]), np.array([1, 1]),
                  np.array([3]), np.array([-1]), np.array([[0]]), np.array([0.0])):
        with pytest.raises(InternalError, match="split_rows: index must be 1-D distinct "
                                                "integers in \\[0, 3\\)"):
            sb.split_rows(index)
    assert sb.rows == 3
    for other in (StateBatch(backend, 4), StateBatch(backend, 3, precision="double"), sb):
        with pytest.raises(InternalError, match="extend: a batch of [34] qubits in"):
            sb.extend([other])
    assert sb.rows == 3


def test_collapse_onto_a_zero_probability_outcome_raises(backend, precision):
    sb = StateBatch(backend, 3, rows=2, precision=precision)
    sb.apply_dense(random_unitary(2, np.random.default_rng(0)), [2])
    before = states(sb)
    with pytest.raises(InternalError) as ei:
        sb.collapse(1, np.array([0, 1]))           # qubit 1 is |0> in both rows
    assert ei.value.code == "INTERNAL_INVARIANT"
    assert "row 1" in ei.value.reason
    np.testing.assert_array_equal(states(sb), before)     # refused: the state is unchanged


def _measure_ref(ref: np.ndarray, qs: list[int], u: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                                         np.ndarray]:
    """The rule of ``StateBatch.measure`` on reference rows: outcomes, collapsed rows, and
    each decision's distance from its threshold (``u (p0 + p1) - p1``, scaled by the total)."""
    rows, n = ref.shape[0], int(ref.shape[1]).bit_length() - 1
    idx = np.arange(1 << n)
    out = np.zeros((rows, len(qs)), dtype=np.uint8)
    margin = np.zeros((rows, len(qs)))
    psi = ref.copy()
    for j, q in enumerate(qs):
        one = ((idx >> q) & 1) == 1
        for r in range(rows):
            p1 = np.sum(np.abs(psi[r, one]) ** 2)
            total = np.sum(np.abs(psi[r]) ** 2)
            o = int(u[r, j] * total < p1)
            margin[r, j] = abs(u[r, j] * total - p1) / total
            out[r, j] = o
            keep = one if o else ~one
            psi[r] = np.where(keep, psi[r], 0) / np.sqrt(np.sum(np.abs(psi[r, keep]) ** 2))
    return out, psi, margin


@pytest.mark.parametrize("n", NS)
def test_measure(backend, precision, n):
    """Outcomes follow the documented rule (where no decision sits within the precision of
    its threshold) and the rows end collapsed onto them, normalised."""
    rng = np.random.default_rng(750 + n)
    rows = 6
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    qs = pick(rng, n, min(n, 3))
    u = rng.random((rows, len(qs)))
    want, collapsed, margin = _measure_ref(ref, qs, u)
    got = sb.measure(qs, u)
    assert got.dtype == np.uint8 and got.shape == (rows, len(qs))
    clear = (margin > 10 * TOL[precision]).all(axis=1)
    assert clear.sum() >= rows - 1, "the draws sit too close to their thresholds"
    np.testing.assert_array_equal(got[clear], want[clear])
    after = states(sb)
    np.testing.assert_allclose(after[clear], collapsed[clear], rtol=0, atol=10 * TOL[precision])
    np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1, atol=TOL[precision])
    for j, q in enumerate(qs):                   # a measured qubit now reads its outcome
        np.testing.assert_allclose(host(backend, sb.prob_one(q)), got[:, j],
                                   atol=TOL[precision])


def test_measure_samples_the_joint_distribution(backend, precision):
    """20 000 copies of one 3-qubit state, two of its qubits measured: the outcome pairs fit
    the marginal |ψ|² over those qubits (χ², 1e-6 bound)."""
    rng = np.random.default_rng(31)
    rows, n = 20_000, 3
    u3 = random_unitary(8, rng)
    sb = StateBatch(backend, n, rows=rows, precision=precision)
    sb.apply_dense(u3, [2, 0, 1])
    psi = apply_ref(np.eye(8)[0], u3, [2, 0, 1], n)
    qs = [2, 0]
    idx = np.arange(8)
    want = {f"{a}{b}": float(np.sum(np.abs(psi[((idx >> 2) & 1 == a) & ((idx & 1) == b)]) ** 2))
            for a in (0, 1) for b in (0, 1)}
    got = sb.measure(qs, rng.random((rows, 2)))
    keys, counts = np.unique([f"{a}{b}" for a, b in got], return_counts=True)
    chi2, dof = chi2_fit(dict(zip(keys.tolist(), counts.tolist())), want)
    assert dof >= 1 and chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof"


def test_measure_keeps_a_tiny_probability_in_single_precision(backend):
    """22 qubits, 2^21 equal amplitudes on the low qubits and P(qubit 21 = 1) = 1e-9: the
    decision compares float64 half sums, so the tail reads 1 exactly when the draw is
    below it (a float32 running sum over the 2^22 entries would have lost it)."""
    n, tail = 22, 1e-9
    sb = StateBatch(backend, n, rows=3, precision="single")
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for q in range(n - 1):
        sb.apply_controlled(h, (), 0, [q])
    a = np.arcsin(np.sqrt(tail)) * 2
    sb.apply_controlled(np.array([[np.cos(a / 2), -np.sin(a / 2)],
                                  [np.sin(a / 2), np.cos(a / 2)]]), (), 0, [n - 1])
    p1 = float(host(backend, sb.prob_one(n - 1))[0])
    assert p1 == pytest.approx(tail, rel=1e-3)
    got = sb.measure([n - 1], np.array([[0.0], [0.5 * p1], [2.0 * p1]]))
    assert got[:, 0].tolist() == [1, 1, 0]
    np.testing.assert_allclose(host(backend, sb.prob_one(n - 1)), [1, 1, 0], atol=1e-6)


def test_measure_refuses_bad_input(backend):
    sb = StateBatch(backend, 2, rows=2)
    for bad in (np.zeros((2, 2)), np.zeros((3, 1)), np.array([[0.5], [1.0]]),
                np.array([[0.5], [np.nan]])):
        with pytest.raises(InternalError) as ei:
            sb.measure([1], bad)
        assert ei.value.code == "INTERNAL_INVARIANT"
    with pytest.raises(InternalError):
        sb.measure([], np.zeros((2, 0)))
    assert sb.measure([0, 1], np.full((2, 2), 0.999)).tolist() == [[0, 0], [0, 0]]


@pytest.mark.parametrize("n", (1, 2, 5, 9))
def test_norms_after(backend, precision, n):
    rng = np.random.default_rng(800 + n)
    rows = 2
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    g = 0.3
    damping = np.array([[[1, 0], [0, np.sqrt(1 - g)]], [[0, np.sqrt(g)], [0, 0]]])
    cases = [(damping, pick(rng, n, 1))]
    for k, m in ((2, 3), (3, 2)):
        if k <= n:
            cases.append((random_kraus(1 << k, m, rng), pick(rng, n, k, "descending")))
    before = states(sb)
    for ops, qs in cases:
        got = sb.norms_after(ops, qs)
        assert got.dtype == np.float64 and got.shape == (len(ops), rows)
        want = [[np.linalg.norm(apply_ref(r, op, qs, n)) ** 2 for r in ref] for op in ops]
        got = host(backend, got)
        np.testing.assert_allclose(got, want, rtol=0, atol=TOL[precision])
        np.testing.assert_allclose(got.sum(axis=0), 1, atol=TOL[precision])
    np.testing.assert_array_equal(states(sb), before)       # norms_after reads only


@pytest.mark.parametrize("n", NS)
def test_probabilities_are_in_logical_order(backend, precision, n):
    rng = np.random.default_rng(900 + n)
    sb, ref = scrambled(backend, n, precision, rng, rows=2, per_row=True)
    real = np.float32 if precision == "single" else np.float64
    for r in range(2):
        p = sb.probabilities(r)
        assert p.dtype == real and p.shape == (1 << n,)
        np.testing.assert_allclose(host(backend, p), np.abs(ref[r]) ** 2, rtol=0,
                                   atol=TOL[precision])


def test_logical_order_on_a_basis_state(backend):
    """X on qubit q of |0...0> after scrambling the layout reads index 1 << q."""
    n = 6
    x = np.array([[0, 1], [1, 0]])
    for q in range(n):
        sb = StateBatch(backend, n)
        sb.apply_dense(np.eye(8), [5, 0, 3])          # permutes the layout only
        sb.apply_dense(x, [q])
        p = host(backend, sb.probabilities(0))
        assert int(np.argmax(p)) == 1 << q and p[1 << q] == 1
        assert int(np.argmax(np.abs(sb.statevector()))) == 1 << q


# ---------------------------------------------------------------- rows

def test_take_rows(backend, precision):
    rng = np.random.default_rng(11)
    n = 5
    sb, ref = scrambled(backend, n, precision, rng, rows=2, per_row=True)
    sb.take_rows(np.array([0, 0, 1]))
    assert sb.rows == 3
    ref = ref[[0, 0, 1]]
    assert_states(sb, ref, precision)
    u = random_unitary(4, rng)
    sb.apply_dense(u, [4, 2])
    ref = np.stack([apply_ref(r, u, [4, 2], n) for r in ref])
    assert_states(sb, ref, precision)
    sb.take_rows(np.array([2]))
    assert sb.rows == 1
    assert_states(sb, ref[[2]], precision)
    with pytest.raises(InternalError):
        sb.take_rows(np.array([1]))


def test_rows_are_independent(backend, precision):
    """Every kernel on a 3-row batch equals three 1-row runs of the same steps."""
    rng = np.random.default_rng(12)
    n = 6
    start = [random_unitary(8, rng) for _ in range(3)]
    steps = [("dense", random_unitary(4, rng), [5, 1]),
             ("diagonal", np.exp(1j * rng.uniform(-3, 3, 8)), [2, 0, 4]),
             ("controlled", random_unitary(2, rng), ([3], 1, [0])),
             ("per_row", [random_unitary(2, rng) for _ in range(3)], [4]),
             ("collapse", np.array([1, 0, 1]), 2),
             ("dense", random_unitary(8, rng), [0, 3, 5])]

    def run(sb: StateBatch, row: slice) -> None:
        sb.apply_per_row(np.stack(start[row]), [1, 3, 2])
        for kind, a, b in steps:
            if kind == "dense":
                sb.apply_dense(a, b)
            elif kind == "diagonal":
                sb.apply_diagonal(a, b)
            elif kind == "controlled":
                sb.apply_controlled(a, b[0], b[1], b[2])
            elif kind == "per_row":
                sb.apply_per_row(np.stack(a[row]), b)
            else:
                sb.collapse(b, a[row])

    batch = StateBatch(backend, n, rows=3, precision=precision)
    run(batch, slice(0, 3))
    p_batch = host(backend, batch.prob_one(4))
    for r in range(3):
        one = StateBatch(backend, n, rows=1, precision=precision)
        run(one, slice(r, r + 1))
        np.testing.assert_allclose(batch.statevector(r), one.statevector(), rtol=0,
                                   atol=TOL[precision])
        np.testing.assert_allclose(p_batch[r], host(backend, one.prob_one(4))[0], rtol=0,
                                   atol=TOL[precision])


# ---------------------------------------------------------------- a full-size state

def test_large_state_round_trip(backend):
    """N = 26 in single precision: dense blocks and their inverses on scattered qubits bring
    |0...0> back, and an X on qubit 20 reads index 2^20 through the permuted layout."""
    n = 26
    rng = np.random.default_rng(13)
    sb = StateBatch(backend, n, precision="single")
    blocks = [(random_unitary(8, rng), [25, 0, 13]), (random_unitary(4, rng), [7, 25]),
              (random_unitary(2, rng), [19]), (random_unitary(16, rng), [3, 22, 11, 16])]
    for u, qs in blocks:
        sb.apply_dense(u, qs)
    for u, qs in reversed(blocks):
        sb.apply_dense(u.conj().T, qs)
    sb.apply_controlled(np.array([[0, 1], [1, 0]]), [], 0, [20])
    p = sb.probabilities(0)
    assert abs(float(p[1 << 20]) - 1) < 1e-5
    assert abs(float(p.sum(dtype=np.float64)) - 1) < 1e-5


# ---------------------------------------------------------------- row subsets

SUBSETS = {"some": 2, "many": 5, "all": 7}
"""Rows given of a 7-row batch: fewer than a third (gathered a row at a time), at least a third
(scale_rows' full pass; permute_rows still gathers), every row (in place)."""


def _bounded(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Complex factors of modulus 0.8 to 1.25 and any phase: repeated products stay near 1."""
    return np.exp(1j * rng.uniform(-np.pi, np.pi, shape)) * rng.uniform(0.8, 1.25, shape)


def _given_rows(rng: np.random.Generator, rows: int, which: str) -> np.ndarray:
    return rng.permutation(rows)[:SUBSETS[which]] if which != "all" else rng.permutation(rows)


@pytest.mark.parametrize("which", list(SUBSETS))
@pytest.mark.parametrize("n", NS)
def test_scale_rows(backend, precision, n, which):
    """A per-row diagonal on the rows given, against the reference on each; the other rows
    keep every bit."""
    rng = np.random.default_rng(1100 + n)
    rows = 7
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    before = states(sb)
    idx = _given_rows(rng, rows, which)
    for k in range(1, min(n, 3) + 1):
        for order in ORDERS:
            qs = pick(rng, n, k, order)
            f = _bounded(rng, (idx.size, 1 << k))
            sb.scale_rows(f, qs, idx)
            for i, r in enumerate(idx):
                ref[r] = apply_ref(ref[r], np.diag(f[i]), qs, n)
    after = states(sb)
    np.testing.assert_allclose(after, ref, rtol=0, atol=50 * TOL[precision])
    rest = np.setdiff1d(np.arange(rows), idx)
    np.testing.assert_array_equal(after[rest], before[rest])


def _random_permutation_factors(rng: np.random.Generator, g: int, dim: int) -> np.ndarray:
    """Per-row factors whose columns cover what permute_rows special-cases: per-row values, one
    value on every row, all ones, all zeros."""
    f = _bounded(rng, (g, dim))
    kinds = rng.permutation(dim)
    for j, kind in zip(kinds, range(dim)):
        if kind % 4 == 1:
            f[:, j] = 0.6 - 0.8j
        elif kind % 4 == 2:
            f[:, j] = 1
        elif kind % 4 == 3:
            f[:, j] = 0
    return f


@pytest.mark.parametrize("which", list(SUBSETS))
@pytest.mark.parametrize("n", NS)
def test_permute_rows(backend, precision, n, which):
    """An operator with one entry per row and column (its row j's entry in column
    sources[j], per-row values) on the rows given, against the reference matrix on each; the
    other rows keep every bit."""
    rng = np.random.default_rng(1200 + n)
    rows = 7
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    before = states(sb)
    idx = _given_rows(rng, rows, which)
    for k in range(1, min(n, 3) + 1):
        for order in ORDERS:
            qs = pick(rng, n, k, order)
            dim = 1 << k
            src = [int(s) for s in rng.permutation(dim)]
            f = _random_permutation_factors(rng, idx.size, dim)
            sb.permute_rows(src, f, qs, idx)
            for i, r in enumerate(idx):
                m = np.zeros((dim, dim), dtype=np.complex128)
                m[np.arange(dim), src] = f[i]
                ref[r] = apply_ref(ref[r], m, qs, n)
    after = states(sb)
    np.testing.assert_allclose(after, ref, rtol=0, atol=50 * TOL[precision])
    rest = np.setdiff1d(np.arange(rows), idx)
    np.testing.assert_array_equal(after[rest], before[rest])


def test_permute_rows_in_passes_of_several_rows(backend, precision):
    """13 rows: passes of 3 rows (13 // 4), the last one short. 9 rows given: gathered. Every
    row given: in place, a pass at a time. Once with sources forming one cycle, whose
    closing column (``sources[1] = 0``, read from the slice saved aside) is zero on rows 0,
    4, 8 and 12: the passes hold that column mixed (rows 0 to 2, 3 to 5, 6 to 8), all
    non-zero (9 to 11) and all zero (row 12, the short pass, which saves no slice); once
    with random sources (a fixed point is a slice scaled in place)."""
    rng = np.random.default_rng(1250)
    n, rows = 6, 13
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    idx = rng.permutation(rows)[:9]

    def permute(src: list[int], f: np.ndarray, qs: list[int], given: np.ndarray) -> None:
        sb.permute_rows(src, f, qs, given)
        dim = len(src)
        for i, r in enumerate(given):
            m = np.zeros((dim, dim), dtype=np.complex128)
            m[np.arange(dim), src] = f[i]
            ref[r] = apply_ref(ref[r], m, qs, n)

    for k in (1, 2):
        qs = pick(rng, n, k)
        dim = 1 << k
        cycle = [int(s) for s in np.roll(np.arange(dim), 1)]
        f = _random_permutation_factors(rng, idx.size, dim)
        permute(cycle, f, qs, idx)
        sb.scale_rows(f[:4], qs, idx[:4])                # 4 of 13: gathered, passes of 3
        for i, r in enumerate(idx[:4]):
            ref[r] = apply_ref(ref[r], np.diag(f[i]), qs, n)
        every = rng.permutation(rows)
        by_row = _random_permutation_factors(rng, rows, dim)
        by_row[:, 1] = _bounded(rng, (rows,))
        by_row[[0, 4, 8, 12], 1] = 0
        permute(cycle, by_row[every], qs, every)
        every = rng.permutation(rows)
        permute([int(s) for s in rng.permutation(dim)],
                _random_permutation_factors(rng, rows, dim), qs, every)
    assert_states(sb, ref, precision)


def test_row_subset_kernels_refuse_bad_input(backend):
    sb = StateBatch(backend, 3, rows=4)
    good = np.ones((2, 2))
    for rows in (np.array([1, 1]), np.array([4, 0]), np.array([-1, 0]), np.array([[0, 1]]),
                 np.array([0.0, 1.0])):
        with pytest.raises(InternalError, match=r"scale_rows: rows must be 1-D distinct"):
            sb.scale_rows(good, [0], rows)
        with pytest.raises(InternalError, match=r"permute_rows: rows must be 1-D distinct"):
            sb.permute_rows((1, 0), good, [0], rows)
    with pytest.raises(InternalError, match=r"scale_rows: factors of shape \(2, 4\), "
                                            r"expected \(2, 2\)"):
        sb.scale_rows(np.ones((2, 4)), [0], np.array([0, 1]))
    with pytest.raises(InternalError, match=r"permute_rows: sources \[1, 1\] are not a "
                                            r"permutation of range\(2\)"):
        sb.permute_rows((1, 1), good, [0], np.array([0, 1]))
    with pytest.raises(InternalError, match=r"permute_rows: sources \[0, 1, 2\] are not a "
                                            r"permutation"):
        sb.permute_rows((0, 1, 2), good, [0], np.array([0, 1]))
    sb.scale_rows(np.ones((0, 2)), [0], np.array([], dtype=np.int64))       # no rows: nothing
    np.testing.assert_array_equal(states(sb), np.tile(np.eye(8)[0], (4, 1)))


@pytest.mark.parametrize("rows", [1, 3, 9])
def test_apply_per_row_in_passes(backend, precision, monkeypatch, rows, array_kernels):
    """apply_per_row goes a quarter of the rows at a time (one at a time below 4 rows), each
    pass relayouting its rows and writing its products over them: with targets moved, with
    targets already at the bottom, and through the logical order when the rank limit (8
    here) needs two transposes."""
    monkeypatch.setattr(state_mod, "_MAX_RANK", 8)
    rng = np.random.default_rng(1300 + rows)
    n = 9
    sb, ref = scrambled(backend, n, precision, rng, rows=rows, per_row=True)
    steps = []
    real = state_mod._layout_steps

    def spy(src, dst):
        out = real(src, dst)
        steps.append(len(out))
        return out

    monkeypatch.setattr(state_mod, "_layout_steps", spy)
    for _ in range(14):
        k = 3
        qs = pick(rng, n, k, rng.choice(ORDERS))
        us = np.stack([random_unitary(1 << k, rng) for _ in range(rows)])
        sb.apply_per_row(us, qs)
        ref = np.stack([apply_ref(r, us[i], qs, n) for i, r in enumerate(ref)])
        bottom = [q for q in range(n) if sb._pos[q] < k]
        us = np.stack([random_unitary(1 << k, rng) for _ in range(rows)])
        qs = sorted(bottom, key=lambda q: sb._pos[q])       # already at the bottom
        sb.apply_per_row(us, qs)
        ref = np.stack([apply_ref(r, us[i], qs, n) for i, r in enumerate(ref)])
    assert 2 in steps, f"no two-step relayout among {steps}"
    assert_states(sb, ref, precision)


# ---------------------------------------------------------------- memory per kernel

LIVE_FACTOR = 2
"""The state-sized arrays every kernel the trajectory routes run may hold at once, the state
included (engine.MEMORY_FACTOR counts these and the allocator's share)."""

PASS_SHARE = 0.5
"""What a kernel that works a quarter of the rows at a time (``state._GATHER_SHARE``) may hold
beside the state: the row-subset kernels apply_per_row, scale_rows and permute_rows, and so
every channel application, grouped or stacked (two copies of a pass's rows at most; a dense
K†K's Kraus weights would hold more, and the channels of the cases below have diagonal
ones)."""

PASS_WISE = ("apply_per_row", "scale_rows", "permute_rows", "apply_channel")
"""The kernel cases bounded by PASS_SHARE instead of LIVE_FACTOR."""


def _kernel_cases() -> list[tuple[str, object]]:
    """Every kernel the noisy routes run on a multi-row batch, as (name, call on a batch)."""
    damp = np.array([[[1, 0], [0, np.sqrt(0.7)]], [[0, np.sqrt(0.3)], [0, 0]]])
    rng = np.random.default_rng(77)
    kraus2 = random_kraus(4, 3, rng)
    rows = 16

    def moved(sb):
        return next(q for q in range(sb.num_qubits) if sb._pos[q] > 2)

    def pair(sb):
        q = moved(sb)
        return [q, (q + 1) % sb.num_qubits]

    some = np.array([3, 11])
    cases = [
        ("apply_per_row, relayout", lambda sb: sb.apply_per_row(
            np.stack([random_unitary(2, rng) for _ in range(rows)]), [moved(sb)])),
        ("apply_per_row, at the bottom", lambda sb: sb.apply_per_row(
            np.stack([random_unitary(2, rng) for _ in range(rows)]), [sb._pos.index(0)])),
        ("apply_per_row, 2 qubits", lambda sb: sb.apply_per_row(
            np.stack([random_unitary(4, rng) for _ in range(rows)]), pair(sb))),
        ("norms_after, diagonal K†K", lambda sb: sb.norms_after(damp, [moved(sb)])),
        ("norms_after, 2-qubit Kraus", lambda sb: sb.norms_after(kraus2, pair(sb))),
        ("measure", lambda sb: sb.measure([0, 1, 2], rng.random((rows, 3)) * 0.99)),
        ("take_rows", lambda sb: sb.take_rows(np.arange(rows)[::-1].copy())),
        ("split_rows", lambda sb: sb.split_rows(np.arange(0, rows, 2))),
        ("split_rows then extend", lambda sb: sb.extend([sb.split_rows(np.arange(0, rows, 2))])),
        ("outcome_weights", lambda sb: sb.outcome_weights(1)),
        ("collapse", lambda sb: sb.collapse(1, np.arange(rows) % 2)),
        ("reset", lambda sb: sb.reset(1, np.arange(rows) % 2)),
        ("probabilities", lambda sb: sb.probabilities(0)),
        ("apply_pair_trace_mix", lambda sb: sb.apply_pair_trace_mix(
            [moved(sb)], [(moved(sb) + 1) % sb.num_qubits], 0.7, 0.15)),
        ("apply_diagonal", lambda sb: sb.apply_diagonal(np.exp(1j * np.arange(8)), [0, 4, 2])),
        ("apply_controlled, 1 qubit by slices", lambda sb: sb.apply_controlled(
            random_unitary(2, rng), (), 0, [moved(sb)])),
        ("apply_controlled, cx", lambda sb: sb.apply_controlled(
            np.array([[0, 1], [1, 0]]), [(moved(sb) + 1) % sb.num_qubits], 1, [moved(sb)])),
        ("apply_controlled, 3 targets", lambda sb: sb.apply_controlled(
            random_unitary(8, rng), [0], 1, [3, 5, 7])),
        ("apply_dense, 1 qubit", lambda sb: sb.apply_dense(random_unitary(2, rng), [moved(sb)])),
        ("apply_dense, 5 qubits", lambda sb: sb.apply_dense(random_unitary(32, rng),
                                                            [3, 0, 9, 5, 2])),
        ("scale_rows, two rows", lambda sb: sb.scale_rows(np.ones((2, 2)), [moved(sb)], some)),
        ("scale_rows, every row", lambda sb: sb.scale_rows(
            np.ones((rows, 2)) * [1, 0.5], [moved(sb)], np.arange(rows))),
        ("permute_rows, two rows", lambda sb: sb.permute_rows(
            (1, 0), np.ones((2, 2)) * [1j, -1j], [moved(sb)], some)),
        ("permute_rows, every row", lambda sb: sb.permute_rows(
            (1, 0), np.ones((rows, 2)) * [1j, -1j], [moved(sb)], np.arange(rows))),
        ("permute_rows, 2 qubits every row", lambda sb: sb.permute_rows(
            (1, 2, 3, 0), np.ones((rows, 4)), pair(sb), np.arange(rows))),
    ]
    channels = [("depolarizing", {"probability": 0.6, "bits": 1}, 1),
                ("depolarizing", {"probability": 0.6, "bits": 2}, 2),
                ("pauli", {"p1": 0.3, "p2": 0.3, "p3": 0.3}, 1),
                ("amplitude_damping", {"probability": 0.4}, 1),
                ("reset", {"p1": 0.3, "p2": 0.3}, 1)]
    for name, args, k in channels:
        ch = make_channel(name, args, k, pauli_strings=False)
        for path, share in (("grouped", 2.0), ("stacked", 0.0)):
            cases.append((f"apply_channel {name} {k}q, {path}", (ch, k, share)))
    return cases


KERNEL_CASES = _kernel_cases()


_SLACK_THREADS = 4


def _few_threads(monkeypatch):
    """Cut the passes of the test into at most ``_SLACK_THREADS`` pieces, whatever the
    machine's CPU count: the allowance of ``_small_slack`` grows with the pieces."""
    monkeypatch.setattr(_threads, "_count", min(_SLACK_THREADS, _threads.thread_count()))


def _small_slack(backend, state_bytes):
    """The bytes a kernel may hold beside its state-sized arrays: a sixteenth of the state for
    small arrays and a fixed 256 KiB for NumPy's ufunc buffers. On NumPy a pass is cut into
    pieces for the thread pool, and every piece running at a time holds its own temporary and
    buffers: 256 KiB a piece, whatever the state's size. That is twice what a run usually
    shows (about 100 KiB), because how many pieces overlap, and so the peak, changes from run
    to run: one run on NumPy 1.26 reached 232 KiB a piece. The tests that use it run on at
    most ``_SLACK_THREADS`` threads (``_few_threads``), so that with their state the whole
    slack stays below one state on any machine and a state-sized temporary still fails."""
    slack = state_bytes // 16 + (256 << 10)
    if backend.name == "numpy":
        slack += (256 << 10) * _threads.piece_count(state_bytes // 16)
    assert slack < state_bytes
    return slack


@pytest.mark.parametrize("name", [c[0] for c in KERNEL_CASES])
def test_kernels_hold_at_most_two_states(backend, monkeypatch, traced, name):
    """Each kernel the trajectory routes run on a 16-row batch (14 qubits, a scrambled layout)
    holds at most LIVE_FACTOR state-sized arrays at once, the state included: its peak in use
    (memtrack.peak_bytes: tracemalloc on NumPy, the pool's live blocks on CuPy) less the state
    is at most one state, and for the pass-wise kernels (PASS_WISE) at most PASS_SHARE of one,
    plus small arrays and NumPy's buffers (``_small_slack``)."""
    _few_threads(monkeypatch)
    call = dict(KERNEL_CASES)[name]
    rng = np.random.default_rng(78)
    sb, _ = scrambled(backend, 14, "single", rng, rows=16, per_row=True)
    sb.apply_dense(random_unitary(8, rng), [2, 0, 1])           # qubits 0-2 in superposition
    sb.apply_per_row(np.stack([random_unitary(2, rng) for _ in range(16)]), [1])
    state_bytes = 16 * (1 << 14) * 8
    if isinstance(call, tuple):
        ch, k, share = call
        monkeypatch.setattr(channel_mod, "STACKED_MIN_SHARE",
                            {**channel_mod.STACKED_MIN_SHARE, backend.name: share})
        qs = [q for q in range(14) if sb._pos[q] > 2][:k]

        def call(s, ch=ch, qs=qs):
            channel_mod.apply_channel(s, ch, qs, np.random.default_rng(5))
    with peak_bytes(backend) as m:
        out = call(sb)
        del out
    slack = _small_slack(backend, state_bytes)
    share = PASS_SHARE if name.startswith(PASS_WISE) else LIVE_FACTOR - 1
    assert m["extra"] <= share * state_bytes + slack, \
        f"{name}: {m['extra'] / state_bytes:.3f} states beside the state (at most {share})"


@pytest.mark.parametrize("name", [c[0] for c in KERNEL_CASES if not isinstance(c[1], tuple)])
def test_kernels_hold_at_most_two_states_beside_a_spare(backend, monkeypatch, traced, name):
    """After a dense block NumPy keeps the array the block replaced as a spare, so the state
    and the spare are already LIVE_FACTOR state-sized arrays. A kernel that follows adds
    nothing state-sized to them: it uses the spare for its temporaries or gives it up before
    it allocates. On CuPy, which keeps no spare, the bound is that of
    test_kernels_hold_at_most_two_states."""
    _few_threads(monkeypatch)
    call = dict(KERNEL_CASES)[name]
    rng = np.random.default_rng(79)
    sb, _ = scrambled(backend, 14, "single", rng, rows=16, per_row=True)
    sb.apply_dense(random_unitary(32, rng), [4, 0, 2, 1, 3])
    held = sb._scratch is not None
    assert held == (backend.name == "numpy")
    state_bytes = 16 * (1 << 14) * 8
    with peak_bytes(backend) as m:
        out = call(sb)
        del out
    slack = _small_slack(backend, state_bytes)
    share = 0 if held else LIVE_FACTOR - 1
    assert m["extra"] <= share * state_bytes + slack, \
        f"{name}: {m['extra'] / state_bytes:.3f} states beside the state and the spare"


def test_outcome_weights_gives_up_the_spare(backend):
    """The weights' temporaries never stand beside the spare array of a dense block."""
    sb = StateBatch(backend, 6, rows=2)
    sb.apply_dense(random_unitary(32, np.random.default_rng(80)), [4, 0, 2, 1, 3])
    assert (sb._scratch is not None) == (backend.name == "numpy")
    sb.outcome_weights(1)
    assert sb._scratch is None


def test_arguments_that_are_not_integers_are_typed_errors(backend, precision):
    with pytest.raises(InternalError, match="num_qubits 2.5 is not an integer"):
        StateBatch(backend, 2.5, precision=precision)
    with pytest.raises(InternalError, match="rows '2' is not an integer"):
        StateBatch(backend, 2, rows="2", precision=precision)
    sb = StateBatch(backend, 3, rows=2, precision=precision)
    with pytest.raises(InternalError, match="ctrl_state 1.0 is not an integer"):
        sb.apply_controlled(np.eye(2), [0], 1.0, [1])
    with pytest.raises(InternalError, match="a source 0.0 is not an integer"):
        sb.permute_rows([0.0, 1.0], np.ones((1, 2)), [0], np.array([0]))
    with pytest.raises(InternalError, match="at least one"):
        sb.take_rows(np.array([], dtype=np.int64))
    assert sb.rows == 2
