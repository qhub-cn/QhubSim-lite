# SPDX-License-Identifier: AGPL-3.0-or-later
"""Circuit-level fusion (``qhubsim.fusion``) against products of the unfused gates.

Every equivalence check builds both sides as 2^n x 2^n complex128 matrices with
``tests/reference.py``'s ``embed`` and multiplies them in op order (tolerance 1e-10). A
``controlled`` Block is expanded here by index arithmetic of this file's own
(:func:`expand_controlled`), never by a helper of ``fusion.py``. Host-side only: no backend.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from qhubsim import fusion, gates
from qhubsim.errors import InternalError, UsageError
from qhubsim.fusion import Block, classify, fuse
from qhubsim.ir import Barrier, Condition, Gate, IfElse, Measure, Reset
from qhubsim.noise import NoiseAnnotation
from qhubsim.qasm3 import parse

from reference import embed, random_unitary

TOL = 1e-10
WIDTHS = (0, 2, 3, 5)


# ---------------------------------------------------------------- helpers

def std(name: str, *qubits: int, params: tuple[float, ...] | None = None,
        rng: np.random.Generator | None = None) -> Gate:
    """Stdgate ``name`` on ``qubits``; missing parameters are drawn from ``rng``."""
    if params is None:
        lo, _ = gates.param_range(name)
        rng = rng or np.random.default_rng(0)
        params = tuple(float(rng.uniform(-math.pi, math.pi)) for _ in range(lo))
    return Gate(name, qubits, gates.gate_matrix(name, params))


def noisy(gate: Gate, annotation: NoiseAnnotation | None = None) -> Gate:
    """``gate`` with a valid annotation: by default a depolarizing as wide as the gate."""
    if annotation is None:
        annotation = NoiseAnnotation("depolarizing",
                                     {"probability": 0.01, "bits": len(gate.qubits)})
    return Gate(gate.name, gate.qubits, gate.matrix, (annotation,))


def random_circuit(rng: np.random.Generator, n: int, count: int) -> list[Gate]:
    """``count`` stdgates drawn uniformly from the gates of at most n qubits."""
    names = sorted(name for name, (_, k) in gates.STDGATES.items() if k <= n)
    out = []
    for _ in range(count):
        name = names[int(rng.integers(len(names)))]
        k = gates.STDGATES[name][1]
        qubits = [int(q) for q in rng.choice(n, size=k, replace=False)]
        out.append(std(name, *qubits, rng=rng))
    return out


def expand_controlled(u: np.ndarray, controls, ctrl_state: int, targets, n: int) -> np.ndarray:
    """The 2^n x 2^n matrix applying ``u`` (index bit i = ``targets[i]``) where control j
    reads bit j of ``ctrl_state``, the identity elsewhere."""
    dim = 1 << n
    full = np.eye(dim, dtype=np.complex128)
    idx = np.arange(dim)
    fire = np.ones(dim, dtype=bool)
    for j, c in enumerate(controls):
        fire &= ((idx >> c) & 1) == ((ctrl_state >> j) & 1)
    rows = np.flatnonzero(fire)
    tmask = sum(1 << t for t in targets)
    sub = np.zeros_like(rows)
    for i, t in enumerate(targets):
        sub |= ((rows >> t) & 1) << i
    full[rows, rows] = 0
    for b in range(u.shape[0]):
        cols = (rows & ~tmask) | sum(((b >> i) & 1) << t for i, t in enumerate(targets))
        full[rows, cols] = u[sub, b]
    return full


def expand(block: Block, n: int) -> np.ndarray:
    """The 2^n x 2^n matrix of ``block``."""
    if block.kind == "diagonal":
        return embed(np.diag(block.matrix), block.qubits, n)
    if block.kind == "dense":
        return embed(block.matrix, block.qubits, n)
    assert block.kind == "controlled"
    c = len(block.controls)
    assert block.qubits[:c] == block.controls
    return expand_controlled(block.matrix, block.controls, block.ctrl_state, block.qubits[c:], n)


def full_of(op, n: int) -> np.ndarray:
    return expand(op, n) if isinstance(op, Block) else embed(op.matrix, op.qubits, n)


def product(ops, n: int) -> np.ndarray:
    """``M_last @ ... @ M_first`` of Blocks and Gates."""
    p = np.eye(1 << n, dtype=np.complex128)
    for op in ops:
        p = full_of(op, n) @ p
    return p


def assert_same_operator(got_ops, want_ops, n: int) -> None:
    np.testing.assert_allclose(product(got_ops, n), product(want_ops, n), atol=TOL, rtol=0)


def check_block(b: Block) -> None:
    """The shape contract of a Block."""
    assert isinstance(b, Block) and b.kind in ("diagonal", "controlled", "dense")
    assert len(set(b.qubits)) == len(b.qubits)
    k = len(b.qubits)
    if b.kind == "diagonal":
        assert b.matrix.shape == (1 << k,)
    elif b.kind == "dense":
        assert b.matrix.shape == (1 << k, 1 << k)
    else:
        c = len(b.controls)
        assert c >= 1 and b.qubits[:c] == b.controls and b.targets == b.qubits[c:]
        assert 0 <= b.ctrl_state < 1 << c
        assert b.matrix.shape == (1 << (k - c), 1 << (k - c)) and k > c
    if b.kind != "controlled":
        assert b.controls == () and b.ctrl_state == 0
    assert b.matrix.dtype == np.complex128


def same_blocks(a: list, b: list) -> bool:
    return len(a) == len(b) and all(
        x.kind == y.kind and x.qubits == y.qubits and x.controls == y.controls
        and x.ctrl_state == y.ctrl_state and np.array_equal(x.matrix, y.matrix)
        for x, y in zip(a, b))


# ---------------------------------------------------------------- equivalence

@pytest.mark.parametrize("seed", range(50))
def test_fused_product_equals_gate_product(seed: int):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 9))
    circ = random_circuit(rng, n, 60)
    before = [g.matrix.copy() for g in circ]
    want = product(circ, n)
    for w in WIDTHS:
        out = fuse(circ, w)
        for b in out:
            check_block(b)
        if w == 0:
            assert len(out) == len(circ)
        else:
            assert len(out) < len(circ)
            assert all(len(b.qubits) <= w for b in out if b.kind == "dense")
        np.testing.assert_allclose(product(out, n), want, atol=TOL, rtol=0,
                                   err_msg=f"n={n} max_width={w}")
    for g, m in zip(circ, before):     # fusion never writes a gate's matrix
        assert np.array_equal(g.matrix, m)


@pytest.mark.parametrize("w", [2, 3, 5])
def test_diagonal_run_is_one_diagonal_block(w: int):
    rng = np.random.default_rng(1)
    circ = [std("rz", 0, rng=rng), std("cz", 1, 2), std("t", 3), std("cp", 4, 5, rng=rng)]
    out = fuse(circ, w)
    assert len(out) == 1 and out[0].kind == "diagonal"
    assert out[0].qubits == (0, 1, 2, 3, 4, 5) and out[0].matrix.shape == (64,)
    assert_same_operator(out, circ, 6)


def test_diagonal_runs_respect_diag_max_width():
    rng = np.random.default_rng(2)
    circ = [std("rz", 0, rng=rng), std("cz", 1, 2), std("t", 3), std("cp", 4, 5, rng=rng),
            std("crz", 0, 5, rng=rng), std("s", 2)]
    out = fuse(circ, 2, diag_max_width=3)
    assert len(out) >= 2
    assert all(b.kind == "diagonal" and len(b.qubits) <= 3 for b in out)
    assert_same_operator(out, circ, 6)


@pytest.mark.parametrize("seed", range(5))
def test_five_qubits_at_width_five_is_one_block(seed: int):
    rng = np.random.default_rng(100 + seed)
    circ = random_circuit(rng, 5, 60)
    assert any(classify(g).kind != "diagonal" for g in circ)   # the claim's precondition
    out = fuse(circ, 5)
    assert len(out) == 1
    check_block(out[0])
    assert_same_operator(out, circ, 5)


# ---------------------------------------------------------------- sliding

def test_gate_slides_past_a_disjoint_block():
    cx01, h2, h0 = std("cx", 0, 1), std("h", 2), std("h", 0)
    out = fuse([cx01, h2, h0], 2)
    assert [b.qubits for b in out] == [(0, 1), (2,)]      # h0 joined cx01 past h2
    assert_same_operator(out, [cx01, h2, h0], 3)
    np.testing.assert_allclose(expand(out[0], 3), product([cx01, h0], 3), atol=TOL)


def test_gate_does_not_slide_past_a_block_sharing_its_qubit():
    cx01, cx02, h0 = std("cx", 0, 1), std("cx", 0, 2), std("h", 0)
    out = fuse([cx01, cx02, h0], 2)
    assert len(out) == 2
    # the first block is cx01 alone, still controlled; h0 went after cx02
    assert out[0].kind == "controlled" and out[0].controls == (0,) and out[0].targets == (1,)
    np.testing.assert_allclose(expand(out[0], 3), product([cx01], 3), atol=TOL)
    assert_same_operator(out, [cx01, cx02, h0], 3)


def test_merged_block_is_classified_by_its_product():
    cx01, cx02 = std("cx", 0, 1), std("cx", 0, 2)
    (b,) = fuse([cx01, cx02], 3)
    assert b.kind == "controlled" and b.controls == (0,) and b.ctrl_state == 1
    assert b.targets == (1, 2)
    assert_same_operator([b], [cx01, cx02], 3)
    h, h_again = std("h", 1), std("h", 1)
    (b,) = fuse([h, h_again], 2)
    assert b.kind == "diagonal" and b.qubits == (1,)
    np.testing.assert_allclose(b.matrix, [1, 1], atol=TOL)


# ---------------------------------------------------------------- planning

def brickwork(n: int, layers: int) -> list[Gate]:
    """``layers`` of a one-qubit gate on every qubit, then cx on alternating neighbours."""
    ops = []
    for layer in range(layers):
        ops += [std("sx", q) for q in range(n)]
        ops += [std("cx", q, q + 1) for q in range(layer % 2, n - 1, 2)]
    return ops


def test_brickwork_plans_few_blocks():
    """Growing one block at a time gives 73 blocks; packing gate by gate gives 125."""
    assert len(fuse(brickwork(24, 50), 6)) <= 80


def test_qft_keeps_its_diagonal_runs():
    """Growing alone gives 33 blocks here, packing gate by gate 30: the smaller plan is used."""
    ops = [std("h", q) for q in range(24)]
    for i in range(23, -1, -1):
        ops += [std("h", i)] + [std("cp", j, i, params=(0.1,)) for j in range(i - 1, -1, -1)]
    assert len(fuse(ops, 6)) <= 30


def test_one_qubit_gates_do_not_join_a_gate_wider_than_the_cap():
    h0, ccx, h2 = std("h", 0), std("ccx", 0, 1, 2), std("h", 2)
    out = fuse([h0, ccx, h2], 2)
    assert [(b.kind, b.qubits) for b in out] == [
        ("dense", (0,)), ("controlled", (0, 1, 2)), ("dense", (2,))]


@pytest.mark.parametrize("name", ["wide", "deep", "one qubit"])
def test_planning_work_per_gate_is_bounded(name: str, monkeypatch: pytest.MonkeyPatch):
    """The joins tried per gate do not grow with the circuit (at most 9 in these cases)."""
    if name == "wide":
        ops = brickwork(1000, 10)
    elif name == "deep":
        ops = brickwork(5, 1500)
    else:
        ops = [std("sx", 0)] * 10_000
    tried = 0
    real = fusion._Open.fits

    def counting(self, *args):
        nonlocal tried
        tried += 1
        return real(self, *args)

    monkeypatch.setattr(fusion._Open, "fits", counting)
    fuse(ops, 3)
    assert 0 < tried <= 20 * len(ops)


# ---------------------------------------------------------------- fences

def test_noisy_gate_is_a_fence():
    h0, x0n, h0b = std("h", 0), noisy(std("x", 0)), std("h", 0)
    for w in (0, 3):
        out = fuse([h0, x0n, h0b], w)
        assert len(out) == 3 and out[1] is x0n
        assert isinstance(out[0], Block) and isinstance(out[2], Block)
    # nothing slides past it, not even a gate on another qubit
    h1, h1b = std("h", 1), std("h", 1)
    out = fuse([h1, x0n, h1b], 3)
    assert len(out) == 3 and out[1] is x0n


def test_noisy_identity_carrier_survives_between_same_qubit_gates():
    annotation = NoiseAnnotation("depolarizing", {"probability": 0.1, "bits": 2})
    carrier = Gate("id", (0, 1), np.eye(4, dtype=np.complex128), (annotation,))
    before, after = std("ch", 0, 1), std("swap", 0, 1)
    for w in (0, 2, 5):
        out = fuse([before, carrier, after], w)
        assert len(out) == 3 and out[1] is carrier
        np.testing.assert_allclose(expand(out[0], 2), product([before], 2), atol=TOL)
        np.testing.assert_allclose(expand(out[2], 2), product([after], 2), atol=TOL)
    # the parser's measure-noise carrier passes through as the same object
    c = parse("qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\n"
              "@noise.depolarizing(0.1, 2) c = measure q;\n")
    h, cx, idg, m0, m1 = c.ops
    out = fuse(c.ops, 4)
    assert len(out) == 4 and isinstance(out[0], Block)
    assert out[1] is idg and out[2] is m0 and out[3] is m1
    assert_same_operator(out[:1], [h, cx], 2)


def test_barrier_is_a_fence():
    b0, b1 = Barrier((0,)), Barrier((1,))
    ops = [std("h", 0), b0, std("h", 0), std("h", 2), b1, std("h", 2)]
    out = fuse(ops, 3)
    assert [type(o) for o in out] == [Block, Barrier, Block, Barrier, Block]
    assert out[1] is b0 and out[3] is b1
    assert out[2].qubits == (0, 2)
    assert_same_operator(out[2:3], ops[2:4], 3)


def _segments(ops):
    """Split an op list at its non-gate / noisy ops: (segments of gates or blocks, fences)."""
    segs, fences, cur = [], [], []
    for op in ops:
        if isinstance(op, Block) or (isinstance(op, Gate) and not op.noise):
            cur.append(op)
        else:
            segs.append(cur)
            fences.append(op)
            cur = []
    segs.append(cur)
    return segs, fences


def test_fence_order_and_segments_are_preserved():
    rng = np.random.default_rng(5)
    n = 4
    cond = Condition("==", (0,), 1)
    fences = [Measure(0, 0), noisy(std("cx", 1, 2)), Barrier((0, 1, 2, 3)), Reset(2),
              IfElse(cond, (std("h", 1), std("h", 1), std("t", 1)), ()),
              Measure(3, 1, (NoiseAnnotation("bit_flip", {"probability": 0.02}),))]
    ops = []
    for f in fences:
        ops.extend(random_circuit(rng, n, int(rng.integers(0, 7))))
        ops.append(f)
    ops.extend(random_circuit(rng, n, 5))
    for w in WIDTHS:
        out = fuse(ops, w)
        got_segs, got_fences = _segments(out)
        want_segs, want_fences = _segments(ops)
        assert len(got_fences) == len(want_fences)
        for got, want in zip(got_fences, want_fences):
            if isinstance(want, IfElse):
                assert isinstance(got, IfElse) and got is not want and got.cond is want.cond
            else:
                assert got is want
        for got, want in zip(got_segs, want_segs):
            assert all(isinstance(b, Block) for b in got)
            assert_same_operator(got, want, n)


def test_ifelse_bodies_are_fused_recursively():
    inner = IfElse(Condition("==", (1,), 0), (std("h", 0), std("s", 0)), ())
    then_ops = (std("x", 0), std("y", 0), inner, std("z", 0))
    else_ops = (std("h", 1), std("h", 1), std("rx", 1, params=(0.3,)))
    outer = IfElse(Condition("!=", (0, 1), 0), then_ops, else_ops)
    h0, h0b = std("h", 0), std("h", 0)
    out = fuse([h0, outer, h0b], 2)
    assert len(out) == 3 and isinstance(out[1], IfElse) and out[1].cond is outer.cond
    t = out[1].then_ops
    assert [type(o) for o in t] == [Block, IfElse, Block]
    assert_same_operator(t[:1], then_ops[:2], 2)
    assert_same_operator(t[2:], then_ops[3:], 2)
    assert t[1].cond is inner.cond and len(t[1].then_ops) == 1 and t[1].else_ops == ()
    assert_same_operator(t[1].then_ops, inner.then_ops, 2)
    assert len(out[1].else_ops) == 1
    assert_same_operator(out[1].else_ops, else_ops, 2)
    # with fusion off the bodies are classified gate by gate
    out = fuse([outer], 0)
    assert [type(o) for o in out[0].then_ops] == [Block, Block, IfElse, Block]
    assert [type(o) for o in out[0].then_ops[2].then_ops] == [Block, Block]
    assert len(out[0].else_ops) == 3


# ---------------------------------------------------------------- classify

def test_classify_kinds_of_stdgates():
    h = std("h", 3)
    b = classify(h)
    assert b.kind == "dense" and b.qubits == (3,)
    assert np.shares_memory(b.matrix, h.matrix) and not b.matrix.flags.writeable  # a view
    rz = std("rz", 2, params=(0.7,))
    b = classify(rz)
    assert b.kind == "diagonal" and b.qubits == (2,)
    np.testing.assert_allclose(b.matrix, np.diag(rz.matrix), atol=0)
    for name in ("cz", "cp", "crz", "id", "t", "s"):
        assert classify(std(name, *range(gates.STDGATES[name][1]))).kind == "diagonal"
    for name in ("swap", "ecr", "sx", "u", "x"):
        assert classify(std(name, *range(gates.STDGATES[name][1]))).kind == "dense"
    x = gates.gate_matrix("x", ())
    b = classify(std("cx", 5, 2))
    assert (b.kind, b.qubits, b.controls, b.ctrl_state) == ("controlled", (5, 2), (5,), 1)
    np.testing.assert_allclose(b.matrix, x, atol=0)
    b = classify(Gate("negctrl @ x", (5, 2), gates.controlled(x, 1, neg=[True])))
    assert (b.kind, b.controls, b.ctrl_state, b.targets) == ("controlled", (5,), 0, (2,))
    b = classify(std("ccx", 0, 4, 2))
    assert (b.controls, b.ctrl_state, b.targets) == ((0, 4), 3, (2,))
    # cswap: one control, the 2-qubit swap as its target unitary
    b = classify(std("cswap", 1, 0, 3))
    assert (b.kind, b.controls, b.ctrl_state, b.targets) == ("controlled", (1,), 1, (0, 3))
    np.testing.assert_allclose(b.matrix, gates.gate_matrix("swap", ()), atol=0)
    # every control the matrix has is found: ctrl @ cx is a 2-control x
    b = classify(Gate("ctrl @ cx", (6, 7, 8), gates.controlled(gates.gate_matrix("cx", ()), 1)))
    assert (b.controls, b.ctrl_state, b.targets) == ((6, 7), 3, (8,))
    for name in ("cy", "ch", "crx", "cry", "cu"):
        b = classify(std(name, 0, 1))
        assert (b.kind, b.controls, b.ctrl_state, b.targets) == ("controlled", (0,), 1, (1,))
    u = random_unitary(8, np.random.default_rng(3))
    assert classify(Gate("u3q", (0, 1, 2), u)).kind == "dense"


@pytest.mark.parametrize("seed", range(20))
def test_classify_finds_controls_at_any_position_and_polarity(seed: int):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 7))
    c = int(rng.integers(1, k))
    perm = [int(p) for p in rng.permutation(k)]
    ctrl_pos, tgt_pos = sorted(perm[:c]), sorted(perm[c:])
    values = [int(v) for v in rng.integers(0, 2, size=c)]
    state = sum(v << j for j, v in enumerate(values))
    u = random_unitary(1 << (k - c), rng)
    m = expand_controlled(u, ctrl_pos, state, tgt_pos, k)     # matrix bit p = qubits[p]
    n = k + 2
    qubits = tuple(int(q) for q in rng.permutation(n)[:k])
    gate = Gate("custom", qubits, m)
    b = classify(gate)
    check_block(b)
    assert b.kind == "controlled"
    assert b.controls == tuple(qubits[p] for p in ctrl_pos)
    assert b.targets == tuple(qubits[p] for p in tgt_pos)
    assert b.ctrl_state == state
    np.testing.assert_allclose(b.matrix, u, atol=1e-12)
    np.testing.assert_allclose(expand(b, n), embed(m, qubits, n), atol=1e-12)


def test_classify_ten_qubit_controlled_gate():
    x = gates.gate_matrix("x", ())
    m = gates.controlled(x, 9, neg=[bool(i % 2) for i in range(9)])
    qubits = tuple(range(9, -1, -1))
    t0 = time.perf_counter()
    b = classify(Gate("ctrl(9) @ x", qubits, m))
    assert time.perf_counter() - t0 < 10.0       # generous: linear in 4^10, not a benchmark
    assert b.kind == "controlled" and b.controls == qubits[:9] and b.targets == (0,)
    assert b.ctrl_state == sum(1 << i for i in range(9) if i % 2 == 0)
    np.testing.assert_allclose(b.matrix, x, atol=0)


# ---------------------------------------------------------------- contract

def test_width_zero_classifies_each_gate_in_order():
    rng = np.random.default_rng(9)
    circ = random_circuit(rng, 6, 40)
    assert same_blocks(fuse(circ, 0), [classify(g) for g in circ])


_FUSE_DIGEST = """
import hashlib, math
import numpy as np
from qhubsim import gates
from qhubsim.fusion import fuse
from qhubsim.ir import Gate
rng = np.random.default_rng(11)
names = sorted(gates.STDGATES)
circ = []
for _ in range(300):
    name = names[int(rng.integers(len(names)))]
    lo, k = gates.param_range(name)[0], gates.STDGATES[name][1]
    qubits = tuple(int(q) for q in rng.choice(8, size=k, replace=False))
    params = [float(rng.uniform(-math.pi, math.pi)) for _ in range(lo)]
    circ.append(Gate(name, qubits, gates.gate_matrix(name, params)))
h = hashlib.sha256()
for w in (2, 4):
    for b in fuse(circ, w):
        h.update(repr((b.kind, b.qubits, b.controls, b.ctrl_state)).encode())
        h.update(np.ascontiguousarray(b.matrix).tobytes())
print(h.hexdigest())
"""


def test_fuse_is_deterministic():
    """The same circuit fuses to the same blocks, bit for bit, in two interpreters with
    different string-hash seeds (set and dict order of str keys differs between them)."""
    import os
    import subprocess
    import sys

    digests = []
    for seed in ("0", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run([sys.executable, "-c", _FUSE_DIGEST], env=env,
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        digests.append(proc.stdout.strip())
    assert len(digests[0]) == 64 and digests[0] == digests[1]


def test_bad_arguments():
    with pytest.raises(UsageError) as e:
        fuse([], -1)
    assert e.value.code == "USAGE_BAD_VALUE" and "-1" in e.value.reason
    with pytest.raises(UsageError) as e:
        fuse([], 11)
    assert e.value.code == "USAGE_BAD_VALUE"
    with pytest.raises(UsageError) as e:
        fuse([], 2, diag_max_width=-3)
    assert e.value.code == "USAGE_BAD_VALUE"
    with pytest.raises(UsageError):
        fuse([], 2.5)
    with pytest.raises(InternalError, match="fuse: object is not an IR op"):
        fuse([object()], 2)


def test_fuse_cost_stays_linear_on_1e5_gates():
    """10^5 gates on 30 qubits, with a qubit that is touched only every 1000th gate (the
    pattern that would make a scan over every earlier block quadratic)."""
    rng = np.random.default_rng(13)
    mats = {name: gates.gate_matrix(name, ()) for name in ("h", "x", "sx", "cx", "cz", "t")}
    ops = []
    for i in range(100_000):
        if i % 1000 == 999:
            ops.append(Gate("h", (0,), mats["h"]))
            continue
        if rng.random() < 0.5:
            name = ("h", "x", "sx", "t")[int(rng.integers(4))]
            ops.append(Gate(name, (int(rng.integers(1, 30)),), mats[name]))
        else:
            name = ("cx", "cz")[int(rng.integers(2))]
            a, b = (int(q) for q in rng.choice(np.arange(1, 30), size=2, replace=False))
            ops.append(Gate(name, (a, b), mats[name]))
    t0 = time.perf_counter()
    out = fuse(ops, 4)
    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0, f"fuse took {elapsed:.1f} s for 10^5 gates"
    assert 0 < len(out) < len(ops)
    for b in out:
        check_block(b)
        assert b.kind == "diagonal" or len(b.qubits) <= 4


# ---------------------------------------------------------------- read-only matrices

def test_gate_and_block_matrices_are_read_only():
    """A Gate holds a read-only copy of a writeable matrix (changing the caller's array later
    does not change the gate) and a read-only view, no copy, of a read-only one (a builder's
    result is one); a one-gate Block shares its gate's matrix; every Block matrix is
    read-only; STDGATES is too."""
    m = np.array(gates.gate_matrix("h", ()))           # a writeable copy
    g = Gate("h", (0,), m)
    assert not g.matrix.flags.writeable and not np.shares_memory(g.matrix, m)
    m[0, 0] = 7
    assert g.matrix[0, 0] != 7
    with pytest.raises(ValueError):
        g.matrix[0, 0] = 7
    ro = gates.gate_matrix("x", ())
    assert not ro.flags.writeable                     # sealed by the builder
    gx = Gate("x", (1,), ro)
    assert np.shares_memory(gx.matrix, ro) and not gx.matrix.flags.writeable
    for block in (classify(gx), *fuse([gx], 4)):
        assert block.kind == "dense" and np.shares_memory(block.matrix, gx.matrix)
        assert not block.matrix.flags.writeable
    circ = [std("h", 0), std("cx", 0, 1), std("t", 1), std("rz", 2), std("cz", 1, 2),
            std("ccx", 0, 1, 2)]
    for w in WIDTHS:
        for block in fuse(circ, w):
            assert not block.matrix.flags.writeable, (w, block.kind)
    with pytest.raises(TypeError):
        gates.STDGATES["h"] = (0, 2)


def test_a_bool_is_not_a_fusion_width():
    for kwargs in ({"max_width": True}, {"max_width": 2, "diag_max_width": False}):
        with pytest.raises(UsageError) as e:
            fuse([], **kwargs)
        assert e.value.code == "USAGE_BAD_VALUE"
