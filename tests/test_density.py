# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``density_matrix`` route (``method="density_matrix"``): exact noise by evolving ρ.

Exactness. The route's ρ is read through its own two steps, ``density.lower`` then
``density.evolve`` (the test-only entry: the 2N-qubit batch the route holds after its walk),
and compared with ``reference.noisy_density_matrix``, a brute-force walk on 2^N x 2^N
matrices that uses none of the package's kernels: the whole matrix, and its diagonal as the
route samples it (``density.probabilities``, through ``StateBatch.diagonal_probabilities``),
to 1e-5 (single) and 1e-12 (double). Comparing the whole matrix catches a superoperator whose
ket and bra halves are swapped, transposed or conjugated, which the diagonal alone need not
show; the channels include a complex Kraus channel that is not symmetric (amplitude damping
times a phase) on a qubit list that reads differently backwards.

Counts. Pearson χ² against the exact distribution (``reference.chi2_fit``) at
``reference.chi2_bound``'s 1e-6 tail, as in ``test_noisy.py``.
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import qhubsim.density as density
import qhubsim.engine as engine_mod
import qhubsim.noise as noise_mod
import qhubsim.state as state_mod
from qhubsim import RunOptions, _threads, simulate
from qhubsim.backend import Backend
from qhubsim.engine import (
    DEFAULT_FUSION_WIDTH,
    DENSE_SLICE_MAX_WIDTH,
    METHODS,
    _plan_route,
    check_options,
)
from qhubsim.errors import EngineError, ResourceError, UsageError
from qhubsim.fusion import Block
from qhubsim.noise import Channel, make_channel
from qhubsim.qasm3 import parse
from qhubsim.state import StateBatch

from conftest import device_of
from memtrack import peak_bytes, traced  # noqa: F401 (traced: a fixture)
from reference import (
    MIXED_NOISE,
    apply_ref,
    chi2_bound,
    chi2_fit,
    embed,
    kraus_text,
    noisy_density_matrix,
    noisy_distribution,
    random_kraus,
    random_unitary,
)

HERE = Path(__file__).parent
NOISE_FIXTURES = HERE / "fixtures" / "noise"
HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
TOL = {"single": 1e-5, "double": 1e-12}
DM_KEYS = ["backend", "device", "precision", "method", "dispatch_path", "fusion_width",
           "blocks", "trajectories", "noise_present", "sampling_mode", "parse_time_s",
           "fusion_time_s", "compute_time_s", "total_time_s"]


def qasm(n: int, body: str, clbits: int | None = None) -> str:
    return HEAD + f"qubit[{n}] q;\nbit[{n if clbits is None else clbits}] c;\n" + body


def damping(g: float) -> np.ndarray:
    return np.array([[[1, 0], [0, math.sqrt(1 - g)]], [[0, math.sqrt(g)], [0, 0]]],
                    dtype=np.complex128)


TWISTED = damping(0.3) @ np.diag([1, 1j])
"""Amplitude damping followed by a phase: complex, and K ≠ K^T, K ≠ conj(K), so a
superoperator built transposed or conjugated gives another channel. Σ K†K = S† S = I."""

KRAUS2 = np.stack([np.kron(a, b) for a in TWISTED for b in damping(0.6)])
"""A two-qubit Kraus channel: TWISTED on its second qubit, amplitude damping 0.6 on its first."""

CHANNELS = {
    "depolarizing-1q": ("@noise.depolarizing(0.3, 1)", 1),
    "depolarizing-2q": ("@noise.depolarizing(0.5, 2)", 2),
    "bit_flip": ("@noise.bit_flip(0.2)", 1),
    "bit_phase_flip": ("@noise.bit_phase_flip(0.3)", 1),
    "phase_flip": ("@noise.phase_flip(0.25)", 1),
    "phase_damping": ("@noise.phase_damping(0.4)", 1),
    "pauli": ("@noise.pauli(0.1, 0.2, 0.15)", 1),
    "amplitude_damping": ("@noise.amplitude_damping(0.35)", 1),
    "reset": ("@noise.reset(0.2, 0.3)", 1),
    "kraus-1q": (kraus_text(TWISTED), 1),
    "kraus-2q": (kraus_text(KRAUS2), 2),
}
"""Every built-in channel kind, one and two qubits: annotation, width."""


def prepare(n: int) -> str:
    """Gates that leave every qubit in superposition with complex coherences."""
    text = "".join(f"ry({0.4 + 0.3 * q}) q[{q}];\nt q[{q}];\n" for q in range(n))
    return text + "h q[0];\ncx q[0], q[1];\nrz(0.9) q[1];\ncx q[1], q[2];\n"


def rotate_back(n: int) -> str:
    """Gates after the channel that turn coherences into populations the readout sees."""
    return f"h q[1];\ns q[0];\nh q[0];\ncx q[0], q[{n - 1}];\nry(0.8) q[{n - 1}];\n"


def channel_circuit(ann: str, k: int, n: int) -> str:
    """The channel on q[1] (one qubit) or after ``cx q[n-1], q[0]`` (two qubits: the list
    (n-1, 0) reads differently backwards), between :func:`prepare` and :func:`rotate_back`."""
    op = f"{ann} sx q[1];\n" if k == 1 else f"{ann} cx q[{n - 1}], q[0];\n"
    return qasm(n, prepare(n) + op + rotate_back(n) + "c = measure q;\n")


def default_width(backend: Backend) -> int:
    return min(DEFAULT_FUSION_WIDTH[backend.device.split(":")[0]], density.DM_FUSION_CAP)


def dm_state(circuit, backend: Backend, precision: str, width: int | None = None) -> StateBatch:
    """The route's 2N-qubit batch after its walk: ``density.lower`` then ``density.evolve``."""
    program = density.lower(circuit, default_width(backend) if width is None else width)
    return density.evolve(program, backend, precision, DENSE_SLICE_MAX_WIDTH[backend.name])


def rho_of(sb: StateBatch, n: int) -> np.ndarray:
    """The ρ a 2n-qubit batch's row 0 holds: amplitude ``i + 2^n j`` is ``ρ[i, j]``."""
    v = sb.statevector(0).astype(np.complex128)
    return v.reshape(1 << n, 1 << n).T


def identity_axes(n: int) -> tuple[int, ...]:
    return tuple(1 + (n - 1 - q) for q in range(n))


def check_exact(circuit, backend: Backend, precision: str, width: int | None = None,
                want: np.ndarray | None = None) -> StateBatch:
    """ρ and its sampled diagonal against the reference; returns the batch."""
    n = circuit.num_qubits
    if want is None:
        want = noisy_density_matrix(circuit)
    sb = dm_state(circuit, backend, precision, width)
    assert sb.num_qubits == 2 * n and sb.rows == 1
    np.testing.assert_allclose(rho_of(sb, n), want, rtol=0, atol=TOL[precision])
    diag = backend.to_host(density.probabilities(sb, n))
    assert diag.dtype == sb.real_dtype and diag.shape == (1 << n,)
    np.testing.assert_allclose(diag, want.diagonal().real, rtol=0, atol=TOL[precision])
    return sb


def _no_strings(*args, **kwargs):
    raise AssertionError("the density_matrix route built a depolarizing channel's Pauli strings")


# ---------------------------------------------------------------- exactness

@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("name", list(CHANNELS))
def test_every_channel_kind_is_exact(backend: Backend, precision: str, name: str,
                                     n: int) -> None:
    ann, k = CHANNELS[name]
    check_exact(parse(channel_circuit(ann, k, n)), backend, precision)


def test_superoperator_index_convention() -> None:
    """``S[a + 2^k b, a' + 2^k b'] = Σ_i K_i[a, a'] conj(K_i[b, b'])``: index bits 0..k-1 are
    the ket qubits, k..2k-1 their bra copies; that is Σ kron(conj(K), K). The test operators
    tell it from the transposed and the conjugated mixes."""
    k, d = 2, 4
    s = density.superoperator(make_channel("kraus", {"krauses": tuple(KRAUS2)}, k))
    brute = np.zeros((d * d, d * d), dtype=np.complex128)
    for kk in KRAUS2:
        for a, b, a2, b2 in itertools.product(range(d), repeat=4):
            brute[a + d * b, a2 + d * b2] += kk[a, a2] * np.conj(kk[b, b2])
    np.testing.assert_allclose(s, brute, rtol=0, atol=1e-15)
    # ket and bra halves swapped (= conj(S)), the transposed operators (= S^T), and both
    for wrong in (sum(np.kron(kk, kk.conj()) for kk in KRAUS2), s.T, s.conj().T):
        assert np.abs(s - wrong).max() > 0.05
    p = 0.3
    flip = density.superoperator(make_channel("bit_flip", {"probability": p}, 1))
    x = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(flip, (1 - p) * np.eye(4) + p * np.kron(x, x), atol=1e-15)


DEPOL_OPS = {1: "ry(0.3) q[2]", 2: "cx q[3], q[1]", 4: "g4 q[3], q[0], q[4], q[1]"}
G4 = "gate g4 a, b, c, d { h a; cx a, b; ry(0.3) c; cx c, d; t b; }\n"


@pytest.mark.parametrize("k, p", [(1, "0.6"), (2, "0.6"), (4, "0.6"), (1, "4.0/3"),
                                  (2, "16.0/15")])
def test_depolarizing_by_width_is_exact(backend: Backend, precision: str,
                                        monkeypatch: pytest.MonkeyPatch, k: int, p: str) -> None:
    """Depolarizing of 1, 2 and 4 qubits (the 4-qubit one wider than DM_MAX_CHANNEL_QUBITS),
    against the reference, which builds the 4^k Pauli strings; the route never does. Also at
    the largest p the channel takes, 4^k / (4^k - 1), where the mix's ``keep = 1 - p`` is
    negative (the identity string's weight is 0)."""
    n = 5
    text = qasm(n, G4 + prepare(n) + f"@noise.depolarizing({p}, {k}) {DEPOL_OPS[k]};\n"
                + rotate_back(n) + "c = measure q;\n")
    circuit = parse(text)
    want = noisy_density_matrix(circuit)
    monkeypatch.setattr(noise_mod, "_pauli_strings", _no_strings)
    check_exact(circuit, backend, precision, want=want)


def test_depolarizing_on_ten_qubits(backend: Backend, monkeypatch: pytest.MonkeyPatch,
        array_kernels: None) -> None:
    """bits = 10 on every qubit after a dense block (a permuted layout): E(ρ) = (1 - p) ρ +
    p I / 2^10, against ρ = |ψ⟩⟨ψ| of the noiseless gates (reference.apply_ref)."""
    monkeypatch.setattr(noise_mod, "_pauli_strings", _no_strings)
    n, p = 10, 0.3
    gates = "h q[0];\necr q[5], q[2];\nry(0.7) q[7];\ncx q[7], q[3];\n"
    circuit = parse(qasm(n, gates + f"@noise.depolarizing({p}, {n}) c = measure q;\n"))
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1
    for op in parse(qasm(n, gates)).ops:
        psi = apply_ref(psi, op.matrix, op.qubits, n)
    want = (1 - p) * np.outer(psi, psi.conj()) + p * np.eye(1 << n) / (1 << n)
    sb = check_exact(circuit, backend, "double", width=0, want=want)
    assert sb.axis_map != identity_axes(2 * n)


def test_noiseless_ghz(backend: Backend) -> None:
    n = 5
    text = qasm(n, "h q[0];\n" + "".join(f"cx q[{q}], q[{q + 1}];\n" for q in range(n - 1))
                + "c = measure q;\n")
    res = simulate(text, device=device_of(backend), method="density_matrix", shots=2000,
                   seed=3)
    md = res.metadata
    assert (md["dispatch_path"], md["method"], md["noise_present"]) == (
        "density_matrix", "density_matrix", False)
    assert set(res.counts) == {"0" * n, "1" * n}       # both appear: P(miss) = 2^-1999
    assert sum(res.counts.values()) == 2000
    want = np.zeros((1 << n, 1 << n))
    want[np.ix_([0, (1 << n) - 1], [0, (1 << n) - 1])] = 0.5
    check_exact(parse(text), backend, "single", want=want)


ONE_QUBIT_NOISE = ["@noise.depolarizing(0.05, 1)", "@noise.bit_flip(0.03)",
                   "@noise.bit_phase_flip(0.02)", "@noise.phase_flip(0.04)",
                   "@noise.phase_damping(0.05)", "@noise.pauli(0.01, 0.02, 0.03)",
                   "@noise.amplitude_damping(0.04)", "@noise.reset(0.02, 0.01)",
                   kraus_text(TWISTED)]
TWO_QUBIT_NOISE = ["@noise.depolarizing(0.05, 2)", kraus_text(KRAUS2)]


def long_noisy_circuit(n: int, ops: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(ops):
        if rng.random() < 0.5:
            q = int(rng.integers(n))
            gate = str(rng.choice(["h", "t", "sx", f"ry({rng.uniform(0, 3):.4f})",
                                   f"rz({rng.uniform(0, 3):.4f})", f"rx({rng.uniform(0, 3):.4f})"]))
            ann = str(rng.choice(ONE_QUBIT_NOISE)) if rng.random() < 0.6 else ""
            lines.append(f"{ann} {gate} q[{q}];\n")
        else:
            a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
            gate = str(rng.choice(["cx", "cz", "ecr", f"crx({rng.uniform(0, 3):.4f})"]))
            ann = str(rng.choice(TWO_QUBIT_NOISE)) if rng.random() < 0.5 else ""
            lines.append(f"{ann} {gate} q[{a}], q[{b}];\n")
    return qasm(n, "".join(lines) + "c = measure q;\n")


def test_trace_stays_one_after_a_long_noisy_circuit(backend: Backend, precision: str) -> None:
    """200 ops, about half of them noisy, every channel kind: ρ keeps trace 1 and stays
    Hermitian; in double precision it is the reference's to 1e-10."""
    n = 4
    circuit = parse(long_noisy_circuit(n, 200, 11))
    sb = dm_state(circuit, backend, precision)
    rho = rho_of(sb, n)
    tol = 1e-4 if precision == "single" else 1e-10
    assert abs(np.trace(rho) - 1) <= tol, np.trace(rho)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=0, atol=tol)
    if precision == "double":
        np.testing.assert_allclose(rho, noisy_density_matrix(circuit), rtol=0, atol=1e-10)


def test_a_wide_dense_block_leaves_a_permuted_layout(backend: Backend, precision: str,
        array_kernels: None) -> None:
    """A fused 4-qubit dense block (fusion width 4) moves its ket and bra qubits to the
    bottom of the batch; the channels after it and the diagonal read that layout."""
    n = 5
    body = (prepare(n) + "ecr q[4], q[1];\nry(0.6) q[3];\ncx q[3], q[4];\nh q[1];\n"
            "crx(0.5) q[1], q[0];\n"
            + CHANNELS["amplitude_damping"][0] + " id q[3];\n"
            + CHANNELS["kraus-2q"][0] + " cx q[4], q[1];\n"
            + "@noise.depolarizing(0.2, 2) ecr q[2], q[0];\n"
            + rotate_back(n) + "c = measure q;\n")
    circuit = parse(qasm(n, body))
    program = density.lower(circuit, 4)
    assert any(isinstance(s, Block) and s.kind == "dense" and len(s.qubits) == 4
               and all(q < n for q in s.qubits) for s in program.steps), \
        "no fused 4-qubit dense block on the ket qubits"
    sb = check_exact(circuit, backend, precision, width=4)
    assert sb.axis_map != identity_axes(2 * n)


# ---------------------------------------------------------------- StateBatch kernels

def _random_rows(backend: Backend, num_qubits: int, rows: int, precision: str,
                 rng: np.random.Generator) -> StateBatch:
    sb = StateBatch(backend, num_qubits, rows=rows, precision=precision)
    sb.apply_per_row(np.stack([random_unitary(1 << num_qubits, rng) for _ in range(rows)]),
                     list(range(num_qubits)))
    return sb


@pytest.mark.parametrize("k", [1, 2, 3])
def test_pair_trace_mix_is_the_depolarizing_superoperator(backend: Backend, precision: str,
                                                          k: int,
        array_kernels: None) -> None:
    """``apply_pair_trace_mix(Q, Q + n, 1 - p, p / 2^k)`` on a scrambled batch equals the
    depolarizing superoperator built from the 4^k Pauli strings, applied as a dense block and
    by the reference."""
    n, p, rows = 4, 0.7, 2
    qs = [3, 0, 2][:k]
    bra = [q + n for q in qs]
    s = density.superoperator(make_channel("depolarizing", {"probability": p, "bits": k}, k))
    a = _random_rows(backend, 2 * n, rows, precision, np.random.default_rng(30))
    b = _random_rows(backend, 2 * n, rows, precision, np.random.default_rng(30))
    for sb in (a, b):
        sb.apply_dense(random_unitary(4, np.random.default_rng(31)), [5, 1])
    assert a.axis_map != identity_axes(2 * n)
    before = np.stack([a.statevector(r) for r in range(rows)]).astype(np.complex128)
    a.apply_pair_trace_mix(qs, bra, 1 - p, p / 2 ** k)
    b.apply_dense(s, qs + bra)
    full = embed(s, qs + bra, 2 * n)
    for r in range(rows):
        np.testing.assert_allclose(a.statevector(r), b.statevector(r), rtol=0,
                                   atol=TOL[precision])
        np.testing.assert_allclose(a.statevector(r), full @ before[r], rtol=0,
                                   atol=TOL[precision])


def test_pair_trace_mix_relayouts_when_the_view_would_be_too_deep(
        backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs whose split view would exceed the array rank limit are moved to the bottom
    first (one transpose-copy): same values, targets at the bottom afterwards. With the limit
    at 8, the split view of these six bits (rank 9) is refused and the move (rank 7) is not."""
    n, k = 5, 3
    qs, bra = [2, 0, 1], [7, 5, 6]
    a = _random_rows(backend, 2 * n, 1, "double", np.random.default_rng(40))
    b = _random_rows(backend, 2 * n, 1, "double", np.random.default_rng(40))
    a.apply_pair_trace_mix(qs, bra, 0.4, 0.6 / 2 ** k)
    assert a.axis_map == identity_axes(2 * n)         # in place: the layout is unchanged
    monkeypatch.setattr(state_mod, "_MAX_RANK", 8)
    b.apply_pair_trace_mix(qs, bra, 0.4, 0.6 / 2 ** k)
    assert sorted(b._pos[q] for q in qs + bra) == list(range(2 * k))
    np.testing.assert_allclose(b.statevector(0), a.statevector(0), rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 3])
def test_pair_trace_mix_works_in_place(backend: Backend, traced: None, k: int) -> None:
    """Beside the state, one array of the paired slices' size (a 4^-k share of the state)."""
    n = 9
    sb = StateBatch(backend, 2 * n, rows=1, precision="single")
    sb.apply_dense(random_unitary(8, np.random.default_rng(41)), [9, 0, 4])
    qs = [0, 4, 7][:k]
    state = (1 << (2 * n)) * 8
    with peak_bytes(backend) as m:
        sb.apply_pair_trace_mix(qs, [q + n for q in qs], 0.5, 0.5 / 2 ** k)
    # NumPy: the pass is cut into pieces for the thread pool; measured, about 100 KB more per
    # piece running at a time, whatever the state's size
    pieces = _threads.piece_count(1 << (2 * n)) if backend.name == "numpy" else 0
    assert m["extra"] <= state // 4 ** k + (256 << 10) + (128 << 10) * pieces, m["extra"]


def test_diagonal_probabilities_read_a_permuted_layout(backend: Backend, precision: str,
        array_kernels: None) -> None:
    """The real part of each row's diagonal, clipped at 0, in logical order, from a layout
    that dense applies have permuted (several runs of paired bits)."""
    n, rows = 4, 3
    sb = _random_rows(backend, 2 * n, rows, precision, np.random.default_rng(50))
    sb.apply_dense(random_unitary(4, np.random.default_rng(51)), [6, 1])
    sb.apply_dense(random_unitary(2, np.random.default_rng(52)), [2])
    assert sb.axis_map != identity_axes(2 * n)
    clipped = 0
    for r in range(rows):
        diag = sb.statevector(r).astype(np.complex128).reshape(1 << n, 1 << n).T.diagonal()
        clipped += int((diag.real < 0).sum())
        got = backend.to_host(sb.diagonal_probabilities(r, n))
        assert got.dtype == sb.real_dtype and got.shape == (1 << n,)
        np.testing.assert_allclose(got, np.maximum(diag.real, 0), rtol=0, atol=TOL[precision])
    assert clipped > 0, "no negative entry was clipped"


def test_diagonal_probabilities_fall_back_to_the_logical_layout(
        backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """A layout whose diagonal view would exceed the rank limit is first brought to the
    logical order (one transpose-copy); the values are the same."""
    n = 4
    sb = _random_rows(backend, 2 * n, 1, "double", np.random.default_rng(53))
    sb.apply_dense(random_unitary(2, np.random.default_rng(54)), [2])   # 3 runs: rank 6
    diag = sb.statevector(0).reshape(1 << n, 1 << n).T.diagonal().real
    monkeypatch.setattr(state_mod, "_MAX_RANK", 5)
    got = backend.to_host(sb.diagonal_probabilities(0, n))
    assert sb.axis_map == identity_axes(2 * n)
    np.testing.assert_allclose(got, np.maximum(diag, 0), rtol=0, atol=1e-12)


def test_diagonal_probabilities_read_a_view(backend: Backend, traced: None,
        array_kernels: None) -> None:
    """No copy of the 4^n amplitudes: what the call holds is a few arrays of 2^n."""
    n = 9
    sb = StateBatch(backend, 2 * n, rows=1, precision="single")
    sb.apply_dense(random_unitary(16, np.random.default_rng(55)), [9, 0, 13, 4])
    assert sb.axis_map != identity_axes(2 * n)
    with peak_bytes(backend) as m:
        p = sb.diagonal_probabilities(0, n)
    del p
    assert m["extra"] <= 4 * (1 << n) * 8 + (256 << 10), m["extra"]


def test_kernels_refuse_bad_pairs(backend: Backend) -> None:
    from qhubsim.errors import InternalError

    sb = StateBatch(backend, 6, rows=1)
    for a, b in (([0], [0]), ([0, 1], [3]), ([], [])):
        with pytest.raises(InternalError):
            sb.apply_pair_trace_mix(a, b, 0.5, 0.25)
    for n in (2, 4, 0):
        with pytest.raises(InternalError):
            sb.diagonal_probabilities(0, n)


# ---------------------------------------------------------------- counts and metadata

MIXED = MIXED_NOISE       # reference.py: every channel kind, a non-commuting stack


def test_counts_fit_the_exact_distribution(backend: Backend) -> None:
    exact = noisy_distribution(parse(MIXED))
    res = simulate(MIXED, device=device_of(backend), method="density_matrix", shots=40_000,
                   seed=13, trajectories=7, sampling_mode="per_trajectory")
    assert sum(res.counts.values()) == 40_000 and list(res.counts) == sorted(res.counts)
    chi2, dof = chi2_fit(res.counts, exact)
    assert dof >= 5 and chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof"
    md = res.metadata
    assert list(md) == DM_KEYS
    assert (md["method"], md["dispatch_path"], md["noise_present"]) == (
        "density_matrix", "density_matrix", True)
    assert md["trajectories"] == 1                    # one exact evolution
    assert md["sampling_mode"] == "per_trajectory"    # as given; the route ignores it
    assert md["fusion_width"] == default_width(backend) and md["blocks"] >= 1
    assert res.statevector is None


def test_seeds(backend: Backend) -> None:
    kw = {"device": device_of(backend), "method": "dm", "shots": 3000}
    a, b, c = (simulate(MIXED, seed=s, **kw) for s in (5, 5, 6))
    assert a.counts == b.counts and a.counts != c.counts


def _key_distribution(probs: np.ndarray, circuit) -> dict[str, float]:
    """Basis-state probabilities as counts keys: clbit c reads the qubit its last measurement
    reads, clbit 0 rightmost."""
    clbit_map = engine_mod._terminal_clbit_map(circuit)
    width = len(clbit_map)
    out: dict[str, float] = {}
    for idx in np.flatnonzero(probs > 1e-15):
        key = "".join("1" if clbit_map[c] is not None and (int(idx) >> clbit_map[c]) & 1
                      else "0" for c in reversed(range(width)))
        out[key] = out.get(key, 0.0) + float(probs[idx])
    return out


STATIC_EXAMPLES = sorted(p.name for p in NOISE_FIXTURES.glob("0[1-6]_*.qasm"))


@pytest.mark.parametrize("name", STATIC_EXAMPLES)
def test_agrees_with_the_trajectory_route_on_the_noise_examples(backend: Backend,
                                                               name: str) -> None:
    """The static noise examples: the route's exact distribution is the reference's, and both
    the trajectory route's counts (one trajectory per shot) and this route's fit it."""
    assert len(STATIC_EXAMPLES) == 6
    text = (NOISE_FIXTURES / name).read_text(encoding="utf-8")
    circuit = parse(text)
    n = circuit.num_qubits
    probs = backend.to_host(density.probabilities(dm_state(circuit, backend, "double"), n))
    exact = _key_distribution(probs, circuit)
    want = noisy_distribution(circuit)
    assert set(exact) == set(want)
    for key, p in want.items():
        assert abs(exact[key] - p) <= 1e-12, (key, exact[key], p)
    kw = {"device": device_of(backend), "shots": 20_000, "seed": 17}
    traj = simulate(text, sampling_mode="per_trajectory", method="statevector", **kw)
    dm = simulate(text, method="density_matrix", precision="double", **kw)
    assert traj.metadata["dispatch_path"] == "batched_trajectory"
    assert dm.metadata["dispatch_path"] == "density_matrix"
    for res in (traj, dm):
        chi2, dof = chi2_fit(res.counts, exact)
        assert chi2 <= chi2_bound(max(dof, 1)), (res.metadata["dispatch_path"], chi2, dof)


# ---------------------------------------------------------------- refusals and the guard

FEEDBACK = qasm(2, "h q[0];\nc[0] = measure q[0];\nif (c[0]) x q[1];\nc[1] = measure q[1];\n")


@pytest.mark.parametrize("text, route", [
    (FEEDBACK, "shot_branching"),
    ((NOISE_FIXTURES / "07_feedback_with_noise.qasm").read_text(encoding="utf-8"),
     "batched_trajectory_dynamic")], ids=["noiseless", "noisy"])
def test_a_dynamic_circuit_is_refused(backend: Backend, text: str, route: str) -> None:
    with pytest.raises(EngineError) as exc:
        simulate(text, device=device_of(backend), method="density_matrix")
    err = exc.value
    assert (err.code, err.exit_code) == ("ENGINE_FEATURE_UNSUPPORTED", 5)
    assert "dynamic" in err.reason and "density_matrix" in err.reason
    assert route in err.hint and "statevector" in err.hint
    assert _plan_route(parse(text), "statevector") == route
    with pytest.raises(EngineError):
        _plan_route(parse(text), "density_matrix")


def test_plan_route_takes_the_method() -> None:
    static_feedback = FEEDBACK.replace("if (c[0]) x q[1];\n", "")
    for text, statevector, auto in ((MIXED, "batched_trajectory", "batched_trajectory"),
                                    (static_feedback, "state_vector", "stabilizer")):
        circuit = parse(text)
        assert _plan_route(circuit, "density_matrix") == "density_matrix"
        assert _plan_route(circuit, "statevector") == statevector
        assert _plan_route(circuit, "auto") == _plan_route(circuit) == auto
    noisy_feedback = (NOISE_FIXTURES / "07_feedback_with_noise.qasm").read_text(encoding="utf-8")
    for text, statevector, auto in ((FEEDBACK, "shot_branching", "stabilizer_dynamic"),
                                    (noisy_feedback, "batched_trajectory_dynamic",
                                     "batched_trajectory_dynamic")):
        circuit = parse(text)
        assert _plan_route(circuit, "statevector") == statevector
        assert _plan_route(circuit, "auto") == _plan_route(circuit) == auto
    assert engine_mod.ROUTE_METHOD["density_matrix"] == "density_matrix"
    assert set(engine_mod.ROUTE_METHOD) == set(engine_mod.ROUTES)
    assert {engine_mod.ROUTE_METHOD[r] for r in engine_mod.ROUTES
            if r not in ("density_matrix", "stabilizer", "stabilizer_dynamic")} == {"statevector"}


def test_return_statevector_is_refused(backend: Backend) -> None:
    for text in (MIXED, qasm(2, "h q[0];\ncx q[0], q[1];\n")):
        with pytest.raises(EngineError) as exc:
            simulate(text, device=device_of(backend), method="density_matrix",
                     return_statevector=True)
        assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED"
        assert "statevector" in exc.value.hint


def test_a_wide_channel_other_than_depolarizing_is_refused(
        backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only depolarizing runs wider than DM_MAX_CHANNEL_QUBITS (3). The package's own channels
    are no wider (``@noise.kraus`` takes at most 3 qubits); with that cap lifted to 4, a 4-qubit
    Kraus channel parses and the route refuses it, naming it and its width."""
    assert density.DM_MAX_CHANNEL_QUBITS == 3
    rng = np.random.default_rng(60)
    ops = random_kraus(16, 2, rng)
    with pytest.raises(EngineError) as exc:
        density.lower_channel(Channel("kraus", 4, "kraus", None, ops), (0, 1, 2, 3), 5)
    assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED"
    assert "kraus" in exc.value.reason and "4 qubits" in exc.value.reason
    wide = make_channel("depolarizing", {"probability": 0.2, "bits": 4}, 4, pauli_strings=False)
    assert isinstance(density.lower_channel(wide, (0, 1, 2, 3), 5), density.Mix)
    three = make_channel("kraus", {"krauses": tuple(random_kraus(8, 2, rng))}, 3)
    assert isinstance(density.lower_channel(three, (4, 0, 2), 5), Block)
    monkeypatch.setattr(noise_mod, "MAX_KRAUS_ARITY", 4)
    text = qasm(5, G4 + "h q[0];\n" + kraus_text(ops) + " g4 q[0], q[1], q[2], q[3];\n"
                + "c = measure q;\n")
    with pytest.raises(EngineError) as exc:
        simulate(text, device=device_of(backend), method="density_matrix")
    assert exc.value.code == "ENGINE_FEATURE_UNSUPPORTED" and "4 qubits" in exc.value.reason


def test_the_density_matrix_factor_depends_on_the_pool() -> None:
    """The density matrix's guard factor: 3 on a backend with an allocator pool (CuPy: room
    for a pinned cached block, measured on a GH200 at N = 16), 2 without one (NumPy, whose
    kernels hold the row and one row-sized temporary); every other route the same on both."""
    cpu = Backend(np, "numpy", "cpu")
    gpu = Backend(np, "cupy", "fake:0")              # the name alone decides pools_memory
    assert (cpu.pools_memory, gpu.pools_memory) == (False, True)
    assert engine_mod.route_memory("density_matrix", gpu) == engine_mod.MEMORY_FACTOR[
        "batched_trajectory"] and engine_mod.route_memory("density_matrix", gpu).factor == 3
    assert engine_mod.route_memory("density_matrix", cpu) == engine_mod.MEMORY_FACTOR[
        "state_vector"] and engine_mod.route_memory("density_matrix", cpu).factor == 2
    for route, mem in engine_mod.MEMORY_FACTOR.items():
        if route != "density_matrix":
            assert engine_mod.route_memory(route, cpu) == engine_mod.route_memory(route, gpu) \
                == mem
    assert engine_mod._row_bytes(12, "double", "density_matrix", cpu) == (1 << 12) * 16 * 2
    assert engine_mod._row_bytes(12, "double", "density_matrix", gpu) == (1 << 12) * 16 * 3


def test_the_guard_counts_the_density_matrix(backend: Backend,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """2N qubits at the backend's factor (2 on NumPy, 3 on CuPy), refused before anything is
    allocated, with the message naming the density matrix and what the factor counts; the
    trajectory route fits the same memory."""
    n = 6
    text = qasm(n, "h q[0];\n@noise.depolarizing(0.1, 2) cx q[0], q[5];\nc = measure q;\n")
    factor = 3 if backend.name == "cupy" else 2
    assert engine_mod.route_memory("density_matrix", backend).factor == factor
    need = (1 << (2 * n)) * 8 * factor
    sizes: list[int] = []
    real = density.StateBatch

    def spy(backend, num_qubits, rows=1, precision="single"):
        sizes.append(num_qubits)
        return real(backend, num_qubits, rows=rows, precision=precision)

    monkeypatch.setattr(density, "StateBatch", spy)
    monkeypatch.setattr(type(backend), "free_memory", lambda self: need - 1)
    with pytest.raises(ResourceError) as exc:
        simulate(text, device=device_of(backend), method="density_matrix", shots=50)
    err = exc.value
    assert err.code == "RESOURCE_MEMORY_INFEASIBLE"
    assert f"density matrix of {n} qubits" in err.reason and f"{need:,} bytes" in err.reason
    assert engine_mod.route_memory("density_matrix", backend).counts in err.reason
    assert ("allocator's share" in err.reason) == (backend.name == "cupy")
    assert "statevector" in err.hint
    assert sizes == []
    traj = simulate(text, device=device_of(backend), shots=50, trajectories=10,
                    method="statevector")
    assert traj.metadata["dispatch_path"] == "batched_trajectory"
    monkeypatch.setattr(type(backend), "free_memory", lambda self: need)
    res = simulate(text, device=device_of(backend), method="density_matrix", shots=50)
    assert sizes == [2 * n] and sum(res.counts.values()) == 50


# ---------------------------------------------------------------- the option, fusion, the CLI

BELL = qasm(2, "h q[0];\ncx q[0], q[1];\nc = measure q;\n")


def test_method_option_is_normalised() -> None:
    assert RunOptions().method == "auto"
    assert METHODS["dm"] == "density_matrix"
    assert {"auto", "statevector", "density_matrix"} <= set(METHODS.values())
    for given, want in ((" DM ", "density_matrix"), ("Density_Matrix\n", "density_matrix"),
                        ("STATEVECTOR", "statevector"), (" auto", "auto"),
                        ("dm", "density_matrix")):
        assert check_options(RunOptions(method=given)).method == want
    for bad in ("dense", "", "density matrix", None, 3, b"dm"):
        with pytest.raises(UsageError) as exc:
            check_options(RunOptions(method=bad))
        assert exc.value.code == "USAGE_BAD_VALUE" and "method" in exc.value.reason
    md = simulate(BELL, shots=10, device="cpu", method=" DM ").metadata
    assert (md["method"], md["dispatch_path"]) == ("density_matrix", "density_matrix")


AUTO_CASES = [
    (qasm(2, "h q[0];\nt q[0];\ncx q[0], q[1];\nc = measure q;\n"), "state_vector"),  # not
    # Clifford: auto takes a static Clifford circuit to the tableau (test_clifford.py)
    (MIXED, "batched_trajectory"),
    (FEEDBACK.replace("h q[0];", "ry(0.7) q[0];"), "shot_branching"),   # not Clifford: auto
    # takes a dynamic Clifford circuit to the dynamic tableau (test_clifford_dynamic.py)
    ((NOISE_FIXTURES / "07_feedback_with_noise.qasm").read_text(encoding="utf-8"),
     "batched_trajectory_dynamic")]


@pytest.mark.parametrize("text, route", AUTO_CASES, ids=[c[1] for c in AUTO_CASES])
def test_auto_and_statevector_take_the_state_vector_routes(backend: Backend, text: str,
                                                           route: str) -> None:
    runs = [simulate(text, device=device_of(backend), shots=300, seed=4, trajectories=20, **kw)
            for kw in ({}, {"method": "auto"}, {"method": "statevector"},
                       {"method": " StateVector "})]
    for res in runs:
        assert res.metadata["dispatch_path"] == route
        assert res.metadata["method"] == "statevector"
        assert res.counts == runs[0].counts


def test_fusion_width(backend: Backend) -> None:
    """The width, given or default, is capped at DM_FUSION_CAP (the smaller of the resolved
    width and the cap is used); metadata records the width used."""
    dev = device_of(backend)
    md = simulate(MIXED, device=dev, method="density_matrix", shots=10).metadata
    assert md["fusion_width"] == default_width(backend)
    assert density.DM_FUSION_CAP == 4
    for given, width in ((10, 4), (6, 4), (4, 4), (2, 2), (1, 0), (0, 0)):
        md = simulate(MIXED, device=dev, method="density_matrix", shots=10,
                      fusion=given).metadata
        assert md["fusion_width"] == width
    circuit = parse(long_noisy_circuit(4, 60, 12))
    want = noisy_density_matrix(circuit)
    blocks = []
    for width in (0, 2, 4, 6):
        check_exact(circuit, backend, "double", width=width, want=want)
        blocks.append(density.lower(circuit, width).blocks)
    assert blocks[0] > max(blocks[1:])                 # fusion merged some gates


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "qhubsim", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=600)


def test_cli_method(tmp_path: Path) -> None:
    src = NOISE_FIXTURES / "03_amplitude_damping_idle.qasm"
    counts = []
    for flag in (["--method", "density_matrix"], ["--method=DM"]):
        out = tmp_path / "out.json"
        proc = run_cli("--input", str(src), "--output", str(out), "--shots", "1000",
                       "--seed", "2", "--device", "cpu", *flag, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        blob = json.loads(out.read_text(encoding="utf-8"))
        md = blob["metadata"]
        assert (md["method"], md["dispatch_path"]) == ("density_matrix", "density_matrix")
        assert set(blob["counts"]) <= {"000", "001"} and sum(blob["counts"].values()) == 1000
        counts.append(blob["counts"])
    assert counts[0] == counts[1]
    out = tmp_path / "bad.json"
    proc = run_cli("--input", str(src), "--output", str(out), "--method", "dense",
                   "--device", "cpu", cwd=tmp_path)
    assert proc.returncode == 2 and "E_USAGE_BAD_VALUE" in proc.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["error"]["code"] == "E_USAGE_BAD_VALUE"
    proc = run_cli("--input", str(NOISE_FIXTURES / "07_feedback_with_noise.qasm"), "--output",
                   str(out), "--method", "density_matrix", "--device", "cpu", cwd=tmp_path)
    assert proc.returncode == 5 and "E_ENGINE_FEATURE_UNSUPPORTED" in proc.stderr
    proc = run_cli("--help", cwd=tmp_path)
    text = " ".join(proc.stdout.split())
    assert proc.returncode == 0 and "--method" in text and "density_matrix" in text
