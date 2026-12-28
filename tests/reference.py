# SPDX-License-Identifier: AGPL-3.0-or-later
"""Brute-force references for the state kernels: NumPy complex128, obviously correct, N <= 12.

Nothing here imports :mod:`qhubsim.state`; every routine works on the flat index with
explicit bit arithmetic. Conventions: bit q of a flat state index is qubit q,
and index bit i of a k-qubit matrix acts on ``qubits[i]`` (LSB first).

Also here: :func:`noisy_density_matrix`, a static noisy circuit's density matrix by a
brute-force walk (no trajectories), and :func:`noisy_distribution`, the exact outcome
distribution read off its diagonal; :func:`dynamic_distribution`, the same
for any circuit, dynamic ones included, by following every measurement outcome; and
:func:`chi2_fit`, a binned χ² goodness-of-fit of sampled counts against a distribution, and
:func:`two_sample_chi2`, the homogeneity χ² of two count sets;
:func:`kraus_text`, a ``@noise.kraus`` annotation of given operators.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def _check(u: np.ndarray, qubits: Sequence[int], n: int) -> tuple[np.ndarray, list[int]]:
    u = np.asarray(u, dtype=np.complex128)
    qs = [int(q) for q in qubits]
    if len(set(qs)) != len(qs) or any(not 0 <= q < n for q in qs):
        raise ValueError(f"qubits {qs} must be distinct and in [0, {n})")
    if u.shape != (1 << len(qs), 1 << len(qs)):
        raise ValueError(f"matrix of shape {u.shape} does not act on {len(qs)} qubits")
    return u, qs


def _index_parts(qubits: Sequence[int], n: int) -> tuple[np.ndarray, np.ndarray]:
    """For every flat index: the index with the gate's qubit bits cleared, and its gate
    sub-index (bit i = the bit of ``qubits[i]``)."""
    idx = np.arange(1 << n, dtype=np.int64)
    mask = 0
    sub = np.zeros_like(idx)
    for i, q in enumerate(qubits):
        mask |= 1 << q
        sub |= ((idx >> q) & 1) << i
    return idx & ~mask, sub


def _spread(b: int, qubits: Sequence[int]) -> int:
    """The flat-index bits of gate sub-index ``b``."""
    return sum(((b >> i) & 1) << q for i, q in enumerate(qubits))


def embed(u: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """The 2^n x 2^n matrix of the k-qubit ``u`` acting on ``qubits`` of an n-qubit state.

    Entry ``[i, j]`` is ``u[sub(i), sub(j)]`` when i and j agree on every other qubit, else 0.
    """
    u, qs = _check(u, qubits, n)
    rest, sub = _index_parts(qs, n)
    full = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    rows = np.arange(1 << n)
    for b in range(1 << len(qs)):
        full[rows, rest | _spread(b, qs)] = u[sub, b]
    return full


def apply_ref(psi: np.ndarray, u: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """``embed(u, qubits, n) @ psi`` without building the 2^n x 2^n matrix."""
    u, qs = _check(u, qubits, n)
    psi = np.asarray(psi, dtype=np.complex128).reshape(-1)
    if psi.size != 1 << n:
        raise ValueError(f"state of {psi.size} amplitudes is not a {n}-qubit state")
    rest, sub = _index_parts(qs, n)
    out = np.zeros_like(psi)
    for b in range(1 << len(qs)):
        out += u[sub, b] * psi[rest | _spread(b, qs)]
    return out


def controlled_matrix(u: np.ndarray, num_controls: int, ctrl_state: int) -> np.ndarray:
    """The matrix on ``controls + targets`` (controls the low index bits) that applies ``u``
    to the targets when control i reads bit i of ``ctrl_state``, and is the identity else."""
    u = np.asarray(u, dtype=np.complex128)
    t = u.shape[0]
    full = np.eye(t << num_controls, dtype=np.complex128)
    fire = [(j << num_controls) | ctrl_state for j in range(t)]
    full[np.ix_(fire, fire)] = u
    return full


def random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    """A Haar-random d x d unitary (QR of a complex Gaussian, phases fixed)."""
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_kraus(d: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """``m`` random d x d Kraus operators with ``Σ K†K = I``: the blocks of a random isometry."""
    z = rng.standard_normal((m * d, d)) + 1j * rng.standard_normal((m * d, d))
    v, _ = np.linalg.qr(z)
    return v.reshape(m, d, d)


def kraus_text(ops: np.ndarray) -> str:
    """A ``@noise.kraus`` annotation holding ``ops`` (each row-major, as ``[re, im]`` pairs,
    in fixed-point notation: within 1e-17 of the matrices, far inside the 1e-6 CPTP check)."""
    mats = ["[" + ", ".join(f"[{float(z.real):.17f}, {float(z.imag):.17f}]"
                            for z in np.asarray(k, dtype=np.complex128).reshape(-1)) + "]"
            for k in ops]
    return "@noise.kraus(krauses=[" + ", ".join(mats) + "])"


def noisy_density_matrix(circuit) -> np.ndarray:
    """The density matrix of a static circuit with ``@noise`` just before its readout.

    ρ starts at |0…0⟩⟨0…0|; a gate maps it to U ρ U† and then each of its channels, in
    their stacked order, to Σ K ρ K† (a mixed-unitary channel's K = √p U); a measure's
    channels act on its qubit where it stands; the measurements themselves are left for
    the end. The channel operators come from :func:`qhubsim.noise.make_channel` (their
    weights are tested in ``test_noise_channels.py``; a depolarizing channel as its 4^k
    explicit Pauli strings). Returns ``(2^n, 2^n)`` complex128, ``ρ[i, j]`` with bit q of i
    and j qubit q. N <= 8.
    """
    from qhubsim.ir import Barrier, Gate, Measure
    from qhubsim.noise import make_channel

    n = circuit.num_qubits
    if n > 8:
        raise ValueError(f"noisy_density_matrix takes at most 8 qubits, not {n}")
    rho = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    rho[0, 0] = 1

    def channels(noise, qubits) -> None:
        nonlocal rho
        for ann in noise:
            ch = make_channel(ann.name, ann.args, len(qubits))
            ops = ch.ops if ch.kind == "kraus" else np.sqrt(ch.probs)[:, None, None] * ch.ops
            full = [embed(k, qubits, n) for k in ops]
            rho = sum(e @ rho @ e.conj().T for e in full)

    for op in circuit.ops:
        if isinstance(op, Gate):
            u = embed(op.matrix, op.qubits, n)
            rho = u @ rho @ u.conj().T
            channels(op.noise, op.qubits)
        elif isinstance(op, Measure):
            channels(op.noise, (op.qubit,))
        elif not isinstance(op, Barrier):
            raise ValueError(f"noisy_density_matrix: {type(op).__name__} is not static")
    return rho


def noisy_distribution(circuit) -> dict[str, float]:
    """The exact counts distribution of a static circuit with ``@noise``, by density matrix:
    the diagonal of :func:`noisy_density_matrix`, the measurements read at the end. Keys as
    the engine writes them, clbit 0 rightmost (the last measurement of a clbit wins); only
    keys of probability above 1e-15 are listed. N <= 8.
    """
    from qhubsim.ir import Measure

    rho = noisy_density_matrix(circuit)
    clbit_qubit: dict[int, int] = {}
    for op in circuit.ops:
        if isinstance(op, Measure):
            clbit_qubit[op.clbit] = op.qubit
    probs = np.clip(rho.diagonal().real, 0, None)
    width = circuit.num_clbits
    out: dict[str, float] = {}
    for idx in np.flatnonzero(probs > 1e-15):
        key = ["0"] * width
        for c, q in clbit_qubit.items():
            key[width - 1 - c] = "1" if (int(idx) >> q) & 1 else "0"
        k = "".join(key)
        out[k] = out.get(k, 0.0) + float(probs[idx])
    return out


def _holds(cond, bits: Sequence[int]) -> bool:
    """Whether a condition holds: its bits, least significant first, read as an unsigned
    integer and compared with ``cond.value``; a bit never written reads 0."""
    x = sum(int(bits[b]) << i for i, b in enumerate(cond.bits))
    v = cond.value
    return {"==": x == v, "!=": x != v, "<": x < v, "<=": x <= v, ">": x > v,
            ">=": x >= v}[cond.rel]


def dynamic_distribution(circuit, prune: float = 1e-15) -> dict[str, float]:
    """The exact counts distribution of any circuit, dynamic or static, noisy or not.

    A density-matrix walk of the op TREE (``if``/``else`` bodies as written, no lowering):
    a gate maps ρ to U ρ U† and then applies its channels; a measure applies its channels,
    then follows both outcomes, each with its probability ``tr(P ρ)`` and the projected,
    renormalised ρ, and writes the clbit; a reset follows both outcomes the same way and
    flips the qubit back to 0 on outcome 1, writing nothing; an ``if`` takes the body its
    condition picks on the branch's clbits (a clbit never written reads 0). A branch whose
    probability falls below ``prune`` is dropped. Keys as the engine writes them (the
    final clbits, clbit 0 rightmost; last write wins). N <= 6, a few dozen outcome
    branches.
    """
    from qhubsim.ir import Barrier, Gate, IfElse, Measure, Reset
    from qhubsim.noise import make_channel

    n, width = circuit.num_qubits, circuit.num_clbits
    if n > 6:
        raise ValueError(f"dynamic_distribution takes at most 6 qubits, not {n}")
    idx = np.arange(1 << n)
    x_gate = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    out: dict[str, float] = {}

    def channels(rho: np.ndarray, noise, qubits) -> np.ndarray:
        for ann in noise:
            ch = make_channel(ann.name, ann.args, len(qubits))
            ops = ch.ops if ch.kind == "kraus" else np.sqrt(ch.probs)[:, None, None] * ch.ops
            full = [embed(k, qubits, n) for k in ops]
            rho = sum(e @ rho @ e.conj().T for e in full)
        return rho

    def outcomes(rho: np.ndarray, q: int):
        for o in (0, 1):
            keep = (((idx >> q) & 1) == o).astype(np.float64)
            r = rho * np.outer(keep, keep)
            w = float(np.trace(r).real)
            if w > prune:
                yield o, r / w, w

    def walk(ops: tuple, rho: np.ndarray, bits: tuple, p: float) -> None:
        if p < prune:
            return
        if not ops:
            key = "".join("1" if bits[c] else "0" for c in reversed(range(width)))
            out[key] = out.get(key, 0.0) + p
            return
        op, rest = ops[0], ops[1:]
        if isinstance(op, Gate):
            u = embed(op.matrix, op.qubits, n)
            walk(rest, channels(u @ rho @ u.conj().T, op.noise, op.qubits), bits, p)
        elif isinstance(op, Barrier):
            walk(rest, rho, bits, p)
        elif isinstance(op, IfElse):
            body = op.then_ops if _holds(op.cond, bits) else op.else_ops
            walk(tuple(body) + rest, rho, bits, p)
        elif isinstance(op, Measure):
            for o, r, w in outcomes(channels(rho, op.noise, (op.qubit,)), op.qubit):
                walk(rest, r, bits[:op.clbit] + (o,) + bits[op.clbit + 1:], p * w)
        elif isinstance(op, Reset):
            flip = embed(x_gate, [op.qubit], n)
            for o, r, w in outcomes(rho, op.qubit):
                walk(rest, flip @ r @ flip if o else r, bits, p * w)
        else:
            raise ValueError(f"dynamic_distribution: unexpected {type(op).__name__}")

    rho0 = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    rho0[0, 0] = 1
    walk(tuple(circuit.ops), rho0, (0,) * width, 1.0)
    return out


CHI2_Z = 4.7534
"""The standard normal quantile of one-sided tail 1e-6: :func:`chi2_bound`'s default."""


def chi2_bound(dof: int, z: float = CHI2_Z) -> float:
    """The χ²(dof) quantile whose upper tail is Φ̄(z), by the Wilson–Hilferty approximation
    (slightly above the exact value at small dof, so a correct sample fails less often)."""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + z * math.sqrt(a)) ** 3


def chi2_fit(counts: Mapping[str, int], probs: Mapping[str, float],
             min_expected: float = 20.0) -> tuple[float, int]:
    """Pearson's χ² of ``counts`` against the distribution ``probs``, and its degrees of
    freedom.

    Keys are taken in descending probability and merged into bins of at least
    ``min_expected`` expected counts (the light tail joins the last bin), so the χ²
    approximation holds. A key of ``counts`` outside ``probs`` raises ``AssertionError``.
    """
    stray = set(counts) - set(probs)
    assert not stray, f"keys outside the distribution's support: {sorted(stray)[:8]}"
    shots = sum(counts.values())
    keys = sorted(probs, key=lambda k: -probs[k])
    bins_e, bins_o, e, o = [], [], 0.0, 0.0
    for k in keys:
        e += shots * probs[k]
        o += counts.get(k, 0)
        if e >= min_expected:
            bins_e.append(e)
            bins_o.append(o)
            e = o = 0.0
    if bins_e:
        bins_e[-1] += e
        bins_o[-1] += o
    else:
        bins_e, bins_o = [e], [o]
    be, bo = np.array(bins_e), np.array(bins_o)
    return float(np.sum((bo - be) ** 2 / be)), len(be) - 1


def two_sample_chi2(a: dict[str, int], b: dict[str, int],
                    min_expected: float = 20.0) -> tuple[float, int]:
    """Homogeneity χ² of two count sets of equal total, keys binned by their pooled count
    (descending) into bins of at least ``2 * min_expected`` pooled counts."""
    assert sum(a.values()) == sum(b.values())
    keys = sorted(set(a) | set(b), key=lambda k: -(a.get(k, 0) + b.get(k, 0)))
    bins, ca, cb = [], 0, 0
    for k in keys:
        ca += a.get(k, 0)
        cb += b.get(k, 0)
        if ca + cb >= 2 * min_expected:
            bins.append((ca, cb))
            ca = cb = 0
    if bins:
        bins[-1] = (bins[-1][0] + ca, bins[-1][1] + cb)
    else:
        bins = [(ca, cb)]
    chi2 = sum((x - y) ** 2 / (x + y) for x, y in bins if x + y)
    return chi2, len(bins) - 1


MIXED_NOISE = '''OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
h q[0];
@noise.depolarizing(0.3, 1) ry(0.7) q[1];
@noise.depolarizing(0.4, 2) cx q[0], q[1];
@noise.amplitude_damping(0.4) @noise.bit_flip(0.2) @noise.phase_damping(0.3) id q[0];
@noise.kraus(krauses=[[[sqrt(0.7), 0], [0, 0], [0, 0], [sqrt(0.7), 0]],
                      [[0, 0], [0, -sqrt(0.3)], [0, sqrt(0.3)], [0, 0]]])
h q[2];
@noise.reset(0.1, 0.2) id q[2];
@noise.pauli(0.1, 0.05, 0.05) x q[2];
cx q[1], q[2];
@noise.bit_flip(0.1) measure q[0] -> c[0];
@noise.phase_flip(0.2) measure q[1] -> c[1];
measure q[2] -> c[2];
'''
"""A static noisy circuit with every channel kind: 1- and 2-qubit depolarizing, Kraus
(built-in and custom), a mixed-unitary pauli, measure noise, and a stack of three
annotations whose first two do not commute (damping then a bit flip differs from the
reverse), so a route that applied a stack out of order would leave the reference's
distribution. Shared by test_noisy.py and test_density.py."""


__all__ = ["CHI2_Z", "MIXED_NOISE", "apply_ref", "chi2_bound", "chi2_fit", "controlled_matrix",
           "dynamic_distribution", "embed", "kraus_text", "noisy_density_matrix",
           "noisy_distribution", "random_kraus", "random_unitary", "two_sample_chi2"]
