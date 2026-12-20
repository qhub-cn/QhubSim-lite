# SPDX-License-Identifier: AGPL-3.0-or-later
"""High-statistics bias detectors: the sampler and every fixed channel, at sample sizes
where a 1 % relative bias of an outcome probability near 0.3 is more than 5σ (average
mode's channel weights excepted, below).

The other statistical tests see biases of about 5 to 10 % relative. Here:

* ``sample_indices`` draws 10^7 indices of a fixed 4-outcome distribution (float32 and
  float64 weights, both backends): σ of a frequency p is ``sqrt(p (1 - p) / 10^7)``, so 5σ
  is 0.58 % relative at p = 0.07 and 0.18 % at p = 0.44.
* ``per_trajectory`` (route ``batched_trajectory``): one qubit per run, 10^6 shots, each
  channel set so the qubit reads 1 with a probability near 0.3: 5σ is 0.0023, 0.76 %
  relative.
* the static and the dynamic tableau (the Pauli channels): one circuit, each channel on
  its own qubit, 10^6 shots; the same σ per qubit, and a χ² over the joint outcomes.
* ``average`` mode, in two parts. Its frequencies are a mean over T trajectories of m
  draws each, so a qubit's σ is ``sqrt(Var(p_t) / T + E[p_t (1 - p_t)] / (T m))``
  (``p_t``: the qubit's probability of 1 in one trajectory).
  (a) The draws and the rescale: every trajectory the same (a deterministic channel),
  ``Var(p_t) = 0``, 2·10^6 shots and ``m = max(1024, ceil(16 shots / T))``: 20 000
  trajectories of 1600 draws (5000 of 6400 on CuPy), 3.2·10^7 draws on both: 5σ is 0.14 %
  relative at p = 0.3.
  (b) The channel weights, on NumPy: one 8-qubit product circuit, a channel per qubit,
  50 000 trajectories; ``Var(p_t)`` from the channels' branches written out by hand (the
  documented unravelings: a mixed-unitary channel draws its unitaries with their fixed
  weights, a Kraus channel its operators with weight ``|K psi|^2``). Each trajectory is
  one draw of a channel's branch, so a 1 % relative bias in a weight w needs about
  ``2.5e5 (1 - w) / w`` trajectories (6e5 at w = 0.3), past a test's budget: this part
  detects about 3.4 % relative in a two-branch w = 0.3, and less in a weight among several
  (7.7 % in the p of ``depolarizing(0.4, 1)``, 5 to 22 % in one weight of
  ``pauli(0.1, 0.15, 0.2)``). The channel draws are the per_trajectory route's
  code, checked to 0.76 % above; (a) and (b) cover what average mode adds.

The expected probabilities are closed forms written here, not ``make_channel``'s. Every
bound is 5σ (per key or per qubit) plus, in average mode, the rescale's rounding.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qhubsim import simulate
from qhubsim.backend import Backend, get_backend
from qhubsim.sampling import sample_indices

from conftest import device_of
from reference import chi2_bound, chi2_fit

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def marginal(counts: dict[str, int], width: int, q: int) -> float:
    """P(clbit q = 1) of the counts (clbit 0 rightmost)."""
    total = sum(counts.values())
    return sum(n for k, n in counts.items() if k[width - 1 - q] == "1") / total


def product(marginals: list[float]) -> dict[str, float]:
    n = len(marginals)
    out = {}
    for index in range(1 << n):
        p = 1.0
        for i, m in enumerate(marginals):
            p *= m if (index >> i) & 1 else 1 - m
        out[format(index, f"0{n}b")] = p
    return out


# ---------------------------------------------------------------- the sampler

@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sample_indices_has_no_bias_at_1e7(backend: Backend, dtype: str) -> None:
    probs = np.array([0.07, 0.18, 0.31, 0.44])
    n = 10_000_000
    idx = backend.to_host(sample_indices(backend, backend.xp.asarray(probs.astype(dtype)), n,
                                         seed=20261128))
    freq = np.bincount(idx, minlength=4) / n
    sd = np.sqrt(probs * (1 - probs) / n)
    assert np.all(np.abs(freq - probs) <= 5 * sd), (freq - probs) / sd
    chi2 = float(np.sum((freq - probs) ** 2 * n / probs))
    assert chi2 <= chi2_bound(3), chi2


# ---------------------------------------------------------------- per_trajectory

PER_TRAJECTORY = {   # one qubit: preparation, channel, rotation; P(1) by hand
    "bit_flip": ("", "@noise.bit_flip(0.3) id q[0];", "", 0.3),
    "phase_flip": ("h q[0];", "@noise.phase_flip(0.3) id q[0];", "h q[0];", 0.3),
    "bit_phase_flip": ("", "@noise.bit_phase_flip(0.3) id q[0];", "", 0.3),
    "pauli": ("", "@noise.pauli(0.1, 0.2, 0.15) id q[0];", "", 0.1 + 0.2),
    "depolarizing": ("", "@noise.depolarizing(0.6, 1) id q[0];", "", 0.6 / 2),
    # Z weight (1 - sqrt(1 - 0.84)) / 2 = 0.3 on |+>
    "phase_damping": ("h q[0];", "@noise.phase_damping(0.84) id q[0];", "h q[0];", 0.3),
    "amplitude_damping": ("x q[0];", "@noise.amplitude_damping(0.3) id q[0];", "", 0.7),
    # |+>: to |0> with p1, to |1> with p2, kept otherwise: p2 + (1 - p1 - p2) / 2
    "reset": ("h q[0];", "@noise.reset(0.3, 0.25) id q[0];", "", 0.25 + 0.45 / 2),
}


@pytest.mark.slow
@pytest.mark.parametrize("channel", list(PER_TRAJECTORY))
def test_each_channel_per_trajectory_at_1e6(backend: Backend, channel: str) -> None:
    prep, noise, rotate, p = PER_TRAJECTORY[channel]
    text = HEAD + f"qubit[1] q;\nbit[1] c;\n{prep}\n{noise}\n{rotate}\nc[0] = measure q[0];\n"
    shots = 1_000_000
    res = simulate(text, shots=shots, seed=31, device=device_of(backend), method="statevector",
                   sampling_mode="per_trajectory")
    assert res.metadata["dispatch_path"] == "batched_trajectory"
    f = res.counts.get("1", 0) / shots
    sd = math.sqrt(p * (1 - p) / shots)
    assert abs(f - p) <= 5 * sd, f"{channel}: {f:.5f} against {p:.5f}, {(f - p) / sd:+.1f} sigma"


# ---------------------------------------------------------------- the tableau

PAULI_QUBITS = [   # (preparation, channel, rotation back, P(1))
    ("", "@noise.bit_flip(0.3)", "", 0.3),
    ("h q[1];", "@noise.phase_flip(0.3)", "h q[1];", 0.3),
    ("", "@noise.bit_phase_flip(0.3)", "", 0.3),
    ("", "@noise.pauli(0.1, 0.2, 0.15)", "", 0.3),
    ("h q[4]; s q[4];", "@noise.pauli(0.1, 0.2, 0.15)", "sdg q[4]; h q[4];", 0.1 + 0.15),
    ("", "@noise.depolarizing(0.6, 1)", "", 0.3),
    ("h q[6];", "@noise.phase_damping(0.84)", "h q[6];", 0.3),
]


def _pauli_circuit(dynamic: bool) -> str:
    n = len(PAULI_QUBITS)
    lines = [HEAD + f"qubit[{n + 1}] q;\nbit[{n + 1}] c;"]
    for q, (prep, noise, rotate, _) in enumerate(PAULI_QUBITS):
        lines += [prep, f"{noise} id q[{q}];", rotate]
    if dynamic:          # a measured qubit used again: the per-shot tableau
        lines += [f"h q[{n}];", f"c[{n}] = measure q[{n}];", f"if (c[{n}]) x q[{n}];"]
    lines += [f"c[{q}] = measure q[{q}];" for q in range(n)]
    if not dynamic:
        lines += [f"c[{n}] = measure q[{n}];"]
    return "\n".join(ln for ln in lines if ln) + "\n"


@pytest.mark.slow
@pytest.mark.parametrize("dynamic", [False, True], ids=["stabilizer", "stabilizer_dynamic"])
def test_pauli_channels_on_the_tableau_at_1e6(dynamic: bool) -> None:
    shots = 1_000_000
    res = simulate(_pauli_circuit(dynamic), shots=shots, seed=32, device="cpu")
    assert res.metadata["dispatch_path"] == ("stabilizer_dynamic" if dynamic else "stabilizer")
    n = len(PAULI_QUBITS)
    want = [p for *_, p in PAULI_QUBITS]
    for q, p in enumerate(want):
        f = marginal(res.counts, n + 1, q)
        sd = math.sqrt(p * (1 - p) / shots)
        assert abs(f - p) <= 5 * sd, f"qubit {q}: {f:.5f} against {p}, {(f - p) / sd:+.1f} sigma"
    last = 0.5 if dynamic else 0.0       # the extra qubit: 50/50 at its measure, else |0>
    joint = product(want + [last]) if dynamic else {
        "0" + k: v for k, v in product(want).items()}
    chi2, dof = chi2_fit(res.counts, {k: v for k, v in joint.items() if v > 0})
    assert chi2 <= chi2_bound(dof), f"χ² {chi2:.1f} over {dof} dof"


# ---------------------------------------------------------------- average mode

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0 + 0j, -1.0])
_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def _ry(t: float) -> np.ndarray:
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _mixed(*pairs: tuple[float, np.ndarray]) -> tuple[str, list]:
    return "mixed", list(pairs)


def _kraus(*ops: np.ndarray) -> tuple[str, list]:
    return "kraus", list(ops)


_PD_Q = (1 - math.sqrt(1 - 0.5)) / 2
_AVERAGE = [    # (annotation, its branches written out, rotation as qasm, its matrix)
    ("@noise.bit_flip(0.3)", _mixed((0.7, _I), (0.3, _X)), "", _I),
    ("@noise.phase_flip(0.3)", _mixed((0.7, _I), (0.3, _Z)), "h", _H),
    ("@noise.bit_phase_flip(0.3)", _mixed((0.7, _I), (0.3, _Y)), "", _I),
    ("@noise.pauli(0.1, 0.15, 0.2)", _mixed((0.55, _I), (0.1, _X), (0.15, _Y), (0.2, _Z)),
     "ry(0.7)", _ry(0.7)),
    ("@noise.depolarizing(0.4, 1)", _mixed((0.7, _I), (0.1, _X), (0.1, _Y), (0.1, _Z)),
     "ry(0.7)", _ry(0.7)),
    ("@noise.phase_damping(0.5)", _mixed((1 - _PD_Q, _I), (_PD_Q, _Z)), "h", _H),
    ("@noise.amplitude_damping(0.3)",
     _kraus(np.diag([1, math.sqrt(0.7)]).astype(complex),
            np.array([[0, math.sqrt(0.3)], [0, 0]], dtype=complex)), "ry(0.7)", _ry(0.7)),
    ("@noise.reset(0.2, 0.15)",
     _kraus(math.sqrt(0.65) * _I, np.array([[math.sqrt(0.2), 0], [0, 0]], dtype=complex),
            np.array([[0, math.sqrt(0.2)], [0, 0]], dtype=complex),
            np.array([[0, 0], [math.sqrt(0.15), 0]], dtype=complex),
            np.array([[0, 0], [0, math.sqrt(0.15)]], dtype=complex)), "ry(0.7)", _ry(0.7)),
]
PREP = 1.2


def _branches(entry) -> list[tuple[float, float]]:
    """(weight, P(1) after the rotation) of each branch of the qubit's channel."""
    _, (kind, ops), _, rot = entry
    psi = _ry(PREP) @ np.array([1, 0], dtype=complex)
    out = []
    for item in ops:
        if kind == "mixed":
            w, u = item
            phi = u @ psi
        else:
            phi = item @ psi
            w = float(np.vdot(phi, phi).real)
            if w <= 0:
                continue
            phi = phi / math.sqrt(w)
        out.append((w, float(abs((rot @ phi)[1]) ** 2)))
    assert abs(sum(w for w, _ in out) - 1) < 1e-12
    return out


ANGLES = [0.35, 0.8, 1.15, 1.5, 1.9, 2.3, 2.7, 3.0]


@pytest.mark.slow
def test_average_mode_draws_and_rescale_have_no_bias(backend: Backend) -> None:
    """Every trajectory the same state (bit_flip(1.0) is a deterministic X): the marginal
    of qubit j is sin²(θ_j / 2) up to the draws alone, 20 000 x 1600 of them on NumPy and
    5000 x 6400 on CuPy (its per-row loop costs more there), 3.2e7 on both: 5σ is 0.14 %
    relative at p = 0.3."""
    n = len(ANGLES)
    lines = [HEAD + f"qubit[{n}] q;\nbit[{n}] c;"]
    lines += [f"ry({t}) q[{q}];" for q, t in enumerate(ANGLES)]
    lines += ["@noise.bit_flip(1.0) id q[0];", "c = measure q;"]
    traj, shots = (20_000 if backend.name == "numpy" else 5_000), 2_000_000
    res = simulate("\n".join(lines) + "\n", shots=shots, seed=34, device=device_of(backend),
                   method="statevector", sampling_mode="average", trajectories=traj)
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory" and md["trajectories"] == traj
    m = min(shots, max(1024, -(-16 * shots // traj)))
    rounding = (1 << (n - 1)) / shots
    for q, t in enumerate(ANGLES):
        p = math.sin(t / 2) ** 2
        if q == 0:
            p = 1 - p                                   # the X
        sd = math.sqrt(p * (1 - p) / (traj * m))
        f = marginal(res.counts, n, q)
        assert abs(f - p) <= 5 * sd + rounding, \
            f"qubit {q}: {f:.6f} against {p:.6f}, {(f - p) / sd:+.1f} sigma"


@pytest.mark.slow
def test_every_channel_in_average_mode() -> None:
    """On NumPy: the draws themselves are checked on both backends above and in the
    sampler test; this part checks the channel weights through average mode, whose
    50 000-trajectory loop costs a minute on a GPU."""
    backend = get_backend("cpu")
    n = len(_AVERAGE)
    lines = [HEAD + f"qubit[{n}] q;\nbit[{n}] c;"]
    for q, (noise, _, rot, _) in enumerate(_AVERAGE):
        lines += [f"ry({PREP}) q[{q}];", f"{noise} id q[{q}];"]
        if rot:
            lines.append(f"{rot} q[{q}];")
    lines.append("c = measure q;")
    traj, shots = 50_000, 2_000_000
    res = simulate("\n".join(lines) + "\n", shots=shots, seed=33, device=device_of(backend),
                   method="statevector", sampling_mode="average", trajectories=traj)
    md = res.metadata
    assert md["dispatch_path"] == "batched_trajectory" and md["trajectories"] == traj
    m = min(shots, max(1024, -(-16 * shots // traj)))            # draws per trajectory
    rounding = (1 << (n - 1)) / shots      # a marginal sums 2^(n-1) keys, each rounded
    for q, entry in enumerate(_AVERAGE):
        br = _branches(entry)
        p = sum(w * pt for w, pt in br)
        var = (sum(w * pt * pt for w, pt in br) - p * p) / traj \
            + sum(w * pt * (1 - pt) for w, pt in br) / (traj * m)
        sd = math.sqrt(var)
        f = marginal(res.counts, n, q)
        assert abs(f - p) <= 5 * sd + rounding, \
            f"{entry[0]}: {f:.5f} against {p:.5f}, {(f - p) / sd:+.1f} sigma"
