# SPDX-License-Identifier: AGPL-3.0-or-later
"""The nine @noise channels: operators, weights, checks.

Every channel is trace preserving (Σ K†K = I, or Σ p U†U = I for a mixed-unitary one) to
1e-12 and a mixed-unitary channel's weights sum to 1; the weights are written out
(depolarizing: p/4^k on each non-identity Pauli string; phase_damping: (1-√(1-γ))/2 on Z).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from qhubsim import noise
from qhubsim.errors import CircuitError
from qhubsim.noise import (
    MAX_BUILT_DEPOLARIZING,
    NOISE_KINDS,
    Channel,
    NoiseAnnotation,
    check_annotation,
    check_annotations,
    declared_width,
    depolarizing_weights,
    make_channel,
)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
PAULI = [I2, X, Y, Z]

AD_KRAUS = (np.array([[1, 0], [0, math.sqrt(0.7)]]), np.array([[0, math.sqrt(0.3)], [0, 0]]))

CASES = [
    ("depolarizing", {"probability": 0.1, "bits": 1}, 1),
    ("depolarizing", {"probability": 0.2, "bits": 2}, 2),
    ("depolarizing", {"probability": 0.05, "bits": 3}, 3),
    ("depolarizing", {"probability": 4 / 3, "bits": 1}, 1),     # fully depolarizing
    ("bit_flip", {"probability": 0.3}, 1),
    ("bit_phase_flip", {"probability": 0.3}, 1),
    ("phase_flip", {"probability": 0.3}, 1),
    ("phase_damping", {"probability": 0.36}, 1),
    ("pauli", {"p1": 0.1, "p2": 0.05, "p3": 0.05}, 1),
    ("amplitude_damping", {"probability": 0.4}, 1),
    ("amplitude_damping", {"probability": 0.0}, 1),
    ("reset", {"p1": 0.3, "p2": 0.2}, 1),
    ("kraus", {"krauses": AD_KRAUS}, 1),
    ("kraus", {"krauses": (np.kron(I2, X),)}, 2),
]


def apply(ch: Channel, rho: np.ndarray) -> np.ndarray:
    """The channel on a density matrix."""
    if ch.kind == "mixed_unitary":
        return sum(p * u @ rho @ u.conj().T for p, u in zip(ch.probs, ch.ops))
    return sum(k @ rho @ k.conj().T for k in ch.ops)


def noise_err(fn, *args, match: str) -> CircuitError:
    with pytest.raises(CircuitError) as ei:
        fn(*args)
    assert ei.value.code == "CIRCUIT_NOISE", ei.value.reason
    assert ei.value.exit_code == 7
    assert re.search(match, ei.value.reason), ei.value.reason
    return ei.value


def test_every_kind_has_a_case():
    assert {name for name, _, _ in CASES} == set(NOISE_KINDS)
    assert list(NOISE_KINDS) == ["depolarizing", "bit_flip", "bit_phase_flip", "phase_flip",
                                 "phase_damping", "pauli", "amplitude_damping", "reset", "kraus"]


@pytest.mark.parametrize("name, args, k", CASES,
                         ids=[f"{n}-{i}" for i, (n, _, _) in enumerate(CASES)])
def test_channels_are_trace_preserving(name, args, k):
    ch = make_channel(name, args, k)
    d = 1 << k
    assert (ch.name, ch.num_qubits) == (name, k)
    assert ch.ops.dtype == np.complex128 and ch.ops.ndim == 3 and ch.ops.shape[1:] == (d, d)
    if ch.kind == "mixed_unitary":
        assert ch.probs.dtype == np.float64 and ch.probs.shape == (ch.ops.shape[0],)
        assert abs(ch.probs.sum() - 1) < 1e-12 and (ch.probs >= 0).all()
        for u in ch.ops:
            np.testing.assert_allclose(u.conj().T @ u, np.eye(d), atol=1e-12)
        total = sum(p * u.conj().T @ u for p, u in zip(ch.probs, ch.ops))
    else:
        assert ch.kind == "kraus" and ch.probs is None
        total = sum(kk.conj().T @ kk for kk in ch.ops)
    np.testing.assert_allclose(total, np.eye(d), rtol=0, atol=1e-12)
    check_annotation(name, args, k)
    assert declared_width(name, args) == k


def test_depolarizing_weights_and_pauli_order():
    for k, p in ((1, 0.1), (2, 0.2), (3, 0.05)):
        ch = make_channel("depolarizing", {"probability": p, "bits": k}, k)
        four = 4 ** k
        assert ch.kind == "mixed_unitary" and ch.ops.shape[0] == four
        assert ch.probs[0] == pytest.approx(1 - (four - 1) * p / four, abs=1e-15)
        np.testing.assert_allclose(ch.probs[1:], p / four, rtol=0, atol=1e-15)
    ch = make_channel("depolarizing", {"probability": 0.2, "bits": 2}, 2)
    # branch index digit j (base 4) is the Pauli on matrix bit j (the op's qubits[j])
    for idx in range(16):
        np.testing.assert_array_equal(ch.ops[idx], np.kron(PAULI[idx // 4], PAULI[idx % 4]))
    # E(ρ) = (1-p) ρ + p I/2^k
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1
    np.testing.assert_allclose(apply(ch, rho), 0.8 * rho + 0.2 * np.eye(4) / 4, atol=1e-12)
    zero = np.diag([1.0, 0]).astype(complex)
    mixing = make_channel("depolarizing", {"probability": 1.0, "bits": 1}, 1)
    np.testing.assert_allclose(apply(mixing, zero), I2 / 2, atol=1e-12)
    top = make_channel("depolarizing", {"probability": 4 / 3, "bits": 1}, 1)   # the domain's end
    assert top.probs[0] == pytest.approx(0, abs=1e-15)
    np.testing.assert_allclose(apply(top, zero), np.diag([1 / 3, 2 / 3]), atol=1e-12)


def test_pauli_channels():
    for name, pauli in (("bit_flip", X), ("bit_phase_flip", Y), ("phase_flip", Z)):
        ch = make_channel(name, {"probability": 0.3}, 1)
        np.testing.assert_allclose(ch.probs, [0.7, 0.3], atol=1e-15)
        np.testing.assert_array_equal(ch.ops[0], I2)
        np.testing.assert_array_equal(ch.ops[1], pauli)
    ch = make_channel("pauli", {"p1": 0.1, "p2": 0.05, "p3": 0.05}, 1)
    np.testing.assert_allclose(ch.probs, [0.8, 0.1, 0.05, 0.05], atol=1e-15)
    for got, want in zip(ch.ops, PAULI):
        np.testing.assert_array_equal(got, want)
    # a partition an ULP above 1 is accepted, its identity weight clamped to 0
    ch = make_channel("pauli", {"p1": 0.1, "p2": 0.2, "p3": 0.7 + 1e-12}, 1)
    assert ch.probs[0] == 0.0 and abs(ch.probs.sum() - 1) < 1e-12


def test_phase_damping_is_the_z_mixture_with_the_damping_weight():
    g = 0.36
    ch = make_channel("phase_damping", {"probability": g}, 1)
    q = (1 - math.sqrt(1 - g)) / 2                   # 0.1, not the raw 0.36
    np.testing.assert_allclose(ch.probs, [1 - q, q], atol=1e-15)
    np.testing.assert_array_equal(ch.ops[1], Z)
    plus = np.full((2, 2), 0.5, dtype=complex)
    out = apply(ch, plus)                            # the coherence shrinks by √(1-γ)
    assert out[0, 1] == pytest.approx(0.5 * math.sqrt(1 - g), abs=1e-12)


def test_amplitude_damping_and_reset():
    ch = make_channel("amplitude_damping", {"probability": 0.4}, 1)
    assert ch.kind == "kraus"
    want = [[[1, 0], [0, math.sqrt(0.6)]], [[0, math.sqrt(0.4)], [0, 0]]]
    np.testing.assert_allclose(ch.ops, want, atol=1e-15)
    np.testing.assert_allclose(apply(ch, np.diag([0, 1.0]).astype(complex)), np.diag([0.4, 0.6]),
                               atol=1e-12)
    zero = make_channel("amplitude_damping", {"probability": 0.0}, 1)   # the identity
    assert zero.kind == "mixed_unitary" and zero.probs.tolist() == [1.0]
    np.testing.assert_array_equal(zero.ops[0], I2)
    ch = make_channel("reset", {"p1": 0.3, "p2": 0.2}, 1)
    assert ch.kind == "kraus" and ch.ops.shape == (5, 2, 2)
    out = apply(ch, np.diag([0, 1.0]).astype(complex))   # |1>: 0.3 to |0>, the rest stays
    np.testing.assert_allclose(out, np.diag([0.3, 0.7]), atol=1e-12)
    out = apply(ch, np.diag([1.0, 0]).astype(complex))   # |0>: 0.2 to |1>
    np.testing.assert_allclose(out, np.diag([0.8, 0.2]), atol=1e-12)


def test_kraus_channel():
    ch = make_channel("kraus", {"krauses": AD_KRAUS}, 1)
    assert ch.kind == "kraus" and ch.probs is None and ch.ops.shape == (2, 2, 2)
    np.testing.assert_allclose(ch.ops[1], AD_KRAUS[1])
    two = make_channel("kraus", {"krauses": [np.kron(X, I2).tolist()]}, 2)   # lists are fine
    np.testing.assert_array_equal(two.ops[0], np.kron(X, I2))
    eight = make_channel("kraus", {"krauses": (np.eye(8),)}, 3)
    assert eight.num_qubits == 3


@pytest.mark.parametrize("krauses, k, match", [
    ((), 1, "no operators"),
    ((np.eye(2) * 0.9,), 1, "not trace preserving"),
    ((np.ones((2, 3)),), 1, "operator 0 is 2x3; Kraus operators must be square"),
    ((np.eye(2), np.eye(4)), 1, "share one dimension"),
    ((np.eye(3),), 1, "not 2\\^k"),
    ((np.eye(1),), 1, "not 2\\^k"),
    ((np.eye(16),), 4, "channel spans 4 qubits; 1..3"),
    ((np.eye(16),), 1, "spans 4 qubit\\(s\\) but decorates an op acting on 1"),
    ((np.array([[1, np.nan], [0, 1]]),), 1, "non-finite"),
    ((np.zeros(4),), 1, "must be square"),
    (([[1, 0], [0]],), 1, "not a numeric matrix")])
def test_kraus_list_errors(krauses, k, match):
    noise_err(make_channel, "kraus", {"krauses": krauses}, k, match=match)
    noise_err(check_annotation, "kraus", {"krauses": krauses}, k, match=match)


@pytest.mark.parametrize("name, args, k, match", [
    ("depolarizing", {"probability": 0.01, "bits": 1}, 2,
     "spans 1 qubit\\(s\\) but decorates an op acting on 2 qubit\\(s\\)"),
    ("depolarizing", {"probability": 0.01, "bits": 2}, 1, "spans 2 qubit"),
    ("bit_flip", {"probability": 0.1}, 2, "@noise.bit_flip spans 1 qubit"),
    ("kraus", {"krauses": AD_KRAUS}, 2, "@noise.kraus spans 1 qubit"),
    ("depolarizing", {"probability": 0.01}, 1,
     "missing argument 'bits' \\(it takes: probability, bits\\)"),
    ("depolarizing", {"bits": 1}, 1, "missing argument 'probability'"),
    ("depolarizing", {"probability": 0.01, "bits": 1.5}, 1, "whole number"),
    ("depolarizing", {"probability": 0.01, "bits": 0}, 1, "bits must be in \\[1, 10\\]"),
    ("depolarizing", {"probability": 0.01, "bits": 11}, 11, "bits must be in \\[1, 10\\]"),
    ("depolarizing", {"probability": 0.01, "bits": math.inf}, 1, "finite"),
    ("depolarizing", {"probability": 1.5, "bits": 1}, 1, "4\\^n/\\(4\\^n-1\\)"),
    ("depolarizing", {"probability": -0.1, "bits": 2}, 2, "probability must be in"),
    ("bit_flip", {"probability": 1.5}, 1, "probability must be in \\[0, 1\\] \\(got 1.5\\)"),
    ("phase_flip", {"probability": -0.1}, 1, "must be in \\[0, 1\\]"),
    ("amplitude_damping", {"probability": math.nan}, 1, "must be in \\[0, 1\\]"),
    ("bit_flip", {}, 1, "missing argument 'probability'"),
    ("bit_flip", {"probability": "x"}, 1, "must be a number"),
    ("pauli", {"p1": 0.5, "p2": 0.5, "p3": 0.5}, 1, "p1 \\+ p2 \\+ p3 must not exceed 1"),
    ("pauli", {"p1": 0.5, "p2": 0.5}, 1, "missing argument 'p3'"),
    ("reset", {"p1": 0.7, "p2": 0.7}, 1, "p1 \\+ p2 must not exceed 1"),
    ("bogus", {}, 1, "unknown noise channel '@noise.bogus'")])
def test_argument_errors(name, args, k, match):
    noise_err(make_channel, name, args, k, match=match)
    noise_err(check_annotation, name, args, k, match=match)


@pytest.mark.parametrize("bits", [MAX_BUILT_DEPOLARIZING + 1, 10])
def test_wide_depolarizing_is_built_without_its_strings(bits):
    args = {"probability": 0.01, "bits": bits}
    check_annotation("depolarizing", args, bits)       # a valid channel
    assert declared_width("depolarizing", args) == bits
    ch = make_channel("depolarizing", args, bits)
    assert (ch.name, ch.num_qubits, ch.kind) == ("depolarizing", bits, "mixed_unitary")
    assert ch.ops is None and ch.probs is None and ch.probability == 0.01
    noise_err(make_channel, "depolarizing", {"probability": 1.5, "bits": bits}, bits,
              match="probability must be in")      # the rate is still checked


def test_depolarizing_without_strings_and_its_weights():
    for k, p in ((1, 0.1), (2, 0.2), (3, 0.05)):
        args = {"probability": p, "bits": k}
        bare = make_channel("depolarizing", args, k, pauli_strings=False)
        full = make_channel("depolarizing", args, k)
        assert bare.ops is None and bare.probs is None
        assert bare.probability == full.probability == p and full.ops.shape[0] == 4 ** k
        first, each = depolarizing_weights(k, p)
        assert first == pytest.approx(1 - (4 ** k - 1) * p / 4 ** k, abs=1e-15)
        assert each == pytest.approx(p / 4 ** k, abs=1e-15)
        np.testing.assert_allclose(full.probs, [first] + [each] * (4 ** k - 1), atol=1e-15)
    assert depolarizing_weights(1, 4 / 3) == (0.0, pytest.approx(1 / 3))   # the domain's end
    other = make_channel("bit_flip", {"probability": 0.1}, 1, pauli_strings=False)
    assert other.ops.shape == (2, 2, 2) and other.probability is None
    assert noise.PAULIS.shape == (4, 2, 2) and not noise.PAULIS.flags.writeable


def test_check_annotations_adds_the_annotation_location():
    good = NoiseAnnotation("bit_flip", {"probability": 0.1}, "c.qasm:3:1")
    bad = NoiseAnnotation("depolarizing", {"probability": 0.1, "bits": 2}, "c.qasm:7:5")
    check_annotations((good,), 1)
    e = noise_err(check_annotations, (good, bad), 1, match="spans 2 qubit")
    assert e.loc == "c.qasm:7:5" and "bits=1" in e.hint
    e = noise_err(check_annotations, (NoiseAnnotation("bit_flip", {"probability": 2}),), 1,
                  match="must be in")
    assert e.loc is None
    ann = NoiseAnnotation("pauli", {"p1": 0.1, "p2": 0.0, "p3": 0.0})
    with pytest.raises(TypeError):
        ann.args["p1"] = 0.2                       # the arguments are read-only
