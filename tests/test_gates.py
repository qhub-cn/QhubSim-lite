# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gate matrices, gate modifiers and the IR dataclasses (host side: NumPy complex128).

Conventions under test: a gate matrix's index bit i is ``qubits[i]`` (LSB first), so a
controlled form's controls are the low bits; ``u`` is the OpenQASM 3 / Qiskit U; ``rz`` is
the stdgates ``diag(e^{-iλ/2}, e^{+iλ/2})``; a real ``pow`` takes the principal branch.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from qhubsim.errors import CircuitError, InternalError
from qhubsim.gates import STDGATES, adjoint, controlled, gate_matrix, param_range, power
from qhubsim.ir import Barrier, Circuit, Condition, Gate, IfElse, Measure, Reset

SQ = 1 / math.sqrt(2)
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
H = SQ * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.diag([1, 1j])
T = np.diag([1, np.exp(1j * math.pi / 4)])
TDG = np.diag([1, np.exp(-1j * math.pi / 4)])
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
Y = np.array([[0, -1j], [1j, 0]])
ECR = SQ * np.array([[0, 1, 0, 1j], [1, 0, -1j, 0], [0, 1j, 0, 1], [-1j, 0, 1, 0]])
P0 = np.diag([1, 0]).astype(complex)
P1 = np.diag([0, 1]).astype(complex)

# cx written out, and ccx and cswap as the basis permutations they are: references that do
# not go through controlled().
CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
CCX = np.eye(8, dtype=complex)[[0, 1, 2, 7, 4, 5, 6, 3]]     # |011> <-> |111>
CSWAP = np.eye(8, dtype=complex)[[0, 1, 2, 5, 4, 3, 6, 7]]   # |011> <-> |101>

THETA, PHI, LAM, GAMMA = 0.3, -0.7, 1.1, 0.45
SAMPLE_PARAMS = (THETA, PHI, LAM, GAMMA)

# The dialect's built-in gates, written out as name -> (n_params, n_qubits); n_params is
# the least count (cu also takes a 4th, the control-subspace phase γ).
REFERENCE_STDGATES = {
    "id": (0, 1), "x": (0, 1), "y": (0, 1), "z": (0, 1), "h": (0, 1),
    "s": (0, 1), "sdg": (0, 1), "t": (0, 1), "tdg": (0, 1), "sx": (0, 1), "sxdg": (0, 1),
    "cx": (0, 2), "cy": (0, 2), "cz": (0, 2), "ch": (0, 2), "swap": (0, 2), "ecr": (0, 2),
    "ccx": (0, 3), "cswap": (0, 3), "toffoli": (0, 3), "fredkin": (0, 3),
    "u": (3, 1), "U": (3, 1), "u3": (3, 1), "u2": (2, 1), "u1": (1, 1),
    "p": (1, 1), "phase": (1, 1), "rx": (1, 1), "ry": (1, 1), "rz": (1, 1),
    "cu": (3, 2), "crx": (1, 2), "cry": (1, 2), "crz": (1, 2), "cp": (1, 2),
}


def u_closed(theta: float, phi: float, lam: float) -> np.ndarray:
    """OpenQASM 3 U(θ,φ,λ), written out."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s],
                     [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]])


def ctrl_ref(u: np.ndarray, neg: tuple[bool, ...] = (False,)) -> np.ndarray:
    """The controlled form I⊗|0><0| + U⊗|1><1|, over len(neg) controls.

    Built with kron and projectors only: ``kron(U, F) + kron(I, I - F)``, where F is the
    kron of control i's projector (|0><0| when ``neg[i]``, else |1><1|) with control 0 the
    rightmost factor, i.e. index bit 0.
    """
    fire = np.ones((1, 1), dtype=complex)
    for flag in neg:
        fire = np.kron(P0 if flag else P1, fire)
    return np.kron(u, fire) + np.kron(np.eye(u.shape[0]), np.eye(fire.shape[0]) - fire)


def assert_unitary(m: np.ndarray) -> None:
    np.testing.assert_allclose(m @ m.conj().T, np.eye(m.shape[0]), atol=1e-12)


def close(a: np.ndarray, b: np.ndarray, atol: float = 1e-12) -> None:
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


# ---- the stdgate table ---------------------------------------------------------------

def test_stdgate_table_is_the_reference_one() -> None:
    assert STDGATES == REFERENCE_STDGATES


def test_param_range() -> None:
    assert param_range("cu") == (3, 4)
    assert param_range("rx") == (1, 1)
    assert param_range("h") == (0, 0)


@pytest.mark.parametrize("name", sorted(STDGATES))
def test_stdgate_unitary_and_size(name: str) -> None:
    n_params, n_qubits = STDGATES[name]
    m = gate_matrix(name, SAMPLE_PARAMS[:n_params])
    assert isinstance(m, np.ndarray)
    assert m.dtype == np.complex128
    assert m.shape == (2 ** n_qubits, 2 ** n_qubits)
    assert_unitary(m)


def test_cu_four_params_unitary() -> None:
    m = gate_matrix("cu", SAMPLE_PARAMS)
    assert m.shape == (4, 4)
    assert_unitary(m)


def test_builders_return_read_only_arrays() -> None:
    """Every matrix is sealed, so ir.Gate keeps it without a copy (ir.frozen_matrix); a
    parameterless gate has one array, a parameterised one a new array per call."""
    a = gate_matrix("h", [])
    assert gate_matrix("h", ()) is a
    assert not np.shares_memory(gate_matrix("rx", [1]), gate_matrix("rx", [1]))
    close(a, H)
    for m in (a, controlled(X, 1), controlled(X, 0), adjoint(T), adjoint(np.array([[1j]])),
              power(X, 0.5), power(X, 3), power(X, 0), power(X, -1), gate_matrix("cu", [1, 2, 3])):
        assert not m.flags.writeable
        with pytest.raises(ValueError):
            m[0, 0] = 7
    g = Gate("h", (0,), a)
    assert np.shares_memory(g.matrix, a)                 # kept, not copied
    close(gate_matrix("h", []), H)


# ---- closed forms ----------------------------------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("id", I2), ("x", X), ("y", Y), ("z", Z), ("h", H),
    ("s", S), ("sdg", S.conj()), ("t", T), ("tdg", TDG), ("sx", SX), ("sxdg", SX.conj().T),
    ("swap", SWAP), ("ecr", ECR), ("cx", CX), ("ccx", CCX), ("cswap", CSWAP),
])
def test_fixed_closed_forms(name: str, expected: np.ndarray) -> None:
    close(gate_matrix(name, []), expected)


def test_rotation_closed_forms() -> None:
    c, s = math.cos(THETA / 2), math.sin(THETA / 2)
    close(gate_matrix("rx", [THETA]), np.array([[c, -1j * s], [-1j * s, c]]))
    close(gate_matrix("ry", [THETA]), np.array([[c, -s], [s, c]]))
    # the stdgates rz: symmetric, not the engine's diag(1, e^{iλ})
    close(gate_matrix("rz", [THETA]), np.diag([np.exp(-0.5j * THETA), np.exp(0.5j * THETA)]))
    for name in ("p", "u1", "phase"):
        close(gate_matrix(name, [THETA]), np.diag([1, np.exp(1j * THETA)]))


def test_u_openqasm3_convention() -> None:
    expected = u_closed(THETA, PHI, LAM)
    for name in ("u", "U", "u3"):
        close(gate_matrix(name, [THETA, PHI, LAM]), expected)
    close(gate_matrix("u2", [PHI, LAM]), u_closed(math.pi / 2, PHI, LAM))
    # gates.hpp builds rx/ry from U: the same phase convention
    close(gate_matrix("u", [THETA, -math.pi / 2, math.pi / 2]), gate_matrix("rx", [THETA]))
    close(gate_matrix("u", [THETA, 0, 0]), gate_matrix("ry", [THETA]))
    # p = U(0, 0, λ); rz differs from it by the global phase e^{-iλ/2}
    close(gate_matrix("u", [0, 0, LAM]), gate_matrix("p", [LAM]))
    close(gate_matrix("rz", [LAM]), np.exp(-0.5j * LAM) * gate_matrix("p", [LAM]))


def test_cx_control_is_qubits0() -> None:
    cx = gate_matrix("cx", [])
    e = np.eye(4)
    # index bit i <-> qubits[i]: |q1 q0> = |01> is index 1, |11> index 3
    np.testing.assert_array_equal(cx @ e[:, 1], e[:, 3])
    np.testing.assert_array_equal(cx @ e[:, 3], e[:, 1])
    np.testing.assert_array_equal(cx @ e[:, 0], e[:, 0])
    np.testing.assert_array_equal(cx @ e[:, 2], e[:, 2])  # target set, control clear


def test_controlled_stdgates_match_the_reference_definition() -> None:
    # cy/cz/ch = controlled(base); crx/cry/cp = controlled U(θ,-π/2,π/2) / U(θ,0,0) /
    # U(0,0,λ); crz = controlled(symmetric rz); cu = controlled(e^{iγ} U).
    # Every reference is ctrl_ref of a closed form, never controlled() or gate_matrix.
    c, s = math.cos(THETA / 2), math.sin(THETA / 2)
    close(gate_matrix("cy", []), ctrl_ref(Y))
    close(gate_matrix("cz", []), ctrl_ref(Z))
    close(gate_matrix("ch", []), ctrl_ref(H))
    close(gate_matrix("crx", [THETA]), ctrl_ref(np.array([[c, -1j * s], [-1j * s, c]])))
    close(gate_matrix("cry", [THETA]), ctrl_ref(np.array([[c, -s], [s, c]])))
    close(gate_matrix("crz", [THETA]),
          ctrl_ref(np.diag([np.exp(-0.5j * THETA), np.exp(0.5j * THETA)])))
    close(gate_matrix("cp", [THETA]), ctrl_ref(np.diag([1, np.exp(1j * THETA)])))
    close(gate_matrix("cu", [THETA, PHI, LAM]), ctrl_ref(u_closed(THETA, PHI, LAM)))
    # γ multiplies the controlled block only: a phase on the control-|1> subspace
    close(gate_matrix("cu", [THETA, PHI, LAM, GAMMA]),
          ctrl_ref(np.exp(1j * GAMMA) * u_closed(THETA, PHI, LAM)))
    assert not np.allclose(gate_matrix("cu", [THETA, PHI, LAM, GAMMA]),
                           np.exp(1j * GAMMA) * ctrl_ref(u_closed(THETA, PHI, LAM)))
    # crz is ctrl @ rz, so it is not cp: they differ by a phase on the control subspace
    assert not np.allclose(gate_matrix("crz", [THETA]), gate_matrix("cp", [THETA]))
    for alias, name in (("toffoli", "ccx"), ("fredkin", "cswap")):
        close(gate_matrix(alias, []), gate_matrix(name, []))


def test_ctrl_ref_is_the_written_out_literal() -> None:
    # the reference itself, pinned on the hand-written matrices above
    np.testing.assert_array_equal(ctrl_ref(X), CX)
    np.testing.assert_array_equal(ctrl_ref(X, (False, False)), CCX)
    np.testing.assert_array_equal(ctrl_ref(SWAP), CSWAP)


# ---- modifiers -------------------------------------------------------------------------

def test_controlled_against_independent_references() -> None:
    close(controlled(X, 1), CX)
    close(controlled(X, 2), CCX)
    close(controlled(SWAP, 1), CSWAP)
    close(controlled(CX, 1), CCX)  # a new control lands below cx's own: ccx
    close(controlled(X, 0), X)
    u = u_closed(THETA, PHI, LAM)  # not symmetric: a transposed block fails
    close(controlled(u, 1), ctrl_ref(u))
    close(controlled(u, 2), ctrl_ref(u, (False, False)))
    # two-qubit blocks that change under a swap of their own qubits: their bit order
    # under the controls is checked
    for block in (ECR, np.kron(u, H)):
        assert not np.allclose(SWAP @ block @ SWAP, block)
        close(controlled(block, 1), ctrl_ref(block))
        close(controlled(block, 2), ctrl_ref(block, (False, False)))
        close(controlled(block, 2, [False, True]), ctrl_ref(block, (False, True)))


def test_negctrl_against_independent_references() -> None:
    u = u_closed(THETA, PHI, LAM)
    for neg in ((True,), (True, False), (False, True), (True, True), (True, False, True)):
        close(controlled(u, len(neg), list(neg)), ctrl_ref(u, neg))
        close(controlled(ECR, len(neg), list(neg)), ctrl_ref(ECR, neg))


def test_negctrl() -> None:
    e = np.eye(8)
    # one negative control: fires on q0 = 0, so |00> <-> |10> (index 0 <-> 2)
    nx = controlled(X, 1, [True])
    np.testing.assert_array_equal(nx @ np.eye(4)[:, 0], np.eye(4)[:, 2])
    np.testing.assert_array_equal(nx @ np.eye(4)[:, 1], np.eye(4)[:, 1])
    # mixed: q0 negative, q1 positive -> fires on q0 = 0, q1 = 1 (index 2 <-> 6)
    m = controlled(X, 2, [True, False])
    np.testing.assert_array_equal(m @ e[:, 2], e[:, 6])
    for i in (0, 1, 3, 4, 5, 7):
        np.testing.assert_array_equal(m @ e[:, i], e[:, i])
    close(controlled(X, 2, [False, False]), gate_matrix("ccx", []))
    assert_unitary(controlled(gate_matrix("u", [THETA, PHI, LAM]), 3, [True, False, True]))


def test_controlled_global_phase_is_p() -> None:
    # ctrl @ gphase(θ) = p(θ): a 1x1 "gate" under one control
    close(controlled(np.array([[np.exp(1j * THETA)]]), 1), gate_matrix("p", [THETA]))


@pytest.mark.parametrize("n_ctrl,neg", [(-1, ()), (2, (True,)), (1, (True, False))])
def test_controlled_bad_arguments(n_ctrl: int, neg: tuple[bool, ...]) -> None:
    with pytest.raises(InternalError):
        controlled(X, n_ctrl, neg)


def test_adjoint() -> None:
    close(adjoint(T), TDG)
    close(adjoint(S), gate_matrix("sdg", []))
    close(adjoint(SX), gate_matrix("sxdg", []))
    # docs/qasm3-extensions.md: inv @ u(θ, φ, λ) is u(-θ, -λ, -φ)
    close(adjoint(gate_matrix("u", [THETA, PHI, LAM])), gate_matrix("u", [-THETA, -LAM, -PHI]))


def test_power_integer() -> None:
    close(power(S, 2), Z)
    close(power(S, -2), Z)
    close(power(T, -1), TDG)
    close(power(H, 0), I2)
    close(power(H, 3), H)
    close(power(SX, 2), X)
    # an exponent within 1e-12 of an integer is that integer (repeated product, exact)
    np.testing.assert_array_equal(power(X, 1 + 1e-13), X)


def test_power_at_huge_integer_exponents() -> None:
    """Past 2^16 a gate of finite order takes the exponent modulo it (h to the 10^15 by
    squaring alone is 1.117 I); any other gate stays unitary."""
    big = 10 ** 15
    for m, order in ((H, 2), (X, 2), (gate_matrix("h", []), 2), (S, 4), (SX, 4), (T, 8),
                     (ECR, 2), (CX, 2), (SWAP, 2), (CCX, 2), (-1j * X, 4)):
        for k in (big, big + 1, -big - 3, (1 << 16) + 1):
            close(power(m, k), power(m, k % order))
            close(power(m, float(k)), power(m, k % order))
    u = gate_matrix("u", [THETA, PHI, LAM])      # no finite order
    for k in (big, -big, (1 << 40) + 7):
        assert_unitary(power(u, k))
    close(power(u, (1 << 16) + 5), np.linalg.matrix_power(u, (1 << 16) + 5), atol=1e-9)


@pytest.mark.parametrize("name,order", [
    ("id", 1), ("x", 2), ("y", 2), ("z", 2), ("h", 2), ("cx", 2), ("cy", 2), ("cz", 2),
    ("ch", 2), ("swap", 2), ("ecr", 2), ("ccx", 2), ("cswap", 2), ("s", 4), ("sdg", 4),
    ("sx", 4), ("sxdg", 4), ("t", 8), ("tdg", 8),
])
def test_every_built_in_of_finite_order_still_reduces(name: str, order: int) -> None:
    """The rounding-level order bound still finds every built-in of finite order, so its
    huge powers stay exact (h to the 10^15 by squaring alone is 1.117 I): each is checked
    against its closed form, I, the gate or its adjoint, not against another power()."""
    from qhubsim.gates import _finite_order

    m = gate_matrix(name, [])
    assert _finite_order(m) == order
    big = 1 << 40                                     # a multiple of every order here
    eye, dg = np.eye(m.shape[0]), m.conj().T
    for k, want in ((big, eye), (big + 1, m), (big - 1, dg), (-big, eye), (-big - 1, dg),
                    (-big + 1, m)):
        close(power(m, k), want)


@pytest.mark.parametrize("order", range(1, 25))
def test_every_order_up_to_24_is_found_at_one_and_two_nonzeros_a_row(order: int) -> None:
    """p(2 pi / k) (one nonzero a row, where the bound is tightest) and ry(4 pi / k) (two)
    are of order k, and each is found: k 2^35 + 1 of either is the gate, k 2^35 - 1 its
    adjoint."""
    from qhubsim.gates import _finite_order

    k = order << 35
    for m in (gate_matrix("p", [2 * math.pi / order]),
              gate_matrix("ry", [4 * math.pi / order])):
        assert _finite_order(m) == order
        close(power(m, k + 1), m)
        close(power(m, k - 1), m.conj().T)


def test_a_gate_merely_close_to_a_finite_order_is_not_snapped() -> None:
    """U(1e-12, 0, 0) is 5e-13 from I. A 1e-12 order bound took it as order 1, so
    pow(2^40) of it was I (P(1) = 0); it is ry(2^40 * 1e-12) = ry(1.0995...), P(1) = 0.273."""
    from qhubsim.gates import _finite_order

    k = 1 << 40
    near_i = gate_matrix("U", [1e-12, 0, 0])
    assert _finite_order(near_i) == 0
    got = power(near_i, k)
    close(got, gate_matrix("ry", [k * 1e-12]), atol=1e-9)
    assert abs(abs(got[1, 0]) ** 2 - math.sin(k * 1e-12 / 2) ** 2) < 1e-9
    assert 0.27 < abs(got[1, 0]) ** 2 < 0.28
    # 1e-12 from t (order 8): its 2^40-th power is p(2^40 * 1e-12) up to the float t's own
    # rounding times 2^40 (about 2.4e-4 in the phase), not I
    near_t = gate_matrix("p", [math.pi / 4 + 1e-12])
    assert _finite_order(near_t) == 0
    got = power(near_t, k)
    assert float(np.abs(got - I2).max()) > 0.5
    close(got, gate_matrix("p", [k * 1e-12]), atol=1e-3)
    assert_unitary(got)
    # a near miss at the smallest width: U(1e-14, 0, 0) is 5e-15 (22 eps) from I, about 3
    # times the bound at n = 1 (2 (w + 1 + L) eps, w = 2 nonzeros a row, L = 1 factor);
    # 2^50 of it is ry(11.26)
    k = 1 << 50
    near_i = gate_matrix("U", [1e-14, 0, 0])
    assert _finite_order(near_i) == 0
    close(power(near_i, k), gate_matrix("ry", [k * 1e-14]), atol=1e-9)


@pytest.mark.parametrize("n_ctrl,theta,k", [
    (8, 4e-13, 1 << 40),    # 2e-13 from I; 2 n dim eps at dim 512 is 2.3e-13
    (5, 2e-14, 1 << 46),    # 1e-14 from I; 2 n dim eps at dim 64 is 2.8e-14
])
def test_a_wide_controlled_gate_merely_close_to_i_is_not_snapped(n_ctrl: int, theta: float,
                                                                 k: int) -> None:
    """A controlled gate's products round as its 2x2 block's do, at any width: the order
    bound scales with the nonzeros of a row or column (2 here), not with the dimension, under
    which these were taken as order 1 and their huge powers came out I."""
    from qhubsim.gates import _finite_order

    neg = (True,) * n_ctrl
    m = controlled(gate_matrix("U", [theta, 0, 0]), n_ctrl, neg)
    assert _finite_order(m) == 0
    got = power(m, k)
    close(got, ctrl_ref(gate_matrix("ry", [k * theta]), neg), atol=1e-9)
    assert abs(got[1 << n_ctrl, 0]) ** 2 > 0.04         # P(target = 1): 0.048, 0.42


def test_a_huge_power_of_a_ten_qubit_near_identity_gate_through_the_parser() -> None:
    """negctrl(9) @ U(8e-13, 0, 0) is 4e-13 from I, within the former 2 n dim eps = 4.5e-13
    at dim 1024, so pow(2^40) of it was I and P(q[9] = 1) = 0. It is controlled-ry(2^40 *
    8e-13 = 0.8796): P = sin^2(0.4398) = 0.181."""
    from qhubsim import simulate
    from qhubsim.gates import _finite_order

    neg = (True,) * 9
    assert _finite_order(controlled(gate_matrix("U", [8e-13, 0, 0]), 9, neg)) == 0
    qs = ", ".join(f"q[{i}]" for i in range(10))
    res = simulate(f"OPENQASM 3.0;\nqubit[10] q;\npow(1099511627776) @ negctrl(9) @ "
                   f"U(8e-13, 0, 0) {qs};\n", method="statevector", device="cpu",
                   precision="double", return_statevector=True, shots=10)
    p1 = abs(complex(res.statevector[1 << 9])) ** 2
    assert abs(p1 - math.sin(1099511627776 * 8e-13 / 2) ** 2) < 1e-9, p1
    assert 0.18 < p1 < 0.19


@pytest.mark.parametrize("name,order,n_ctrl,neg", [
    ("h", 2, 9, False), ("t", 8, 9, True), ("sx", 4, 8, False), ("ecr", 2, 8, True),
    ("sdg", 4, 9, None),
])
def test_a_wide_controlled_gate_of_finite_order_still_reduces(name: str, order: int,
                                                              n_ctrl: int,
                                                              neg: bool | None) -> None:
    """The bound still finds the order of a controlled gate of up to 10 qubits (its residue
    is its block's: h^2 1 eps, t^8 3 eps), so its huge powers stay exact; the controls
    positive, negative, or alternating (None)."""
    from qhubsim.gates import _finite_order

    flags = tuple(i % 2 == 0 for i in range(n_ctrl)) if neg is None else (neg,) * n_ctrl
    block = gate_matrix(name, [])
    m = controlled(block, n_ctrl, flags)
    assert _finite_order(m) == order
    big = 1 << 40                                     # a multiple of every order here
    for k, want in ((big, np.eye(m.shape[0])), (big + 1, ctrl_ref(block, flags)),
                    (big - 1, ctrl_ref(block.conj().T, flags)),
                    (-big - 1, ctrl_ref(block.conj().T, flags))):
        close(power(m, k), want)


def test_a_dense_composed_gate_of_finite_order_still_reduces() -> None:
    """A composed body is dense (h on each of 10 qubits: every entry nonzero), and the bound
    scales with its 1024 nonzeros a row as its products' rounding does: order 2 is found."""
    from qhubsim.gates import _finite_order
    from qhubsim.qasm3 import parse

    names = [f"r{i}" for i in range(10)]
    src = ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
           f"gate hh {', '.join(names)} {{ {' '.join(f'h {n};' for n in names)} }}\n"
           "qubit[10] q;\n"
           f"pow(1099511627777) @ hh {', '.join(f'q[{i}]' for i in range(10))};\n")
    (g,) = parse(src).ops
    h10 = np.ones((1, 1), dtype=complex)
    for _ in range(10):
        h10 = np.kron(H, h10)
    assert _finite_order(h10) == 2
    close(g.matrix, h10)
    (composed,) = parse(src.replace("pow(1099511627777) @ ", "inv @ inv @ ")).ops
    close(composed.matrix, h10)
    assert _finite_order(composed.matrix, 10) == 2      # the parser's own matrix, 10 factors


# ---- composed bodies: the factor count ----------------------------------------------------

_HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
_K50 = 1 << 50
_T32 = "gate g a { " + "t a; " * 32 + "}\n"                        # t^32 = I, 32 factors
_CP32 = "gate g a, b, c { " + "cp(pi/4) a, c; " * 32 + "}\n"     # cp(8 pi) = I


def _p_one(src: str, nq: int, qubit: int) -> float:
    """P(qubit = 1) of the double-precision state vector of ``src`` (after _HEAD)."""
    from qhubsim import simulate

    res = simulate(_HEAD + src, method="statevector", device="cpu", precision="double",
                   return_statevector=True, shots=10)
    sv = np.asarray(res.statevector)
    assert sv.shape == (1 << nq,)
    return float(sum(abs(sv[i]) ** 2 for i in range(1 << nq) if (i >> qubit) & 1))


@pytest.mark.parametrize("mods", ["", "inv @ ", "pow(2) @ "])
def test_a_composed_body_of_finite_order_is_found_past_its_own_rounding(mods: str) -> None:
    """32 t in a body are I, but the composed matrix carries 32 roundings of t's phase
    (e^{i fl(pi)/4} is 7.9e-17 short of pi/4 each time): 2.5e-15, 11 eps from I. A bound
    without the body's factor count (4 n eps at one nonzero a row) found no order, and
    pow(2^50) made the 2.5e-15 a phase of 2.8 rad: P(1) = 0.97 between two h, where it is
    0. inv keeps the count (it moves entries exactly); pow(2) of it doubles it."""
    src = _T32 + f"qubit[1] q;\nh q[0];\npow({_K50}) @ {mods}g q[0];\nh q[0];\n"
    assert _p_one(src, 1, 0) < 1e-20


@pytest.mark.parametrize("mods,ctrl", [("", ""), ("negctrl @ ", "q[3], ")])
def test_a_composed_three_qubit_body_of_finite_order_is_found(mods: str, ctrl: str) -> None:
    """32 cp(pi/4) a, c in a 3-qubit body are cp(8 pi) = I, 11 eps from I by the same
    rounding; the former bound (4 n eps: the body is diagonal) found no order, so with x on
    q[0] and h on q[2] around the pow, P(q[2] = 1) was 0.97 where it is 0. A control keeps
    the count (it embeds the matrix exactly)."""
    src = _CP32 + (f"qubit[4] q;\nx q[0];\nh q[2];\npow({_K50}) @ {mods}g {ctrl}q[0], q[1], "
                   "q[2];\nh q[2];\n")
    assert _p_one(src, 4, 2) < 1e-20


def test_a_near_miss_inside_a_composed_body_is_not_snapped() -> None:
    """The count widens the bound by the body's own rounding only: 32 t and U(1e-12, 0, 0)
    in one body (33 factors) is 5e-13, 2252 eps, from I, far past 2 (w + 1 + 33) eps at
    n = 1, so pow(2^40) of it is ry(1.0995): P(1) = 0.273 (the 32 t's 2.5e-15 move it by
    about 1e-5), not the 0 of a snap to I."""
    k = 1 << 40
    src = ("gate g a { " + "t a; " * 32 + "U(1e-12, 0, 0) a; }\n"
           f"qubit[1] q;\npow({k}) @ g q[0];\n")
    p1 = _p_one(src, 1, 0)
    assert abs(p1 - math.sin(k * 1e-12 / 2) ** 2) < 1e-3, p1


@pytest.mark.parametrize("exact", ["cx a, b; ", "y a; "])
def test_exact_gates_in_a_body_are_no_rounded_factors(exact: str) -> None:
    """A gate whose entries are all 0, ±1 or ±i multiplies exactly, so it adds nothing to a
    body's factor count. 1200 cx (or y, its i entries) compose to I exactly, so the body
    with U(1e-12, 0, 0) on b is I x U(1e-12, 0, 0), 5e-13 from I. Counted as 1201 factors,
    the bound at n = 1 was 2 (2 + 1 + 1201) eps = 5.3e-13 and pow(2^40) of it was snapped to
    I (P(q[1] = 1) = 0); it is ry(2^40 * 1e-12) = ry(1.0995) on q[1], P = 0.273."""
    k = 1 << 40
    src = ("gate g a, b { " + exact * 1200 + "U(1e-12, 0, 0) b; }\n"
           f"qubit[2] q;\npow({k}) @ g q[0], q[1];\n")
    p1 = _p_one(src, 2, 1)
    assert abs(p1 - math.sin(k * 1e-12 / 2) ** 2) < 1e-6, p1
    from qhubsim.gates import exact_factor

    assert exact_factor(gate_matrix(exact.split()[0], []))
    assert not exact_factor(gate_matrix("U", [1e-12, 0, 0]))
    assert not exact_factor(gate_matrix("h", []))


def test_equal_matrices_of_different_provenance_keep_their_own_answers() -> None:
    """The factor count travels with the call (the memo keeps it per gate and parameters),
    not with the matrix's content. U(0, 0, l) with l the composed phase of 32 t has the
    body's matrix to rounding, but it is one factor and 11 eps from I, a gate of its own:
    pow(2^50) of it is p(2^50 l), while the body's is I, in the same circuit."""
    from qhubsim.qasm3 import parse

    (body,) = parse(_HEAD + _T32 + "qubit[1] q;\ninv @ inv @ g q[0];\n").ops
    lam = float(np.angle(body.matrix[1, 1]))
    assert 2e-15 < -lam < 3e-15, lam            # 32 x 7.9e-17 = 2.5e-15, 11 eps: past 6 eps
    single = gate_matrix("U", [0, 0, lam])
    assert float(np.abs(single - body.matrix).max()) < 1e-14
    src = _T32 + (f"qubit[2] q;\nh q[0];\nh q[1];\npow({_K50}) @ U(0, 0, {lam!r}) q[0];\n"
                  f"pow({_K50}) @ g q[1];\nh q[0];\nh q[1];\n")
    assert abs(_p_one(src, 2, 0) - math.sin(_K50 * lam / 2) ** 2) < 1e-6
    assert _p_one(src, 2, 1) < 1e-20


def test_a_huge_power_of_a_near_identity_gate_through_the_parser() -> None:
    from qhubsim import simulate

    res = simulate("OPENQASM 3.0;\nqubit[1] q;\npow(1099511627776) @ U(1e-12, 0, 0) q[0];\n",
                   method="statevector", device="cpu", precision="double",
                   return_statevector=True, shots=10)
    p1 = abs(complex(res.statevector[1])) ** 2
    assert abs(p1 - math.sin(1099511627776 * 1e-12 / 2) ** 2) < 1e-9, p1


def test_power_real_principal_branch() -> None:
    # the eigenvalue -1 has square root +i: pow(0.5) @ x is sx, pow(0.5) @ z is s
    close(power(X, 0.5), SX)
    close(power(Z, 0.5), S)
    close(power(gate_matrix("rx", [THETA]), 0.5), gate_matrix("rx", [THETA / 2]))
    ccx = gate_matrix("ccx", [])
    r = power(ccx, 0.5)  # degenerate eigenvalues
    assert_unitary(r)
    close(r @ r, ccx)
    q = power(gate_matrix("u", [THETA, PHI, LAM]), 1 / 3)
    close(q @ q @ q, gate_matrix("u", [THETA, PHI, LAM]))


# ---- errors ----------------------------------------------------------------------------

def test_unknown_gate() -> None:
    with pytest.raises(CircuitError) as ei:
        gate_matrix("foo", [])
    assert ei.value.code == "CIRCUIT_UNKNOWN_IDENTIFIER"
    assert "foo" in ei.value.reason


@pytest.mark.parametrize("name,params", [
    ("rx", []), ("h", [0.1]), ("u", [1.0, 2.0]), ("cu", [1.0, 2.0]), ("cu", [1, 2, 3, 4, 5]),
])
def test_wrong_param_count(name: str, params: list[float]) -> None:
    with pytest.raises(CircuitError) as ei:
        gate_matrix(name, params)
    assert ei.value.code == "CIRCUIT_ARITY"


def test_param_range_unknown_gate() -> None:
    with pytest.raises(CircuitError) as ei:
        param_range("foo")
    assert ei.value.code == "CIRCUIT_UNKNOWN_IDENTIFIER"


@pytest.mark.parametrize("p", [math.nan, math.inf, -math.inf])
def test_power_non_finite_exponent(p: float) -> None:
    with pytest.raises(CircuitError) as ei:
        power(X, p)
    assert ei.value.code == "CIRCUIT_EXPRESSION"


# ---- IR --------------------------------------------------------------------------------

def g(name: str, *qubits: int, noise: tuple = ()) -> Gate:
    return Gate(name, qubits, gate_matrix(name, []), noise)


def test_terminal_measures_are_static() -> None:
    c = Circuit(2, 2, (g("h", 0), g("cx", 0, 1), Measure(0, 0), Measure(1, 1)))
    assert not c.is_dynamic


def test_measure_then_gate_is_dynamic() -> None:
    assert Circuit(1, 1, (g("h", 0), Measure(0, 0), g("x", 0))).is_dynamic
    assert Circuit(2, 1, (Measure(0, 0), g("cx", 1, 0))).is_dynamic  # as either operand


def test_measure_then_other_qubit_or_barrier_is_static() -> None:
    assert not Circuit(2, 1, (Measure(0, 0), g("x", 1))).is_dynamic
    assert not Circuit(2, 2, (Measure(0, 0), Barrier((0, 1)), Measure(1, 1))).is_dynamic


def test_remeasure_reset_and_if_are_dynamic() -> None:
    assert Circuit(1, 2, (Measure(0, 0), Measure(0, 1))).is_dynamic
    assert Circuit(1, 1, (Reset(0), Measure(0, 0))).is_dynamic
    cond = Condition("==", (0,), 1)
    assert Circuit(2, 1, (Measure(0, 0), IfElse(cond, (g("x", 1),), ()))).is_dynamic


def test_has_noise() -> None:
    noise = (object(),)  # an annotation; its type is noise.py's
    assert not Circuit(1, 1, (g("h", 0), Measure(0, 0))).has_noise
    assert Circuit(1, 1, (g("h", 0, noise=noise), Measure(0, 0))).has_noise
    assert Circuit(1, 1, (g("h", 0), Measure(0, 0, noise))).has_noise
    nested = IfElse(Condition("==", (0,), 1), (),
                    (IfElse(Condition("!=", (0,), 0), (g("x", 0, noise=noise),), ()),))
    assert Circuit(1, 1, (Measure(0, 0), nested)).has_noise
    assert not Circuit(1, 1, (Measure(0, 0), IfElse(Condition("==", (0,), 1),
                                                    (g("x", 0),), ()))).has_noise


def test_gate_is_frozen_and_array_safe() -> None:
    a, b = g("h", 0), g("h", 0)
    assert a != b  # identity equality: comparing never touches the matrix
    assert len({a, b, Circuit(1, 0, (a,))}) == 3  # hashable
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.name = "x"  # type: ignore[misc]


def test_validate_hashes_a_shared_matrix_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hand-built circuit of many gates sharing one read-only array: the array's content
    is hashed (and probed) once, not on every gate (a 2^10-qubit-wide matrix is 16 MiB per
    hash); a distinct array of equal content is hashed but not probed again; another view
    of the same buffer (its transpose) is content of its own and is probed."""
    import qhubsim.validate as validate_mod
    from qhubsim.validate import validate

    hashed: list[int] = []
    probed: list[int] = []
    real_key, real_probes = validate_mod._content_key, validate_mod._probes
    monkeypatch.setattr(validate_mod, "_content_key",
                        lambda m: hashed.append(m.shape[0]) or real_key(m))
    monkeypatch.setattr(validate_mod, "_probes",
                        lambda dim: probed.append(dim) or real_probes(dim))
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64)))
    wide = np.ascontiguousarray(q)
    wide.flags.writeable = False
    ops = [Gate("w", tuple(range(6)), wide) for _ in range(200)]
    ops += [Gate("w", tuple(range(6)), wide.copy()), Gate("wt", tuple(range(6)), wide.T),
            Measure(0, 0)]
    validate(Circuit(6, 1, ops))
    assert hashed == [64, 64, 64] and probed == [64, 64]
    bad = np.eye(2, dtype=complex) * 1.1
    bad.flags.writeable = False
    with pytest.raises(CircuitError) as ei:
        validate(Circuit(1, 1, [Gate("b", (0,), bad), Gate("b", (0,), bad), Measure(0, 0)]))
    assert ei.value.code == "CIRCUIT_GATE_DEFINITION"


def test_fields_are_normalised() -> None:
    gate = Gate("cx", [0, 1], [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    assert gate.qubits == (0, 1)
    assert isinstance(gate.matrix, np.ndarray) and gate.matrix.dtype == np.complex128
    assert gate.noise == ()
    c = Circuit(2, 0, [gate])
    assert c.ops == (gate,) and c.global_phase == 0.0
    cond = Condition("<=", [0, 1], 2)
    assert cond.bits == (0, 1)
    assert cond == Condition("<=", (0, 1), 2)  # value equality where no array is held
    assert Barrier([0, 1]) == Barrier((0, 1)) and Reset(0) == Reset(0)
    branch = IfElse(cond, [gate], [])
    assert branch.then_ops == (gate,) and branch.else_ops == ()


def test_gate_matrix_must_fit_its_qubits() -> None:
    """A hand-built gate's matrix of the wrong shape, or not of numbers: a CircuitError."""
    for matrix in (gate_matrix("cx", []), np.ones((2, 3)), np.eye(2)[None]):
        with pytest.raises(CircuitError) as ei:
            Gate("bad", (0,), matrix)
        assert ei.value.code == "CIRCUIT_ARITY" and "2x2" in ei.value.reason
    for matrix in ("h", [[object(), 0], [0, 1]]):
        with pytest.raises(CircuitError) as ei:
            Gate("bad", (0,), matrix)
        assert ei.value.code == "CIRCUIT_GATE_DEFINITION"


def test_condition_relation_checked() -> None:
    for rel in ("==", "!=", "<", "<=", ">", ">="):
        Condition(rel, (0,), 0)
    with pytest.raises(InternalError):
        Condition("=", (0,), 1)


def test_a_parameter_that_is_not_a_number_is_a_circuit_error():
    for bad in (["a"], [None], [1j]):
        with pytest.raises(CircuitError) as ei:
            gate_matrix("rx", bad)
        assert ei.value.code == "CIRCUIT_EXPRESSION"
