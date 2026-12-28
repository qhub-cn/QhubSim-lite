# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stdgate matrices and the gate modifiers ``ctrl`` / ``negctrl`` / ``inv`` / ``pow``.

Host side, NumPy complex128; every public function that returns a matrix returns a
read-only array, which ``qhubsim.ir.Gate`` keeps without a copy. The array is new, except
that ``gate_matrix`` returns one shared array per parameterless gate.

Conventions:

* Index bit i of a gate matrix is the gate's operand ``qubits[i]`` (LSB first). A
  controlled gate lists its controls first, so they are the low bits: ``cx`` with control
  ``qubits[0]`` maps |q1 q0> = |01> to |11>.
* ``u`` (also spelled ``U`` and ``u3``) is the OpenQASM 3 / Qiskit U:

      U(θ, φ, λ) = [[cos(θ/2),          -e^{iλ} sin(θ/2)],
                    [e^{iφ} sin(θ/2),  e^{i(φ+λ)} cos(θ/2)]]

  with ``rx(θ) = U(θ, -π/2, π/2)``, ``ry(θ) = U(θ, 0, 0)``, ``u2(φ, λ) = U(π/2, φ, λ)`` and
  ``p = u1 = phase = U(0, 0, λ) = diag(1, e^{iλ})``.
* ``rz(λ)`` is the stdgates ``diag(e^{-iλ/2}, e^{+iλ/2})`` wherever it appears: alone, in a
  gate body or under a modifier, so ``ctrl @ rz`` equals ``crz`` (which is not ``cp``).
* ``cu(θ, φ, λ[, γ])`` is ``ctrl @ (e^{iγ} U(θ, φ, λ))``; ``cp``, ``crx``, ``cry``, ``crz``,
  ``cy``, ``cz``, ``ch`` are ``ctrl @`` their one-qubit gate, ``ccx`` (``toffoli``) is
  ``ctrl(2) @ x`` and ``cswap`` (``fredkin``) ``ctrl @ swap``.

The modifiers act on matrices only. The name-aware rules of ``docs/qasm3.md``
(``pow(k) @ rx(t)`` is ``rx(k·t)`` for any real k, ``pow(k) @ s`` is ``p(k·π/2)``, which differ
from the principal matrix power once an eigenphase crosses the branch cut) belong to the
parser, which knows the gate's name and angles.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from types import MappingProxyType

import numpy as np

from qhubsim.errors import CircuitError, InternalError

STDGATES: Mapping[str, tuple[int, int]] = MappingProxyType({
    # fixed
    "id": (0, 1), "x": (0, 1), "y": (0, 1), "z": (0, 1), "h": (0, 1),
    "s": (0, 1), "sdg": (0, 1), "t": (0, 1), "tdg": (0, 1), "sx": (0, 1), "sxdg": (0, 1),
    "cx": (0, 2), "cy": (0, 2), "cz": (0, 2), "ch": (0, 2), "swap": (0, 2), "ecr": (0, 2),
    "ccx": (0, 3), "cswap": (0, 3), "toffoli": (0, 3), "fredkin": (0, 3),
    # parameterised
    "u": (3, 1), "U": (3, 1), "u3": (3, 1), "u2": (2, 1), "u1": (1, 1),
    "p": (1, 1), "phase": (1, 1), "rx": (1, 1), "ry": (1, 1), "rz": (1, 1),
    "cu": (3, 2), "crx": (1, 2), "cry": (1, 2), "crz": (1, 2), "cp": (1, 2),
})
"""Read-only map from every built-in gate name to ``(n_params, n_qubits)``.

``n_params`` is the least parameter count; ``param_range`` gives the accepted range
(``cu`` takes 3 or 4). The names, by ``(n_params, n_qubits)``:

* ``(0, 1)`` ``id x y z h s sdg t tdg sx sxdg``; ``(0, 2)`` ``cx cy cz ch swap ecr``;
  ``(0, 3)`` ``ccx toffoli cswap fredkin``;
* ``(1, 1)`` ``p phase u1 rx ry rz``; ``(2, 1)`` ``u2``; ``(3, 1)`` ``u U u3``
  (``U`` is OpenQASM 3's built-in spelling of ``u``);
* ``(1, 2)`` ``cp crx cry crz``; ``(3, 2)`` ``cu``.
"""

_MAX_PARAMS: dict[str, int] = {"cu": 4}  # most parameters of a gate with an optional one

_INTEGRAL_TOL = 1e-12   # an exponent this close to an integer is that integer
_BRANCH_TOL = 1e-12     # an eigenphase this close to -π is read as +π
_SQUARING_MAX = 1 << 16  # integral exponents up to this: plain repeated squaring
_ORDER_MAX = 24          # the finite orders power() looks for past _SQUARING_MAX
# u^n within _ORDER_ULPS * n * (w + 1 + L) * eps of I (largest entry) makes n u's order:
# rounding level, not a closeness.
# * w + 1, the products: w is the most nonzero entries in a row or column of u. An entry of a
#   product with u sums at most w nonzero terms of unit rows and columns and the complex
#   multiply rounds once more; an exact zero adds nothing, so a controlled 1-qubit gate
#   rounds as its 2x2 block (w = 2) at any width, a dense composed body as w = dim.
# * L, u itself: the number of rounded factors u was composed of (a built-in 1, a body of
#   32 t 32; power_with_factors). A factor whose entries are all 0, ±1 or ±i (x, y, z, cx,
#   swap, ccx, s; exact_factor) multiplies exactly and is not counted: a body of 1200 cx and
#   U(1e-12, 0, 0) has L = 1. A matrix of L factors is only known to about L eps, so a
#   deviation from finite order below that cannot be told from rounding, and taking the
#   order is the best estimate; above it u is not snapped. The rounding of a body can add
#   up: e^{i fl(pi)/4} is 7.9e-17 short of pi/4 in every t, so 32 t compose to 11 eps from I.
# Measured residues: h^2 1 eps, t^8 3 eps, s^4 and sx^4 0. The former bounds missed or
# snapped: an absolute 1e-12 snapped U(1e-12, 0, 0), 5e-13 from I, to I; 2 n dim eps
# (4.5e-13 at dim 1024) snapped negctrl(9) @ U(8e-13, 0, 0), 4e-13 from I; 2 n (w + 1) eps
# (4 n eps: the body is diagonal) found no order in a body of 32 t, I.
_ORDER_ULPS = 2
_EPS = float(np.finfo(np.float64).eps)
_FACTORS_MAX = 1 << 52   # L eps = 1: a matrix of more factors is known to no digit


def param_range(name: str) -> tuple[int, int]:
    """The least and greatest parameter count gate ``name`` accepts.

    Args:
        name: The gate name, as spelled in the source.

    Returns:
        ``(least, greatest)``; the two are equal except for ``cu``, which takes 3 or 4.

    Raises:
        CircuitError: If ``name`` is not a stdgate (``CIRCUIT_UNKNOWN_IDENTIFIER``).
    """
    info = STDGATES.get(name)
    if info is None:
        raise CircuitError("CIRCUIT_UNKNOWN_IDENTIFIER", f"unknown gate {name!r}")
    lo = info[0]
    return lo, _MAX_PARAMS.get(name, lo)


# ---- the matrices -----------------------------------------------------------------------

def _sealed(a: np.ndarray) -> np.ndarray:
    """Make ``a``, a new array no one else holds, read-only.

    Args:
        a: The array; its ``writeable`` flag is cleared in place.

    Returns:
        ``a`` itself.
    """
    a.flags.writeable = False
    return a


def _m(rows: list[list[complex]]) -> np.ndarray:
    """Build a matrix from its rows.

    Args:
        rows: The entries, one list per row.

    Returns:
        A new writable complex128 array.
    """
    return np.array(rows, dtype=np.complex128)


def _x() -> np.ndarray:
    """The Pauli X matrix.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[0, 1], [1, 0]])


def _y() -> np.ndarray:
    """The Pauli Y matrix.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[0, -1j], [1j, 0]])


def _z() -> np.ndarray:
    """The Pauli Z matrix.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[1, 0], [0, -1]])


def _h() -> np.ndarray:
    """The Hadamard matrix.

    Returns:
        A new writable 2x2 complex128 array.
    """
    s = math.sqrt(0.5)
    return _m([[s, s], [s, -s]])


def _diag1(phase: complex) -> np.ndarray:
    """The one-qubit phase gate ``diag(1, phase)``.

    Args:
        phase: The factor on |1>.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[1, 0], [0, phase]])


def _sx() -> np.ndarray:
    """The ``sx`` matrix, the square root of X.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])


def _sxdg() -> np.ndarray:
    """The ``sxdg`` matrix, the inverse of ``sx``.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]])


def _swap() -> np.ndarray:
    """The two-qubit swap matrix.

    Returns:
        A new writable 4x4 complex128 array.
    """
    return _m([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def _ecr() -> np.ndarray:
    """The echoed cross-resonance gate.

    The matrix of Qiskit's ``ECRGate().to_matrix()``.

    Returns:
        A new writable 4x4 complex128 array.
    """
    s, si = math.sqrt(0.5), 1j * math.sqrt(0.5)
    return _m([[0, s, 0, si], [s, 0, -si, 0], [0, si, 0, s], [-si, 0, s, 0]])


def _u(theta: float, phi: float, lam: float) -> np.ndarray:
    """The OpenQASM 3 / Qiskit ``U(θ, φ, λ)`` of the module docstring.

    Args:
        theta: θ, radians.
        phi: φ, radians.
        lam: λ, radians.

    Returns:
        A new writable 2x2 complex128 array.
    """
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return _m([[c, -cmath.exp(1j * lam) * s],
               [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c]])


def _rx(theta: float) -> np.ndarray:
    """The X rotation ``rx(θ) = U(θ, -π/2, π/2)``, written with exact zeros.

    Args:
        theta: The rotation angle, radians.

    Returns:
        A new writable 2x2 complex128 array.
    """
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return _m([[c, -1j * s], [-1j * s, c]])


def _ry(theta: float) -> np.ndarray:
    """The Y rotation ``ry(θ) = U(θ, 0, 0)``.

    Args:
        theta: The rotation angle, radians.

    Returns:
        A new writable 2x2 complex128 array.
    """
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return _m([[c, -s], [s, c]])


def _rz(lam: float) -> np.ndarray:
    """The stdgates Z rotation ``diag(e^{-iλ/2}, e^{+iλ/2})`` (module docstring).

    Args:
        lam: The rotation angle λ, radians.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _m([[cmath.exp(-0.5j * lam), 0], [0, cmath.exp(0.5j * lam)]])


def _p(lam: float) -> np.ndarray:
    """The phase gate ``p(λ) = U(0, 0, λ) = diag(1, e^{iλ})``.

    Args:
        lam: The phase λ, radians.

    Returns:
        A new writable 2x2 complex128 array.
    """
    return _diag1(cmath.exp(1j * lam))


def _cu(p: list[float]) -> np.ndarray:
    """The ``cu`` stdgate, ``ctrl @ (e^{iγ} U(θ, φ, λ))``.

    Args:
        p: ``[θ, φ, λ]`` or ``[θ, φ, λ, γ]``, radians; γ defaults to 0.

    Returns:
        A new read-only 4x4 complex128 array, the control on index bit 0.
    """
    block = _u(p[0], p[1], p[2])
    if len(p) == 4:
        block *= cmath.exp(1j * p[3])
    return controlled(block, 1)


_BUILDERS: dict[str, Callable[[list[float]], np.ndarray]] = {
    "id": lambda p: np.eye(2, dtype=np.complex128),
    "x": lambda p: _x(),
    "y": lambda p: _y(),
    "z": lambda p: _z(),
    "h": lambda p: _h(),
    "s": lambda p: _diag1(1j),
    "sdg": lambda p: _diag1(-1j),
    "t": lambda p: _diag1(cmath.exp(0.25j * math.pi)),
    "tdg": lambda p: _diag1(cmath.exp(-0.25j * math.pi)),
    "sx": lambda p: _sx(),
    "sxdg": lambda p: _sxdg(),
    "cx": lambda p: controlled(_x(), 1),
    "cy": lambda p: controlled(_y(), 1),
    "cz": lambda p: controlled(_z(), 1),
    "ch": lambda p: controlled(_h(), 1),
    "swap": lambda p: _swap(),
    "ecr": lambda p: _ecr(),
    "ccx": lambda p: controlled(_x(), 2),
    "toffoli": lambda p: controlled(_x(), 2),
    "cswap": lambda p: controlled(_swap(), 1),
    "fredkin": lambda p: controlled(_swap(), 1),
    "u": lambda p: _u(p[0], p[1], p[2]),
    "U": lambda p: _u(p[0], p[1], p[2]),
    "u3": lambda p: _u(p[0], p[1], p[2]),
    "u2": lambda p: _u(math.pi / 2, p[0], p[1]),
    "u1": lambda p: _p(p[0]),
    "p": lambda p: _p(p[0]),
    "phase": lambda p: _p(p[0]),
    "rx": lambda p: _rx(p[0]),
    "ry": lambda p: _ry(p[0]),
    "rz": lambda p: _rz(p[0]),
    "cu": _cu,
    "crx": lambda p: controlled(_rx(p[0]), 1),
    "cry": lambda p: controlled(_ry(p[0]), 1),
    "crz": lambda p: controlled(_rz(p[0]), 1),
    "cp": lambda p: controlled(_p(p[0]), 1),
}  # one entry per STDGATES row (tests/test_gates.py builds every one)


@cache
def _fixed_matrix(name: str) -> np.ndarray:
    """The matrix of a parameterless stdgate, built once.

    Args:
        name: The gate name, a ``STDGATES`` key that takes no parameters.

    Returns:
        The read-only complex128 array every call for ``name`` shares.
    """
    return _sealed(_BUILDERS[name]([]))


def gate_matrix(name: str, params: Sequence[float]) -> np.ndarray:
    """The matrix of stdgate ``name`` with its evaluated parameters (radians).

    Args:
        name: The gate name, a key of ``STDGATES``.
        params: The evaluated parameters in source order, radians; each is converted with
            ``float``.

    Returns:
        A read-only ``2^k x 2^k`` complex128 array, ``k = STDGATES[name][1]``; index bit
        i is the operand ``qubits[i]`` and a controlled gate's controls are the low bits.
        A gate without parameters has one array, shared by every call; any other call
        builds a new one.

    Raises:
        CircuitError: ``CIRCUIT_UNKNOWN_IDENTIFIER`` for a name not in ``STDGATES``,
            ``CIRCUIT_ARITY`` for a parameter count outside ``param_range``,
            ``CIRCUIT_EXPRESSION`` for a parameter that is not a number, or when the
            matrix has an entry that is not finite: finite
            angles whose sum overflows (``U(0, 1e308, 1e308)`` holds ``e^{i·inf}``), or a
            non-finite parameter.
    """
    lo, hi = param_range(name)
    if not lo <= len(params) <= hi:
        want = str(lo) if lo == hi else f"{lo} to {hi}"
        raise CircuitError("CIRCUIT_ARITY",
                           f"gate {name!r} takes {want} parameter(s), got {len(params)}")
    if hi == 0:
        return _fixed_matrix(name)
    try:
        values = [float(v) for v in params]
    except (TypeError, ValueError):
        raise CircuitError("CIRCUIT_EXPRESSION", f"gate {name!r}: the parameters "
                           f"{list(params)!r} are not all numbers") from None
    try:
        m = _BUILDERS[name](values)
    except (ValueError, OverflowError):          # math / cmath of an infinite argument
        m = None
    if m is None or not np.isfinite(m).all():
        shown = ", ".join(f"{v:g}" for v in values)
        raise CircuitError("CIRCUIT_EXPRESSION",
                           f"gate '{name}({shown})' has a matrix entry that is not a finite "
                           "number (an angle, or a sum of its angles, overflows)",
                           hint="reduce the angles modulo 2*pi")
    return _sealed(m)


# ---- modifiers --------------------------------------------------------------------------

def _square(u: np.ndarray, what: str) -> np.ndarray:
    """Check that ``u`` is a ``2^k x 2^k`` matrix (k >= 0) and return it as complex128.

    Args:
        u: The matrix to check.
        what: The caller's name, for the error message.

    Returns:
        ``u`` through ``np.asarray(u, dtype=complex128)``: no copy when it is complex128
        already.

    Raises:
        InternalError: If ``u`` is not a square matrix whose side is a power of two
            (``INTERNAL_INVARIANT``).
    """
    m = np.asarray(u, dtype=np.complex128)
    n = m.shape[0] if m.ndim == 2 else 0
    if m.ndim != 2 or m.shape[1] != n or n < 1 or n & (n - 1):
        raise InternalError("INTERNAL_INVARIANT",
                            f"{what}: expected a 2^k x 2^k matrix, got shape {m.shape}")
    return m


def controlled(u: np.ndarray, n_ctrl: int, neg: Sequence[bool] = ()) -> np.ndarray:
    """``u`` under ``n_ctrl`` controls: the ``ctrl(n) @`` / ``negctrl(n) @`` modifiers.

    The controls are the low index bits 0..n_ctrl-1 and ``u`` acts on the bits above them,
    so the controls are the first operands, as in a modifier call's operand list. Control i
    fires on |1>, or on |0> when ``neg[i]`` is true; an empty ``neg`` makes every control
    positive. ``u`` may be ``1 x 1`` (``ctrl @ gphase(θ)`` is ``p(θ)``).

    Args:
        u: The controlled gate's matrix, ``2^k x 2^k``.
        n_ctrl: The number of controls, at least 0.
        neg: One polarity flag per control, ``neg[i]`` for control i (index bit i), true for
            a ``negctrl``; empty for all positive controls.

    Returns:
        A new read-only ``2^(n_ctrl + k)``-square complex128 array, the identity except on
        the rows and columns where every control fires, which hold ``u``.

    Raises:
        InternalError: ``n_ctrl < 0``, ``neg`` neither empty nor of length ``n_ctrl``, or
            ``u`` not a ``2^k x 2^k`` matrix (``INTERNAL_INVARIANT``).
    """
    m = _square(u, "controlled")
    n_ctrl = int(n_ctrl)
    neg = tuple(bool(b) for b in neg)
    if n_ctrl < 0 or (neg and len(neg) != n_ctrl):
        raise InternalError("INTERNAL_INVARIANT",
                            f"controlled: n_ctrl={n_ctrl} with {len(neg)} polarity flag(s)")
    fire = sum(1 << i for i in range(n_ctrl) if not (neg and neg[i]))
    dim_t = m.shape[0]
    out = np.eye(dim_t << n_ctrl, dtype=np.complex128)
    idx = (np.arange(dim_t) << n_ctrl) | fire     # the rows/columns where the controls fire
    out[np.ix_(idx, idx)] = m
    return _sealed(out)


def adjoint(u: np.ndarray) -> np.ndarray:
    """The conjugate transpose of ``u``: the ``inv @`` modifier of a unitary.

    Args:
        u: A square matrix.

    Returns:
        A new read-only, C-contiguous complex128 array.
    """
    return _sealed(np.ascontiguousarray(np.asarray(u, dtype=np.complex128).conj().T))


def _line_nonzeros(m: np.ndarray) -> int:
    """The most nonzero entries in a row or column of ``m``.

    Args:
        m: A 2-D array.

    Returns:
        The largest count of nonzero entries over every row and every column.
    """
    nonzero = m != 0
    return int(max(nonzero.sum(axis=0).max(), nonzero.sum(axis=1).max()))


def exact_factor(m: np.ndarray) -> bool:
    """Whether a matrix product with ``m`` rounds nothing.

    True when every entry of ``m`` is exactly 0, 1, -1, i or -i and no row or column has two
    nonzeros (``x``, ``y``, ``z``, ``cx``, ``swap``, ``ccx``, ``s``, ... as built here): a
    product with ``m`` only moves, negates or swaps the real and imaginary parts of the other
    factor's entries. A gate body that composes such a matrix does not count it as a rounded
    factor (``power_with_factors``).

    Args:
        m: The matrix to test.

    Returns:
        True when ``m`` is such an exact factor.
    """
    a = np.asarray(m)
    re, im = np.abs(a.real), np.abs(a.imag)
    unit = ((re == 1) & (im == 0)) | ((re == 0) & (im == 1))
    if not np.all(unit | ((re == 0) & (im == 0))):
        return False
    return _line_nonzeros(a) <= 1


def _clamp_factors(n: int) -> int:
    """Clamp a rounded-factor count to the range the factor arithmetic uses.

    Args:
        n: The count; converted with ``int``.

    Returns:
        ``n`` clamped to 1 .. ``_FACTORS_MAX``.
    """
    return min(max(int(n), 1), _FACTORS_MAX)


def _finite_order(m: np.ndarray, factors: int = 1) -> int:
    """The least n in 1 to ``_ORDER_MAX`` with ``m^n`` within rounding of the identity.

    Within rounding means the largest entry of ``m^n - I`` is at most
    ``_ORDER_ULPS * n * (w + 1 + L) * eps``, ``w`` the most nonzero entries in a row or
    column of ``m`` and ``L`` = ``factors`` the rounded factors ``m`` was composed of.

    The products' rounding scales with ``w``, not with the dimension, and ``m``'s own with
    ``L``: a deviation that small is what rounding alone leaves in a gate of order n, so
    float64 cannot tell it from one. A gate farther away (``U(1e-12, 0, 0)``, 5e-13 from I,
    or ``negctrl(9) @ U(8e-13, 0, 0)``, 4e-13 from I, ``w = 2``, ``L = 1``) has no finite
    order here; a body of 32 ``t`` (11 eps from I, ``L = 32``) has order 1.

    Args:
        m: The square complex128 matrix, unitary.
        factors: ``L``, the rounded factors ``m`` was composed of; clamped to
            1 .. ``_FACTORS_MAX``.

    Returns:
        The order n, or 0 when no power up to ``_ORDER_MAX`` is within rounding of I.
    """
    step = _ORDER_ULPS * (_line_nonzeros(m) + 1 + _clamp_factors(factors)) * _EPS
    eye = np.eye(m.shape[0], dtype=np.complex128)
    q = m
    for n in range(1, _ORDER_MAX + 1):
        if float(np.abs(q - eye).max()) <= n * step:
            return n
        q = q @ m
    return 0


def _product(a: np.ndarray, b: np.ndarray, unitarise: bool) -> np.ndarray:
    """The matrix product ``a @ b``, optionally brought back to unitary.

    With ``unitarise``, one Newton-Schulz step ``x (3I - x^H x) / 2`` takes the near-unitary
    product back to unitary (its deviation squared).

    Args:
        a: The left factor, square complex128.
        b: The right factor, of ``a``'s shape.
        unitarise: Whether to apply the Newton-Schulz step.

    Returns:
        A new complex128 array of ``a``'s shape.
    """
    x: np.ndarray = a @ b
    if unitarise:
        x = x @ (3 * np.eye(x.shape[0], dtype=np.complex128) - x.conj().T @ x) / 2
    return x


def power(u: np.ndarray, p: float, factors: int = 1) -> np.ndarray:
    """``u`` to the real power ``p``: the ``pow(p) @`` modifier on a matrix.

    An integral ``p`` (within 1e-12) is a repeated product by squaring, a negative one on
    the adjoint (``u`` is unitary). Squaring multiplies the rounding of ``u`` with the
    exponent (``h`` squared is ``(1 + 2.2e-16) I``, and ``h`` to the 10^15 by squaring alone
    is 1.117 I), so past 2^16:

    * a ``u`` of finite order n up to 24 takes the exponent modulo n. Finite order n means
      ``u^n`` within rounding of I, ``2 n (w + 1 + L) eps`` with ``w`` the most nonzeros in
      a row or column and ``L`` = ``factors``, the rounded factors ``u`` was composed of (1
      for a gate matrix built once, the default). ``h``, ``x``, ``cx``, ``swap``, ``ecr``
      have order 2, ``s``, ``sx`` 4, ``t`` 8, the same under any controls, and a body of 32
      ``t`` (I to 11 eps, ``L = 32``) 1;
    * any other ``u``, also one merely close to such a gate (``U(1e-12, 0, 0)``), is squared
      with each product brought back to unitary (one Newton-Schulz step), so the result
      stays unitary; its phases carry the input's rounding times the exponent.

    Any other ``p`` is ``V diag(l^p) V^-1`` from the eigendecomposition
    ``u = V diag(l) V^-1`` on the principal branch, ``arg l`` in ``(-π, π]``: an eigenphase
    within 1e-12 of ``-π`` is read as ``+π``, so the eigenvalue -1 has square root +i and
    ``power(X, 0.5)`` is ``sx``, ``power(Z, 0.5)`` is ``s`` (``docs/qasm3.md``).

    Args:
        u: The gate's matrix, unitary, ``2^k x 2^k``.
        p: The real exponent.
        factors: ``L``, the rounded factors ``u`` was composed of (1 for a gate matrix built
            once); see ``power_with_factors``.

    Returns:
        A new read-only complex128 array of ``u``'s shape.

    Raises:
        CircuitError: ``CIRCUIT_EXPRESSION`` for a non-finite ``p``, or when the
            eigendecomposition fails.
        InternalError: ``u`` is not a ``2^k x 2^k`` matrix (``INTERNAL_INVARIANT``).
    """
    return power_with_factors(u, p, factors)[0]


def power_with_factors(u: np.ndarray, p: float, factors: int = 1) -> tuple[np.ndarray, int]:
    """``power``, and the result's rounded-factor count.

    The count is ``e L`` for an integral exponent, the result being ``e`` factors of ``u``
    (``e`` after the reduction modulo a finite order); ``ceil(|p| L) + w`` for any other, the
    eigendecomposition and its solve rounding as one product of ``w`` terms (``w`` the most
    nonzero entries in a row or column of ``u``). At least 1, at most 2^52.

    Args:
        u: The gate's matrix, unitary, ``2^k x 2^k``.
        p: The real exponent.
        factors: ``L``, the rounded factors ``u`` was composed of; clamped to 1 .. 2^52.

    Returns:
        ``(matrix, count)``: the new read-only complex128 power of ``u``'s shape, and its
        rounded-factor count.

    Raises:
        CircuitError: ``CIRCUIT_EXPRESSION`` for a non-finite ``p``, or when the
            eigendecomposition fails.
        InternalError: ``u`` is not a ``2^k x 2^k`` matrix (``INTERNAL_INVARIANT``).
    """
    m = _square(u, "power")
    p = float(p)
    factors = _clamp_factors(factors)
    if not math.isfinite(p):
        raise CircuitError("CIRCUIT_EXPRESSION", f"pow: the exponent {p} is not a finite number")
    k = round(p)
    if abs(p - k) < _INTEGRAL_TOL:
        e = abs(k)
        base = adjoint(m) if k < 0 else m
        unitarise = False
        if e > _SQUARING_MAX:
            order = _finite_order(base, factors)
            if order:
                e %= order
            else:
                unitarise = True
        out = _clamp_factors(e * factors)
        result = np.eye(m.shape[0], dtype=np.complex128)
        while e:
            if e & 1:
                result = _product(base, result, unitarise)
            e >>= 1
            if e:
                base = _product(base, base, unitarise)
        return _sealed(result), out
    try:
        lam, vec = np.linalg.eig(m)
        arg = np.angle(lam)
        arg = np.where(arg <= -math.pi + _BRANCH_TOL, arg + 2 * math.pi, arg)
        lam_p = np.abs(lam) ** p * np.exp(1j * p * arg)
        # V diag(l^p) V^-1, as a solve: X V = V diag(l^p)  <=>  V^T X^T = (V diag(l^p))^T
        result = np.ascontiguousarray(np.linalg.solve(vec.T, (vec * lam_p).T).T)
    except np.linalg.LinAlgError as exc:
        raise CircuitError(
            "CIRCUIT_EXPRESSION",
            f"pow({p}): the gate's eigendecomposition failed, so a non-integer power is "
            f"undefined ({exc})") from exc
    return _sealed(result), _clamp_factors(math.ceil(abs(p) * factors) + _line_nonzeros(m))


__all__ = [
    "STDGATES",
    "adjoint",
    "controlled",
    "exact_factor",
    "gate_matrix",
    "param_range",
    "power",
    "power_with_factors",
]
