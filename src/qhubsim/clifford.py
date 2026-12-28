# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Clifford tableau and the static ``stabilizer`` route.

Gate and channel recognition, the Aaronson-Gottesman tableau, and the static ``stabilizer``
route's sampler with its Pauli frames. Everything runs on the host in NumPy, whatever
``device`` is requested (``metadata.device`` reads ``cpu``).

Paulis
------
A Pauli string on k qubits is a pair of k-bit masks (x, z): qubit j holds I (0, 0), X (1, 0),
Y (1, 1) or Z (0, 1), and the string is the Hermitian ``P(x, z) = i^|x & z| X^x Z^z`` (so
Y = iXZ). Its *local index* is ``x | z << k``; bit j of x and of z is the gate's or channel's
``qubits[j]``, as index bit j of a gate matrix is. Two strings multiply as
``P(a) P(b) = i^e P(a ^ b)`` with ``e = |xa & za| + |xb & zb| + 2 |za & xb| -
|(xa ^ xb) & (za ^ zb)|`` (mod 4). ``pair_phase`` and ``chain_phase`` evaluate that with
popcounts over 64 qubits per word.

Recognition
-----------
``clifford_table`` decides from a gate's matrix (1 or 2 qubits, controls counted in the width)
whether it is Clifford: it conjugates X and Z of each qubit, ``U P U†``, and accepts when every
image is a signed Pauli string within ``CLIFFORD_TOL``. For an image with Pauli coefficients
``c``, normalised to unit norm, the test is ``2 |c*| r < CLIFFORD_TOL`` with ``c*`` the largest
and ``r`` the norm of the others: for ``rz(θ)``, whose image of X is ``cos θ X + sin θ Y``,
that is ``|sin 2θ| < 1e-9``. The images give the whole conjugation table (4 or 16 entries) and
its sign-free symplectic matrix; the global phase never enters. A gate of 3 or more qubits is
Clifford only when its matrix is exactly a phase times the identity. The test is on the
matrix, so ``sx``, ``sxdg``, ``ecr``, ``cy`` and Clifford custom gates are accepted.

``pauli_channel`` decides whether a channel is Pauli: every operator a scalar multiple of
a Pauli string (bit flip, phase flip, bit-phase flip, phase damping, Pauli, a ``@noise.kraus``
list of Paulis, an amplitude damping of 0), within the same tolerance. A depolarizing channel
of any width is recognised from its probability, without its 4^k strings.

The tableau
-----------
``Tableau``: 2n rows, rows 0..n-1 the destabilizers and n..2n-1 the stabilizers, each a
Pauli string with x and z packed in ``uint64`` words along the qubits (bit q % 64 of word
q // 64) and a sign. A gate is ``apply_table``: each row's local index on the gate's qubits
is read, the table looked up for all rows at once, the bits and the sign written back.
Measurement follows Aaronson and Gottesman (quant-ph/0406196) with the row products' signs
from ``pair_phase`` / ``chain_phase``; the destabilizer signs are not maintained (no outcome
reads them).

The static sampler
------------------
One tableau pass with symbolic signs: a row's sign is an affine form over GF(2) in coin
variables, a constant bit plus a bit-packed coefficient row. A random measurement adds a coin
and a deterministic one reads a form, so the terminal outcomes are ``bits = A c + b`` with the
coins c uniform (``terminal_forms``, A kept bit-packed). The shots are one random coin
matrix, bit-packed across shots, and ``A c`` is one ``reduceat`` per block of A's distinct
rows. Pauli noise is a Pauli frame per shot, bit-packed across shots: every channel
occurrence draws its string for every shot at once (``qhubsim.pauli_draws.pauli_words``),
gates conjugate the frames (signs dropped), and a measured qubit's outcome is XORed with its
frame's x bit at the end. No gate of a static circuit touches a measured qubit, so every
measurement is read on the final tableau; a measure's channels act where it stands.

Cost: the gates O(ops · n) (a gate reads and writes one word of each of the 2n rows) and the
m terminal measurements O(m · n² / 64), once; then per shot O((nnz(A) + 3m) / 64) word
operations for the outcomes (nnz(A) the coin entries of A's distinct rows), O((g k² + c) / 64)
for the frames (g the gates from the first channel on, c the channel occurrences), O(1) per
shot a channel hits, and O(m + C) byte operations to unpack the outcomes and build the
shot's key (C the clbits).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple, cast

import numpy as np

from ._engine_common import _static_steps
from .errors import invariant
from .fusion import Block, classify
from .ir import Circuit, Gate, IfElse, Measure, Op, else_chain
from .noise import PAULIS, Channel, NoiseAnnotation, make_channel
from .pauli_draws import _ALL, _LE_U64, _ONE, HIT_BYTES, MIX_CACHE_BYTES, CounterMix, pauli_words

CLIFFORD_TOL = 1e-9
"""Tolerance of the Clifford and Pauli tests (``|sin 2θ| < 1e-9`` for a rotation), applied to
each conjugated image as ``2 |c*| r < CLIFFORD_TOL`` (module docstring)."""

STABILIZER_CHUNK_BYTES = 1 << 26
"""Byte budget, 64 MiB (``1 << 26``), of the per-shot working arrays (Pauli frames, outcome
bits, keys) of one chunk of shots of the static sampler (``chunk_shots``). The counts do not
depend on it. Read at run time, so a test can lower it."""


# ---------------------------------------------------------------- word-parallel Pauli algebra

_M1, _M2, _M4 = (np.uint64(0x5555_5555_5555_5555), np.uint64(0x3333_3333_3333_3333),
                 np.uint64(0x0F0F_0F0F_0F0F_0F0F))
_H01 = np.uint64(0x0101_0101_0101_0101)


def _popcount_swar(a: np.ndarray) -> Any:
    """Set bits of a ``uint64`` array, summed over its last axis, by the SWAR bit-count.

    The SWAR count works on pairs, nibbles, bytes, then a multiply that sums the bytes: the
    path on NumPy before 2.0, which has no ``bitwise_count``; tested against it where it
    exists.

    Args:
        a: The words; converted to uint64.

    Returns:
        The counts, int64 of shape ``a.shape[:-1]`` (an int64 scalar for a 1-D ``a``).
    """
    a = np.asarray(a, dtype=np.uint64)
    a = a - ((a >> _ONE) & _M1)
    a = (a & _M2) + ((a >> np.uint64(2)) & _M2)
    a = (a + (a >> np.uint64(4))) & _M4
    return ((a * _H01) >> np.uint64(56)).astype(np.int64).sum(axis=-1)


def _popcount_native(a: np.ndarray) -> Any:
    """Set bits of a ``uint64`` array, summed over its last axis, by ``np.bitwise_count``.

    The path on NumPy 2.0 and later.

    Args:
        a: The uint64 words.

    Returns:
        The counts, int64 of shape ``a.shape[:-1]`` (an int64 scalar for a 1-D ``a``).
    """
    return np.bitwise_count(a).sum(axis=-1, dtype=np.int64)


_popcount = _popcount_native if hasattr(np, "bitwise_count") else _popcount_swar
"""Set bits of a ``uint64`` array, summed over its last axis (int64): ``np.bitwise_count``
where NumPy has it (2.0 and later), else ``_popcount_swar``."""


def pair_phase(xa: np.ndarray, za: np.ndarray, xb: np.ndarray, zb: np.ndarray) -> Any:
    """The exponent e (mod 4, int64) of ``P(a) P(b) = i^e P(a ^ b)``, word-parallel.

    Arguments are ``uint64`` word arrays whose last axis runs along the qubits; leading axes
    broadcast, so one string against many rows is one call.

    Args:
        xa: The x words of string a.
        za: The z words of string a.
        xb: The x words of string b.
        zb: The z words of string b.

    Returns:
        e in 0..3, int64 of the broadcast leading shape (a scalar when there is none).
    """
    e = (_popcount(xa & za) + _popcount(xb & zb) + 2 * _popcount(za & xb)
         - _popcount((xa ^ xb) & (za ^ zb)))
    return e & 3


def chain_phase(xs: np.ndarray, zs: np.ndarray) -> int:
    """The exponent e (mod 4) of the ordered product of the k Pauli strings in ``xs``, ``zs``.

    The product ``P_0 P_1 ... P_{k-1}`` of the rows has
    ``e = Σ |x_j & z_j| + 2 Σ |x_j & (z_0 ^ ... ^ z_{j-1})| - |X & Z|`` with X, Z the rows'
    XOR (module docstring), evaluated in one vectorised pass.

    Args:
        xs: The x words, ``(k, W)`` uint64, row j string ``P_j``.
        zs: The z words, ``(k, W)`` uint64.

    Returns:
        e in 0..3; 0 for k = 0.
    """
    if xs.shape[0] == 0:
        return 0
    zpre = np.bitwise_xor.accumulate(zs, axis=0)
    # ignored: NumPy's stubs lose reduce's default overload when mypy targets Python 3.10
    xall = np.bitwise_xor.reduce(xs, axis=0)  # type: ignore[call-overload, unused-ignore]
    e = (int(_popcount(xs & zs).sum()) + 2 * int(_popcount(xs[1:] & zpre[:-1]).sum())
         - int(_popcount(xall & zpre[-1])))
    return e & 3


def _mul(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    """The product ``(i^ea P(xa, za)) (i^eb P(xb, zb))`` of two Pauli strings as int masks.

    Args:
        a: ``(xa, za, ea)``: the x and z masks of the first string and its phase exponent.
        b: ``(xb, zb, eb)``, the second string likewise.

    Returns:
        ``(x, z, e mod 4)`` of the product.
    """
    xa, za, ea = a
    xb, zb, eb = b
    pc = int.bit_count
    e = ea + eb + pc(xa & za) + pc(xb & zb) + 2 * pc(za & xb) - pc((xa ^ xb) & (za ^ zb))
    return xa ^ xb, za ^ zb, e & 3


@functools.lru_cache(maxsize=4)
def _pauli_basis(k: int) -> np.ndarray:
    """The 4^k Pauli strings of k qubits, by local index ``x | z << k``.

    Args:
        k: The number of qubits.

    Returns:
        A read-only ``(4^k, 2^k, 2^k)`` complex128 array; matrix bit j is qubit j. Cached
        for the last four k.
    """
    codes = np.array([[0, 3], [1, 2]])                  # [x][z] -> I, Z / X, Y
    out = np.empty((4 ** k, 1 << k, 1 << k), dtype=np.complex128)
    for idx in range(4 ** k):
        m = np.ones((1, 1), dtype=np.complex128)
        for j in reversed(range(k)):                     # kron puts its first factor high
            m = np.kron(m, PAULIS[codes[(idx >> j) & 1][(idx >> (k + j)) & 1]])
        out[idx] = m
    out.flags.writeable = False
    return out


def _as_pauli(m: np.ndarray, k: int) -> tuple[int, complex, float] | None:
    """``m`` as ``c P`` for a Pauli string P, or None when it is not that within tolerance.

    ``m`` is expanded in the Pauli basis; it is rejected when the share outside the largest
    Pauli component fails the ``CLIFFORD_TOL`` test (module docstring). A zero ``m`` is
    ``0 I``.

    Args:
        m: A ``2^k x 2^k`` complex matrix.
        k: The number of qubits ``m`` acts on.

    Returns:
        ``(local index of P, c, |m|)``, ``|m|`` the norm of ``m``'s Pauli coefficients
        (``|c|`` when ``m = c P``), or None.
    """
    d = 1 << k
    c = np.einsum("pij,ji->p", _pauli_basis(k), m) / d   # tr(P m) / d, P Hermitian
    mag = np.abs(c)
    best = int(np.argmax(mag))
    norm = math.sqrt(float((mag ** 2).sum()))
    if norm == 0.0:
        return 0, 0j, 0.0
    rest = np.delete(mag, best)
    r = math.sqrt(float((rest ** 2).sum())) / norm
    if not 2.0 * (mag[best] / norm) * r < CLIFFORD_TOL:
        return None
    return best, complex(c[best]), norm


# ---------------------------------------------------------------- gate recognition

class CliffordTable(NamedTuple):
    """How a Clifford gate on k qubits conjugates Pauli strings.

    ``U P(l) U† = (-1)^sign[l] P(image[l])`` for every local index l (``x | z << k``, bit j
    on ``qubits[j]``).

    Attributes:
        num_qubits: k; 0 for ``IDENTITY_TABLE``, which fits any qubits.
        image: The local index of each string's image, ``(4^k,)`` intp, read-only.
        sign: The sign bit of each string's image, ``(4^k,)`` uint8, read-only.
        symplectic: The ``(2k, 2k)`` 0/1 uint8 matrix of the same map with the signs
            dropped: output bit o (x of qubit j: o = j; z: o = k + j) is the XOR of the
            input bits i where ``symplectic[o, i]`` is 1, the map a Pauli frame takes.
        is_pauli: The map moves no bit (only signs change: I, X, Y, Z and their products).
        is_identity: Nothing changes.
    """

    num_qubits: int
    image: np.ndarray
    sign: np.ndarray
    symplectic: np.ndarray
    is_pauli: bool
    is_identity: bool


def _sealed(a: np.ndarray) -> np.ndarray:
    """Make ``a``, a new array no one else holds, read-only.

    Args:
        a: The array; its ``writeable`` flag is cleared in place.

    Returns:
        ``a`` itself.
    """
    a.flags.writeable = False
    return a


IDENTITY_TABLE = CliffordTable(0, _sealed(np.zeros(1, dtype=np.intp)),
                               _sealed(np.zeros(1, dtype=np.uint8)),
                               _sealed(np.zeros((0, 0), dtype=np.uint8)), True, True)
"""The table of a gate that is a phase times the identity, on any number of qubits
(``num_qubits`` 0, ``is_identity`` True)."""


def _table_from_images(k: int, images: Sequence[tuple[int, int]]) -> CliffordTable:
    """The conjugation table of a Clifford gate from the images of its generators.

    Each other string's image is the product of its generators' images, in the order
    ``P(x, z) = i^|x&z| X^x Z^z``.

    Args:
        k: The number of qubits.
        images: The images ``(local index, sign bit)`` of X_0..X_{k-1}, then Z_0..Z_{k-1}.

    Returns:
        The table, its arrays read-only.

    Raises:
        InternalError: If an image comes out not Hermitian, an odd power of i
            (``INTERNAL_INVARIANT``).
    """
    size = 4 ** k
    mask = (1 << k) - 1
    gens = [(idx & mask, idx >> k, 2 * s) for idx, s in images]
    image = np.empty(size, dtype=np.intp)
    sign = np.empty(size, dtype=np.uint8)
    for l in range(size):
        x, z = l & mask, l >> k
        acc = (0, 0, (x & z).bit_count() & 3)          # P(x, z) = i^|x&z| X^x Z^z
        for j in range(k):
            if (x >> j) & 1:
                acc = _mul(acc, gens[j])
        for j in range(k):
            if (z >> j) & 1:
                acc = _mul(acc, gens[k + j])
        ax, az, e = acc
        if e & 1:
            raise invariant(f"clifford_table: the image of Pauli {l} is not Hermitian")
        image[l] = ax | (az << k)
        sign[l] = e >> 1
    sym = np.array([[(images[i][0] >> o) & 1 for i in range(2 * k)] for o in range(2 * k)],
                   dtype=np.uint8)
    identity_map = bool(np.array_equal(image, np.arange(size)))
    return CliffordTable(k, _sealed(image), _sealed(sign), _sealed(sym), identity_map,
                         identity_map and not sign.any())


@functools.lru_cache(maxsize=4096)
def _table_of(data: bytes, dim: int) -> CliffordTable | None:
    """The conjugation table of a 1- or 2-qubit matrix, cached by the matrix's bytes.

    Each generator's image ``U P U†`` must be a signed Pauli string (``_as_pauli``) of
    norm 1 within 1e-6, with a real coefficient, and not the identity; otherwise the matrix
    is not Clifford, or not unitary.

    Args:
        data: The matrix's C-order complex128 bytes, the cache key.
        dim: Its side, ``2^k``.

    Returns:
        The table, or None when the matrix is not a Clifford unitary.
    """
    u = np.frombuffer(data, dtype=np.complex128).reshape(dim, dim)
    k = dim.bit_length() - 1
    basis = _pauli_basis(k)
    images = []
    for gen in [1 << j for j in range(k)] + [1 << (k + j) for j in range(k)]:
        got = _as_pauli(u @ basis[gen] @ u.conj().T, k)
        if got is None:
            return None
        idx, c, norm = got
        if not (abs(norm - 1.0) <= 1e-6 and abs(c.imag) <= CLIFFORD_TOL and idx != 0):
            return None                                  # not unitary
        images.append((idx, int(c.real < 0)))
    return _table_from_images(k, images)


def clifford_table(matrix: np.ndarray) -> CliffordTable | None:
    """The conjugation table of a gate matrix, or None when the gate is not Clifford.

    1- and 2-qubit matrices (controls included in the width) are Clifford when every image
    ``U X_j U†``, ``U Z_j U†`` is a signed Pauli string within ``CLIFFORD_TOL`` (module
    docstring); the global phase is ignored. A matrix of 3 or more qubits is Clifford only
    when it is exactly a phase times the identity (``IDENTITY_TABLE``). 1- and 2-qubit
    results are cached by the matrix's bytes, so equal matrices give the same table object.

    Args:
        matrix: The gate's ``2^k x 2^k`` matrix, k >= 1; index bit j is ``qubits[j]``.

    Returns:
        The table, its arrays read-only, or None when the matrix is not a Clifford unitary.

    Raises:
        InternalError: If ``matrix`` is not square with a power-of-two side of at least 2
            (``INTERNAL_INVARIANT``).
    """
    m = np.ascontiguousarray(matrix, dtype=np.complex128)
    dim = m.shape[0] if m.ndim == 2 else 0
    if m.ndim != 2 or m.shape[1] != dim or dim < 2 or dim & (dim - 1):
        raise invariant(f"clifford_table: a matrix of shape {m.shape} is not a gate's")
    if dim >= 8:                     # not cached: a wide matrix is a large key
        phase = m[0, 0]
        if abs(abs(phase) - 1.0) <= CLIFFORD_TOL and np.array_equal(m, phase * np.eye(dim)):
            return IDENTITY_TABLE
        return None
    return _table_of(m.tobytes(), dim)


def block_matrix(block: Block) -> np.ndarray:
    """The ``2^k x 2^k`` matrix of a fusion Block on ``block.qubits``.

    Index bit i is ``qubits[i]``; a controlled block's controls are its low bits
    (``qhubsim.fusion.Block``).

    Args:
        block: A ``dense``, ``diagonal`` or ``controlled`` Block.

    Returns:
        A dense block's own (read-only) matrix. For the other kinds a new complex matrix,
        the diagonal on the diagonal, or the identity with the target unitary on the rows
        and columns where the controls read ``ctrl_state``.
    """
    if block.kind == "dense":
        return block.matrix
    if block.kind == "diagonal":
        return np.diag(block.matrix)
    c = len(block.controls)
    t = block.matrix.shape[0]
    full = np.eye(t << c, dtype=np.complex128)
    fire = [(j << c) | block.ctrl_state for j in range(t)]
    full[np.ix_(fire, fire)] = block.matrix
    return full


def gate_table(gate: Gate, *, as_block: bool = False) -> CliffordTable | None:
    """The conjugation table of ``gate`` (``clifford_table``), or None when not Clifford.

    The table is of the gate's own matrix, which the ``stabilizer`` route applies; with
    ``as_block``, of the matrix of its fusion Block (``fusion.classify``, which reads an entry
    within ``fusion.STRUCTURE_TOL`` of its structural value as that value), which the
    ``stabilizer_dynamic`` lowering applies. The planner tests each route's own input, so it
    and the lowering cannot fall on two sides of ``CLIFFORD_TOL``; equal matrices give
    the same cached table.

    Args:
        gate: The gate to test.
        as_block: Test the matrix of the gate's fusion Block instead of its own.

    Returns:
        The table, or None.
    """
    if as_block:
        return clifford_table(block_matrix(classify(gate)))
    return clifford_table(gate.matrix)


# ---------------------------------------------------------------- channel recognition

class PauliChannel(NamedTuple):
    """A Pauli channel on ``num_qubits`` qubits: Pauli string i drawn with a fixed weight.

    A depolarizing channel holds neither strings nor probabilities (both None) and its
    ``depolarizing`` probability p instead: the identity with weight ``1 - (4^k-1)p/4^k``,
    each other string ``p/4^k`` (``qhubsim.noise.depolarizing_weights``).

    Attributes:
        strings: The Pauli codes of each string, ``(m, k)`` uint8, 0 I 1 X 2 Y 3 Z, column j
            on ``qubits[j]``; None for a depolarizing channel.
        probabilities: The probability of each string, ``(m,)`` float64, summing to 1; None
            for a depolarizing channel.
        num_qubits: k, the qubits the channel spans.
        depolarizing: The depolarizing probability p; None for the other channels.
    """

    strings: np.ndarray | None
    probabilities: np.ndarray | None
    num_qubits: int
    depolarizing: float | None = None


def _codes(idx: int, k: int) -> list[int]:
    """The Pauli codes of local index ``idx``, qubit 0 first.

    Args:
        idx: The local index ``x | z << k``.
        k: The number of qubits.

    Returns:
        k codes, 0 I 1 X 2 Y 3 Z.
    """
    xz = [[0, 3], [1, 2]]
    return [xz[(idx >> j) & 1][(idx >> (k + j)) & 1] for j in range(k)]


def pauli_channel(channel: Channel) -> PauliChannel | None:
    """``channel`` as a ``PauliChannel``, or None when it is not a Pauli channel.

    A channel is Pauli when every operator is a scalar multiple of a Pauli string (within
    ``CLIFFORD_TOL``, scale-free). A mixed-unitary channel keeps its weights; a Kraus
    channel ``K_i = c_i P_i`` takes the weights ``|c_i|^2`` (state-independent), normalised;
    a zero operator is a weight-0 identity. A depolarizing channel is recognised from its
    probability alone, at any width.

    Args:
        channel: A channel from ``qhubsim.noise.make_channel``; a depolarizing
            one need not carry its Pauli strings.

    Returns:
        The Pauli channel, its arrays read-only, or None.

    Raises:
        InternalError: If a depolarizing channel has no probability, another channel no
            operators, or the weights do not sum to a positive number
            (``INTERNAL_INVARIANT``).
    """
    k = channel.num_qubits
    if channel.name == "depolarizing":
        if channel.probability is None:
            raise invariant("pauli_channel: a depolarizing channel without its probability")
        return PauliChannel(None, None, k, float(channel.probability))
    if channel.ops is None:
        raise invariant(f"pauli_channel: the @noise.{channel.name} channel has no operators")
    strings = np.zeros((len(channel.ops), k), dtype=np.uint8)
    weights = np.zeros(len(channel.ops), dtype=np.float64)
    for i, op in enumerate(channel.ops):
        got = _as_pauli(np.asarray(op, dtype=np.complex128), k)
        if got is None:
            return None
        idx, _c, norm = got
        strings[i] = _codes(idx, k)
        weights[i] = norm * norm
    if channel.kind == "mixed_unitary":
        weights = np.asarray(channel.probs, dtype=np.float64)
    total = float(weights.sum())
    if not total > 0.0:
        raise invariant(f"pauli_channel: the @noise.{channel.name} channel has no weight")
    return PauliChannel(_sealed(strings), _sealed(weights / total), k)


# ---------------------------------------------------------------- circuit recognition

def _op_offence(op: Op, as_block: bool) -> str | None:
    """Why ``op`` keeps a circuit off the tableau, or None.

    A gate is tested by ``gate_table``; the channels of a gate or a measure are built
    (without a depolarizing channel's Pauli strings) and tested by ``pauli_channel``.
    Other ops pass.

    Args:
        op: The operation.
        as_block: Test a gate as its fusion Block (a dynamic circuit).

    Returns:
        A sentence naming the operation and what is not Clifford or Pauli about it, or None.

    Raises:
        InternalError: If an op's noise holds something other than a
            ``qhubsim.noise.NoiseAnnotation`` (``INTERNAL_INVARIANT``).
    """
    if isinstance(op, Gate) and gate_table(op, as_block=as_block) is None:
        k = len(op.qubits)
        what = ("is not a Clifford gate" if k <= 2 else
                f"acts on {k} qubits and is not the identity (a gate of 3 or more qubits is "
                "Clifford only as a phase times the identity)")
        return f"gate '{op.name}' on qubit(s) {', '.join(map(str, op.qubits))} {what}"
    if isinstance(op, (Gate, Measure)):
        qubits = op.qubits if isinstance(op, Gate) else (op.qubit,)
        for ann in op.noise:
            if not isinstance(ann, NoiseAnnotation):
                raise invariant(f"an op's noise holds a {type(ann).__name__}")
            ch = make_channel(ann.name, ann.args, len(qubits), pauli_strings=False)
            if pauli_channel(ch) is None:
                on = (f"gate '{op.name}'" if isinstance(op, Gate)
                      else f"the measure of qubit {op.qubit}")
                at = f" (at {ann.loc})" if ann.loc else ""
                return (f"the @noise.{ann.name} channel{at} on {on} is not a Pauli channel "
                        "(an operator is not a multiple of a Pauli string)")
    return None


def _first_offence(ops: Iterable[Op], as_block: bool) -> tuple[Op, str] | None:
    """The first op that keeps a circuit off the tableau, and why.

    An ``if`` is searched in its chain's order: every link's ``then`` body, then the last
    link's ``else`` body.

    Args:
        ops: The operations, in circuit order.
        as_block: Test gates as their fusion Blocks (a dynamic circuit).

    Returns:
        ``(op, reason)`` (``_op_offence``), or None when every op passes.
    """
    for op in ops:
        if isinstance(op, IfElse):
            chain = else_chain(op)
            for body in [link.then_ops for link in chain] + [chain[-1].else_ops]:
                found = _first_offence(body, as_block)
                if found is not None:
                    return found
            continue
        why = _op_offence(op, as_block)
        if why is not None:
            return op, why
    return None


def circuit_is_clifford(circuit: Circuit) -> Op | None:
    """The first operation that keeps ``circuit`` off the tableau, or None.

    None means every gate is Clifford (``clifford_table``) and every channel Pauli
    (``pauli_channel``). ``if`` bodies are searched in order (an else-if chain link by
    link); measures, resets and barriers are allowed, a measure's channels checked. A dynamic
    circuit's gates are tested as their fusion Blocks, the matrices the
    ``stabilizer_dynamic`` lowering reads, a static circuit's by their own matrices, as the
    ``stabilizer`` route reads them (``gate_table``). ``clifford_offence`` says why.

    Args:
        circuit: The circuit to test.

    Returns:
        The first offending operation, or None when the circuit can run on the tableau.
    """
    found = _first_offence(circuit.ops, circuit.is_dynamic)
    return None if found is None else found[0]


def clifford_offence(circuit: Circuit) -> str | None:
    """Why ``circuit_is_clifford`` turned ``circuit`` away, or None.

    Args:
        circuit: The circuit to test.

    Returns:
        A sentence naming the first offending operation, or None when there is none.
    """
    found = _first_offence(circuit.ops, circuit.is_dynamic)
    return None if found is None else found[1]


# ---------------------------------------------------------------- the tableau

def _bit(words: np.ndarray, q: int) -> np.ndarray:
    """Bit q of every row of a word array.

    Args:
        words: ``(..., W)`` uint64 words along the qubits, bit q in bit q % 64 of word
            q // 64.
        q: The qubit.

    Returns:
        The bits, uint8 of shape ``(...,)``.
    """
    out: np.ndarray = ((words[..., q >> 6] >> np.uint64(q & 63)) & _ONE).astype(np.uint8)
    return out


def _set_bit(words: np.ndarray, q: int, bits: np.ndarray) -> None:
    """Set bit q of every row of a word array, in place.

    Args:
        words: ``(..., W)`` uint64 words along the qubits; modified in place.
        q: The qubit.
        bits: The new bits, 0 or 1, of shape ``(...,)``.
    """
    w, b = q >> 6, np.uint64(q & 63)
    words[..., w] = (words[..., w] & ~(_ONE << b)) | (bits.astype(np.uint64) << b)


def apply_table(x: np.ndarray, z: np.ndarray, r: np.ndarray, table: CliffordTable,
                qubits: Sequence[int]) -> None:
    """Conjugate every row by a Clifford gate on ``qubits``, in place.

    Leading axes are batches (a stack of tableaux takes one call). Each row's local index on
    ``qubits`` is read, the table looked up for all rows at once and the bits and sign
    written back.

    Args:
        x: The x words, ``(..., rows, W)`` uint64 along the qubits; modified in place.
        z: The z words, of ``x``'s shape; modified in place.
        r: The sign bits, ``(..., rows)`` uint8; modified in place.
        table: The gate's conjugation table.
        qubits: The gate's qubits, ``qubits[j]`` the table's local qubit j.

    Raises:
        InternalError: If the table is not the identity and ``qubits`` is not of its width
            (``INTERNAL_INVARIANT``).
    """
    if table.is_identity:
        return
    k = table.num_qubits
    if len(qubits) != k:
        raise invariant(f"apply_table: a {k}-qubit table on qubits {tuple(qubits)}")
    idx = np.zeros(r.shape, dtype=np.intp)
    for j, q in enumerate(qubits):
        idx |= _bit(x, q).astype(np.intp) << j
        idx |= _bit(z, q).astype(np.intp) << (k + j)
    r ^= table.sign[idx]
    if table.is_pauli:
        return
    new = table.image[idx]
    for j, q in enumerate(qubits):
        _set_bit(x, q, (new >> j) & 1)
        _set_bit(z, q, (new >> (k + j)) & 1)


class Outcome(NamedTuple):
    """A measurement's outcome as an affine form over the coins.

    The outcome is ``constant`` XOR the coins whose bits ``form`` sets.

    Attributes:
        constant: The constant bit, 0 or 1.
        form: The coins the outcome adds, ``(ceil(max_coins/64),)`` uint64, coin j in bit
            j % 64 of word j // 64.
        random: True when the measurement drew a new coin.
    """

    constant: int
    form: np.ndarray
    random: bool


def tableau_bytes(num_qubits: int, max_coins: int) -> int:
    """The bytes a ``Tableau`` holds.

    x and z (``2n x ceil(n/64)`` words each), the coin forms (``2n x ceil(max_coins/64)``
    words) and the sign bytes.

    Args:
        num_qubits: n, the tableau's qubits.
        max_coins: The coins it has room for.

    Returns:
        The bytes, as ``Tableau.nbytes`` counts them.
    """
    rows = 2 * num_qubits
    return rows * (16 * (-(-num_qubits // 64)) + 8 * (-(-max_coins // 64)) + 1)


class Tableau:
    """An Aaronson-Gottesman tableau with symbolic signs (module docstring).

    It starts in ``|0...0>``: destabilizer i is X_i, stabilizer i is Z_i, every sign +.

    Args:
        num_qubits: n, at least 1.
        max_coins: The random measurements it has room for, at least 0.

    Raises:
        InternalError: If ``num_qubits < 1`` or ``max_coins < 0`` (``INTERNAL_INVARIANT``).

    Attributes:
        num_qubits: The number of qubits n.
        max_coins: The coins the tableau has room for.
        x: ``(2n, ceil(n/64))`` uint64, the x bits of row i's Pauli string; rows 0..n-1 the
            destabilizers (X_i at start), n..2n-1 the stabilizers (Z_i).
        z: ``(2n, ceil(n/64))`` uint64, the z bits of row i's Pauli string.
        r: ``(2n,)`` uint8, the constant bit of each row's sign.
        coins: ``(2n, ceil(max_coins/64))`` uint64, the coins each row's sign adds.
        num_coins: The coins drawn so far (random measurements).
    """

    def __init__(self, num_qubits: int, max_coins: int = 0) -> None:
        n = int(num_qubits)
        if n < 1 or max_coins < 0:
            raise invariant(f"Tableau({num_qubits}, {max_coins})")
        self.num_qubits = n
        self.max_coins = int(max_coins)
        words = -(-n // 64)
        self.x = np.zeros((2 * n, words), dtype=np.uint64)
        self.z = np.zeros((2 * n, words), dtype=np.uint64)
        self.r = np.zeros(2 * n, dtype=np.uint8)
        self.coins = np.zeros((2 * n, -(-self.max_coins // 64)), dtype=np.uint64)
        self.num_coins = 0
        q = np.arange(n)
        bits = _ONE << (q & 63).astype(np.uint64)
        self.x[q, q >> 6] = bits
        self.z[n + q, q >> 6] = bits

    @property
    def nbytes(self) -> int:
        """Bytes of the tableau's arrays (``tableau_bytes``)."""
        return int(self.x.nbytes + self.z.nbytes + self.r.nbytes + self.coins.nbytes)

    def apply(self, table: CliffordTable, qubits: Sequence[int]) -> None:
        """Apply a Clifford gate (``apply_table``) to every row.

        Args:
            table: The gate's conjugation table.
            qubits: The gate's qubits, ``qubits[j]`` the table's local qubit j.
        """
        apply_table(self.x, self.z, self.r, table, qubits)

    def measure(self, q: int) -> Outcome:
        """Measure qubit ``q`` in the Z basis, collapsing the tableau (Aaronson-Gottesman).

        Random (a stabilizer anticommutes with Z_q): the first such row p is multiplied into
        every other row that anticommutes, row p - n takes row p, and row p becomes
        ``(-1)^c Z_q`` for a new coin c: the outcome is c. Deterministic: the outcome is the
        sign of the product of the stabilizers whose destabilizers anticommute with Z_q, an
        affine form of the earlier coins.

        Args:
            q: The qubit.

        Returns:
            ``(0, the new coin's form, True)`` when the outcome is random, else the constant
            and the form of the earlier coins it adds, with ``random`` False.

        Raises:
            InternalError: A random outcome beyond ``max_coins``, or a broken tableau: two
                stabilizers that anticommute, no generator with Z on ``q``, or a sign that is
                not real (``INTERNAL_INVARIANT``).
        """
        n = self.num_qubits
        x, z, r, coins = self.x, self.z, self.r, self.coins
        col = _bit(x, q).astype(bool)
        hit = np.flatnonzero(col[n:])
        if hit.size:
            p = n + int(hit[0])
            c = self.num_coins
            if c >= self.max_coins:          # checked before any row is rewritten
                raise invariant(f"Tableau.measure: coin {c} beyond the {self.max_coins} "
                                "reserved")
            rows = np.flatnonzero(col)
            rows = rows[rows != p]
            stab = rows[rows >= n]
            if stab.size:
                e = pair_phase(x[p], z[p], x[stab], z[stab])
                if (e & 1).any():
                    raise invariant("Tableau.measure: two stabilizers anticommute")
                r[stab] ^= (e >> 1).astype(np.uint8) ^ r[p]
                coins[stab] ^= coins[p]
            x[rows] ^= x[p]
            z[rows] ^= z[p]
            d = p - n
            x[d], z[d], r[d], coins[d] = x[p], z[p], r[p], coins[p]
            self.num_coins += 1
            x[p] = 0
            z[p] = 0
            z[p, q >> 6] = _ONE << np.uint64(q & 63)
            r[p] = 0
            coins[p] = 0
            coins[p, c >> 6] = _ONE << np.uint64(c & 63)
            return Outcome(0, coins[p].copy(), True)
        rows = np.flatnonzero(col[:n]) + n
        if not rows.size:
            raise invariant(f"Tableau.measure: no generator holds Z on qubit {q}")
        e = chain_phase(x[rows], z[rows])
        if e & 1:
            raise invariant("Tableau.measure: the stabilizers' product is not Hermitian")
        # ignored: NumPy's stubs lose reduce's default overload when mypy targets Python 3.10
        constant = (e >> 1) ^ int(
            np.bitwise_xor.reduce(r[rows]))  # type: ignore[call-overload, unused-ignore]
        return Outcome(constant,
                       np.bitwise_xor.reduce(  # type: ignore[call-overload, unused-ignore]
                           coins[rows], axis=0),
                       False)


class TerminalForms(NamedTuple):
    """The terminal outcomes of a tableau as ``bits = A c + b`` over GF(2).

    ``coins`` unpacks A.

    Attributes:
        qubits: The measured qubits, ascending.
        constant: b, ``(m,)`` uint8.
        words: A bit-packed, ``(m, ceil(k/64))`` uint64, coin j in bit j % 64 of word
            j // 64.
        num_coins: k, the coins drawn.
    """

    qubits: tuple[int, ...]
    constant: np.ndarray
    words: np.ndarray
    num_coins: int

    @property
    def coins(self) -> np.ndarray:
        """A as ``(m, k)`` bool (an unpacked copy, m x k bytes)."""
        if self.num_coins == 0:
            return np.zeros((len(self.qubits), 0), dtype=bool)
        return _unpack(self.words, self.num_coins).astype(bool)


def terminal_forms(tableau: Tableau, qubits: Iterable[int]) -> TerminalForms:
    """Measure ``qubits`` on ``tableau`` and return their outcomes' affine forms.

    Each qubit is measured once, in ascending order.

    Args:
        tableau: The tableau after the circuit's gates; collapsed in place. It needs room
            for a coin per random outcome, at most one per qubit.
        qubits: The measured qubits, in any order, repeats allowed.

    Returns:
        The forms, rows in ascending qubit order, over every coin the tableau has drawn.

    Raises:
        InternalError: As ``Tableau.measure`` (``INTERNAL_INVARIANT``).
    """
    qs = tuple(sorted({int(q) for q in qubits}))
    outs = [tableau.measure(q) for q in qs]
    k = tableau.num_coins
    wk = -(-k // 64)
    words = (np.stack([o.form[:wk] for o in outs]) if outs
             else np.zeros((0, wk), dtype=np.uint64))
    return TerminalForms(qs, np.array([o.constant for o in outs], dtype=np.uint8), words, k)


# ---------------------------------------------------------------- bit packing, Pauli frames

def _pack(bits: np.ndarray, words: int) -> np.ndarray:
    """Pack bool lanes into uint64 words.

    Args:
        bits: ``(rows, count)`` bools.
        words: W, the words per row, at least ``ceil(count/64)``.

    Returns:
        ``(rows, W)`` uint64, lane t in bit t % 64 of word t // 64; lanes past ``count``
        are 0.
    """
    b = np.packbits(np.asarray(bits, dtype=bool), axis=-1, bitorder="little")
    out = np.zeros((*b.shape[:-1], 8 * words), dtype=np.uint8)
    out[..., :b.shape[-1]] = b
    return out.view(_LE_U64).astype(np.uint64, copy=False)


def _unpack(words: np.ndarray, count: int) -> np.ndarray:
    """The first ``count`` lanes of uint64 words, unpacked.

    Args:
        words: ``(rows, W)`` uint64, lane t in bit t % 64 of word t // 64.
        count: The lanes to unpack, at most ``64 W``.

    Returns:
        ``(rows, count)`` uint8, 0 or 1.
    """
    b = np.ascontiguousarray(words, dtype=_LE_U64).view(np.uint8)
    return np.unpackbits(b, axis=-1, count=count, bitorder="little")


def conjugate_frames(fx: np.ndarray, fz: np.ndarray, table: CliffordTable,
                     qubits: Sequence[int]) -> None:
    """Conjugate bit-packed Pauli frames by a Clifford gate, signs dropped, in place.

    The new bits on ``qubits`` are the table's symplectic map of the old ones.

    Args:
        fx: ``(n, W)`` uint64, row q the x bits of qubit q across 64 shot lanes per word;
            modified in place.
        fz: ``(n, W)`` uint64, the z bits likewise; modified in place.
        table: The gate's conjugation table.
        qubits: The gate's qubits, ``qubits[j]`` the table's local qubit j.
    """
    if table.is_pauli:
        return
    k = table.num_qubits
    qs = list(qubits)
    ins = np.concatenate([fx[qs], fz[qs]])                     # (2k, W)
    sel = np.where(table.symplectic.astype(bool), _ALL, np.uint64(0))
    # ignored: NumPy's stubs lose reduce's default overload when mypy targets Python 3.10
    out = np.bitwise_xor.reduce(  # type: ignore[call-overload, unused-ignore]
        sel[:, :, None] & ins[None, :, :], axis=1)
    fx[qs] = out[:k]
    fz[qs] = out[k:]


# ---------------------------------------------------------------- the static route

class _GateStep(NamedTuple):
    """A Clifford gate step of a ``StaticProgram``.

    Attributes:
        table: The gate's conjugation table, never the identity.
        qubits: The gate's qubits.
    """

    table: CliffordTable
    qubits: tuple[int, ...]


class _ChannelStep(NamedTuple):
    """A Pauli channel occurrence of a ``StaticProgram``.

    Attributes:
        channel: The channel.
        qubits: The qubits it acts on.
        occurrence: The occurrence's number, from 0 in program order; it selects the
            channel's seeds.
    """

    channel: PauliChannel
    qubits: tuple[int, ...]
    occurrence: int


class StaticProgram(NamedTuple):
    """A static Clifford circuit lowered for the tableau (``lower_static``).

    Attributes:
        steps: The steps in order: Clifford gates (their tables) and channel occurrences
            (numbered from 0).
        num_qubits: The number of qubits of the circuit.
        gates: The number of gate steps (identities are dropped).
        channels: The number of channel occurrences.
    """

    steps: list[Any]
    num_qubits: int
    gates: int
    channels: int


def lower_static(circuit: Circuit) -> StaticProgram:
    """The steps of a static Clifford circuit, unfused, in the order the static routes use.

    That order (``_engine_common._static_steps``) is each gate, then its channels; a
    measure's channels where it stands; barriers, identity gates and the measures themselves
    dropped.

    Args:
        circuit: A static circuit whose gates are Clifford and channels Pauli.

    Returns:
        The program.

    Raises:
        InternalError: A gate that is not Clifford or a channel that is not Pauli (the route
            planner refuses those first), or an op a static circuit cannot hold
            (``INTERNAL_INVARIANT``).
    """
    steps: list[Any] = []
    gates = occurrence = 0
    for item in _static_steps(circuit.ops, "stabilizer"):
        if isinstance(item, Block):
            raise invariant("stabilizer route: a fused block in the unfused walk")
        if isinstance(item, Gate):
            table = clifford_table(item.matrix)
            if table is None:
                raise invariant(f"stabilizer route: gate {item.name!r} is not Clifford")
            if not table.is_identity:
                steps.append(_GateStep(table, item.qubits))
                gates += 1
            continue
        for channel in item.channels:
            pc = pauli_channel(channel)
            if pc is None:
                raise invariant(f"stabilizer route: @noise.{channel.name} is not Pauli")
            steps.append(_ChannelStep(pc, item.qubits, occurrence))
            occurrence += 1
    return StaticProgram(steps, circuit.num_qubits, gates, occurrence)


def _static_shot_bytes(num_qubits: int, measured: int, clbits: int, noisy: bool) -> float:
    """Bytes per shot of the static sampler's chunk arrays.

    ``chunk_shots`` sizes the chunk by it and ``static_bytes`` counts it: three
    bit-packed words per measured qubit (the coins drawn, at most one per measured qubit; the
    outcomes of A's distinct rows; the outcomes per qubit), the unpacked outcome bytes, the
    key twice (gathered, then placed) and packed, and a key word; with noise the frames (two
    bits per qubit), a channel's hits (``qhubsim.pauli_draws.HIT_BYTES``) and the
    chunk's counter hashes (``qhubsim.pauli_draws.MIX_CACHE_BYTES``).

    Args:
        num_qubits: The circuit's qubits.
        measured: The measured qubits.
        clbits: The clbits, the key's width.
        noisy: Whether the circuit has a channel.

    Returns:
        The bytes per shot, fractional.
    """
    noise = num_qubits / 4 + HIT_BYTES + MIX_CACHE_BYTES if noisy else 0
    return 3 * measured / 8 + measured + 2 * clbits + clbits / 8 + 8 + noise


def _coin_block_bytes(coins: int, words: int) -> int:
    """The most bytes ``_coin_lanes`` holds for one block of A's rows.

    Enough for one row of every coin (per row its unpacked bits, output words and segment
    start; per set bit its index pair, two flag bytes and the coin words it gathers).

    Args:
        coins: k, the coins.
        words: The words per coin in the chunk (shot lanes / 64).

    Returns:
        The block's byte budget.
    """
    return coins * (8 * words + 19) + 8 * words + 8


def chunk_shots(num_qubits: int, measured: int, clbits: int, shots: int, noisy: bool) -> int:
    """Shots per chunk of the static sampler.

    A multiple of 64 whose arrays (``_static_shot_bytes``) fit
    ``STABILIZER_CHUNK_BYTES``; at least 64, at most ``shots`` rounded up to 64.

    Args:
        num_qubits: The circuit's qubits.
        measured: The measured qubits.
        clbits: The clbits.
        shots: The shots requested.
        noisy: Whether the circuit has a channel.

    Returns:
        The chunk's shots.
    """
    per_shot = _static_shot_bytes(num_qubits, measured, clbits, noisy)
    fit = int(STABILIZER_CHUNK_BYTES // per_shot) // 64 * 64
    return max(64, min(fit, -(-shots // 64) * 64))


_KEY_BYTES = 288
"""Bytes a distinct outcome takes beside its characters: the headers of its two keys, its slots
in the three dicts ``_key_strings`` holds at once, and its place in the sort."""


def counts_bytes(random_bits: int, clbits: int, shots: int) -> int:
    """The most bytes the counts of a tableau route take.

    Each distinct outcome is held as a packed key (``_tally``) and as a string of ``clbits``
    characters (``_key_strings``).

    Args:
        random_bits: The bits that fix an outcome: there are at most ``2**random_bits``.
        clbits: The clbits, the key's width.
        shots: The shots requested, which bound the distinct outcomes too.

    Returns:
        The bytes.
    """
    return min(shots, 1 << random_bits) * (_KEY_BYTES + clbits + -(-clbits // 8))


def static_bytes(num_qubits: int, measured: int, clbits: int, shots: int, noisy: bool,
                 random_bits: int) -> int:
    """The most bytes the static route holds.

    The counts (``counts_bytes``); the tableau with a coin per measured qubit
    (``tableau_bytes``); A bit-packed three times over (the forms, their distinct rows and
    ``np.unique``'s sort); one chunk of arrays
    (``chunk_shots``, ``_static_shot_bytes``) and one block of the coin evaluation
    (``_coin_block_bytes``).

    Args:
        num_qubits: The circuit's qubits.
        measured: The measured qubits.
        clbits: The clbits.
        shots: The shots requested.
        noisy: Whether the circuit has a channel.
        random_bits: The bits that fix an outcome (``counts_bytes``).

    Returns:
        The peak bytes.
    """
    chunk = chunk_shots(num_qubits, measured, clbits, shots, noisy)
    per_shot = _static_shot_bytes(num_qubits, measured, clbits, noisy)
    forms = measured * 8 * (-(-measured // 64)) + 8 * measured
    return (counts_bytes(random_bits, clbits, shots) + tableau_bytes(num_qubits, measured)
            + 3 * forms + math.ceil(chunk * per_shot)
            + _coin_block_bytes(measured, chunk // 64))


def _coin_lanes(rows: np.ndarray, coins: np.ndarray) -> np.ndarray:
    """``A c`` over GF(2) for every shot lane at once.

    Row i of the result is the XOR of the coin words ``coins[j]`` over the coins j that the
    bit-packed row ``rows[i]`` sets.

    The rows go in blocks, each one ``np.bitwise_xor.reduceat`` over the coin words its set
    bits gather; a block's unpacked bits, index pairs, gathered words and output rows stay
    within ``_coin_block_bytes`` (one row at least), so nothing of size ``rows x k`` is
    ever unpacked whole.

    Args:
        rows: The rows of A, ``(u, ceil(k/64))`` uint64, coin j in bit j % 64 of word
            j // 64.
        coins: ``(k, words)`` uint64, coin j's value in each shot lane.

    Returns:
        ``(u, words)`` uint64, row i the outcome bits of ``rows[i]`` in each shot lane.
    """
    k, words = coins.shape
    u = rows.shape[0]
    out = np.zeros((u, words), dtype=np.uint64)
    if k == 0 or u == 0:
        return out
    cost = np.cumsum(k + 8 * words + 8 + _popcount(rows) * (8 * words + 18))
    budget = _coin_block_bytes(k, words)
    lo = 0
    while lo < u:
        spent = int(cost[lo - 1]) if lo else 0
        hi = max(lo + 1, int(np.searchsorted(cost, spent + budget, side="right")))
        r, cols = np.nonzero(_unpack(rows[lo:hi], k))
        if cols.size:
            starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
            out[lo + r[starts]] = np.bitwise_xor.reduceat(coins[cols], starts, axis=0)
        lo = hi
    return out


def _key_strings(packed: dict[bytes, int], clbits: int) -> dict[str, int]:
    """Turn counts keyed by packed clbits into counts keyed by bitstrings.

    Args:
        packed: The counts, each key the clbits packed little-endian (clbit c in bit c % 8
            of byte c // 8).
        clbits: The number of clbits.

    Returns:
        The counts keyed by ``clbits``-character strings, clbit 0 rightmost, in ascending
        key order.
    """
    out: dict[str, int] = {}
    for raw, n in packed.items():
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=clbits,
                             bitorder="little")
        out[(bits[::-1] + ord("0")).tobytes().decode("ascii")] = n
    return {k: out[k] for k in sorted(out)}


def _tally(keys: np.ndarray, into: dict[bytes, int]) -> None:
    """Count the rows of packed keys into ``into``.

    Keys of at most 8 bytes are counted as one uint64 each; wider ones as rows.

    Args:
        keys: ``(count, nb)`` uint8, one packed key per shot.
        into: The counts by key bytes; updated in place.
    """
    nb = keys.shape[1]
    if nb <= 8:
        wide = np.zeros((keys.shape[0], 8), dtype=np.uint8)
        wide[:, :nb] = keys
        vals, counts = np.unique(wide.view(_LE_U64).ravel(), return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            raw = int(v).to_bytes(8, "little")[:nb]
            into[raw] = into.get(raw, 0) + c
        return
    rows, counts = np.unique(keys, axis=0, return_counts=True)
    for row, c in zip(rows, counts.tolist()):
        raw = row.tobytes()
        into[raw] = into.get(raw, 0) + c


class StaticRun(NamedTuple):
    """What ``run_static`` returns.

    Attributes:
        counts: The counts, keys over every clbit, clbit 0 rightmost, ascending.
        gates: The number of gates applied (identities not counted).
        channels: The number of channel occurrences.
        coins: The number of coins drawn (random terminal measurements).
        chunk: The chunk size, in shots.
    """

    counts: dict[str, int]
    gates: int
    channels: int
    coins: int
    chunk: int


def run_static(program: StaticProgram, clbit_map: Sequence[int | None], shots: int,
               coin_rng: np.random.Generator,
               channel_keys: Callable[[int], np.ndarray],
               check_coins: Callable[[int], None]) -> StaticRun:
    """Sample ``shots`` terminal outcomes of a lowered static Clifford circuit.

    Args:
        program: From ``lower_static``.
        clbit_map: For each clbit, the qubit its last measurement reads, or None for a clbit
            nothing measures into, which reads 0 (``engine._terminal_clbit_map``).
        shots: 1 or more.
        coin_rng: The coins' stream: shot word w of coin j is word ``w * k + j`` of its raw
            output (k the coins), so the counts do not depend on the chunking.
        channel_keys: Maps channel occurrence c to its two uint64 seeds
            (``qhubsim.pauli_draws.pauli_words``), which draw shot t's string by
            its number, whatever the chunk.
        check_coins: Called with the number of coins before the first shot is drawn; it
            raises to refuse the run.

    Returns:
        The counts (keys over every clbit, clbit 0 rightmost, ascending) with the gates,
        channel occurrences, coins and chunk size of the run.

    Raises:
        InternalError: If no clbit reads a qubit, or the counts do not sum to ``shots``
            (``INTERNAL_INVARIANT``).
    """
    n = program.num_qubits
    measured = sorted({q for q in clbit_map if q is not None})
    width = len(clbit_map)
    if not measured:
        raise invariant("stabilizer route: nothing is measured")
    pos = {q: i for i, q in enumerate(measured)}
    tab = Tableau(n, len(measured))
    first_channel = None
    for i, step in enumerate(program.steps):
        if isinstance(step, _GateStep):
            tab.apply(step.table, step.qubits)
        elif first_channel is None:
            first_channel = i
    forms = terminal_forms(tab, measured)
    del tab
    k = forms.num_coins
    check_coins(k)
    if k:            # A's distinct rows: rows[inverse[i]] is measured qubit i's
        rows, inverse = np.unique(forms.words, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
    noisy = first_channel is not None
    frame_steps = program.steps[first_channel:] if noisy else []
    seeds = {s.occurrence: channel_keys(s.occurrence) for s in frame_steps
             if isinstance(s, _ChannelStep)}
    chunk = chunk_shots(n, len(measured), width, shots, noisy)
    used = [c for c, q in enumerate(clbit_map) if q is not None]
    src = np.array([pos[cast(int, clbit_map[c])] for c in used], dtype=np.intp)
    base = np.where(forms.constant.astype(bool), _ALL, np.uint64(0))
    packed: dict[bytes, int] = {}
    done = 0
    while done < shots:
        count = min(chunk, shots - done)
        words = -(-count // 64)
        if k:
            coins = coin_rng.bit_generator.random_raw(words * k).reshape(words, k).T
            out = _coin_lanes(rows, coins)[inverse]                 # (m, words)
            del coins
            out ^= base[:, None]
        else:
            out = np.repeat(base[:, None], words, axis=1)
        if noisy:
            fx = np.zeros((n, words), dtype=np.uint64)
            fz = np.zeros((n, words), dtype=np.uint64)
            mix = CounterMix(done, count)                # shared by the chunk's channels
            for step in frame_steps:
                if isinstance(step, _GateStep):
                    conjugate_frames(fx, fz, step.table, step.qubits)
                    continue
                bx, bz = pauli_words(step.channel, seeds[step.occurrence], done, count, mix)
                qs = list(step.qubits)
                fx[qs] ^= bx
                fz[qs] ^= bz
            out ^= fx[measured]
            del fx, fz, mix
        bits = _unpack(out, count)                                   # (m, count)
        keys = np.zeros((count, width), dtype=np.uint8)
        keys[:, used] = bits[src].T
        _tally(np.packbits(keys, axis=1, bitorder="little"), packed)
        done += count
    counts = _key_strings(packed, width)
    if sum(counts.values()) != shots:
        raise invariant(f"stabilizer route: counts sum to {sum(counts.values())}, expected "
                        f"{shots}")
    return StaticRun(counts, program.gates, program.channels, k, chunk)


__all__ = ["CLIFFORD_TOL", "IDENTITY_TABLE", "STABILIZER_CHUNK_BYTES", "CliffordTable",
           "Outcome", "PauliChannel", "StaticProgram", "StaticRun", "Tableau", "TerminalForms",
           "apply_table", "block_matrix", "chain_phase", "chunk_shots",
           "circuit_is_clifford", "clifford_offence", "clifford_table", "conjugate_frames",
           "counts_bytes", "gate_table", "lower_static", "pair_phase", "pauli_channel",
           "run_static", "static_bytes", "tableau_bytes", "terminal_forms"]
