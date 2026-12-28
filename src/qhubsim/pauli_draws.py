# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pauli-channel draws for the tableau routes, bit-packed across shots.

NumPy only, host side. ``pauli_words`` is the draw both tableau routes make (the static
``stabilizer`` sampler in ``qhubsim.clifford``, the per-shot tableaux in
``qhubsim.clifford_dynamic``); ``splitmix`` also gives the dynamic route its
outcome coins.

Channel draws
-------------
``pauli_words`` draws a channel occurrence's Pauli string for every shot of a chunk at once,
bit-sliced: first the shots it *hits* (any string but the identity), each with probability
``p`` (the channel's non-identity weight) to a resolution of 2^-64 (``bernoulli_words``:
exactly ``p`` for ``p >= 2^-12``, the float64's own bits, else ``p`` rounded down to a multiple
of 2^-64), by comparing a 64-bit uniform per shot with ``p · 2^64`` one bit plane at a time
across 64 shots per word, stopping once every shot is decided (about 8 planes per word): O(shots
/ 64). Then each hit shot draws its string among the non-identity ones by a 53-bit uniform:
depolarizing uniformly over its 4^k - 1, another channel by its weights. The random words
are splitmix64 finalisers keyed by the occurrence's two seeds (``stream_hash``) and indexed by
the shot (its word and plane, or its number), so a chunk draws what the whole run draws for
its shots, whatever the chunking.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import invariant
from .noise import depolarizing_weights

if TYPE_CHECKING:
    from .clifford import PauliChannel

_ONE = np.uint64(1)
_ALL = np.uint64(0xFFFF_FFFF_FFFF_FFFF)
_LE_U64 = np.dtype("<u8")
"""The tableau routes' word constants (one, all lanes set, the little-endian word type), here
for ``qhubsim.clifford`` and ``qhubsim.clifford_dynamic`` too."""
_TWO64 = 18446744073709551616.0           # 2^64 as a float: p * _TWO64 is exact
_UNIT53 = 1.0 / 9007199254740992.0        # 2^-53

# splitmix64 (Steele, Lea and Flood 2014): the increment and the finaliser's constants
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_SH30, _SH27, _SH31, _SH11 = (np.uint64(s) for s in (30, 27, 31, 11))

# Pauli codes as noise.py numbers them: 0 I, 1 X, 2 Y, 3 Z.
_CODE_X = np.array([0, 1, 1, 0], dtype=np.uint8)
_CODE_Z = np.array([0, 0, 1, 1], dtype=np.uint8)

HIT_BYTES = 64
"""Bytes budgeted per shot of a noisy chunk for a channel draw's working arrays (64).

``pauli_words`` allocates them per hit shot. The peak is about 40 bytes per hit while the
hash runs (the hit's word, lane bit and shot index, and the finaliser's array and one
temporary, 8 bytes each) and 40 + k while a k-qubit channel's codes are built (k <= 10, so at
most 50); each array is freed as soon as it is used. ``tests/test_clifford.py`` measures a
10-qubit depolarizing channel that hits every shot."""

MIX_CACHE_BYTES = 16
"""Most bytes per shot of a chunk that its ``CounterMix`` holds (16).

64 bit planes of one word per 64 shots, and one word per shot. Counted beside ``HIT_BYTES``
by the tableau routes' byte models."""


def splitmix(key: Any, counter: np.ndarray) -> np.ndarray:
    """splitmix64's output number ``counter`` from the state ``key``.

    The finaliser of ``key + (counter + 1) * golden``, wrapping. One stream's draws: two keys
    that differ by m golden steps give the same values m counters apart, so the draws of
    several streams use ``stream_hash``; the ``stabilizer_dynamic`` route's outcome coins,
    one stream, use this.

    Args:
        key: The generator state, anything ``numpy.uint64`` takes.
        counter: The output numbers, a uint64 array (or anything that converts to one).

    Returns:
        A uint64 array of ``counter``'s shape, one 64-bit output per counter.
    """
    z = np.uint64(key) + (np.asarray(counter, dtype=np.uint64) + _ONE) * _GOLDEN
    z = (z ^ (z >> _SH30)) * _MIX1
    z = (z ^ (z >> _SH27)) * _MIX2
    out: np.ndarray = z ^ (z >> _SH31)
    return out


def _mix_in_place(z: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser of ``z + golden`` (uint64, wrapping), written into ``z``.

    The same values as ``dynamic._mix``, with one temporary at a time.

    Args:
        z: A uint64 array, overwritten.

    Returns:
        ``z``, now holding the finalised values.
    """
    z += _GOLDEN
    z ^= z >> _SH30
    z *= _MIX1
    z ^= z >> _SH27
    z *= _MIX2
    z ^= z >> _SH31
    return z


def _mix(x: Any) -> np.ndarray:
    """``_mix_in_place`` on a new copy of ``x``.

    Args:
        x: The values, anything ``numpy.array`` converts to uint64.

    Returns:
        A new uint64 array of ``x``'s shape; ``x`` is left as it is.
    """
    return _mix_in_place(np.array(x, dtype=np.uint64))


def stream_hash(key: Any, counter: np.ndarray) -> np.ndarray:
    """A uint64 for draw ``counter`` of the stream keyed ``key``.

    The finaliser of ``key`` XOR the finalised counter, as ``dynamic._hash`` keys its draws
    (module docstring, "Channel draws"). The counter is mixed before it meets the key, so the
    streams of two keys are not shifts of one sequence, as ``splitmix``'s can be. The
    inner half does not depend on the key: ``CounterMix`` keeps it for a chunk's channel
    occurrences.

    Args:
        key: The stream's key, anything ``numpy.uint64`` takes.
        counter: The draw numbers, a uint64 array (or anything that converts to one).

    Returns:
        A uint64 array of ``counter``'s shape holding ``mix(key ^ mix(counter))``, ``mix``
        the splitmix64 finaliser of its argument plus the golden increment.
    """
    m = _mix(counter)
    m ^= np.uint64(key)
    return _mix_in_place(m)


def _keyed(key: Any, mixed: np.ndarray) -> np.ndarray:
    """The outer half of ``stream_hash``, ``mix(key ^ mixed)``, written into ``mixed``.

    Args:
        key: The stream's key, anything ``numpy.uint64`` takes.
        mixed: ``mix(counter)`` for the wanted counters, a fresh uint64 array that this
            overwrites.

    Returns:
        ``mixed``, now ``stream_hash(key, counter)``.
    """
    mixed ^= np.uint64(key)
    return _mix_in_place(mixed)


class CounterMix:
    """The key-independent half of ``stream_hash``, ``mix(counter)``, for one chunk.

    It serves the channel draws of the chunk of shots ``first .. first + count - 1``: bit
    plane i of word w, counter ``64 (first / 64 + w) + i`` (``bernoulli_words``), and
    shot s, counter s (``pauli_words``). Each array is made the first time a draw asks
    for it and kept, so every channel occurrence of the chunk shares it and pays one
    finaliser pass, ``mix(key ^ cached)``: the values of ``stream_hash`` exactly. At most
    ``MIX_CACHE_BYTES`` per shot (``nbytes``).

    Args:
        first: The chunk's first shot, a multiple of 64.
        count: The number of shots in the chunk.

    Raises:
        InternalError: ``first`` is not a multiple of 64 (``INTERNAL_INVARIANT``).

    Attributes:
        first: The chunk's first shot, a multiple of 64.
        count: The number of shots in the chunk.
        words: The number of 64-shot words, ``ceil(count / 64)``.
    """

    def __init__(self, first: int, count: int) -> None:
        if first % 64:
            raise invariant(f"CounterMix: first shot {first} is not a multiple of 64")
        self.first, self.count = int(first), int(count)
        self.words = -(-self.count // 64)
        self._planes: list[np.ndarray | None] = [None] * 64
        self._shots: np.ndarray | None = None

    def plane(self, i: int) -> np.ndarray:
        """``mix(64 (first / 64 + w) + i)`` for the chunk's words w, uint64 (read-only use).

        Args:
            i: The bit plane, 0 to 63.

        Returns:
            The cached array, shape ``(words,)``, made on the first call for ``i``; callers
            must not modify it.
        """
        got = self._planes[i]
        if got is None:
            c = np.uint64(self.first // 64) + np.arange(self.words, dtype=np.uint64)
            c *= np.uint64(64)
            c += np.uint64(i)
            got = self._planes[i] = _mix_in_place(c)
        return got

    def shots(self) -> np.ndarray:
        """``mix(s)`` for the chunk's shots s from ``first``, uint64 (read-only use).

        Returns:
            The cached array, shape ``(count,)``, made on the first call; callers must not
            modify it.
        """
        if self._shots is None:
            self._shots = _mix_in_place(np.uint64(self.first)
                                        + np.arange(self.count, dtype=np.uint64))
        return self._shots

    @property
    def nbytes(self) -> int:
        """Bytes the arrays made so far hold."""
        return (sum(a.nbytes for a in self._planes if a is not None)
                + (self._shots.nbytes if self._shots is not None else 0))


def bernoulli_words(p: float, key: Any, first_word: int, words: int,
                    mix: CounterMix | None = None) -> np.ndarray:
    """``words`` uint64 words of lanes each set with probability ``p``.

    Lane t of word w is set when the 64-bit uniform of shot ``64 (first_word + w) + t`` is
    below ``P = floor(p · 2^64)``, so with probability ``P / 2^64`` (``p`` itself when
    ``p >= 2^-12``, else ``p`` to 2^-64). ``p <= 0`` sets none, ``p >= 1`` all.

    The comparison runs from the uniform's top bit down, 64 lanes per word: plane i's bits
    are ``stream_hash(key, 64 w + i)``; a lane is decided at the first plane where its bit and
    P's differ (below if P's bit is 1), and a word leaves the loop once all its lanes are
    decided or P has no set bit left (about 8 planes per word, at most P's lowest set bit).
    ``mix``, the chunk's ``CounterMix`` (its words those of this call), supplies the
    counters' inner hash: the same words, one finaliser pass per plane instead of two.

    Args:
        p: The probability of each lane.
        key: The stream's key (a channel occurrence's hit seed).
        first_word: The index of the first word in the run, the chunk's first shot / 64.
        words: The number of words.
        mix: The chunk's ``CounterMix`` for the same words, or None to hash the
            counters here.

    Returns:
        A uint64 array of shape ``(words,)``; bit t of word w is lane t.

    Raises:
        InternalError: ``mix`` covers other words than this call's
            (``INTERNAL_INVARIANT``).
    """
    if mix is not None and (mix.first // 64 != first_word or mix.words != words):
        raise invariant(f"bernoulli_words: a CounterMix of words {mix.first // 64}.. "
                        f"({mix.words}) for words {first_word}.. ({words})")
    if not p > 0.0:
        return np.zeros(words, dtype=np.uint64)
    if p >= 1.0:
        return np.full(words, _ALL, dtype=np.uint64)
    threshold = int(p * _TWO64)                   # exact: p * 2^64 is a float, then floored
    lt = np.zeros(words, dtype=np.uint64)
    if threshold == 0 or words == 0:
        return lt
    eq = np.full(words, _ALL, dtype=np.uint64)
    live = np.arange(words, dtype=np.int64)
    base = (np.uint64(first_word) + live.astype(np.uint64)) * np.uint64(64)
    for plane in range(64):
        shift = 63 - plane
        bits = (stream_hash(key, base[live] + np.uint64(plane)) if mix is None
                else _keyed(key, mix.plane(plane)[live]))
        e = eq[live]
        if (threshold >> shift) & 1:
            lt[live] |= e & ~bits
            e &= bits
        else:
            e &= ~bits
        eq[live] = e
        if (threshold & ((1 << shift) - 1)) == 0:   # no set bit left: an equal lane is >= P
            break
        live = live[e != 0]
        if live.size == 0:
            break
    return lt


def hit_law(channel: PauliChannel) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
    """The channel's non-identity weight, and the map from a hit shot's uniform to its string.

    A depolarizing channel draws uniformly over its 4^k - 1 non-identity strings (base-4
    digit j on ``qubits[j]``); another channel by the weights of its non-identity strings, a
    string of weight 0 never.

    Args:
        channel: The Pauli channel, on k qubits.

    Returns:
        The pair ``(p, pick)`` of the probability ``p`` that a shot is hit, at most 1, and
        ``pick(u)``, which maps the hit shots' uniforms in [0, 1) (float64, ``(hits,)``) to their
        strings' Pauli codes, uint8 ``(hits, k)``, 0 I 1 X 2 Y 3 Z, column j on the
        channel's ``qubits[j]``.

    Raises:
        InternalError: A channel that is not depolarizing carries no strings or no
            probabilities (``INTERNAL_INVARIANT``).
    """
    k = channel.num_qubits
    if channel.depolarizing is not None:
        four = 4 ** k
        _first, each = depolarizing_weights(k, channel.depolarizing)
        shifts = 2 * np.arange(k, dtype=np.int64)

        def depolarizing(u: np.ndarray) -> np.ndarray:
            """The Pauli codes of strings drawn uniformly among the non-identity ones.

            Args:
                u: The hit shots' uniforms in [0, 1), float64, shape ``(hits,)``.

            Returns:
                uint8 ``(hits, k)``: column j is base-4 digit j of the string's index,
                1 to 4^k - 1.
            """
            idx = np.minimum((u * (four - 1)).astype(np.int64), four - 2)
            idx += 1
            codes = np.empty((u.size, k), dtype=np.uint8)
            digit = np.empty_like(idx)            # one temporary, not (hits, k) of them
            for j in range(k):
                np.right_shift(idx, shifts[j], out=digit)
                np.bitwise_and(digit, 3, out=digit)
                codes[:, j] = digit
            return codes

        return min(1.0, (four - 1) * each), depolarizing
    strings, probs = channel.strings, channel.probabilities
    if strings is None or probs is None:
        raise invariant("hit_law: a Pauli channel without strings")
    other = np.flatnonzero(strings.any(axis=1) & (probs > 0))
    if not other.size:
        return 0.0, lambda u: np.zeros((u.size, k), dtype=np.uint8)
    cum = np.cumsum(probs[other])

    def weighted(u: np.ndarray) -> np.ndarray:
        """The Pauli codes of strings drawn by the weights of the non-identity strings.

        Args:
            u: The hit shots' uniforms in [0, 1), float64, shape ``(hits,)``.

        Returns:
            uint8 ``(hits, k)``: the rows of ``channel.strings`` drawn.
        """
        s = np.minimum(np.searchsorted(cum, u * cum[-1], side="right"), other.size - 1)
        codes: np.ndarray = strings[other[s]]
        return codes

    return min(1.0, float(cum[-1])), weighted


def pauli_words(channel: PauliChannel, keys: np.ndarray, first: int, count: int,
                mix: CounterMix | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The channel's Pauli string for shots ``first .. first + count - 1``, bit-sliced.

    A shot is hit with the channel's non-identity weight (``bernoulli_words``, keyed by
    ``keys[0]``); a hit shot s draws its string with the uniform ``stream_hash(keys[1], s)``'s
    top 53 bits (``hit_law``). The cost is O(count / 64) words plus O(1) per hit.
    ``mix``, the chunk's ``CounterMix`` (for these shots), supplies the counters' inner
    hash to both draws: the same strings, one finaliser pass instead of two.

    Args:
        channel: The Pauli channel, on k qubits.
        keys: The occurrence's two uint64 seeds: ``keys[0]`` keys the hits, ``keys[1]``
            the strings.
        first: The chunk's first shot, a multiple of 64.
        count: The number of shots in the chunk.
        mix: The chunk's ``CounterMix`` for the same shots, or None to hash the
            counters here.

    Returns:
        The pair ``(x, z)`` of uint64 arrays of shape ``(k, ceil(count / 64))`` with row j the
        channel's ``qubits[j]`` and lane t of word w shot ``first + 64 w + t`` (lanes past
        ``count`` are 0); a set bit in ``x`` (``z``) means the shot's Pauli on that qubit has an
        X (a Z) part.

    Raises:
        InternalError: ``first`` is not a multiple of 64, or ``mix`` covers other shots
            (``INTERNAL_INVARIANT``).
    """
    if first % 64:
        raise invariant(f"pauli_words: first shot {first} is not a multiple of 64")
    if mix is not None and (mix.first != first or mix.count != count):
        raise invariant(f"pauli_words: a CounterMix of shots {mix.first}.. ({mix.count}) for "
                        f"shots {first}.. ({count})")
    k = channel.num_qubits
    words = -(-count // 64)
    x = np.zeros((k, words), dtype=np.uint64)
    z = np.zeros((k, words), dtype=np.uint64)
    p_any, pick = hit_law(channel)
    hit = bernoulli_words(p_any, keys[0], first // 64, words, mix)
    tail = count - 64 * (words - 1)
    if words and tail < 64:
        hit[-1] &= (_ONE << np.uint64(tail)) - _ONE
    nz = np.flatnonzero(hit)
    if not nz.size:
        return x, z
    lanes = np.unpackbits(hit[nz].astype(_LE_U64).view(np.uint8).reshape(-1, 8), axis=1,
                          bitorder="little")                    # (words hit, 64)
    wi, lane = np.nonzero(lanes)       # two views of one (hits, 2) int64 buffer
    del lanes                          # the working arrays freed as they go (HIT_BYTES)
    word = nz[wi]
    vals = _ONE << lane.astype(np.uint64)
    rel = word * 64                    # the shot's place in the chunk, int64
    rel += lane
    del wi, lane
    if mix is None:
        shot = rel.astype(np.uint64)
        del rel
        shot += np.uint64(first)
        h = stream_hash(keys[1], shot)
        del shot
    else:
        h = _keyed(keys[1], mix.shots()[rel])
        del rel
    h >>= _SH11
    u = h.astype(np.float64)
    del h
    u *= _UNIT53
    codes = pick(u)
    del u
    for j in range(k):
        for out, table in ((x, _CODE_X), (z, _CODE_Z)):
            sel = table[codes[:, j]].astype(bool)
            if sel.any():
                np.bitwise_or.at(out[j], word[sel], vals[sel])
    return x, z


__all__ = ["HIT_BYTES", "MIX_CACHE_BYTES", "CounterMix", "bernoulli_words", "hit_law",
           "pauli_words", "splitmix", "stream_hash"]
