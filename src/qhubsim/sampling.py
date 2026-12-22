# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sampling: draw basis-state indices from ``|ψ|²`` and count them as Qiskit-style keys.

Two-level sampler
-----------------
A single cumulative sum over 2^N single-precision probabilities stops growing once its running
total is about 2^24 times an entry, so later outcomes are drawn too rarely or never.
``sample_indices`` works in two levels instead:

1. **Blocks.** ``probs`` is viewed as rows of ``BLOCK`` = 2^16 entries and each row is
   summed in float64. Each sample picks a block by ``searchsorted`` on the cumulative block
   weights.
2. **Inside the block.** The samples are grouped by block (one ``argsort``). The selected
   blocks are gathered in chunks, each row is turned into weights relative to its block sum,
   and the chunk is cumulated. A second uniform per sample then picks the entry with one
   ``searchsorted`` on the chunk's cumulative weights. The indices are scattered back into
   draw order.

Only the block sums and the gathered blocks are widened: no float64 copy of the whole of
``probs`` is made. A chunk's temporaries come to about ``probs.nbytes`` (16 bytes per gathered
entry, and at most 1024 blocks). Level 1 holds a few arrays of one entry
per sample at once (the uniforms, the block ids, their sort order and the result: some 40
bytes per sample), so its memory grows with ``n``; level 2's per-sample temporaries are
bounded (2^21 samples at a time). An array of up to 2^16 entries is one block.

``sample_rows`` samples many such arrays, the rows of a matrix, in one pass: each row is a
block whose sample count is given, so only level 2 runs.

Integer weights
---------------
Both levels cumulate int64 weights. A block's weight is its share of the total scaled to
2^62. An entry's weight is its share of its block scaled to 2^51. Integer sums are exact in
any order, so the cumulative weights never decrease on any backend (a parallel floating-point
scan need not be monotone). An entry or block of probability zero gets weight zero and covers
an empty interval. A draw is clamped to its total minus one. So a uniform at or past the top
of its range lands on the last entry of non-zero probability, never on a zero-probability
entry or past the end. Level 1 resolves about 2^-53 of the total, not the 2^-62 of its
weights: its draw is a float64 uniform (53 bits) scaled to the block weights, so a block's
probability is off by up to about 2^-53, and a block lighter than that may never be drawn.
Level 2 drops an entry lighter than 2^-51 of its block (its uniform's 2^-53 is finer).
Both are finer than the 2^-24 relative precision of a float32 probability.

Randomness
----------
``sample_indices`` takes its uniforms from ``xp.random.default_rng(seed).random``: the same
seed on the same backend gives the same indices. NumPy and CuPy streams differ.
``sample_rows`` takes them from its caller, in row order, so the indices do not depend on how
the rows are grouped into calls.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .backend import Backend
from .errors import invariant

BLOCK_BITS = 16
"""``log2`` of ``BLOCK``, 16."""
BLOCK = 1 << BLOCK_BITS
"""Entries per block of the first sampling level, 2^16 = 65,536."""

_BLOCK_SCALE = float(1 << 62)
"""A block's integer weight is its share of the total times this. The weights sum to at
most 2^62 (1 + ε), clear of int64 overflow."""

_ENTRY_BITS = 51
_ENTRY_SCALE = float(1 << _ENTRY_BITS)
"""An entry's integer weight is its share of its block sum times this."""

_MAX_CHUNK_BLOCKS = 1 << (62 - _ENTRY_BITS - 1)
"""At most this many (1024) gathered blocks per chunk: their weights then sum to at most
2^61 (1 + ε), and a chunk holds at most 2^26 entries."""

_GATHER_BYTES_PER_ENTRY = 16
"""Peak temporaries per gathered entry: a float64 and an int64 copy."""

_SAMPLES_PER_PASS = 1 << 21
"""Samples whose per-sample temporaries (about ten int64 or float64 each) are live at once."""

_DEVICE_KEY_BITS = 63
"""Keys of up to this many clbits are built as int64 on the device; wider ones on the host."""


def _count(value: Any, what: str) -> int:
    """``value`` as a non-negative Python int, or InternalError.

    Args:
        value: Anything ``operator.index`` accepts (a Python or NumPy integer).
        what: The name of the quantity, for the error message.

    Returns:
        ``operator.index(value)``.

    Raises:
        InternalError: ``value`` is not an integer or is negative (``INTERNAL_INVARIANT``).
    """
    try:
        v = operator.index(value)
    except TypeError as exc:
        raise invariant(f"{what} = {value!r} is not an integer") from exc
    if v < 0:
        raise invariant(f"{what} = {v} is negative")
    return v


def sample_indices(backend: Backend, probs: Any, n: int, seed: int) -> Any:
    """Draw ``n`` basis-state indices from the distribution ``probs``.

    Args:
        backend: The array backend; ``probs`` and the result live on its device.
        probs: A 1-D real ``xp`` array (float32 or float64) of non-negative weights, normally
            ``|ψ|²`` of length 2^N. It need not sum to 1: it is normalised by its float64
            total. A length above ``BLOCK`` must be a multiple of it, as 2^N is.
        n: The number of samples, ≥ 0; 0 returns an empty array without reading the
            values of ``probs``.
        seed: The non-negative seed of ``xp.random.default_rng``.

    Returns:
        An ``xp`` int64 array of shape ``(n,)``, in draw order. Index j appears with
        probability ``probs[j] / sum(probs)``, and an entry of probability 0 never appears.
        The same seed on the same backend gives the same array.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``n`` or ``seed`` is not a non-negative
            integer, or ``probs`` is not 1-D, is empty, is not real floating point, has a
            length the blocks do not divide, has a total that is zero, negative or not
            finite, or has a block with a negative sum. The engine checks user input before
            it gets here.
    """
    xp = backend.xp
    n = _count(n, "n")
    seed = _count(seed, "seed")
    probs = xp.asarray(probs)
    if probs.ndim != 1:
        raise invariant(f"probs has shape {tuple(probs.shape)}; it must be 1-D")
    if probs.size == 0:
        raise invariant("probs is empty")
    if np.dtype(probs.dtype).kind != "f":
        raise invariant(f"probs has dtype {probs.dtype}; it must be real floating point")
    if probs.size > BLOCK and probs.size % BLOCK:
        raise invariant(f"probs has {probs.size} entries, not a multiple of the block "
                        f"size {BLOCK}")
    if n == 0:
        return xp.zeros(0, dtype=xp.int64)
    rng = xp.random.default_rng(seed)
    return _sample_with(backend, probs, n, lambda m: rng.random(m))


def _sample_with(backend: Backend, probs: Any, n: int, draw: Callable[[int], Any]) -> Any:
    """The two-level sampler of ``sample_indices`` with its uniform source as a parameter.

    ``draw(m)`` returns ``m`` float64 uniforms in [0, 1) on the device. They are consumed as
    ``n`` for the blocks, in draw order, then ``n`` for the entries, in block order, in
    pieces. ``probs`` is a checked, non-empty 1-D real array and ``n`` ≥ 1.

    Args:
        backend: The array backend ``probs`` lives on.
        probs: The weights, checked by ``sample_indices``; a length above ``BLOCK``
            is a multiple of it.
        n: The number of samples, ≥ 1.
        draw: The uniform source, ``draw(m)`` → ``m`` float64 uniforms in [0, 1).

    Returns:
        An ``xp`` int64 array of shape ``(n,)``: the sampled indices, in draw order.

    Raises:
        InternalError: ``probs`` has a total that is zero, negative or not finite, a block
            with a negative sum, or integer block weights whose sum is not positive
            (``INTERNAL_INVARIANT``).
    """
    xp = backend.xp
    width = min(BLOCK, probs.size)
    nblocks = probs.size // width
    rows = probs.reshape(nblocks, width)
    bsum = rows.sum(axis=1, dtype=xp.float64)
    total, lowest = (float(v) for v in backend.to_host(xp.stack((bsum.sum(), bsum.min()))))
    if not (math.isfinite(total) and total > 0.0):
        raise invariant(f"probs sums to {total}; it needs a finite, positive total")
    if lowest < 0.0:
        raise invariant(f"a block of probs sums to {lowest} < 0; probabilities are "
                        f"non-negative")

    # ---- level 1: one block per sample
    cum_blocks = xp.cumsum(((bsum / total) * _BLOCK_SCALE).astype(xp.int64))
    weight = int(cum_blocks[-1])
    if weight <= 0:  # the heaviest block has at least 2^62 / nblocks units
        raise invariant(f"block weights sum to {weight}")
    t = (draw(n) * float(weight)).astype(xp.int64)
    xp.clip(t, 0, weight - 1, out=t)
    blk = xp.searchsorted(cum_blocks, t, side="right")
    del t, cum_blocks

    # ---- group the samples by block; blk becomes the sorted block ids
    order = xp.argsort(blk)
    blk = xp.take(blk, order)
    starts = xp.empty(n, dtype=bool)
    starts[0] = True
    starts[1:] = blk[1:] != blk[:-1]
    first = xp.flatnonzero(starts)       # where each selected block's samples begin
    del starts
    selected = xp.take(blk, first)       # the selected blocks, ascending

    # ---- level 2: the entry inside the block, a chunk of selected blocks at a time
    per = max(1, min(_MAX_CHUNK_BLOCKS,
                     probs.nbytes // (_GATHER_BYTES_PER_ENTRY * width)))
    bounds = [*backend.to_host(first[::per]).tolist(), n]
    for k in range(len(bounds) - 1):
        _pick_in_blocks(xp, rows, bsum, selected[k * per:(k + 1) * per], blk,
                        bounds[k], bounds[k + 1], draw)
    out = xp.empty(n, dtype=xp.int64)
    out[order] = blk
    return out


def sample_rows(backend: Backend, probs: Any, n: int, draw: Callable[[int], Any]) -> Any:
    """Draw ``n`` basis-state indices from each row of ``probs``, all rows in one pass.

    A row's indices depend on its own weights and uniforms only, not on the other rows.

    Args:
        backend: The array backend; ``probs`` and the result live on its device.
        probs: A real ``xp`` array of non-negative weights, one distribution per row: at most
            ``_MAX_CHUNK_BLOCKS`` rows of at most ``BLOCK`` entries. A row need not sum to 1.
        n: The number of samples per row, ≥ 1.
        draw: The uniform source, ``draw(m)`` → ``m`` float64 uniforms in [0, 1) on the
            device. It is asked for ``n`` per row, in row order, in pieces.

    Returns:
        An ``xp`` int64 array of shape ``(rows * n,)``: the first row's indices, then the
        second's, and so on. An entry of probability 0 never appears.

    Raises:
        InternalError: A row has a total that is zero, negative or not finite
            (``INTERNAL_INVARIANT``).
    """
    xp = backend.xp
    rows, width = probs.shape
    totals = probs.sum(axis=1, dtype=xp.float64)
    for total in backend.to_host(totals).tolist():
        if not 0.0 < total < math.inf:
            raise invariant(f"a row of probs sums to {total}; it needs a finite, positive total")
    sel = xp.arange(rows, dtype=xp.int64)
    out = xp.repeat(sel, n)
    _pick_in_blocks(xp, probs, totals, sel, out, 0, rows * n, draw)
    out %= width                         # row * width + position -> position
    return out


def _pick_in_blocks(xp: Any, rows: Any, bsum: Any, sel: Any, blk: Any, a: int, b: int,
                    draw: Callable[[int], Any]) -> None:
    """Level 2 of the sampler for one chunk of selected blocks, in place on ``blk``.

    ``blk[a:b]`` holds the sorted block ids of the samples that fell in the blocks ``sel``;
    each is overwritten with the basis-state index its sample draws inside its block (block
    id × block width + position). The chunk's rows are gathered, widened to float64, scaled
    to integer weights relative to their block sums (``_ENTRY_SCALE``) and cumulated
    back to back; the samples are then resolved ``_SAMPLES_PER_PASS`` at a time.

    Args:
        xp: The array module, ``numpy`` or ``cupy``.
        rows: ``probs`` viewed as ``(nblocks, width)``.
        bsum: The float64 block sums, shape ``(nblocks,)``.
        sel: The ids of this chunk's selected blocks, ascending, each with a positive sum.
        blk: The sorted block ids of all samples, shape ``(n,)``; ``blk[a:b]`` is
            overwritten.
        a: The first sample of the chunk in ``blk``.
        b: One past the last sample of the chunk.
        draw: The uniform source, ``draw(m)`` → ``m`` float64 uniforms in [0, 1).
    """
    width = rows.shape[1]
    w = xp.take(rows, sel, axis=0).astype(xp.float64, copy=False)
    w /= xp.take(bsum, sel)[:, None]
    w *= _ENTRY_SCALE
    wi = w.astype(xp.int64)
    del w
    cum = xp.cumsum(wi.reshape(-1))      # rows back to back: row r's own sums plus an offset
    del wi
    ends = cum[width - 1::width]
    lo = xp.zeros_like(ends)
    lo[1:] = ends[:-1]
    tot = ends - lo                      # each row's integer total, > 0 for a selected block
    for s0 in range(a, b, _SAMPLES_PER_PASS):
        s1 = min(b, s0 + _SAMPLES_PER_PASS)
        r = xp.searchsorted(sel, blk[s0:s1])    # the sample's row in this chunk
        v = xp.take(tot, r)
        t = (draw(s1 - s0) * v.astype(xp.float64)).astype(xp.int64)
        xp.minimum(t, v - 1, out=t)
        t += xp.take(lo, r)
        pos = xp.searchsorted(cum, t, side="right")   # a position inside row r
        pos -= r * width
        blk[s0:s1] = xp.take(sel, r) * width + pos


def counts_from_indices(backend: Backend, indices: Any,
                        clbit_of_qubit: Sequence[int | None],
                        num_clbits: int) -> dict[str, int]:
    """Count sampled indices as classical-register keys.

    Args:
        backend: The array backend ``indices`` lives on.
        indices: A 1-D integer ``xp`` array of basis-state indices (bit q is qubit q).
        clbit_of_qubit: ``clbit_of_qubit[q]`` is the clbit that receives qubit q's bit, or
            ``None`` when qubit q is not measured. Qubits past its end are not measured.
            No two qubits share a clbit.
        num_clbits: The key width, ≥ 0.

    Returns:
        A host ``dict`` from key to count, with only the keys that occur. A key has exactly
        ``num_clbits`` characters ``0``/``1``, clbit 0 rightmost; a clbit no qubit writes
        reads ``0``. ``num_clbits == 0`` gives the single key ``""``. No indices give ``{}``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``num_clbits`` is negative or not an
            integer, a clbit is not an integer in ``[0, num_clbits)``, two qubits share a
            clbit, ``indices`` is not a 1-D integer array, or (with indices to count) a
            measured qubit is 63 or above, a bit an int64 index does not have.
    """
    xp = backend.xp
    width = _count(num_clbits, "num_clbits")
    measured: list[tuple[int, int]] = []
    for q, c in enumerate(clbit_of_qubit):
        if c is None:
            continue
        try:
            c = operator.index(c)
        except TypeError as exc:
            raise invariant(f"clbit_of_qubit[{q}] = {c!r} is not an integer") from exc
        if not 0 <= c < width:
            raise invariant(f"clbit_of_qubit[{q}] = {c} is outside [0, {width})")
        measured.append((q, c))
    if len({c for _, c in measured}) != len(measured):
        raise invariant(f"two qubits write the same clbit in {list(clbit_of_qubit)!r}")
    idx = xp.asarray(indices)
    if idx.ndim != 1 or np.dtype(idx.dtype).kind not in "iu":
        raise invariant(f"indices has shape {tuple(idx.shape)} and dtype {idx.dtype}; "
                        f"it must be a 1-D integer array")
    n = int(idx.size)
    if n == 0:
        return {}
    if width == 0:
        return {"": n}
    fmt = f"0{width}b"
    # Qubits whose clbit is the same distance away move together: one mask and one shift.
    groups: dict[int, int] = {}
    for q, c in measured:
        if q >= _DEVICE_KEY_BITS:   # an int64 index has no such bit: its clbit would read 0
            raise invariant(f"qubit {q} is measured into clbit {c}, but an int64 index holds "
                            f"qubits 0 to {_DEVICE_KEY_BITS - 1} only")
        groups[c - q] = groups.get(c - q, 0) | (1 << q)

    if width <= _DEVICE_KEY_BITS:
        idx = idx.astype(xp.int64, copy=False)
        key = None
        for shift, mask in groups.items():
            part = idx & mask
            if shift > 0:
                part <<= shift
            elif shift < 0:
                part >>= -shift
            if key is None:
                key = part
            else:
                key |= part
        if key is None:
            key = xp.zeros(n, dtype=xp.int64)
        values, counts = xp.unique(key, return_counts=True)
        return {format(v, fmt): int(c) for v, c in zip(backend.to_host(values).tolist(),
                                                       backend.to_host(counts).tolist())}

    # Wider than an int64: count the distinct indices on the device, build keys on the host.
    values, counts = xp.unique(idx, return_counts=True)
    out: dict[str, int] = {}
    for v, c in zip(backend.to_host(values).tolist(), backend.to_host(counts).tolist()):
        k = 0
        for shift, mask in groups.items():
            part = v & mask
            k |= part << shift if shift >= 0 else part >> -shift
        s = format(k, fmt)
        out[s] = out.get(s, 0) + int(c)
    return out


__all__ = ["BLOCK", "BLOCK_BITS", "counts_from_indices", "sample_indices", "sample_rows"]
