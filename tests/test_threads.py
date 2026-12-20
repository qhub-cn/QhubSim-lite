# SPDX-License-Identifier: AGPL-3.0-or-later
"""The CPU backend's thread pool (``qhubsim._threads``): how a pass is cut, that every piece
runs exactly once, errors, and the thread count's sources."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from qhubsim import _threads
from qhubsim.errors import UsageError


@pytest.fixture
def four(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four threads and a 64-element threshold."""
    monkeypatch.setattr(_threads, "_count", 4)
    monkeypatch.setattr(_threads, "MIN_PARALLEL_ELEMENTS", 64)


def test_small_arrays_and_one_thread_are_not_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_threads, "_count", 8)
    assert _threads.piece_count(_threads.MIN_PARALLEL_ELEMENTS - 1) == 1
    assert _threads.pieces(1 << 10, 1 << 10) == [(0, 1 << 10)]
    assert _threads.prefixes((2, 2, 1 << 8), 1 << 10) == [()]
    monkeypatch.setattr(_threads, "_count", 1)
    assert _threads.piece_count(1 << 30) == 1
    assert _threads.pieces(1 << 20, 1 << 30) == [(0, 1 << 20)]


def test_piece_count_grows_with_the_square_root_of_the_size(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_threads, "_count", 70)
    low = _threads.MIN_PARALLEL_ELEMENTS
    assert [_threads.piece_count(low << k) for k in range(11)] == \
        [4, 8, 8, 16, 16, 32, 32, 64, 64, 70, 70]
    assert _threads.piece_count(low << 20) == 70
    monkeypatch.setattr(_threads, "_count", 6)
    assert [_threads.piece_count(low << k) for k in (0, 1, 2, 20)] == [4, 6, 6, 6]


@pytest.mark.parametrize(("threads", "want"), [(70, 64), (64, 64), (128, 128), (6, 8), (3, 4)])
def test_prefixes_of_a_qubit_shaped_array_stay_near_the_thread_count(
        monkeypatch: pytest.MonkeyPatch, threads: int, want: int) -> None:
    """Axes of length 2 only allow powers of two: the nearest one within 1.5 times."""
    monkeypatch.setattr(_threads, "_count", threads)
    monkeypatch.setattr(_threads, "MIN_PARALLEL_ELEMENTS", 2)
    assert len(_threads.prefixes((2,) * 30, 1 << 30)) == want


@pytest.mark.parametrize("length", [1, 2, 3, 7, 8, 64, 1000, 4097])
def test_pieces_cover_the_axis_once(four: None, length: int) -> None:
    cuts = _threads.pieces(length, 1 << 20)
    assert 1 <= len(cuts) <= 8
    assert cuts[0][0] == 0 and cuts[-1][1] == length
    assert all(a < b for a, b in cuts)
    assert all(cuts[i][1] == cuts[i + 1][0] for i in range(len(cuts) - 1))


@pytest.mark.parametrize("shape", [(2, 2, 2, 512), (4096,), (3, 5, 7, 11), (2, 1024, 2),
                                   (1, 2, 2, 2, 2, 2, 2, 2, 64), (513, 9)])
def test_prefixes_cover_the_array_once(four: None, shape: tuple[int, ...]) -> None:
    seen = np.zeros(shape, dtype=np.int64)
    cuts = _threads.prefixes(shape, int(np.prod(shape)))
    assert len(cuts) > 1
    for idx in cuts:
        seen[idx] += 1
    assert (seen == 1).all()


def test_run_returns_results_in_order_on_several_threads(four: None) -> None:
    barrier = threading.Barrier(4)
    names: list[str] = []

    def work(i: int) -> int:
        names.append(threading.current_thread().name)
        barrier.wait(timeout=60)         # passes only when four calls run at once
        return i * i

    assert _threads.run(work, [0, 1, 2, 3]) == [0, 1, 4, 9]
    assert len(set(names)) == 4
    assert _threads.run(work, []) == []
    assert _threads.run(lambda i: i + 1, [41]) == [42]


def test_run_raises_after_every_call_has_ended(four: None) -> None:
    done: list[int] = []

    def work(i: int) -> None:
        if i == 2:
            raise ValueError("piece 2")
        done.append(i)

    with pytest.raises(ValueError, match="piece 2"):
        _threads.run(work, list(range(8)))
    assert sorted(done) == [0, 1, 3, 4, 5, 6, 7]


def test_thread_count_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_threads, "_count", None)
    monkeypatch.setenv(_threads.THREADS_ENV, "3")
    assert _threads.thread_count() == 3
    monkeypatch.setattr(_threads, "_count", None)
    monkeypatch.delenv(_threads.THREADS_ENV)
    assert _threads.thread_count() >= 1
    for bad in ("0", "-2", "many", str(_threads.MAX_THREADS + 1)):
        monkeypatch.setattr(_threads, "_count", None)
        monkeypatch.setenv(_threads.THREADS_ENV, bad)
        with pytest.raises(UsageError) as info:
            _threads.thread_count()
        assert info.value.code == "USAGE_BAD_VALUE"
    monkeypatch.delenv(_threads.THREADS_ENV)
    _threads.set_thread_count(2)
    assert _threads.thread_count() == 2
    for bad_count in (0, True, 2.0, _threads.MAX_THREADS + 1):
        with pytest.raises(UsageError):
            _threads.set_thread_count(bad_count)   # type: ignore[arg-type]
    _threads.set_thread_count(None)
    assert _threads.thread_count() >= 1
