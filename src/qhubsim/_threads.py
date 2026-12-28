# SPDX-License-Identifier: AGPL-3.0-or-later
"""A thread pool for the NumPy backend's passes over the state.

NumPy runs a copy, a transpose-copy or an element-wise operation on one core, and only a
matrix product on the BLAS's threads. Those single-core passes release the interpreter lock
while they run, so ``StateBatch`` splits each of them into disjoint pieces of the array and
``run`` hands the pieces to the threads of this pool: the passes then use the memory
bandwidth of every core the process may run on.

The pool is made on first use and kept for the process. Its size is ``thread_count()``:
the environment variable ``QHUBSIM_NUM_THREADS`` when set, else the number of CPUs the
process may run on. Matrix products stay with the BLAS and its own thread setting
(``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``, ...): the pool never calls it.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from functools import partial
from queue import SimpleQueue
from typing import Any, TypeVar

from .errors import UsageError

T = TypeVar("T")

THREADS_ENV = "QHUBSIM_NUM_THREADS"
"""Environment variable that sets the pool's size; 1 keeps every pass on the calling
thread."""

MIN_PARALLEL_ELEMENTS = 1 << 15
"""Arrays below this many elements are processed by the caller alone: handing pieces to the
pool costs more than the pass. Read at call time, so a test can lower it."""

MAX_THREADS = 512
"""The largest pool size accepted."""

_lock = threading.Lock()
_queue: SimpleQueue[Callable[[], None]] | None = None
_workers = 0
_count: int | None = None


def thread_count() -> int:
    """The number of threads a pass is split over.

    Returns:
        ``QHUBSIM_NUM_THREADS`` when set, else the CPUs the process may run on (its
        scheduling affinity where the platform has one, else the machine's CPU count); at
        least 1.

    Raises:
        UsageError: ``QHUBSIM_NUM_THREADS`` is not an integer from 1 to ``MAX_THREADS``
            (``USAGE_BAD_VALUE``).
    """
    global _count
    if _count is None:
        text = os.environ.get(THREADS_ENV, "").strip()
        if text:
            if not text.isdigit() or not 1 <= int(text) <= MAX_THREADS:
                raise UsageError("USAGE_BAD_VALUE",
                                 f"{THREADS_ENV}={text!r} is not an integer from 1 to "
                                 f"{MAX_THREADS}",
                                 hint="the number of threads the CPU backend splits its "
                                      "passes over; unset it to use every CPU of the process")
            _count = int(text)
        else:
            try:
                cpus = len(os.sched_getaffinity(0))
            except AttributeError:          # no affinity API on this platform
                cpus = os.cpu_count() or 1
            _count = max(1, min(cpus, MAX_THREADS))
    return _count


def set_thread_count(threads: int | None) -> None:
    """Set the number of threads, or return to the default.

    The workers already started stay; a smaller count only cuts the passes into fewer
    pieces.

    Args:
        threads: 1 to ``MAX_THREADS``, or None to read ``QHUBSIM_NUM_THREADS`` and the
            CPU count again at the next use.

    Raises:
        UsageError: ``threads`` is not None or an integer from 1 to ``MAX_THREADS``
            (``USAGE_BAD_VALUE``).
    """
    global _count
    if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int)
                                or not 1 <= threads <= MAX_THREADS):
        raise UsageError("USAGE_BAD_VALUE",
                         f"thread count {threads!r} is not an integer from 1 to {MAX_THREADS}",
                         hint="pass None for the default")
    _count = threads


def piece_count(elements: int) -> int:
    """Into how many pieces a pass over ``elements`` array elements is split.

    Args:
        elements: The elements of the array the pass covers.

    Returns:
        1 when the array is below ``MIN_PARALLEL_ELEMENTS`` or one thread is configured.
        Otherwise the number grows with the square root of the size, since each piece
        handed to a thread has a fixed cost: 4 below twice ``MIN_PARALLEL_ELEMENTS``
        elements and twice as many for every factor 4 from there, up to the number of
        threads.
    """
    threads = thread_count()
    if threads <= 1 or elements < MIN_PARALLEL_ELEMENTS:
        return 1
    doublings = (elements // max(1, MIN_PARALLEL_ELEMENTS)).bit_length() + 1
    return max(1, min(threads, 2 << ((doublings + 1) // 2)))


def pieces(length: int, elements: int) -> list[tuple[int, int]]:
    """Cut ``range(length)`` into the ``[a, b)`` ranges one pass is split into.

    Args:
        length: The length of the axis that is cut.
        elements: The elements of the whole array the pass covers.

    Returns:
        Disjoint ranges covering ``range(length)``, in order: at most
        ``piece_count(elements)`` of them.
    """
    want = min(length, piece_count(elements))
    if want <= 1:
        return [(0, length)]
    step = -(-length // want)
    return [(a, min(length, a + step)) for a in range(0, length, step)]


def prefixes(shape: Sequence[int], elements: int) -> list[tuple[Any, ...]]:
    """Index prefixes that cut an array of ``shape`` into the pieces of one pass.

    The leading axes are cut one index at a time while that keeps the pieces within one and
    a half times ``piece_count``; an axis too long for that is cut into ranges instead and
    ends the cutting. So 70 threads get 64 pieces of an array whose axes have length 2, not 128.

    Args:
        shape: The array's shape.
        elements: The elements of the array.

    Returns:
        Index tuples (integers and slices over leading axes), disjoint and covering the
        array: ``[()]`` when the pass is not split.
    """
    want = piece_count(elements)
    cuts: list[tuple[Any, ...]] = [()]
    if want <= 1:
        return cuts
    for size in shape:
        if len(cuts) >= want:
            break
        if 2 * len(cuts) * size <= 3 * want:
            cuts = [(*c, i) for c in cuts for i in range(size)]
            continue
        parts = min(size, want // len(cuts))
        if parts > 1:
            step = -(-size // parts)
            cuts = [(*c, slice(a, min(size, a + step))) for c in cuts
                    for a in range(0, size, step)]
        break
    return cuts


def _work(queue: SimpleQueue[Callable[[], None]]) -> None:
    """A worker's loop: run the jobs put on ``queue``, for the life of the process.

    Args:
        queue: The pool's job queue.
    """
    while True:
        queue.get()()


def _ensure(workers: int) -> SimpleQueue[Callable[[], None]]:
    """The job queue, with at least ``workers`` worker threads reading it.

    Args:
        workers: The number of workers wanted.

    Returns:
        The queue.
    """
    global _queue, _workers
    with _lock:
        if _queue is None:
            _queue = SimpleQueue()
            _workers = 0
        while _workers < workers:
            threading.Thread(target=_work, args=(_queue,), daemon=True,
                             name=f"qhubsim-{_workers}").start()
            _workers += 1
        return _queue


def _after_fork() -> None:
    """Forget the pool in a forked child, whose copy of the worker threads does not run."""
    global _queue, _workers, _lock
    _lock = threading.Lock()
    _queue = None
    _workers = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def run(fn: Callable[[T], Any], items: Sequence[T]) -> list[Any]:
    """Call ``fn`` on every item, the calls spread over the pool, and wait for them all.

    The caller runs the first item itself. With one item, or one thread configured,
    everything runs on the caller.

    Args:
        fn: The work on one item. It must write only what no other item's call touches.
        items: The items.

    Returns:
        ``fn``'s results, in the order of ``items``.

    Raises:
        BaseException: The first exception a call raised, after every call has ended.
    """
    n = len(items)
    if n <= 1 or thread_count() <= 1:
        return [fn(item) for item in items]
    queue = _ensure(min(n, thread_count()) - 1)
    results: list[Any] = [None] * n
    errors: list[BaseException] = []
    done = threading.Semaphore(0)

    def job(i: int) -> None:
        """Run item ``i`` and release the caller's wait.

        Args:
            i: The item's index.
        """
        try:
            results[i] = fn(items[i])
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.release()

    for i in range(1, n):
        queue.put(partial(job, i))
    job(0)
    for _ in range(n):
        done.acquire()
    if errors:
        raise errors[0]
    return results


__all__ = ["MAX_THREADS", "MIN_PARALLEL_ELEMENTS", "THREADS_ENV", "piece_count", "pieces",
           "prefixes", "run", "set_thread_count", "thread_count"]
