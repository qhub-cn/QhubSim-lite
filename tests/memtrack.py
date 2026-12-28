# SPDX-License-Identifier: AGPL-3.0-or-later
"""Memory measurements for the tests: the peak a call holds, and a device of a given size.

:func:`peak_bytes` measures the most memory in use during a block, less what was in use at its
start: on NumPy through ``tracemalloc`` (NumPy reports its array buffers to it), on CuPy
through a memory hook on its default pool (``backend.xp.cuda.MemoryHook``) that adds every
block the pool hands out and subtracts every block given back, so blocks the pool keeps
cached do not count.

:func:`device_of_size` makes the engine see ``free`` bytes (``Backend.free_memory``
patched) and, on CuPy, caps the pool at that much beyond what is in use (``set_limit``),
its cached blocks released first: a run then fails with ``RESOURCE_ALLOC_FAILED`` exactly
when it needs more than ``free`` bytes from the pool, blocks the pool holds but cannot give
back included. On NumPy there is no pool: :func:`peak_bytes` around the run is the measure.
"""

from __future__ import annotations

import threading
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def traced() -> Iterator[None]:
    """NumPy's allocations traced (``tracemalloc``) for the whole test. A test that measures
    with :func:`peak_bytes` takes it, so the arrays it makes before the measured call are
    traced too: an array made before tracing starts is not counted when it is freed, and a
    kernel that frees the state it replaces would seem to hold one state too many."""
    from qhubsim import _threads

    # Start the CPU backend's worker threads and run NumPy once on each before tracing: what
    # a thread allocates on its first NumPy call is not a kernel's memory. The barrier holds
    # every call until all have started, so each worker takes one.
    count = _threads.thread_count()
    barrier = threading.Barrier(count)

    def warm(_: int) -> None:
        a = np.ones((8, 8), dtype=np.complex64)
        np.abs(a.T * a).sum(dtype=np.float64)
        b = a.T.copy()
        b += a * np.complex64(2)
        barrier.wait(timeout=60)

    _threads.run(warm, list(range(count)))
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    yield
    if started:
        tracemalloc.stop()


@contextmanager
def peak_bytes(backend: Any) -> Iterator[dict[str, int]]:
    """``with peak_bytes(backend) as m:`` ... then ``m["extra"]`` (module docstring). On NumPy
    the test must take the :func:`traced` fixture."""
    box: dict[str, int] = {}
    backend.synchronize()
    if backend.name == "numpy":
        if not tracemalloc.is_tracing():
            raise RuntimeError("peak_bytes on NumPy needs the memtrack.traced fixture")
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        yield box
        box["extra"] = tracemalloc.get_traced_memory()[1] - base
        return
    xp = backend.xp
    pool = xp.get_default_memory_pool()
    count = {"live": int(pool.used_bytes())}
    count["peak"] = base = count["live"]

    class _Hook(xp.cuda.MemoryHook):
        name = "qsimlite-test-peak"

        def malloc_postprocess(self, **kw: Any) -> None:
            if kw.get("mem_ptr"):                # 0: a request that failed
                count["live"] += int(kw["mem_size"])
                count["peak"] = max(count["peak"], count["live"])

        def free_postprocess(self, **kw: Any) -> None:
            count["live"] -= int(kw["mem_size"])

    with _Hook():
        yield box
        backend.synchronize()
    box["extra"] = count["peak"] - base


@contextmanager
def device_of_size(backend: Any, monkeypatch: pytest.MonkeyPatch, free: int) -> Iterator[None]:
    """The engine sees ``free`` bytes; on CuPy the pool is capped there (module docstring)."""
    monkeypatch.setattr(type(backend), "free_memory", lambda self: free)
    if backend.name != "cupy":
        yield
        return
    pool = backend.xp.get_default_memory_pool()
    backend.synchronize()
    pool.free_all_blocks()
    pool.set_limit(size=int(pool.used_bytes()) + free)
    try:
        yield
    finally:
        pool.set_limit(size=0)
        pool.free_all_blocks()
