# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared fixtures: the ``backend`` parametrisation every array test runs over, and the
``precision`` one.

``backend`` yields the NumPy backend and the CuPy backend. When CuPy is not usable the
``cupy`` case is skipped, unless ``QHUBSIM_REQUIRE_GPU=1``, in which case it fails: a run
meant to test a GPU must show the CuPy cases executed, never skipped.
``gpu_backend`` is the CuPy case alone, under the same rule.
:func:`device_of` is imported by the test modules (``from conftest import device_of``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from qhubsim.backend import Backend

REQUIRE_GPU_ENV = "QHUBSIM_REQUIRE_GPU"


@pytest.fixture(scope="session")
def _cupy_probe() -> tuple[object | None, str]:
    """Probe the GPU backend once per session: (backend, "") or (None, why it is unusable)."""
    from qhubsim.backend import get_backend
    from qhubsim.errors import EngineError

    try:
        return get_backend("gpu"), ""
    except EngineError as exc:
        return None, str(exc)


@pytest.fixture(params=["numpy", "numpy-pieces", "cupy", "cupy-arrays"])
def backend(request: pytest.FixtureRequest) -> Backend:
    """A :class:`qhubsim.backend.Backend`, once per array module and code path.

    ``numpy-pieces`` is the NumPy backend with the thread pool's size threshold lowered to
    64 elements and at least four threads, so the small states of the tests go through the
    pool's pieces as a large state does; a test that measures memory (``memtrack.traced``)
    keeps the real threshold. ``cupy`` applies narrow gates with the in-place device kernels
    (``qhubsim._gpu_kernels``); ``cupy-arrays`` is the same backend with those kernels
    switched off, so every array test also covers the transpose-and-GEMM path on the GPU.
    """
    from qhubsim.backend import get_backend

    if request.param.startswith("numpy"):
        if request.param == "numpy-pieces" and "traced" not in request.fixturenames:
            from qhubsim import _threads

            monkeypatch = request.getfixturevalue("monkeypatch")
            monkeypatch.setattr(_threads, "MIN_PARALLEL_ELEMENTS", 64)
            monkeypatch.setattr(_threads, "_count", max(4, _threads.thread_count()))
        return get_backend("cpu")
    gpu, why = request.getfixturevalue("_cupy_probe")
    if gpu is None:
        if os.environ.get(REQUIRE_GPU_ENV) == "1":
            pytest.fail(f"{REQUIRE_GPU_ENV}=1 but the cupy backend is unusable: {why}",
                        pytrace=False)
        pytest.skip(f"cupy backend unusable: {why}")
    if request.param == "cupy-arrays":
        request.getfixturevalue("array_kernels")
    return gpu


@pytest.fixture
def array_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch the in-place device kernels off for the test: a dense apply on CuPy then goes
    by the transpose-copy and the GEMM, and permutes the layout, as it does on NumPy."""
    from qhubsim import _gpu_kernels

    monkeypatch.setattr(_gpu_kernels, "RAW_MAX_TARGETS", 0)


@pytest.fixture
def gpu_backend(request: pytest.FixtureRequest) -> Backend:
    """The CuPy backend alone, for a test of real CuPy behaviour: skipped when CuPy is not
    usable, a failure instead under ``QHUBSIM_REQUIRE_GPU=1``, as ``backend``'s case."""
    gpu, why = request.getfixturevalue("_cupy_probe")
    if gpu is None:
        if os.environ.get(REQUIRE_GPU_ENV) == "1":
            pytest.fail(f"{REQUIRE_GPU_ENV}=1 but the cupy backend is unusable: {why}",
                        pytrace=False)
        pytest.skip(f"cupy backend unusable: {why}")
    return gpu


@pytest.fixture(params=["single", "double"])
def precision(request: pytest.FixtureRequest) -> str:
    """Each precision name, ``single`` then ``double``."""
    return request.param


def device_of(backend: Backend) -> str:
    """The ``device`` argument that selects ``backend``: ``"cpu"`` or ``"gpu"``."""
    return "cpu" if backend.name == "numpy" else "gpu"
