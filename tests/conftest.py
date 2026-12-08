# SPDX-License-Identifier: Apache-2.0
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


@pytest.fixture(params=["numpy", "cupy"])
def backend(request: pytest.FixtureRequest) -> Backend:
    """A :class:`qhubsim.backend.Backend`, once per array module."""
    from qhubsim.backend import get_backend

    if request.param == "numpy":
        return get_backend("cpu")
    gpu, why = request.getfixturevalue("_cupy_probe")
    if gpu is None:
        if os.environ.get(REQUIRE_GPU_ENV) == "1":
            pytest.fail(f"{REQUIRE_GPU_ENV}=1 but the cupy backend is unusable: {why}",
                        pytrace=False)
        pytest.skip(f"cupy backend unusable: {why}")
    return gpu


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
