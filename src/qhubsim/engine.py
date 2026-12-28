# SPDX-License-Identifier: AGPL-3.0-or-later
"""The engine: plan a circuit's route and run it on a ``qhubsim.state.StateBatch``.

``run`` does, in order:

1. ``check_options`` on the ``RunOptions`` and the check of a device name (``UsageError``
   for a bad value);
2. ``qhubsim.validate.validate`` on the circuit (a counts run needs a
   measurement; a state-vector-only run does not);
3. ``_plan_route``: the route ``RunOptions.method`` and the circuit take, recorded as
   ``metadata.dispatch_path``; a ``return_statevector`` request is refused on every route
   but ``state_vector`` (``EngineError``);
4. the backend, when ``run`` was given a device name: the host for a route that runs there
   (``HOST_ROUTES``), so a GPU is never started for it, else ``get_backend(device)``;
5. the resource guard: the state's bytes against the backend's free memory, before
   anything is allocated (``ResourceError``; on ``stabilizer_dynamic`` after the lowering,
   which it needs, and before any shot runs);
6. the route's function, which fuses, applies and samples.

``method`` ``"auto"`` takes the tableau for a circuit whose gates are all Clifford and whose
channels are all Pauli (``qhubsim.clifford.circuit_is_clifford``): ``stabilizer`` when it is
static, ``stabilizer_dynamic`` when it is dynamic; unless ``return_statevector`` asks for the
state. Otherwise, as ``"statevector"`` always does, the four state-vector routes by the
circuit's kind. ``"density_matrix"`` takes the ``density_matrix`` route, ``"stabilizer"`` the
tableau.

Routes:

* ``state_vector``: a static noiseless circuit: one state vector, the fused circuit applied
  once, then ``shots`` samples of the terminal measurements. Implemented here.
* ``batched_trajectory``: a static circuit with ``@noise`` annotations: trajectories as the
  rows of a ``qhubsim.state.StateBatch``, advanced in lockstep, each row drawing its own
  branch of every channel (``qhubsim.channel_apply.apply_channel``), in chunks of rows the
  free memory holds. Implemented here; ``_run_batched_trajectory`` describes the sampling
  modes and the randomness.
* ``shot_branching``: a dynamic noiseless circuit (``if``/``else``, ``reset``, a qubit used
  after its measurement): rows split their shots at each measurement.
* ``batched_trajectory_dynamic``: a dynamic noisy circuit: one row per shot.
* ``density_matrix``: ``method="density_matrix"``, a static circuit, noisy or not: its
  density matrix as one row of 2N qubits, every channel applied exactly, then ``shots``
  samples of its diagonal.
* ``stabilizer``: a static Clifford circuit with Pauli channels (``method="stabilizer"``,
  or ``"auto"``): one Aaronson-Gottesman tableau pass on the host with symbolic outcomes,
  ``shots`` samples from one random coin matrix, Pauli noise as bit-packed frames per shot.
* ``stabilizer_dynamic``: a dynamic Clifford circuit with Pauli channels
  (``method="stabilizer"``, or ``"auto"``): a tableau per shot on the host, the shots in
  lockstep over the state-vector dynamic routes' flat program, sharing one x/z tableau
  while their feedback is Pauli.

The ``shot_branching`` and ``batched_trajectory_dynamic`` routes are
``qhubsim.dynamic``'s, the ``density_matrix`` route ``qhubsim.density``'s, the
``stabilizer`` route ``qhubsim.clifford``'s and the ``stabilizer_dynamic`` route
``qhubsim.clifford_dynamic``'s.
"""

from __future__ import annotations

import cmath
import logging
import operator
import platform
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, NamedTuple, cast

import numpy as np

from ._engine_common import _apply_block, _RouteOutput, _static_steps, _Tally
from .backend import Backend, check_device, get_backend
from .channel_apply import apply_channel
from .clifford import circuit_is_clifford, clifford_offence, lower_static, run_static, static_bytes
from .clifford_dynamic import DynamicProgram, dynamic_bytes, lower_dynamic, run_dynamic
from .density import DM_FUSION_CAP, run_density_matrix
from .dynamic import run_dynamic_noisy, run_shot_branching
from .errors import EngineError, ResourceError, UsageError, invariant
from .fusion import MAX_FUSION_WIDTH, Block, classify, fuse
from .ir import Barrier, Circuit, Gate, Measure, Op
from .noise import Channel
from .result import Result, counts_for_clbits
from .sampling import (
    _MAX_CHUNK_BLOCKS,
    _SAMPLES_PER_PASS,
    BLOCK_BITS,
    sample_indices,
    sample_rows,
)
from .state import PRECISIONS, StateBatch
from .validate import validate

_log = logging.getLogger(__name__)

DEFAULT_FUSION_WIDTH: Mapping[str, int] = MappingProxyType({
    "cpu": 7 if platform.machine().lower() in ("x86_64", "amd64") else 6, "cuda": 4, "hip": 4})
"""Default fusion width in qubits for each kind of device (the start of ``Backend.device``).

``fusion=None`` selects 7 on NumPy on an x86 CPU and 6 on any other, and 4 on CUDA and ROCm. On
NumPy a block costs up to two passes over the state (a transpose-copy and a matrix product)
whatever its width, so few, wide blocks are faster; on CuPy a block of up to 5 qubits (4 on a
ROCm device) is one in-place pass whose time grows with its width. Density-matrix runs cap this
width at ``qhubsim.density.DM_FUSION_CAP``; stabilizer routes do not fuse gates.
"""

DENSE_SLICE_MAX_WIDTH: Mapping[str, int] = MappingProxyType({"numpy": 1, "cupy": 1})
"""Largest dense block width, in qubits, applied through target slices, by backend.

The value is 1 for ``"numpy"`` and ``"cupy"``: a one-qubit dense block goes through
``StateBatch.apply_controlled`` with no controls, a wider one through
``StateBatch.apply_dense``.
"""

MAX_SHOTS = 10_000_000
"""Maximum shot count of 10,000,000 per run, and maximum trajectory count.

``check_options`` accepts shot counts from 1 and trajectory counts from 0 through this value.
"""

MAX_SEED = (1 << 64) - 1
"""Maximum random seed of ``2**64 - 1``.

``check_options`` accepts seeds from 0 through this value.
"""

SAMPLING_MODES = ("average", "per_trajectory")
"""Accepted values of ``RunOptions.sampling_mode``, ``"average"`` and ``"per_trajectory"``.

Only static noisy state-vector runs use this choice.
"""

METHODS: Mapping[str, str] = MappingProxyType({
    "auto": "auto", "statevector": "statevector", "density_matrix": "density_matrix",
    "dm": "density_matrix", "stabilizer": "stabilizer"})
"""Accepted method names mapped to their canonical names.

``"auto"``, ``"statevector"``, ``"density_matrix"`` and ``"stabilizer"`` map to
themselves; ``"dm"`` is an alias for ``"density_matrix"``. ``check_options`` ignores case
and surrounding whitespace before resolving the name.
"""

ROUTES = ("state_vector", "batched_trajectory", "shot_branching", "batched_trajectory_dynamic",
          "density_matrix", "stabilizer", "stabilizer_dynamic")
"""Route names recorded in ``metadata["dispatch_path"]``.

``state_vector``, ``batched_trajectory``, ``shot_branching``,
``batched_trajectory_dynamic``, ``density_matrix``, ``stabilizer`` and
``stabilizer_dynamic``. A run takes one of them, by its method and circuit (module
docstring).
"""

ROUTE_METHOD: Mapping[str, str] = MappingProxyType({
    "state_vector": "statevector", "batched_trajectory": "statevector",
    "shot_branching": "statevector", "batched_trajectory_dynamic": "statevector",
    "density_matrix": "density_matrix", "stabilizer": "stabilizer",
    "stabilizer_dynamic": "stabilizer"})
"""Map each execution route to its simulation method.

``density_matrix`` maps to ``"density_matrix"``, ``stabilizer`` and ``stabilizer_dynamic``
to ``"stabilizer"``, and the four other routes to ``"statevector"``. Used for
``metadata["method"]``, which so records the method ``"auto"`` resolved to.
"""

HOST_ROUTES = ("stabilizer", "stabilizer_dynamic")
"""The routes ``stabilizer`` and ``stabilizer_dynamic``, which always run on the CPU with NumPy.

Metadata records ``backend="numpy"`` and ``device="cpu"``. A GPU request (the device
``"gpu"`` or a CuPy backend) is kept as ``metadata["requested_device"]``.
"""

AUTO_TRAJECTORIES = 1060
"""Default count of 1060 noise trajectories in average sampling mode.

Used when ``trajectories=0`` for a static noisy state-vector run.
"""

AVERAGED_OVERSAMPLE = 16
"""Target sampling multiplier of 16 for average-mode trajectories.

For more than one trajectory, draws per trajectory start at
``ceil(AVERAGED_OVERSAMPLE * shots / trajectories)``, then are clamped between
``min(AVERAGED_SAMPLE_FLOOR, shots)`` and ``shots``. One trajectory draws
exactly ``shots`` samples, so the total is not always 16 times ``shots``.
"""

AVERAGED_SAMPLE_FLOOR = 1024
"""Minimum of 1024 draws per trajectory in average sampling mode.

When ``shots`` is smaller, each trajectory draws ``shots`` samples instead.
"""

_MAX_ROWS_PER_CHUNK = 4096
"""Most rows a trajectory or dynamic route holds at once (trajectories, or live branches);
fewer when the backend's free memory holds fewer. Read at run time, so a test can lower it
to force chunking."""

class RouteMemory(NamedTuple):
    """What the resource guard assumes a route holds per row.

    The guard's estimate for a row is ``factor`` times the bytes of the row's state,
    computed in exact integer arithmetic and rounded up.

    Attributes:
        factor: Row states held per row. A ``fractions.Fraction`` gives a non-integer
            factor exactly.
        counts: What those states are, in the words the guard's message gives.
    """

    factor: int | Fraction
    counts: str


_TWO = RouteMemory(2, "the state and one state-sized temporary")
_THREE = RouteMemory(3, "the state, one state-sized temporary and the allocator's share")

MEMORY_FACTOR: Mapping[str, RouteMemory] = MappingProxyType({
    "state_vector": _TWO, "shot_branching": _TWO, "density_matrix": _THREE,
    "batched_trajectory": _THREE, "batched_trajectory_dynamic": _THREE})
"""Memory estimates per row for state-vector and density-matrix routes.

Each value's ``factor`` multiplies the bytes in one row; ``counts`` describes
what the estimate includes. A state-vector row has ``2**N`` amplitudes and a
density-matrix row has ``4**N`` entries, each 8 bytes in single precision or
16 bytes in double precision.

``state_vector`` and ``shot_branching`` use a factor of 2. The two trajectory
routes and ``density_matrix`` use 3. ``UNPOOLED_MEMORY_FACTOR`` overrides the
density-matrix estimate on NumPy. Sampling buffers that scale with the number
of draws are outside these estimates. Stabilizer routes use separate tableau
and sampling-buffer estimates.
"""

UNPOOLED_MEMORY_FACTOR: Mapping[str, RouteMemory] = MappingProxyType({"density_matrix": _TWO})
"""Lower memory estimates for backends without an allocator pool.

``route_memory`` uses this mapping when ``Backend.pools_memory`` is false.
Only ``density_matrix`` has an override: a factor of 2 for the state and one
state-sized temporary, instead of the factor of 3 in ``MEMORY_FACTOR``.
"""


def route_memory(route: str, backend: Backend) -> RouteMemory:
    """The ``RouteMemory`` the resource guard and the chunk sizing take for a route.

    Args:
        route: A route of ``MEMORY_FACTOR``.
        backend: The backend the route runs on.

    Returns:
        ``UNPOOLED_MEMORY_FACTOR``'s entry on a backend without a pool for a route it
        lists, else ``MEMORY_FACTOR``'s.
    """
    if not backend.pools_memory and route in UNPOOLED_MEMORY_FACTOR:
        return UNPOOLED_MEMORY_FACTOR[route]
    return MEMORY_FACTOR[route]

(_CHANNEL_STREAM, _SAMPLE_STREAM, _TABLEAU_COIN_STREAM, _TABLEAU_FRAME_STREAM,
 _TABLEAU_OUTCOME_STREAM, _TABLEAU_NOISE_STREAM, _RESCALE_STREAM) = range(7)
"""``SeedSequence`` spawn-key heads of the host streams: on the trajectory route channel
occurrence c draws from ``(seed, (0, c))``, the final sampling from ``(seed, (1,))`` and the
rescale's first carry from ``(seed, (6,))``; on the ``stabilizer`` route the
coins from ``(seed, (2,))`` and channel occurrence c's Pauli
frames from the two seeds of ``(seed, (3, c))`` (``_stream_keys``); on the
``stabilizer_dynamic`` route the random outcomes from the first seed of ``(seed, (4,))`` and
channel occurrence c from the two of ``(seed, (5, c))``."""

_DTYPE_NAME = {"single": "complex64", "double": "complex128"}


@dataclass
class RunOptions:
    """Execution options for a parsed or hand-built circuit.

    Construction stores values without checking them. ``run`` calls
    ``check_options`` to validate a copy, normalize string options and resolve
    method aliases. Integer options reject booleans, floats and strings.

    Attributes:
        shots: Number of measurement samples, from 1 through ``MAX_SHOTS``
            (10,000,000). Defaults to 1024.
        seed: Random seed from 0 through ``MAX_SEED`` (``2**64 - 1``). Defaults to 0.
            Repeating the same circuit and options on the same backend reproduces
            the counts.
        precision: ``"single"`` (default) for complex64 amplitudes, or ``"double"``
            for complex128. Stabilizer routes do not store amplitudes.
        fusion: Maximum fused block width in qubits. ``None`` (default) selects 7
            on NumPy (6 when the CPU is not x86) and 4 on CUDA or ROCm. Values 0 and 1
            disable fusion; 2 through 10 set the cap. Density-matrix runs cap the
            selected width at 4. Stabilizer routes ignore it.
        trajectories: Trajectory count, from 0 through ``MAX_SHOTS``, for static noisy
            state-vector runs in ``"average"`` mode. The default, 0, selects 1060. Other
            routes and ``"per_trajectory"`` mode ignore it.
        sampling_mode: ``"average"`` (default) samples each trajectory and rescales
            combined counts to ``shots``. ``"per_trajectory"`` uses one trajectory
            per shot. Only static noisy state-vector runs use this option.
        return_statevector: Include the final state vector, with global phase, in
            ``Result.statevector``. Defaults to ``False``. Requires a static noiseless
            circuit and method ``"auto"`` or ``"statevector"``. Measurements are
            optional when true.
        method: ``"auto"`` (default) uses a stabilizer route for supported Clifford
            circuits with only Pauli noise, unless ``return_statevector`` is true;
            otherwise it uses a state-vector route. ``"statevector"`` samples noise through
            trajectories. ``"density_matrix"`` (alias ``"dm"``) evolves a static
            circuit's density matrix exactly, using ``4**N`` entries.
            ``"stabilizer"`` accepts one- and two-qubit Clifford gate matrices and
            Pauli noise. Wider gate matrices must be exactly a phase times the identity.
            State-vector and stabilizer methods accept static and dynamic circuits.
    """

    shots: int = 1024
    seed: int = 0
    precision: str = "single"
    fusion: int | None = None
    trajectories: int = 0
    sampling_mode: str = "average"
    return_statevector: bool = False
    method: str = "auto"


def _shown_int(v: int) -> str:
    """``v`` for a message: its digits, or its size when it is too long to print.

    Python refuses to write an int of more than 4300 decimal digits.

    Args:
        v: The integer.

    Returns:
        Its decimal digits up to 256 bits, else ``"an integer of B bits"`` (``"a negative
        integer of B bits"`` below 0).
    """
    if v.bit_length() <= 256:
        return str(v)
    return f"{'a negative' if v < 0 else 'an'} integer of {v.bit_length()} bits"


def _int_option(value: Any, name: str, lo: int, hi: int) -> int:
    """Check an integer option of ``RunOptions``.

    Args:
        value: The field's value.
        name: The field's name, for the message.
        lo: The smallest value allowed.
        hi: The largest value allowed.

    Returns:
        ``value`` as a plain Python int.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` when ``value`` is a bool (Python's or NumPy's), is
            not an integer (a float or a str, say), or lies outside ``lo`` to ``hi``.
    """
    if isinstance(value, (bool, np.bool_)):
        raise UsageError("USAGE_BAD_VALUE", f"{name} must be an integer, got {value!r}")
    try:
        v = operator.index(value)
    except TypeError:
        raise UsageError("USAGE_BAD_VALUE", f"{name} must be an integer, got {value!r}") from None
    if not lo <= v <= hi:
        raise UsageError("USAGE_BAD_VALUE",
                         f"{name} must be in [{lo}, {hi}] (got {_shown_int(v)})")
    return int(v)


def _choice_option(value: Any, name: str, choices: tuple[str, ...] | Mapping[str, Any]) -> str:
    """``value`` as one of ``choices``.

    Case and surrounding spaces are ignored, as for ``device``
    (``qhubsim.backend.get_backend``).

    Args:
        value: The field's value.
        name: The field's name, for the message.
        choices: The allowed values, lower case (a mapping's keys).

    Returns:
        ``value`` stripped and lower-cased: one of ``choices``.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` when ``value`` is not a str or, so normalised, not
            one of ``choices``.
    """
    choice = value.strip().lower() if isinstance(value, str) else None
    if choice not in choices:
        raise UsageError("USAGE_BAD_VALUE", f"{name} must be one of "
                         f"{', '.join(repr(c) for c in choices)}, got {value!r}")
    return cast(str, choice)        # not None: None is in no choices


def check_options(options: RunOptions) -> RunOptions:
    """Check every field of ``options``; return a copy with plain Python ints.

    ``precision``, ``sampling_mode`` and ``method`` come back lower case and stripped,
    ``method`` as the name its alias stands for (``METHODS``), and ``return_statevector``
    as a ``bool``. The ranges are those ``RunOptions`` documents.

    Args:
        options: The options to check.

    Returns:
        A new ``RunOptions``; ``options`` is not changed.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` when ``options`` is not a ``RunOptions``, or for a
            bad field, which the message names with its value. An integer field given a
            bool, float or str is bad, as is a ``return_statevector`` that is not a bool.
    """
    if not isinstance(options, RunOptions):
        raise UsageError("USAGE_BAD_VALUE",
                         f"options must be a RunOptions, got {type(options).__name__}")
    fusion = options.fusion
    if fusion is not None:
        fusion = _int_option(fusion, "fusion", 0, MAX_FUSION_WIDTH)
    rsv = options.return_statevector
    if not isinstance(rsv, (bool, np.bool_)):
        raise UsageError("USAGE_BAD_VALUE", f"return_statevector must be True or False, "
                         f"got {rsv!r}")
    return RunOptions(
        shots=_int_option(options.shots, "shots", 1, MAX_SHOTS),
        seed=_int_option(options.seed, "seed", 0, MAX_SEED),
        precision=_choice_option(options.precision, "precision", PRECISIONS),
        fusion=fusion,
        trajectories=_int_option(options.trajectories, "trajectories", 0, MAX_SHOTS),
        sampling_mode=_choice_option(options.sampling_mode, "sampling_mode", SAMPLING_MODES),
        return_statevector=bool(rsv),
        method=METHODS[_choice_option(options.method, "method", METHODS)],
    )


def _statevector_route(circuit: Circuit) -> str:
    """The state-vector route of ``circuit``'s kind: static or dynamic, noiseless or noisy.

    Args:
        circuit: The circuit.

    Returns:
        ``state_vector`` (static, noiseless), ``batched_trajectory`` (static, noisy),
        ``shot_branching`` (dynamic, noiseless) or ``batched_trajectory_dynamic`` (dynamic,
        noisy).
    """
    if circuit.is_dynamic:
        return "batched_trajectory_dynamic" if circuit.has_noise else "shot_branching"
    return "batched_trajectory" if circuit.has_noise else "state_vector"


def _tableau_route(circuit: Circuit) -> str:
    """The tableau route of ``circuit``'s kind.

    Args:
        circuit: The circuit.

    Returns:
        ``stabilizer_dynamic`` for a dynamic circuit (whose shots are not draws of one
        final state), ``stabilizer`` for a static one.
    """
    return "stabilizer_dynamic" if circuit.is_dynamic else "stabilizer"


def _plan_route(circuit: Circuit, method: str = "auto", *,
                return_statevector: bool = False) -> str:
    """The route for ``circuit`` under ``method``, as ``metadata.dispatch_path`` names it.

    ``auto``: the tableau for a circuit that
    ``qhubsim.clifford.circuit_is_clifford`` accepts (``_tableau_route``:
    ``stabilizer`` or ``stabilizer_dynamic``), unless ``return_statevector`` (the tableau
    holds no state vector).
    Otherwise, and always for ``statevector``: ``_statevector_route``.
    ``density_matrix``: the ``density_matrix`` route, for a static circuit only.
    ``stabilizer``: the tableau route, for a Clifford circuit only.

    Args:
        circuit: The validated circuit.
        method: A value of ``METHODS`` (an alias already resolved).
        return_statevector: Whether the run asks for the final state vector.

    Returns:
        One of ``ROUTES``.

    Raises:
        EngineError: ``ENGINE_FEATURE_UNSUPPORTED`` for ``density_matrix`` and a dynamic
            circuit (the hint names the routes ``statevector`` and ``auto`` run it on); for
            ``stabilizer`` and a circuit with a gate that is not Clifford or a channel that
            is not Pauli (the reason names the first such operation; the hint the route
            ``statevector`` runs it on).
        InternalError: ``INTERNAL_INVARIANT`` for a ``method`` that is not a value of
            ``METHODS``.
    """
    if method == "density_matrix":
        if circuit.is_dynamic:
            route = _statevector_route(circuit)
            how = ("one trajectory per shot" if circuit.has_noise
                   else "its shots branching at each measurement")
            if circuit_is_clifford(circuit) is None:
                hint = (f"use the statevector method: the circuit then runs on the {route} "
                        f"route, {how}; or the auto method, which runs it on the "
                        "stabilizer_dynamic route, a stabilizer tableau per shot")
            else:
                hint = (f"use the statevector method (or auto): the circuit then runs on the "
                        f"{route} route, {how}")
            raise EngineError(
                "ENGINE_FEATURE_UNSUPPORTED",
                "method density_matrix: the circuit is dynamic (if/else, reset, or a qubit used "
                "after its measurement), and the density_matrix route runs static circuits only",
                hint=hint)
        return "density_matrix"
    if method == "stabilizer":
        route = _statevector_route(circuit)
        why = clifford_offence(circuit)
        if why is not None:
            raise EngineError(
                "ENGINE_FEATURE_UNSUPPORTED",
                f"method stabilizer: {why}; the stabilizer tableau runs Clifford gates and "
                "Pauli channels only",
                hint=f"use the statevector method (or auto): the circuit then runs on the "
                     f"{route} route")
        return _tableau_route(circuit)
    if method not in ("auto", "statevector"):
        raise invariant(f"_plan_route: {method!r} is not a checked method")
    if (method == "auto" and not return_statevector
            and circuit_is_clifford(circuit) is None):
        return _tableau_route(circuit)
    return _statevector_route(circuit)


def _fusion_width(fusion: int | None, backend: Backend) -> int:
    """The width ``qhubsim.fusion.fuse`` is called with (0 = no merging).

    Args:
        fusion: The checked ``RunOptions.fusion``: None, or 0 to
            ``qhubsim.fusion.MAX_FUSION_WIDTH``.
        backend: The backend the run takes.

    Returns:
        The device's ``DEFAULT_FUSION_WIDTH`` for None; 0 for 0 or 1 (each gate
        applied alone); else ``fusion``.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``DEFAULT_FUSION_WIDTH`` has no entry
            for the device.
    """
    if fusion is None:
        try:
            return DEFAULT_FUSION_WIDTH[backend.device.split(":")[0]]
        except KeyError:
            raise invariant(f"no default fusion width for device {backend.device!r}") from None
    return 0 if fusion <= 1 else fusion


def _bytes(n: int) -> str:
    """``n`` bytes for a message.

    Args:
        n: A byte count, 0 or more.

    Returns:
        ``"1,234 bytes"``, with the size in MiB or GiB (4 significant digits) appended in
        parentheses from 1 MiB on; past 2^1000 (a state of about 1000 qubits, whose size in
        GiB no float holds) only its power of two, ``"about 2^B bytes"``.
    """
    if n.bit_length() > 1000:
        return f"about 2^{n.bit_length() - 1} bytes"
    text = f"{n:,} bytes"
    if n >= 1 << 30:
        return f"{text} ({n / (1 << 30):.4g} GiB)"
    if n >= 1 << 20:
        return f"{text} ({n / (1 << 20):.4g} MiB)"
    return text


def _state_qubits(route: str, num_qubits: int) -> int:
    """The qubits of one row of ``route`` for a circuit of ``num_qubits``.

    Args:
        route: One of ``ROUTES``.
        num_qubits: The circuit's qubit count N.

    Returns:
        2N on ``density_matrix`` (ρ as one 2N-qubit row), else N.
    """
    return 2 * num_qubits if route == "density_matrix" else num_qubits


def _row_bytes(num_qubits: int, precision: str, route: str, backend: Backend) -> int:
    """The resource guard's bytes per row on ``route``.

    A row's amplitudes times the route's factor on ``backend`` (``route_memory``),
    rounded up. Integer arithmetic throughout, the factor as an exact fraction, so the bytes
    of 2^N amplitudes are exact for any N (a float product would overflow past N = 1020).

    Args:
        num_qubits: The row's own qubit count (``_state_qubits``), not necessarily the
            circuit's.
        precision: ``"single"`` or ``"double"``.
        route: A route of ``MEMORY_FACTOR``.
        backend: The backend the route runs on.

    Returns:
        The bytes, an exact int.
    """
    state = (1 << num_qubits) * np.dtype(PRECISIONS[precision]).itemsize
    factor = Fraction(route_memory(route, backend).factor)
    return -(-state * factor.numerator // factor.denominator)


def _check_memory(backend: Backend, num_qubits: int, rows: int, precision: str,
                  route: str, free: int) -> None:
    """Refuse a state that does not fit, before anything is allocated.

    Compares ``rows`` times ``_row_bytes`` with ``free``.

    Args:
        backend: The backend the route runs on.
        num_qubits: The circuit's qubit count (the row's comes from ``_state_qubits``).
        rows: The rows the route holds at once (``_rows_per_chunk``).
        precision: ``"single"`` or ``"double"``.
        route: A route of ``MEMORY_FACTOR``.
        free: The backend's free bytes, as ``run`` read them once for the chunk sizing
            and this check.

    Raises:
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` when the rows need more than ``free``
            bytes; the hint lists the remedies that apply.
    """
    required = rows * _row_bytes(_state_qubits(route, num_qubits), precision, route, backend)
    if required <= free:
        return
    remedies = []
    if route == "density_matrix":
        remedies.append("the statevector method (trajectories of 2^N amplitudes, not 4^N)")
    if precision == "double":
        remedies.append("single precision (half the memory)")
    if backend.name == "cupy":
        remedies.append("the CPU backend if the host has more memory")
    remedies.append("a circuit with fewer qubits")
    what = (f"a density matrix of {num_qubits} qubits (a {2 * num_qubits}-qubit row)"
            if route == "density_matrix" else f"a {num_qubits}-qubit state")
    raise ResourceError(
        "RESOURCE_MEMORY_INFEASIBLE",
        f"{what} in {precision} precision ({rows} row(s)) needs "
        f"{_bytes(required)} ({route_memory(route, backend).counts}), but the "
        f"{backend.name} backend on {backend.device} has {_bytes(free)} free",
        hint="use " + ", or ".join(remedies))


_TABLEAU_HINT = ("use fewer shots, fewer measured bits or a circuit with fewer qubits, or free "
                 "host memory")
"""The remedies for a tableau run that does not fit the host."""


def _check_tableau_memory(host: Backend, circuit: Circuit, opts: RunOptions,
                          coins: int) -> None:
    """Refuse a ``stabilizer`` run whose arrays and counts do not fit the host's memory.

    The bytes are ``qhubsim.clifford.static_bytes``'s: the tableau, the sampling buffers and
    the counts. A noiseless circuit has at most ``2**coins`` outcomes, and its coins are known
    once its tableau has run; with noise any measured bit may flip. So the check runs twice:
    before the tableau with no coins, and before the first shot with their number.

    Args:
        host: The NumPy backend the route runs on; its free memory is read here.
        circuit: The static Clifford circuit.
        opts: The checked options (``shots``).
        coins: The circuit's random terminal measurements, 0 while they are not known.

    Raises:
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` when the bytes exceed the host's free
            memory.
    """
    clbit_map = _terminal_clbit_map(circuit)
    measured = len({q for q in clbit_map if q is not None})
    n = circuit.num_qubits
    required = static_bytes(n, measured, len(clbit_map), opts.shots, circuit.has_noise,
                            measured if circuit.has_noise else coins)
    free = int(host.free_memory())
    if required <= free:
        return
    raise ResourceError(
        "RESOURCE_MEMORY_INFEASIBLE",
        f"a stabilizer tableau of {n} qubits ({2 * n} rows), its sampling buffers and "
        f"the counts of {opts.shots} shots need {_bytes(required)}, but the host has "
        f"{_bytes(free)} free",
        hint=_TABLEAU_HINT)


def _check_dynamic_tableau_memory(program: DynamicProgram, circuit: Circuit, shots: int,
                                  free: int) -> None:
    """Refuse a ``stabilizer_dynamic`` run that does not fit the host, before any shot runs.

    The bytes are ``qhubsim.clifford_dynamic.dynamic_bytes``'s: the shared
    tableau, the counts and the smallest chunk of shots.

    Args:
        program: The lowered dynamic program.
        circuit: The circuit it was lowered from.
        shots: The shots of the run.
        free: The host's free bytes.

    Raises:
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` when the bytes exceed ``free``.
    """
    required = dynamic_bytes(program, circuit.num_clbits, shots)
    if required <= free:
        return
    n = circuit.num_qubits
    full = (", each shot holding its own x/z once a feedback body holds a non-Pauli gate or a "
            "measurement" if program.may_split else "")
    raise ResourceError(
        "RESOURCE_MEMORY_INFEASIBLE",
        f"a stabilizer tableau of {n} qubits ({2 * n} rows) per shot, {min(64, shots)} shots "
        f"at a time{full}, and the counts of {shots} shots need {_bytes(required)}, but the "
        f"host has {_bytes(free)} free",
        hint=_TABLEAU_HINT)


def _terminal_clbit_map(circuit: Circuit) -> list[int | None]:
    """For each clbit, the qubit its (last) measurement reads.

    Valid for a static circuit only, where measuring at the end equals measuring in place.

    Args:
        circuit: A static circuit.

    Returns:
        A list of ``circuit.num_clbits`` entries: the qubit the last top-level measurement
        into that clbit reads, or None for a clbit nothing measures into.
    """
    mask: list[int | None] = [None] * circuit.num_clbits
    for op in circuit.ops:
        if isinstance(op, Measure):
            mask[op.clbit] = op.qubit
    return mask


def _slice_width(backend: Backend) -> int:
    """The backend's ``DENSE_SLICE_MAX_WIDTH``: dense blocks up to it go by slices.

    Args:
        backend: The backend the run takes.

    Returns:
        The width in qubits.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``DENSE_SLICE_MAX_WIDTH`` has no
            entry for the backend.
    """
    try:
        return DENSE_SLICE_MAX_WIDTH[backend.name]
    except KeyError:
        raise invariant(f"no dense slice width for backend {backend.name!r}") from None


def _apply_blocks(state: StateBatch, items: list[Block | Op]) -> int:
    """Apply the fused op stream of a static noiseless circuit.

    Args:
        state: The rows, updated in place.
        items: ``qhubsim.fusion.fuse``'s list for the circuit: Blocks, barriers
            and measures (which are sampled at the end).

    Returns:
        The Blocks applied.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` for any other item (a noisy gate, ``reset``,
            ``if``), which a static noiseless circuit cannot hold.
    """
    slice_width = _slice_width(state.backend)
    # for each item, the qubits of the next block that goes through the GEMM: the dense
    # apply before it can then place them in its own transpose-copy
    upcoming: list[tuple[int, ...]] = [()] * len(items)
    nxt: tuple[int, ...] = ()
    for i in range(len(items) - 1, -1, -1):
        upcoming[i] = nxt
        item = items[i]
        if isinstance(item, Block) and item.kind == "dense" and len(item.qubits) > slice_width:
            nxt = item.qubits
    blocks = 0
    for item, ahead in zip(items, upcoming, strict=True):
        if isinstance(item, Block):
            _apply_block(state, item, slice_width, ahead)
            blocks += 1
        elif not isinstance(item, (Barrier, Measure)):   # measures are sampled at the end
            raise invariant(f"state_vector route: unexpected {type(item).__name__} in a "
                            "static noiseless circuit")
    return blocks


def _run_state_vector(circuit: Circuit, opts: RunOptions, backend: Backend,
                      width: int) -> _RouteOutput:
    """The ``state_vector`` route: one state, the fused circuit applied once, then sampled.

    Args:
        circuit: A validated static noiseless circuit.
        opts: The checked options.
        backend: The array backend.
        width: The fusion width.

    Returns:
        The counts of ``shots`` samples of the measured clbits (empty when nothing is
        measured), the final state vector with the circuit's global phase applied when
        ``return_statevector`` asks for it, the Blocks applied and one trajectory.
    """
    t = time.perf_counter()
    items = fuse(circuit.ops, width)
    fusion_time = time.perf_counter() - t
    clbit_map = _terminal_clbit_map(circuit)
    state = StateBatch(backend, circuit.num_qubits, rows=1, precision=opts.precision)
    backend.synchronize()
    t0 = time.perf_counter()
    blocks = _apply_blocks(state, items)
    counts: dict[str, int] = {}
    if any(q is not None for q in clbit_map):
        probs = state.probabilities(0)
        indices = sample_indices(backend, probs, opts.shots, opts.seed)
        del probs
        counts = counts_for_clbits(backend, indices, clbit_map, circuit.num_qubits)
    backend.synchronize()
    compute_time = time.perf_counter() - t0
    statevector = None
    if opts.return_statevector:
        statevector = state.statevector(0)
        if circuit.global_phase:
            statevector *= statevector.dtype.type(cmath.exp(1j * circuit.global_phase))
    return _RouteOutput(counts, statevector, blocks, 1, fusion_time, compute_time)


# ---------------------------------------------------------------- the batched_trajectory route


class _NoiseStep(NamedTuple):
    """One channel occurrence of a noisy program and the host stream its draws come from.

    Attributes:
        channel: The channel.
        qubits: The qubits it acts on.
        rng: The occurrence's own host stream (``_host_stream``).
    """

    channel: Channel
    qubits: tuple[int, ...]
    rng: np.random.Generator


def _host_stream(seed: int, *key: int) -> np.random.Generator:
    """The host generator of stream ``key`` of ``seed``: independent of every other key.

    Args:
        seed: The run's seed.
        *key: The stream's ``SeedSequence`` spawn key (its head one of the ``_*_STREAM``
            constants).

    Returns:
        A PCG64 generator.
    """
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=key)))


def _stream_keys(seed: int, *key: int) -> np.ndarray:
    """Two uint64 seeds of stream ``key`` of ``seed``, for the tableau routes' draws.

    The tableau routes' draws are counter-based (``qhubsim.pauli_draws.pauli_words``).

    Args:
        seed: The run's seed.
        *key: The stream's ``SeedSequence`` spawn key (its head one of the ``_*_STREAM``
            constants).

    Returns:
        A uint64 array of shape ``(2,)``.
    """
    return np.random.SeedSequence(seed, spawn_key=key).generate_state(2, np.uint64)


def _noisy_program(circuit: Circuit, width: int, seed: int) -> list[Block | _NoiseStep]:
    """A static noisy circuit as the list of steps every trajectory walks.

    Noiseless gates are fused between the noisy ops (fences); the walk is
    ``qhubsim._engine_common._static_steps``'s, which the ``density_matrix`` route shares: a
    noisy gate is its own Block (``qhubsim.fusion.classify``; none for an identity, such as the
    ``id`` gate that carries a multi-qubit measure's channel) followed by its channels in their
    stacked order, applied after the gate's matrix; a measure's channels stand where the
    measure does (its readout is deferred to the end of the walk, so this is before it).
    Channel occurrence c draws from host stream ``(seed, (_CHANNEL_STREAM, c))``.

    Args:
        circuit: A static noisy circuit.
        width: The fusion width.
        seed: The run's seed.

    Returns:
        The steps in order: Blocks, and one ``_NoiseStep`` per channel occurrence.

    Raises:
        InternalError: An op a static circuit cannot hold (``reset``, ``if``), from
            ``qhubsim._engine_common._static_steps``.
    """
    program: list[Block | _NoiseStep] = []
    occurrence = 0
    for step in _static_steps(fuse(circuit.ops, width), "batched_trajectory"):
        if isinstance(step, Block):
            program.append(step)
        elif isinstance(step, Gate):
            program.append(classify(step))
        else:
            for channel in step.channels:
                program.append(_NoiseStep(channel, step.qubits,
                                          _host_stream(seed, _CHANNEL_STREAM, occurrence)))
                occurrence += 1
    return program


def _rescale_counts(counts: Mapping[str, int], shots: int, drawn: int,
                    carry: int) -> dict[str, int]:
    """Counts summing to ``drawn`` rescaled to sum to exactly ``shots``.

    A Bresenham-style renormalisation: walk the keys in ascending order, round each
    ``count * shots / drawn`` plus the carried remainder down, carry the new remainder,
    drop the keys that round to 0. Done in integers (remainders kept as numerators over
    ``drawn``), so the carry is exact and the sum is ``shots`` exactly for every first
    ``carry``. Over a uniform first carry each key's mean is exactly
    ``count * shots / drawn``: a key expected less than once still appears on some seeds.
    ``drawn // 2`` rounds half up from an empty remainder.

    Args:
        counts: Key -> count, summing to ``drawn``.
        shots: The total to rescale to.
        drawn: The total of ``counts``, at least 1.
        carry: The first remainder, from 0 to ``drawn - 1``.

    Returns:
        Key -> rescaled count, keys in ascending order, summing to ``shots``.
    """
    out: dict[str, int] = {}
    for key in sorted(counts):
        rounded, carry = divmod(counts[key] * shots + carry, drawn)
        if rounded:
            out[key] = rounded
    return out


def _trajectory_count(opts: RunOptions) -> int:
    """The trajectories a static noisy run takes.

    Args:
        opts: The checked options.

    Returns:
        ``shots`` in ``per_trajectory`` mode, else ``trajectories`` (0 =
        ``AUTO_TRAJECTORIES``).
    """
    if opts.sampling_mode == "per_trajectory":
        return opts.shots
    return opts.trajectories or AUTO_TRAJECTORIES


def _averaged_samples_per_trajectory(shots: int, trajectories: int) -> int:
    """Draws from each trajectory of an ``average``-mode run.

    The averaged counts' sampling error falls with the total number of draws, so about 16 x
    shots of them in all keep it at a quarter of the shot noise of the run modelled.

    Args:
        shots: The run's shots.
        trajectories: The run's trajectories.

    Returns:
        ``ceil(AVERAGED_OVERSAMPLE * shots / trajectories)``, at least
        ``AVERAGED_SAMPLE_FLOOR``, at most ``shots``; ``shots`` for a single
        trajectory.
    """
    if trajectories <= 1:
        return shots
    m = -(-AVERAGED_OVERSAMPLE * shots // trajectories)
    return min(max(m, AVERAGED_SAMPLE_FLOOR), shots)


def _run_batched_trajectory(circuit: Circuit, opts: RunOptions, backend: Backend,
                            width: int, rows: int) -> _RouteOutput:
    """Trajectories of a static noisy circuit, ``rows`` at a time, sampled per mode.

    Every chunk starts from ``|0…0⟩`` and walks ``_noisy_program`` in lockstep. ``average``
    (``--sampling-mode average``): T = ``trajectories`` (0 = 1060) rows, each sampled m times
    from its ``|ψ|²`` (m = ``_averaged_samples_per_trajectory``), and the T x m counts
    rescaled to exactly ``shots`` (``_rescale_counts``, its first carry drawn from the seed).
    Up to ``BLOCK_BITS`` qubits a group of rows is sampled at once
    (``qhubsim.sampling.sample_rows``), above it one row at a time
    (``qhubsim.sampling.sample_indices``). ``per_trajectory``: T =
    ``shots`` rows, one shot each (``StateBatch.measure`` on the measured qubits, the whole
    chunk at once), no rescale.

    Randomness does not depend on the chunking: channel occurrence c draws row t's branch
    from position t of its own host stream (``apply_channel`` takes one uniform per
    row), and the final sampling stream gives row t, in row order, its uniforms, or its
    sampler seed when rows are sampled one at a time. The chunks walk the rows in order,
    so a run in chunks of 7 rows draws what a run in one chunk does.

    Args:
        circuit: A validated static noisy circuit.
        opts: The checked options.
        backend: The array backend.
        width: The fusion width.
        rows: The most rows a chunk holds (``_rows_per_chunk``), at least 1.

    Returns:
        The counts (keys in ascending order, summing to ``shots``), no state vector, the
        Blocks of one trajectory's walk and T trajectories.

    Raises:
        InternalError: ``INTERNAL_INVARIANT`` when ``rows`` is below 1, or the samples
            drawn or the counts do not add up to what the mode asks for.
    """
    if not rows >= 1:
        raise invariant(f"batched_trajectory route given {rows} rows per chunk")
    t = time.perf_counter()
    program = _noisy_program(circuit, width, opts.seed)
    fusion_time = time.perf_counter() - t
    blocks = sum(1 for step in program if isinstance(step, Block))
    n = circuit.num_qubits
    clbit_map = _terminal_clbit_map(circuit)
    measured = sorted({q for q in clbit_map if q is not None})
    shift = np.array(measured, dtype=np.int64)
    per_trajectory = opts.sampling_mode == "per_trajectory"
    total = _trajectory_count(opts)
    per_row = 1 if per_trajectory else _averaged_samples_per_trajectory(opts.shots, total)
    sampler = _host_stream(opts.seed, _SAMPLE_STREAM)
    slice_width = _slice_width(backend)
    tally = _Tally(backend, clbit_map, n)
    _log.info("batched_trajectory: %d trajectories in chunks of %d rows, %s sampling, "
              "%d blocks and %d channel draws per trajectory", total, rows,
              opts.sampling_mode, blocks, len(program) - blocks)
    backend.synchronize()
    t0 = time.perf_counter()
    done = 0
    state: StateBatch | None = None
    while done < total:
        r = min(rows, total - done)
        state = None                        # release the previous chunk before allocating
        state = StateBatch(backend, n, rows=r, precision=opts.precision)
        for step in program:
            if isinstance(step, Block):
                _apply_block(state, step, slice_width)
            else:
                apply_channel(state, step.channel, step.qubits, step.rng)
        if per_trajectory:
            outcomes = state.measure(measured, sampler.random((r, len(measured))))
            tally.add(backend.xp.asarray((outcomes.astype(np.int64) << shift).sum(axis=1)))
        elif n <= BLOCK_BITS:
            # Sampling holds 20 bytes per entry in single precision and 24 in double: for half
            # the rows, at most 5/4 of the state, within the two states the estimate leaves.
            group = max(1, min(r // 2, _MAX_CHUNK_BLOCKS, _SAMPLES_PER_PASS // per_row))
            for i in range(0, r, group):
                probs = backend.xp.stack([state.probabilities(j)
                                          for j in range(i, min(i + group, r))])
                tally.add(sample_rows(backend, probs, per_row,
                                      lambda m: backend.xp.asarray(sampler.random(m))))
                del probs
        else:
            seeds = sampler.bit_generator.random_raw(r) >> np.uint64(1)
            for i in range(r):
                probs = state.probabilities(i)
                tally.add(sample_indices(backend, probs, per_row, int(seeds[i])))
                del probs
        done += r
    del state
    tally.flush()
    backend.synchronize()
    compute_time = time.perf_counter() - t0
    drawn = sum(tally.counts.values())
    if drawn != total * per_row:
        raise invariant(f"batched_trajectory: {drawn} samples drawn, expected {total} "
                        f"trajectories x {per_row}")
    counts = tally.counts
    if not per_trajectory:
        carry = int(_host_stream(opts.seed, _RESCALE_STREAM).integers(drawn))
        counts = _rescale_counts(counts, opts.shots, drawn, carry)
    if sum(counts.values()) != opts.shots:
        raise invariant(f"batched_trajectory: counts sum to {sum(counts.values())}, "
                        f"expected {opts.shots}")
    return _RouteOutput({k: counts[k] for k in sorted(counts)}, None, blocks, total,
                        fusion_time, compute_time)


def _run_shot_branching(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                        rows: int) -> _RouteOutput:
    """The ``shot_branching`` route (``qhubsim.dynamic.run_shot_branching``).

    Args:
        circuit: A validated dynamic noiseless circuit.
        opts: The checked options.
        backend: The array backend.
        width: The fusion width.
        rows: The most rows (live branches) held at once.

    Returns:
        The route's output.
    """
    return run_shot_branching(circuit, opts, backend, width, rows, _slice_width(backend))


def _run_dynamic_noisy(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                       rows: int) -> _RouteOutput:
    """The ``batched_trajectory_dynamic`` route (``qhubsim.dynamic.run_dynamic_noisy``).

    Args:
        circuit: A validated dynamic noisy circuit.
        opts: The checked options.
        backend: The array backend.
        width: The fusion width.
        rows: The most rows (trajectories, one per shot) held at once.

    Returns:
        The route's output.
    """
    return run_dynamic_noisy(circuit, opts, backend, width, rows, _slice_width(backend))


def _run_density_matrix(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                        rows: int) -> _RouteOutput:
    """The ``density_matrix`` route (``qhubsim.density.run_density_matrix``).

    Args:
        circuit: A validated static circuit, noisy or not.
        opts: The checked options.
        backend: The array backend.
        width: The fusion width, already capped at
            ``qhubsim.density.DM_FUSION_CAP``.
        rows: Unused: the route holds one row.

    Returns:
        The route's output.
    """
    return run_density_matrix(circuit, opts, backend, width, _slice_width(backend),
                              _terminal_clbit_map(circuit))       # one row


def _run_stabilizer(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                    rows: int) -> _RouteOutput:
    """The ``stabilizer`` route (``qhubsim.clifford.run_static``), on the host.

    ``blocks`` records the Clifford gates applied (no fusion: each gate as written, the
    identities dropped), ``trajectories`` 1 for a noiseless circuit and ``shots`` for a noisy
    one (a Pauli frame per shot); ``fusion_time_s`` is the lowering (gate and channel
    recognition).

    Args:
        circuit: A validated static Clifford circuit with Pauli channels.
        opts: The checked options.
        backend: The host (NumPy) backend, whose free memory the guard reads.
        width: Unused: no fusion.
        rows: Unused.

    Returns:
        The route's output.

    Raises:
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` from ``_check_tableau_memory``, once
            the coins are known.
    """
    t = time.perf_counter()
    program = lower_static(circuit)
    fusion_time = time.perf_counter() - t
    seed = opts.seed
    t0 = time.perf_counter()
    got = run_static(program, _terminal_clbit_map(circuit), opts.shots,
                     _host_stream(seed, _TABLEAU_COIN_STREAM),
                     lambda c: _stream_keys(seed, _TABLEAU_FRAME_STREAM, c),
                     lambda coins: _check_tableau_memory(backend, circuit, opts, coins))
    compute_time = time.perf_counter() - t0
    _log.info("stabilizer: %d qubits, %d Clifford gates, %d channel occurrences, %d coins, "
              "chunks of %d shots", circuit.num_qubits, got.gates, got.channels, got.coins,
              got.chunk)
    trajectories = opts.shots if circuit.has_noise else 1
    return _RouteOutput(got.counts, None, got.gates, trajectories, fusion_time, compute_time)


def _run_stabilizer_dynamic(circuit: Circuit, opts: RunOptions, backend: Backend, width: int,
                            rows: int) -> _RouteOutput:
    """The ``stabilizer_dynamic`` route: a tableau per shot, on the host.

    ``qhubsim.clifford_dynamic.run_dynamic``. The lowering (``fusion_time_s``),
    then the resource guard (``_check_dynamic_tableau_memory``), then the shots in
    chunks the free memory holds. ``blocks`` records the program's Clifford gates (each
    ``if`` body counted once, the identities dropped), ``trajectories`` ``shots`` (one
    tableau per shot).

    Args:
        circuit: A validated dynamic Clifford circuit with Pauli channels.
        opts: The checked options.
        backend: The host (NumPy) backend, whose free memory sizes the chunks.
        width: Unused: no fusion.
        rows: Unused.

    Returns:
        The route's output.

    Raises:
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` from
            ``_check_dynamic_tableau_memory``.
    """
    t = time.perf_counter()
    program = lower_dynamic(circuit)
    fusion_time = time.perf_counter() - t
    free = int(backend.free_memory())
    _check_dynamic_tableau_memory(program, circuit, opts.shots, free)
    seed = opts.seed
    t0 = time.perf_counter()
    got = run_dynamic(program, circuit.num_clbits, opts.shots,
                      _stream_keys(seed, _TABLEAU_OUTCOME_STREAM)[0],
                      lambda c: _stream_keys(seed, _TABLEAU_NOISE_STREAM, c), free)
    compute_time = time.perf_counter() - t0
    _log.info("stabilizer_dynamic: %d qubits, %d instructions (%d Clifford gates, %d channel "
              "occurrences), %d chunk(s) of up to %d shots, %d of them on the full batch",
              circuit.num_qubits, len(program.instrs), got.gates, got.channels, got.chunks,
              got.chunk, got.full_chunks)
    return _RouteOutput(got.counts, None, got.gates, opts.shots, fusion_time, compute_time)


_ROUTE_RUNNERS: Mapping[str, Callable[[Circuit, RunOptions, Backend, int, int],
                                      _RouteOutput]] = \
    MappingProxyType({"state_vector": lambda circuit, opts, backend, width, _rows:
                      _run_state_vector(circuit, opts, backend, width),     # one row
                      "batched_trajectory": _run_batched_trajectory,
                      "shot_branching": _run_shot_branching,
                      "batched_trajectory_dynamic": _run_dynamic_noisy,
                      "density_matrix": _run_density_matrix,
                      "stabilizer": _run_stabilizer,
                      "stabilizer_dynamic": _run_stabilizer_dynamic})


_ROW_ROUTES = frozenset({"batched_trajectory", "shot_branching", "batched_trajectory_dynamic"})
"""The routes that hold rows in chunks (``metadata["rows_per_chunk"]``)."""


def _rows_per_chunk(route: str, opts: RunOptions, num_qubits: int, backend: Backend,
                    free: int) -> int:
    """The rows a route holds at once, which the resource guard checks.

    Args:
        route: A state-vector or density-matrix route.
        opts: The checked options.
        num_qubits: The circuit's qubit count.
        backend: The backend the route runs on.
        free: The backend's free bytes, the guard's own reading.

    Returns:
        ``state_vector`` and ``density_matrix``: 1. The others: the rows the route can use
        (``batched_trajectory``: its trajectories; ``shot_branching``: ``shots``, the most
        branches there can be; ``batched_trajectory_dynamic``: ``shots``, one trajectory
        each), at most ``_MAX_ROWS_PER_CHUNK``, and at most what the free memory holds
        at the guard's estimate per row; at least 1, so a state that does not fit even once
        is refused by the guard.
    """
    if route in ("state_vector", "density_matrix"):
        return 1
    wanted = _trajectory_count(opts) if route == "batched_trajectory" else opts.shots
    fit = free // _row_bytes(num_qubits, opts.precision, route, backend)
    return max(1, min(wanted, fit, _MAX_ROWS_PER_CHUNK))


def run(circuit: Circuit, options: RunOptions, backend: Backend | str) -> Result:
    """Validate and simulate a circuit with the requested options.

    A counts run needs at least one classical bit and one measurement. A request
    for the final state vector makes measurements optional, but requires a static
    noiseless circuit and method ``"auto"`` or ``"statevector"``.

    Args:
        circuit: Parsed or hand-built ``qhubsim.ir.Circuit``.
        options: ``RunOptions`` to validate and use. The supplied object is not changed.
        backend: A ``Backend`` from ``qhubsim.backend.get_backend``, or a device choice:
            ``"auto"``, ``"cpu"`` or ``"gpu"``. Device strings ignore case and surrounding
            whitespace. Selection happens after route planning, so stabilizer routes
            use the CPU without initializing a GPU. A GPU backend or explicit
            ``"gpu"`` choice is recorded as ``metadata["requested_device"]`` when a
            stabilizer route overrides it.

    Returns:
        A ``Result`` with counts, metadata and the requested state vector.
            ``input_file`` is ``None``, ``metadata["parse_time_s"]`` is 0, and
            ``metadata["total_time_s"]`` is this call's duration in seconds.
            ``qhubsim.simulate`` sets the file path and parse time, and extends
            ``total_time_s`` to cover its whole call.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` for invalid argument types, options or
            device choices.
        CircuitError: The circuit fails ``qhubsim.validate.validate``, including
            ``CIRCUIT_EMPTY`` for a counts run without classical bits or measurements
            and ``CIRCUIT_NOISE`` for invalid noise widths.
        EngineError: ``ENGINE_FEATURE_UNSUPPORTED`` for an unsupported state-vector
            request, a dynamic density-matrix circuit, or a stabilizer circuit
            with unsupported gates or non-Pauli noise. ``ENGINE_NOT_BUILT`` if the
            selected route requires a GPU and CuPy cannot run on it.
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` if the route's memory estimate
            exceeds available memory; ``RESOURCE_ALLOC_FAILED`` if an allocation
            fails during route execution. The memory guard is an estimate and does
            not cover every allocation.
        InternalError: ``INTERNAL_INVARIANT`` if a hand-built circuit contains an
            unknown operation type or an execution invariant fails.
    """
    start = time.perf_counter()
    opts = check_options(options)
    if not isinstance(circuit, Circuit):
        raise UsageError("USAGE_BAD_VALUE", f"circuit must be a qhubsim.ir.Circuit, got "
                         f"{type(circuit).__name__}")
    device: str | None = None
    if isinstance(backend, str):
        device = check_device(backend)
    elif not isinstance(backend, Backend):
        raise UsageError("USAGE_BAD_VALUE", f"backend must be a qhubsim.backend.Backend "
                         f"or a device name, got {type(backend).__name__}")
    validate(circuit, for_counts=not opts.return_statevector)
    route = _plan_route(circuit, opts.method, return_statevector=opts.return_statevector)
    runner = _ROUTE_RUNNERS[route]
    if opts.return_statevector and route in ("density_matrix", "stabilizer",
                                             "stabilizer_dynamic"):
        what = ("evolves the circuit's density matrix, which is not a state vector"
                if route == "density_matrix" else
                "evolves a stabilizer tableau, which holds no state vector")
        raise EngineError("ENGINE_FEATURE_UNSUPPORTED",
                          f"return_statevector: method {ROUTE_METHOD[route]} {what}",
                          hint="use the statevector method (or auto) to get the state vector "
                               "of a noiseless circuit, or run it for counts")
    if opts.return_statevector and route == "batched_trajectory":
        raise EngineError("ENGINE_FEATURE_UNSUPPORTED",
                          f"return_statevector: the circuit runs on the {route} route, whose "
                          "trajectories each end in a state of their own; there is no single "
                          "final state vector",
                          hint="remove the @noise annotations to get the state vector of the "
                               "noiseless circuit, or run it for counts")
    if opts.return_statevector and route != "state_vector":
        raise EngineError("ENGINE_FEATURE_UNSUPPORTED",
                          f"return_statevector: the circuit is dynamic (if/else, reset, or a "
                          f"qubit used after its measurement) and runs on the {route} route, "
                          "where each outcome history ends in a state of its own; there is no "
                          "single final state vector",
                          hint="run it for counts, or drop the if/else, reset and mid-circuit "
                               "measurements to get the state vector")
    requested: str | None = None
    if route in HOST_ROUTES:
        if device == "gpu":
            requested = device
        elif isinstance(backend, Backend) and backend.name != "numpy":
            requested = backend.device
        backend = get_backend("cpu")
        if requested is not None:
            _log.info("route %s runs on the host; the GPU asked for (%s) is not used", route,
                      requested)
        rows, width = 1, 0
        if route == "stabilizer":
            _check_tableau_memory(backend, circuit, opts, 0)  # stabilizer_dynamic: its runner
    else:
        if device is not None:
            backend = get_backend(device)
        backend = cast(Backend, backend)    # with no device name it was a Backend already
        free = int(backend.free_memory())   # once: the chunk and the guard agree on it
        rows = _rows_per_chunk(route, opts, circuit.num_qubits, backend, free)
        _check_memory(backend, circuit.num_qubits, rows, opts.precision, route, free)
        width = _fusion_width(opts.fusion, backend)
        if route == "density_matrix":
            width = min(width, DM_FUSION_CAP)        # given or default, capped
    _log.info("route %s (method %s): %d qubits, %d clbits, fusion width %d, %d row(s) at a "
              "time, %s on %s", route, opts.method, circuit.num_qubits, circuit.num_clbits,
              width, rows, backend.name, backend.device)
    try:
        out = runner(circuit, opts, backend, width, rows)
    except Exception as exc:
        if not backend.is_out_of_memory(exc):
            raise
        # The failed route's frames still hold its arrays; the ResourceError keeps this
        # exception as its cause, so drop their locals before raising it.
        traceback.clear_frames(exc.__traceback__)
        where = (f"the host ran out of memory during the {route} route on the {backend.name} "
                 f"backend on {backend.device}, in a host-side array"
                 if backend.is_host_out_of_memory(exc) else
                 f"the {backend.name} backend on {backend.device} ran out of memory during "
                 f"the {route} route")
        raise ResourceError("RESOURCE_ALLOC_FAILED", f"{where} ({exc})") from exc
    metadata: dict[str, Any] = {"backend": backend.name, "device": backend.device}
    if requested is not None:
        metadata["requested_device"] = requested
    metadata |= {
        "precision": _DTYPE_NAME[opts.precision],
        "method": ROUTE_METHOD[route],
        "dispatch_path": route,
        "fusion_width": width,
        "blocks": out.blocks,
        "trajectories": out.trajectories,
    }
    if out.branches is not None:
        metadata["branches"] = out.branches
    if route in _ROW_ROUTES:
        metadata["rows_per_chunk"] = rows     # the rows held at once, as the guard sized them
    metadata |= {
        "noise_present": circuit.has_noise,
        "sampling_mode": opts.sampling_mode,
        "parse_time_s": 0.0,
        "fusion_time_s": out.fusion_time_s,
        "compute_time_s": out.compute_time_s,
        "total_time_s": time.perf_counter() - start,
    }
    return Result(counts=out.counts, metadata=metadata, statevector=out.statevector,
                  seed=opts.seed, shots=opts.shots)


__all__ = ["AUTO_TRAJECTORIES", "AVERAGED_OVERSAMPLE", "AVERAGED_SAMPLE_FLOOR",
           "DEFAULT_FUSION_WIDTH", "DENSE_SLICE_MAX_WIDTH", "HOST_ROUTES", "MAX_SEED",
           "MAX_SHOTS", "MEMORY_FACTOR", "METHODS", "ROUTES", "ROUTE_METHOD", "SAMPLING_MODES",
           "UNPOOLED_MEMORY_FACTOR", "RouteMemory", "RunOptions", "check_options",
           "route_memory", "run"]
