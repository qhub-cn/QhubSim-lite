# SPDX-License-Identifier: AGPL-3.0-or-later
"""The static noiseless route end to end: engine, result object and Python API.

State vectors are compared with a brute-force walk of the UNFUSED parsed gates
(``tests/reference.py``), global phase included on both sides, at tolerance 1e-5 (single) /
1e-12 (double). Counts are checked by exact support, key shape and seed determinism. The
resource guard must refuse a state that does not fit before anything is allocated.
"""

from __future__ import annotations

import cmath
import json
import math
import platform
import re
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import qhubsim
import qhubsim.engine as engine_mod
from qhubsim import Result, RunOptions, simulate
from qhubsim.backend import Backend, get_backend
from qhubsim.engine import (
    DEFAULT_FUSION_WIDTH,
    DENSE_SLICE_MAX_WIDTH,
    MAX_SHOTS,
    _plan_route,
    check_options,
    run,
)
from qhubsim.errors import CircuitError, InternalError, ResourceError, UsageError
from qhubsim.ir import Circuit, Gate, Measure
from qhubsim.qasm3 import parse
from qhubsim.result import counts_for_clbits

from conftest import device_of
from reference import apply_ref

FIXTURES = Path(__file__).parent / "fixtures" / "circuits"
TOL = {"single": 1e-5, "double": 1e-12}
DTYPE = {"single": np.complex64, "double": np.complex128}
METADATA_KEYS = ["backend", "device", "precision", "method", "dispatch_path", "fusion_width",
                 "blocks", "trajectories", "noise_present", "sampling_mode", "parse_time_s",
                 "fusion_time_s", "compute_time_s", "total_time_s"]

BELL = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""

# Every block kind, descending / non-adjacent qubits, a barrier, top-level gphase and the
# gphase of an inlined custom gate's body (both in Circuit.global_phase).
MIXED = """OPENQASM 3.0;
include "stdgates.inc";
gate g(a) x0, x1 { gphase(a); rx(a) x0; cz x0, x1; }
qubit[5] q;
bit[5] c;
gphase(0.25);
h q;
g(0.7) q[4], q[0];
ctrl @ ry(0.3) q[3], q[1];
negctrl @ x q[2], q[4];
ccx q[4], q[2], q[0];
rz(0.9) q[3];
p(0.4) q[1];
cp(0.2) q[0], q[3];
swap q[1], q[4];
crx(1.1) q[2], q[0];
u(0.1, 0.2, 0.3) q[3];
barrier q;
t q[0];
s q[1];
sdg q[2];
y q[4];
cx q[3], q[2];
c = measure q;
"""


def default_width(backend: Backend) -> int:
    return DEFAULT_FUSION_WIDTH[backend.device.split(":")[0]]


def fixture_text(name: str) -> str:
    return (FIXTURES / f"{name}.qasm").read_text(encoding="utf-8")


def reference_state(circuit: Circuit) -> np.ndarray:
    """The circuit's gates applied one by one, unfused, from |0...0>, times its global phase."""
    n = circuit.num_qubits
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1
    for op in circuit.ops:
        if isinstance(op, Gate):
            psi = apply_ref(psi, op.matrix, op.qubits, n)
    return psi * cmath.exp(1j * circuit.global_phase)


def run_text(text: str, backend: Backend, **kw) -> Result:
    return run(parse(text), RunOptions(**kw), backend)


# ---------------------------------------------------------------- counts

def test_bell_counts(backend: Backend) -> None:
    res = simulate(BELL, shots=1000, seed=1, device=device_of(backend), method="statevector")
    assert isinstance(res, Result)
    assert set(res.counts) == {"00", "11"}          # both appear: P(miss) = 2^-999
    assert sum(res.counts.values()) == 1000
    assert all(type(v) is int for v in res.counts.values())
    assert res.statevector is None
    assert list(res.metadata) == METADATA_KEYS
    md = res.metadata
    assert md["backend"] == backend.name and md["device"] == backend.device
    assert md["precision"] == "complex64"
    assert md["dispatch_path"] == "state_vector"
    assert md["trajectories"] == 1 and md["noise_present"] is False
    assert md["sampling_mode"] == "average"
    assert md["fusion_width"] == default_width(backend)
    assert md["blocks"] >= 1
    for key in ("parse_time_s", "fusion_time_s", "compute_time_s", "total_time_s"):
        assert isinstance(md[key], float) and md[key] >= 0.0
    assert md["parse_time_s"] > 0.0
    assert md["total_time_s"] >= md["compute_time_s"] + md["fusion_time_s"] + md["parse_time_s"]


def test_partial_measurement_and_unmeasured_clbits(backend: Backend) -> None:
    # q0 and q2 are |1>, q1 and q3 |0>; only q2 (-> c[0]) and q3 (-> c[3]) are measured.
    text = """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[4] q;
    bit[5] c;
    x q[0];
    x q[2];
    measure q[2] -> c[0];
    measure q[3] -> c[3];
    """
    res = run_text(text, backend, shots=50, method="statevector")
    assert res.counts == {"00001": 50}


def test_measured_bits_land_on_their_clbits(backend: Backend) -> None:
    # Crossed map, a clbit in a second register, idle clbits in between.
    text = """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[3] q;
    bit[2] a;
    bit[3] b;
    x q[0];
    x q[2];
    measure q[0] -> a[1];
    measure q[1] -> a[0];
    measure q[2] -> b[2];
    """
    res = run_text(text, backend, shots=30, method="statevector")
    assert res.counts == {"10010": 30}       # clbit 4 (b[2]) and clbit 1 (a[1]) read 1


@pytest.mark.parametrize("first, second, key", [("q[0]", "q[1]", "1"), ("q[1]", "q[0]", "0")])
def test_same_clbit_twice_keeps_last_write(backend: Backend, first: str, second: str,
                                           key: str) -> None:
    text = f"""OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    x q[1];
    c[0] = measure {first};
    c[0] = measure {second};
    """
    res = run_text(text, backend, shots=40, method="statevector")
    assert res.counts == {"0" + key: 40}
    assert res.metadata["dispatch_path"] == "state_vector"


def test_qubit_measured_into_two_clbits_is_dynamic(backend: Backend) -> None:
    # A second measurement of a qubit reads a new collapse: the qubit is used after its
    # measurement, so the circuit takes a dynamic route.
    text = """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    h q[0];
    c[0] = measure q[0];
    c[1] = measure q[0];
    """
    circuit = parse(text)
    assert circuit.is_dynamic
    res = run(circuit, RunOptions(shots=200, method="statevector"), backend)
    assert res.metadata["dispatch_path"] == "shot_branching"
    assert set(res.counts) <= {"00", "11"} and sum(res.counts.values()) == 200


def test_counts_for_clbits_copies_a_qubit_into_several_clbits(backend: Backend) -> None:
    # Clbits 0 and 2 both read qubit 0, clbit 1 reads qubit 1, clbit 3 nothing.
    xp = backend.xp
    indices = xp.asarray(np.array([0, 1, 2, 3, 1, 1], dtype=np.int64))
    counts = counts_for_clbits(backend, indices, [0, 1, 0, None], num_qubits=2)
    # index 0 -> "0000", 1 (q0) -> "0101" (x3), 2 (q1) -> "0010", 3 -> "0111"
    assert counts == {"0000": 1, "0010": 1, "0101": 3, "0111": 1}
    assert list(counts) == sorted(counts)


def test_counts_for_clbits_plain_map_is_sorted(backend: Backend) -> None:
    xp = backend.xp
    indices = xp.asarray(np.array([3, 0, 3, 2, 1, 3], dtype=np.int64))
    counts = counts_for_clbits(backend, indices, [1, 0], num_qubits=2)
    assert counts == {"00": 1, "01": 1, "10": 1, "11": 3}
    assert list(counts) == ["00", "01", "10", "11"]


def test_same_seed_same_counts(backend: Backend) -> None:
    text = fixture_text("rand12x20")
    a = simulate(text, shots=2000, seed=7, device=device_of(backend)).counts
    b = simulate(text, shots=2000, seed=7, device=device_of(backend)).counts
    c = simulate(text, shots=2000, seed=8, device=device_of(backend)).counts
    assert a == b
    assert a != c
    assert sum(a.values()) == sum(c.values()) == 2000


def test_large_seed_accepted(backend: Backend) -> None:
    res = simulate(BELL, shots=100, seed=(1 << 64) - 1, device=device_of(backend),
                   method="statevector")
    assert set(res.counts) <= {"00", "11"} and sum(res.counts.values()) == 100


# ---------------------------------------------------------------- state vectors

def test_ghz10_statevector(backend: Backend, precision: str) -> None:
    res = simulate(fixture_text("ghz10"), shots=10, device=device_of(backend),
                   precision=precision, return_statevector=True)
    sv = res.statevector
    assert isinstance(sv, np.ndarray) and sv.dtype == DTYPE[precision] and sv.shape == (1024,)
    want = np.zeros(1024, dtype=np.complex128)
    want[0] = want[1023] = 1 / math.sqrt(2)
    assert np.max(np.abs(sv - want)) <= TOL[precision]
    assert set(res.counts) <= {"0" * 10, "1" * 10}


@pytest.mark.parametrize("fusion", [0, 1, 2, 5, None])
def test_rand12x20_matches_unfused_reference(backend: Backend, precision: str,
                                             fusion: int | None) -> None:
    circuit = parse(fixture_text("rand12x20"))
    res = run(circuit, RunOptions(shots=10, precision=precision, fusion=fusion,
                                  return_statevector=True), backend)
    want = reference_state(circuit)
    assert res.statevector.dtype == DTYPE[precision]
    assert np.max(np.abs(res.statevector - want)) <= TOL[precision]
    width = default_width(backend) if fusion is None else (0 if fusion <= 1 else fusion)
    assert res.metadata["fusion_width"] == width
    n_gates = sum(isinstance(op, Gate) for op in circuit.ops)
    if width == 0:
        assert res.metadata["blocks"] == n_gates
    else:
        assert 1 <= res.metadata["blocks"] < n_gates


@pytest.mark.parametrize("fusion", [0, 2, 3, 5, None])
def test_mixed_circuit_matches_unfused_reference(backend: Backend, precision: str,
                                                 fusion: int | None) -> None:
    circuit = parse(MIXED)
    assert circuit.global_phase == pytest.approx(0.25 + 0.7)
    res = run(circuit, RunOptions(shots=10, precision=precision, fusion=fusion,
                                  return_statevector=True), backend)
    assert np.max(np.abs(res.statevector - reference_state(circuit))) <= TOL[precision]


@pytest.mark.parametrize("slice_width", [0, 1, 2])
@pytest.mark.parametrize("fusion", [0, 2])
@pytest.mark.parametrize("name", ["rand12x20", "mixed"])
def test_narrow_dense_routing_matches_reference(backend: Backend, precision: str, name: str,
                                                fusion: int, slice_width: int,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    # Both routings of a dense block (slices up to DENSE_SLICE_MAX_WIDTH, GEMM above it)
    # give the unfused reference state. At fusion 0 every U/h/y is a 1-qubit dense block and
    # MIXED's lone swap a 2-qubit one (zero entries: the slice path skips them); at fusion 2
    # rand12x20's U U cx runs merge into 2-qubit dense blocks.
    circuit = parse(MIXED if name == "mixed" else fixture_text(name))
    by_slices: list[int] = []
    by_gemm: list[int] = []
    real_controlled = engine_mod.StateBatch.apply_controlled
    real_dense = engine_mod.StateBatch.apply_dense

    def spy_controlled(self, u, controls, ctrl_state, targets):
        if not controls:
            by_slices.append(len(targets))
        return real_controlled(self, u, controls, ctrl_state, targets)

    def spy_dense(self, u, qubits, upcoming=()):
        by_gemm.append(len(qubits))
        return real_dense(self, u, qubits, upcoming)

    monkeypatch.setattr(engine_mod.StateBatch, "apply_controlled", spy_controlled)
    monkeypatch.setattr(engine_mod.StateBatch, "apply_dense", spy_dense)
    monkeypatch.setattr(engine_mod, "DENSE_SLICE_MAX_WIDTH",
                        MappingProxyType({backend.name: slice_width}))
    res = run(circuit, RunOptions(shots=10, precision=precision, fusion=fusion,
                                  return_statevector=True), backend)
    assert np.max(np.abs(res.statevector - reference_state(circuit))) <= TOL[precision]
    assert all(k <= slice_width for k in by_slices)
    assert all(k > slice_width for k in by_gemm)
    assert by_slices or by_gemm, "no dense block was applied: the routing went unchecked"
    if fusion == 0:     # 1-qubit dense blocks exist; MIXED also has the 2-qubit swap
        assert (1 in by_slices) == (slice_width >= 1) and (1 in by_gemm) == (slice_width == 0)
        if name == "mixed":
            assert (2 in by_slices) == (slice_width == 2) and (2 in by_gemm) == (slice_width < 2)
    elif name == "rand12x20":
        assert (2 in by_slices) == (slice_width == 2) and (2 in by_gemm) == (slice_width < 2)


def test_routing_tables_cover_both_backends() -> None:
    assert set(DENSE_SLICE_MAX_WIDTH) == {"numpy", "cupy"}
    cpu = 7 if platform.machine().lower() in ("x86_64", "amd64") else 6       # docs/reference.md
    assert dict(DEFAULT_FUSION_WIDTH) == {"cpu": cpu, "cuda": 4, "hip": 4}
    for name, device, width in (("numpy", "cpu", cpu), ("cupy", "cuda:0 GPU", 4),
                                ("cupy", "hip:1 GPU", 4)):
        assert engine_mod._fusion_width(None, Backend(np, name, device)) == width
    assert all(2 <= w <= 10 for w in DEFAULT_FUSION_WIDTH.values())
    assert all(w in (0, 1, 2) for w in DENSE_SLICE_MAX_WIDTH.values())


def test_unknown_backend_has_no_slice_width(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "DENSE_SLICE_MAX_WIDTH", MappingProxyType({}))
    with pytest.raises(InternalError) as info:
        run_text(BELL, get_backend("cpu"), shots=10, method="statevector")
    assert info.value.code == "INTERNAL_INVARIANT"


def test_statevector_carries_global_phase(backend: Backend, precision: str) -> None:
    text = """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[1] q;
    gphase(pi / 2);
    x q[0];
    """
    res = simulate(text, device=device_of(backend), precision=precision,
                   return_statevector=True)
    assert np.max(np.abs(res.statevector - np.array([0, 1j]))) <= TOL[precision]
    assert res.counts == {}      # nothing measured


@pytest.mark.parametrize("method", ["statevector", "density_matrix", "auto"])
@pytest.mark.parametrize("gate", ["U(0, 1e308, 1e308) q[0];",
                                  "ctrl @ U(0, 1e308, 1e308) q[0], q[1];"])
def test_a_gate_whose_matrix_overflows_is_refused_on_every_method(method: str,
                                                                  gate: str) -> None:
    """e^{i·inf}: CIRCUIT_EXPRESSION at the gate on each method, auto's Clifford test
    included (which read the NaN matrix as not Clifford, and the state vector then went
    NaN), for counts and for the state vector."""
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\n'
            f"{gate}\nc = measure q;\n")
    for kw in ({}, {"return_statevector": True}):
        with pytest.raises(CircuitError) as exc:
            simulate(text, device="cpu", method=method, **kw)
        assert exc.value.code == "CIRCUIT_EXPRESSION", exc.value.reason
        assert exc.value.loc == "<string>:6:" + str(gate.index("U") + 1)


def test_a_huge_global_phase_gives_a_finite_state(backend: Backend) -> None:
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ngphase(1e308);\n'
            "gphase(1e308);\nx q[0];\n")
    res = simulate(text, device=device_of(backend), precision="double",
                   return_statevector=True)
    want = complex(np.exp(1e308j)) ** 2
    assert np.isfinite(res.statevector).all()
    assert np.max(np.abs(res.statevector - np.array([0, want]))) <= 1e-12


def test_custom_param_probabilities(backend: Backend) -> None:
    # myrot(pi/3) = ry(pi/3) on q0, h q1, cx q0 -> q1: 000 .375, 010 .375, 001 .125, 011 .125.
    res = simulate(fixture_text("custom_param"), shots=10, device=device_of(backend),
                   precision="double", return_statevector=True)
    p = np.abs(res.statevector) ** 2
    want = np.zeros(8)
    want[[0b000, 0b010, 0b001, 0b011]] = [0.375, 0.375, 0.125, 0.125]
    assert np.max(np.abs(p - want)) <= 1e-12


def test_no_measurement(backend: Backend) -> None:
    text = """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    h q[0];
    """
    res = simulate(text, device=device_of(backend), return_statevector=True)
    assert res.counts == {}
    assert np.max(np.abs(res.statevector - np.array([1, 1, 0, 0]) / math.sqrt(2))) <= 1e-6
    with pytest.raises(CircuitError) as exc:
        simulate(text, device=device_of(backend))
    assert exc.value.code == "CIRCUIT_EMPTY"


def test_no_clbits_statevector_only(backend: Backend) -> None:
    text = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nx q[2];\n'
    res = simulate(text, device=device_of(backend), return_statevector=True)
    assert res.counts == {}
    assert np.flatnonzero(np.abs(res.statevector) > 0.5).tolist() == [4]
    with pytest.raises(CircuitError) as exc:
        simulate(text, device=device_of(backend))
    assert exc.value.code == "CIRCUIT_EMPTY"


# ---------------------------------------------------------------- routes and guards

def test_plan_route() -> None:
    assert _plan_route(parse(BELL), "statevector") == "state_vector"
    assert _plan_route(parse(fixture_text("noise_bitflip")), "statevector") == \
        "batched_trajectory"
    assert _plan_route(parse(fixture_text("teleport")), "statevector") == "shot_branching"
    assert _plan_route(parse(fixture_text("noise_dynamic"))) == "batched_trajectory_dynamic"


@pytest.mark.parametrize("name, route", [("teleport", "shot_branching"),
                                         ("noise_dynamic", "batched_trajectory_dynamic")])
def test_dynamic_routes_run(backend: Backend, name: str, route: str) -> None:
    res = run(parse(fixture_text(name)), RunOptions(shots=100, method="statevector"), backend)
    assert res.metadata["dispatch_path"] == route
    assert sum(res.counts.values()) == 100


def test_sixty_qubits_refused_before_allocation(backend: Backend,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    def no_state(*args, **kwargs):
        raise AssertionError("the state was allocated before the resource guard")

    monkeypatch.setattr(engine_mod, "StateBatch", no_state)
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[60] q;\nbit[60] c;\n'
            "h q[0];\nc = measure q;\n")
    with pytest.raises(ResourceError) as exc:
        run(parse(text), RunOptions(method="statevector"), backend)
    err = exc.value
    assert err.code == "RESOURCE_MEMORY_INFEASIBLE" and err.exit_code == 8
    sizes = [int(s.replace(",", "")) for s in re.findall(r"(\d[\d,]*) bytes", err.reason)]
    assert sizes[0] == (1 << 60) * 8 * 2           # required: state + one GEMM temporary
    assert len(sizes) == 2 and 0 < sizes[1] < sizes[0]   # available
    assert err.hint


@pytest.mark.parametrize("factor", [Fraction(5, 2), 2.5, Fraction(7, 3)])
def test_the_guard_bytes_are_exact_at_any_width(monkeypatch: pytest.MonkeyPatch,
                                                factor: Fraction | float) -> None:
    """A factor that is not an integer at 4096 qubits (the parser's most): the exact bytes,
    rounded up, in integers (a float product overflows past 1020 qubits), and the guard
    refuses the run with them."""
    cpu = get_backend("cpu")
    memory = engine_mod.RouteMemory(factor, "a test's factor")
    monkeypatch.setattr(engine_mod, "MEMORY_FACTOR", MappingProxyType(
        {**engine_mod.MEMORY_FACTOR, "state_vector": memory}))
    f = Fraction(factor)
    assert engine_mod._row_bytes(4096, "double", "state_vector", cpu) == \
        -(-(1 << 4096) * 16 * f.numerator // f.denominator)
    assert engine_mod._row_bytes(3, "single", "state_vector", cpu) == math.ceil(64 * f)
    text = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4096] q;\nbit[1] c;\nt q[0];\n'
            "measure q[0] -> c[0];\n")
    with pytest.raises(ResourceError) as exc:
        run(parse(text), RunOptions(method="statevector", precision="double"), cpu)
    assert exc.value.code == "RESOURCE_MEMORY_INFEASIBLE"
    assert "about 2^4101 bytes" in exc.value.reason          # 2^4096 x 16 B x 2.5 or 7/3
    assert "a test's factor" in exc.value.reason


def test_guard_uses_free_memory(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(backend), "free_memory", lambda self: 100)
    with pytest.raises(ResourceError) as exc:
        run_text(BELL, backend, precision="double", method="statevector")   # 4 x 16 B x 2
    assert "128 bytes" in exc.value.reason and "100 bytes" in exc.value.reason
    assert "single" in exc.value.hint
    monkeypatch.setattr(type(backend), "free_memory", lambda self: 4 * 8 * 2)
    assert set(run_text(BELL, backend, shots=20, method="statevector").counts) <= {
        "00", "11"}                                                           # exactly fits


def test_out_of_memory_is_resource_error(backend: Backend,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    def oom(*args, **kwargs):
        raise MemoryError("out of memory allocating 64 bytes")   # CuPy's OOM subclasses it

    monkeypatch.setattr(engine_mod, "StateBatch", oom)
    with pytest.raises(ResourceError) as exc:
        run_text(BELL, backend, method="statevector")
    assert exc.value.code == "RESOURCE_ALLOC_FAILED"
    assert "64 bytes" in exc.value.reason


def test_zero_qubits_refused(backend: Backend) -> None:
    with pytest.raises(CircuitError) as exc:
        run(Circuit(0, 1, (Measure(0, 0),)), RunOptions(), backend)
    assert exc.value.code == "CIRCUIT_EMPTY"


# ---------------------------------------------------------------- options

BAD_OPTIONS = [
    {"shots": 0}, {"shots": -1}, {"shots": MAX_SHOTS + 1}, {"shots": True}, {"shots": 2.0},
    {"shots": "10"}, {"seed": -1}, {"seed": 1 << 64}, {"seed": 1.5}, {"seed": False},
    {"precision": "half"}, {"precision": "single precision"}, {"precision": None},
    {"fusion": -1}, {"fusion": 11}, {"fusion": 2.0}, {"fusion": True},
    {"trajectories": -1}, {"trajectories": 0.5}, {"trajectories": MAX_SHOTS + 1},
    {"sampling_mode": "mean"}, {"sampling_mode": ["average"]},
    {"return_statevector": 1}, {"return_statevector": "yes"},
]


@pytest.mark.parametrize("bad", BAD_OPTIONS, ids=lambda d: f"{next(iter(d))}={d[next(iter(d))]!r}")
def test_bad_option_is_usage_error(bad: dict) -> None:
    with pytest.raises(UsageError) as exc:
        simulate(BELL, device="cpu", **bad)
    assert exc.value.code == "USAGE_BAD_VALUE" and exc.value.exit_code == 2
    with pytest.raises(UsageError):
        check_options(RunOptions(**bad))


@pytest.mark.parametrize("name, value, shown", [
    ("shots", 10 ** 5000, "an integer of 16610 bits"),
    ("seed", -(10 ** 5000), "a negative integer of 16610 bits"),
    ("fusion", 10 ** 5000, "an integer of 16610 bits"),
    ("seed", 1 << 64, str(1 << 64))],
    ids=["shots-10^5000", "seed-minus-10^5000", "fusion-10^5000", "seed-2^64"])
def test_a_huge_integer_option_is_a_usage_error(name: str, value: int, shown: str) -> None:
    """An option past 4300 digits, which Python will not print, is refused with its size."""
    with pytest.raises(UsageError) as exc:
        simulate(BELL, device="cpu", **{name: value})
    assert exc.value.code == "USAGE_BAD_VALUE"
    assert exc.value.reason.endswith(f"(got {shown})"), exc.value.reason


def test_bad_device_is_usage_error() -> None:
    with pytest.raises(UsageError) as exc:
        simulate(BELL, device="tpu")
    assert exc.value.code == "USAGE_BAD_VALUE"


def test_check_options_normalises() -> None:
    opts = check_options(RunOptions(shots=np.int64(5), seed=np.uint64(3), fusion=np.int32(2)))
    assert (opts.shots, opts.seed, opts.fusion) == (5, 3, 2)
    assert type(opts.shots) is int and type(opts.seed) is int and type(opts.fusion) is int
    # the string options ignore case and surrounding spaces, as device does
    opts = check_options(RunOptions(precision=" Double ", sampling_mode="PER_TRAJECTORY\n"))
    assert (opts.precision, opts.sampling_mode) == ("double", "per_trajectory")
    md = simulate(BELL, shots=10, device=" CPU", precision="SINGLE",
                  sampling_mode=" Average").metadata
    assert (md["precision"], md["sampling_mode"]) == ("complex64", "average")
    assert RunOptions() == RunOptions(shots=1024, seed=0, precision="single", fusion=None,
                                      trajectories=0, sampling_mode="average",
                                      return_statevector=False)


def test_options_recorded(backend: Backend) -> None:
    res = simulate(BELL, shots=64, seed=5, device=device_of(backend), precision="double",
                   fusion=0, trajectories=7, sampling_mode="per_trajectory",
                   method="statevector")
    md = res.metadata
    assert (res.shots, res.seed) == (64, 5)
    assert md["precision"] == "complex128" and md["fusion_width"] == 0 and md["blocks"] == 2
    assert md["sampling_mode"] == "per_trajectory"
    assert md["trajectories"] == 1         # a noiseless circuit runs one state


# ---------------------------------------------------------------- sources and JSON

def test_source_forms(tmp_path: Path) -> None:
    bell3 = FIXTURES / "bell3.qasm"
    by_path = simulate(bell3, shots=100, device="cpu")
    by_str = simulate(str(bell3), shots=100, device="cpu")
    plain = tmp_path / "circuit.txt"                  # an existing file without .qasm
    plain.write_text(bell3.read_text(encoding="utf-8"), encoding="utf-8")
    by_plain = simulate(str(plain), shots=100, device="cpu")
    by_text = simulate(bell3.read_text(encoding="utf-8"), shots=100, device="cpu")
    assert by_path.input_file == str(bell3) and by_str.input_file == str(bell3)
    assert by_plain.input_file == str(plain)
    assert by_text.input_file is None
    assert by_path.counts == by_str.counts == by_plain.counts == by_text.counts


@pytest.mark.parametrize("name", ["missing.qasm", "no/such/dir/x.qasm"])
def test_missing_file_is_usage_error(tmp_path: Path, name: str) -> None:
    with pytest.raises(UsageError) as exc:
        simulate(str(tmp_path / name), device="cpu")
    assert exc.value.code == "USAGE_INPUT_NOT_FOUND"
    with pytest.raises(UsageError):
        simulate(tmp_path / name, device="cpu")


def test_directory_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(UsageError) as exc:
        simulate(tmp_path, device="cpu")
    assert exc.value.code == "USAGE_INPUT_NOT_FOUND"


class _Fspath:
    def __init__(self, value: object) -> None:
        self.value = value

    def __fspath__(self) -> object:
        return self.value


@pytest.mark.parametrize("source", ["a\x00.qasm", "\ud800.qasm", _Fspath("b\x00.qasm"),
                                    _Fspath("\udfff.qasm")])
def test_a_path_that_names_no_file_is_usage_error(source: object) -> None:
    """A NUL or an unpaired surrogate in a path: USAGE_INPUT_NOT_FOUND, not a bare
    ValueError / UnicodeEncodeError; the reason echoes the path in ASCII."""
    with pytest.raises(UsageError) as exc:
        simulate(source, device="cpu")
    assert exc.value.code == "USAGE_INPUT_NOT_FOUND"
    assert exc.value.reason.isascii(), exc.value.reason


def test_a_pathlike_of_the_wrong_type_is_usage_error() -> None:
    with pytest.raises(UsageError) as exc:
        simulate(_Fspath(3), device="cpu")
    assert exc.value.code == "USAGE_BAD_VALUE"


def test_non_utf8_file_is_circuit_error(tmp_path: Path) -> None:
    bad = tmp_path / "latin1.qasm"
    bad.write_bytes(b"OPENQASM 3.0;\n// caf\xe9\nqubit[1] q;\n")
    with pytest.raises(CircuitError) as exc:
        simulate(bad, device="cpu")
    assert exc.value.code == "CIRCUIT_FILE"


def test_a_file_saved_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    """A leading UTF-8 BOM is dropped; a bad byte after it is reported at its offset in the
    file, the mark included."""
    text = (FIXTURES / "bell3.qasm").read_text(encoding="utf-8")
    marked = tmp_path / "bom.qasm"
    marked.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert simulate(marked, shots=100, device="cpu").counts == \
        simulate(text, shots=100, device="cpu").counts
    bad = tmp_path / "bom_latin1.qasm"
    bad.write_bytes(b"\xef\xbb\xbfOPENQASM 3.0;\n// caf\xe9\n")
    with pytest.raises(CircuitError) as exc:
        simulate(bad, device="cpu")
    assert exc.value.code == "CIRCUIT_FILE"
    assert "byte 0xe9 at offset 23" in exc.value.reason, exc.value.reason


def test_syntax_error_located_in_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.qasm"
    bad.write_text("OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\ncx q[0], q[5];\n", encoding="utf-8")
    with pytest.raises(CircuitError) as exc:
        simulate(bad, device="cpu")
    assert exc.value.loc is not None and exc.value.loc.startswith(f"{bad}:4:")


def test_wrong_source_type() -> None:
    with pytest.raises(UsageError) as exc:
        simulate(b"OPENQASM 3.0;", device="cpu")
    assert exc.value.code == "USAGE_BAD_VALUE"
    assert "qiskit.qasm3.dumps(circuit)" in exc.value.hint


def test_to_json(backend: Backend) -> None:
    res = simulate(FIXTURES / "custom_param.qasm", shots=500, seed=2, device=device_of(backend))
    text = res.to_json()
    blob = json.loads(text)
    assert list(blob) == ["qhubsim_version", "status", "engine", "seed", "shots",
                          "input_file", "compute_time_s", "counts", "metadata"]
    assert blob["qhubsim_version"] == qhubsim.__version__
    assert blob["status"] == "ok" and blob["engine"] == backend.name
    assert (blob["seed"], blob["shots"]) == (2, 500)
    assert blob["input_file"] == str(FIXTURES / "custom_param.qasm")
    assert blob["compute_time_s"] == res.metadata["compute_time_s"]
    assert list(blob["counts"]) == sorted(blob["counts"]) and blob["counts"] == res.counts
    assert sum(blob["counts"].values()) == 500
    assert list(blob["metadata"]) == METADATA_KEYS
    text_only = json.loads(simulate(BELL, shots=10, device="cpu").to_json())
    assert "input_file" not in text_only


def test_package_exports() -> None:
    assert set(qhubsim.__all__) >= {"QhubSimError", "simulate", "Result", "RunOptions",
                                    "__version__"}
    assert issubclass(UsageError, qhubsim.QhubSimError)
    assert qhubsim.simulate is simulate


def test_package_files() -> None:
    """The packaging the wheel and the licence rely on: pyproject names the README, the
    licence files and the py.typed marker, which exist; NOTICE names the holder as the
    repository's LICENSE does; every package, test and CI script carries the SPDX
    line (after a shebang)."""
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'readme = "README.md"' in pyproject
    assert 'license-files = ["LICENSE", "NOTICE"]' in pyproject
    assert 'qhubsim = ["py.typed"]' in pyproject
    for name in ("README.md", "LICENSE", "NOTICE"):
        assert (root / name).is_file(), name
    assert (Path(qhubsim.__file__).parent / "py.typed").is_file()
    notice = (root / "NOTICE").read_text(encoding="utf-8")
    assert "Copyright (c) 2025-2026 Beijing Zhongke Liangshu Technology Co., Ltd." in notice
    assert "北京中科量枢科技有限公司" in notice
    spdx = "# SPDX-License-Identifier: AGPL-3.0-or-later"
    scripts = [p for pattern in ("src/qhubsim/**/*.py", "tests/*.py", "tests/tools/*.py",
                                 ".github/scripts/*")
               for p in sorted(root.glob(pattern))]
    missing = [str(p.relative_to(root)) for p in scripts
               if spdx not in p.read_text(encoding="utf-8").splitlines()[:2]]
    assert len(scripts) > 45 and missing == [], missing
