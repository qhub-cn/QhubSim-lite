# SPDX-License-Identifier: AGPL-3.0-or-later
"""Documented promises that no other test held: one test (or a few) per sentence.

Each test names the file (the README, or a reference file under ``docs/``) and the statement
it checks. Grouped by subject: the parser's refusals
and limits, the routes' fixed settings (the snap, the row cap, the seed range, the tableau's
device independence), the results objects, the command line's exit 6 and integer syntax,
the host-memory readers (on injected file contents), and why ``ENGINE_NOT_BUILT`` and
``device="auto"`` fall back (on a stand-in CuPy module). The real-CuPy cases of the last
two (an out-of-memory, the error classes) are in test_backend.py.
"""

from __future__ import annotations

import io
import json
import logging
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import qhubsim.backend as backend_mod
import qhubsim.cli as cli_mod
import qhubsim.engine as engine_mod
import qhubsim.qasm3.parser as parser_mod
from qhubsim import simulate
from qhubsim.backend import Backend, get_backend
from qhubsim.engine import RunOptions, run
from qhubsim.errors import CircuitError, EngineError, InternalError
from qhubsim.gates import gate_matrix, power
from qhubsim.qasm3 import parse

from conftest import device_of

HEAD = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
FIXTURES = Path(__file__).parent / "fixtures" / "circuits"


def refused(text: str) -> CircuitError:
    with pytest.raises(CircuitError) as ei:
        parse(text)
    return ei.value


# ---------------------------------------------------------------- the parser

@pytest.mark.parametrize("call", ["CX q[0], q[1];", "cphase(0.3) q[0], q[1];"])
def test_cx_and_cphase_are_not_built_in(call: str) -> None:
    """docs/qasm3.md: `stdgates.inc` also names `CX` and `cphase`; they are not accepted
    (`E_CIRCUIT_UNKNOWN_IDENTIFIER`)."""
    err = refused(HEAD + "qubit[2] q;\n" + call + "\n")
    assert err.code == "CIRCUIT_UNKNOWN_IDENTIFIER" and err.loc is not None


@pytest.mark.parametrize("cond,code", [
    ("c[0] || c[1]", "CIRCUIT_UNSUPPORTED"),          # joining bits
    ("c[0] && c[1]", "CIRCUIT_UNSUPPORTED"),
    ("c == 1 && c[0] == 0", "CIRCUIT_SYNTAX"),        # after a comparison
    ("c == 1 || c == 2", "CIRCUIT_SYNTAX"),
])
def test_conditions_cannot_be_joined(cond: str, code: str) -> None:
    """docs/qasm3.md table: `&&` or `||` joining bits is E_CIRCUIT_UNSUPPORTED, after a comparison
    E_CIRCUIT_SYNTAX."""
    err = refused(HEAD + f"qubit[2] q;\nbit[2] c;\nc = measure q;\nif ({cond}) x q[0];\n")
    assert err.code == code, (cond, err.code, err.reason)


def test_opaque_is_openqasm_2() -> None:
    """docs/qasm3.md table: `opaque` is E_CIRCUIT_VERSION (qreg, creg and OPENQASM 2.0 are tested
    in test_parser.py)."""
    assert refused(HEAD + "opaque g q;\nqubit[1] q;\n").code == "CIRCUIT_VERSION"


def test_a_gate_never_called_is_never_checked() -> None:
    """docs/qasm3.md: a definition's body is checked when the gate is called; a gate that is never
    called is never checked."""
    body = "gate bad a { nosuchgate a; }\nqubit[1] q;\nbit[1] c;\n"
    circuit = parse(HEAD + body + "c[0] = measure q[0];\n")
    assert circuit.num_qubits == 1
    err = refused(HEAD + body + "bad q[0];\nc[0] = measure q[0];\n")
    assert err.code == "CIRCUIT_UNKNOWN_IDENTIFIER"


def test_the_composition_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """docs/qasm3.md: composing one call may cost at most 2^38 complex multiply-adds
    (E_CIRCUIT_GATE_DEFINITION). The cap's value, and the refusal with it lowered (reaching
    2^38 for real would cost that much work)."""
    assert parser_mod.MAX_COMPOSITION_WORK == 1 << 38
    # a modified call is composed: 32 gates into a 4-qubit product, each charged at least
    # MIN_COMPOSITION_CHARGE = 2^14, so 2^19 in all
    text = (HEAD + "gate w a, b, c, d { " + " ".join(["h a; cx a, b; cx b, c; cx c, d;"] * 8)
            + " }\nqubit[4] q;\nbit[4] c;\ninv @ w q[0], q[1], q[2], q[3];\nc = measure q;\n")
    parse(text)                                     # within the default cap
    monkeypatch.setattr(parser_mod, "MAX_COMPOSITION_WORK", 1 << 16)
    err = refused(text)
    assert err.code == "CIRCUIT_GATE_DEFINITION" and "exceeds 65536" in err.reason, err.reason


def test_a_pow_chain_takes_the_principal_power_at_each_pow() -> None:
    """docs/qasm3.md: `pow(a) @ pow(b) @ ctrl @ s` scales the inner phase b·π/2 reduced to (−π, π]:
    pow(3) of ctrl@s is the phase -π/2 (not 3π/2), so pow(0.5) of it is e^{-iπ/4}, where
    Qiskit's CSGate().power(3).power(0.5) is e^{3iπ/4}."""
    (g,) = [op for op in parse(
        HEAD + "qubit[2] q;\npow(0.5) @ pow(3) @ ctrl @ s q[0], q[1];\n").ops]
    want = np.diag([1, 1, 1, np.exp(-0.25j * math.pi)])
    np.testing.assert_allclose(g.matrix, want, rtol=0, atol=1e-12)
    assert abs(g.matrix[3, 3] - np.exp(0.75j * math.pi)) > 1


def test_finite_orders_up_to_24() -> None:
    """docs/qasm3.md: a gate of finite order up to 24 takes a huge integer exponent modulo
    its order."""
    from qhubsim.gates import _finite_order

    p24 = gate_matrix("p", [2 * math.pi / 24])
    assert _finite_order(p24) == 24
    assert _finite_order(gate_matrix("p", [2 * math.pi / 25])) == 0      # beyond 24
    k = (1 << 40) + 5                                   # k mod 24 = 21
    np.testing.assert_allclose(power(p24, k), gate_matrix("p", [(k % 24) * 2 * math.pi / 24]),
                               rtol=0, atol=1e-12)


def test_an_alias_in_a_condition() -> None:
    """docs/qasm3.md: a condition may test an alias (`let r = c[0:1];`), its first bit the least
    significant."""
    text = HEAD + ("qubit[3] q;\nbit[3] c;\nlet r = c[0:1];\nx q[1];\nc[0] = measure q[0];\n"
                   "c[1] = measure q[1];\nif (r == 2) x q[2];\nc[2] = measure q[2];\n")
    res = simulate(text, shots=50, device="cpu", method="statevector")
    assert res.counts == {"110": 50}


@pytest.mark.parametrize("dev,ok", [(5e-7, True), (5e-6, False)])
def test_the_kraus_completeness_tolerance_is_1e_6(dev: float, ok: bool) -> None:
    """docs/qasm3.md: your own Kraus operators, with Σ K†K = I to within 1e-6 (the largest
    entry)."""
    # K0 = diag(a, √0.7), K1 = √0.3 I with a² = 0.7 + dev: Σ K†K = diag(1 + dev, 1)
    a, b, c = math.sqrt(0.7 + dev), math.sqrt(0.7), math.sqrt(0.3)
    text = HEAD + ("qubit[1] q;\nbit[1] c;\n"
                   f"@noise.kraus(krauses=[[[{a!r}, 0], [0, 0], [0, 0], [{b!r}, 0]], "
                   f"[[{c!r}, 0], [0, 0], [0, 0], [{c!r}, 0]]]) id q[0];\n"
                   "c[0] = measure q[0];\n")
    if ok:                                    # checked with the annotations, at validate
        assert sum(simulate(text, shots=10, device="cpu").counts.values()) == 10
    else:
        with pytest.raises(CircuitError) as ei:
            simulate(text, shots=10, device="cpu")
        assert ei.value.code == "CIRCUIT_NOISE" and "not trace preserving" in ei.value.reason


# ---------------------------------------------------------------- routes' fixed settings

def test_the_default_row_cap_is_4096(caplog: pytest.LogCaptureFixture) -> None:
    """docs/methods.md: at most 4096 rows are held at once. Unpatched: 10 000 trajectories of a
    small circuit run in chunks of 4096 rows, as the route's log line says."""
    assert engine_mod._MAX_ROWS_PER_CHUNK == 4096
    text = (HEAD + "qubit[2] q;\nbit[2] c;\nh q[0];\n@noise.depolarizing(0.1, 2) cx q[0], q[1];\n"
            "c = measure q;\n")
    with caplog.at_level(logging.INFO, logger="qhubsim"):
        res = simulate(text, shots=10_000, device="cpu", method="statevector",
                       sampling_mode="per_trajectory")
    assert res.metadata["trajectories"] == 10_000 and res.metadata["rows_per_chunk"] == 4096
    assert any("10000 trajectories in chunks of 4096 rows" in r.getMessage()
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_tableau_counts_do_not_depend_on_the_device() -> None:
    """docs/methods.md: the counts of a seed on the tableau are the same on every backend: the
    tableau runs on the host whatever `device` says."""
    text = (FIXTURES / "teleport.qasm").read_text(encoding="utf-8")
    static = (FIXTURES / "ghz12.qasm").read_text(encoding="utf-8")
    for circuit in (static, text):
        runs = [simulate(circuit, shots=3000, seed=9, device=d) for d in ("cpu", "auto", "gpu")]
        assert {r.metadata["dispatch_path"] for r in runs} <= {"stabilizer", "stabilizer_dynamic"}
        assert runs[0].counts == runs[1].counts == runs[2].counts


NOISY_STATIC = HEAD + ("qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\n"
                       "@noise.amplitude_damping(0.2) id q[1];\nc = measure q;\n")
NOISY_DYNAMIC = HEAD + ("qubit[2] q;\nbit[2] c;\nh q[0];\nc[0] = measure q[0];\nif (c[0]) x q[1];\n"
                        "@noise.amplitude_damping(0.2) id q[1];\nc[1] = measure q[1];\n")
NOISELESS_DYNAMIC = HEAD + ("qubit[2] q;\nbit[2] c;\nry(0.4) q[0];\nc[0] = measure q[0];\n"
                            "if (c[0]) x q[1];\nc[1] = measure q[1];\n")


@pytest.mark.parametrize("text,kw,route", [
    (NOISY_STATIC, {"sampling_mode": "per_trajectory"}, "batched_trajectory"),
    (NOISY_STATIC, {"sampling_mode": "average"}, "batched_trajectory"),
    (NOISY_STATIC, {"method": "density_matrix"}, "density_matrix"),
    (NOISY_DYNAMIC, {}, "batched_trajectory_dynamic"),
    (NOISELESS_DYNAMIC, {}, "shot_branching"),
], ids=["per_trajectory", "average", "density_matrix", "dynamic_noisy", "shot_branching"])
def test_the_largest_seed_on_every_route(backend: Backend, text: str, kw: dict,
                                         route: str) -> None:
    """README: seeds 0 to 2^64 - 1. The largest one on the trajectory, density-matrix and
    dynamic routes (the state-vector and tableau routes are tested elsewhere): it runs and
    repeats its counts."""
    kw = {"method": "statevector", **kw}
    a = simulate(text, shots=500, seed=2 ** 64 - 1, device=device_of(backend), **kw)
    b = simulate(text, shots=500, seed=2 ** 64 - 1, device=device_of(backend), **kw)
    assert a.metadata["dispatch_path"] == route and a.seed == 2 ** 64 - 1
    assert a.counts == b.counts and sum(a.counts.values()) == 500


@pytest.mark.parametrize("precision,tol", [("single", 1e-5), ("double", 1e-12)])
def test_numpy_and_cupy_state_vectors_agree(gpu_backend: Backend, precision: str,
                                            tol: float) -> None:
    """docs/design.md: NumPy against CuPy state vectors, directly (each is also checked against
    the reference elsewhere): a 12-qubit random circuit and the modifier circuit."""
    for path in (FIXTURES / "rand12x20.qasm",
                 Path(__file__).parent / "fixtures" / "conventions" / "modifiers.qasm"):
        text = "\n".join(ln for ln in path.read_text(encoding="utf-8").splitlines()
                         if "measure" not in ln) + "\n"
        a, b = (simulate(text, device=d, method="statevector", precision=precision,
                         return_statevector=True) for d in ("cpu", "gpu"))
        assert b.metadata["backend"] == "cupy" and a.metadata["backend"] == "numpy"
        np.testing.assert_allclose(np.asarray(b.statevector), np.asarray(a.statevector),
                                   rtol=0, atol=tol)


# ---------------------------------------------------------------- results

def test_engine_run_leaves_parse_time_at_zero() -> None:
    """docs/reference.md: `engine.run` (a parsed Circuit) leaves `parse_time_s` at 0."""
    res = run(parse((FIXTURES / "bell3.qasm").read_text(encoding="utf-8")), RunOptions(shots=10),
              get_backend("cpu"))
    assert res.metadata["parse_time_s"] == 0


def test_result_to_dict_is_the_json_blob() -> None:
    """docs/reference.md: `to_dict()` and `to_json()` give the results blob, without the state
    vector."""
    res = simulate((FIXTURES / "bell3.qasm").read_text(encoding="utf-8"), shots=20,
                   device="cpu", return_statevector=True)
    d = res.to_dict()
    assert d == json.loads(res.to_json()) and d["counts"] == res.counts
    assert "statevector" not in d and res.statevector is not None
    assert list(d)[:3] == ["qhubsim_version", "status", "engine"]


def test_a_single_line_str_is_text() -> None:
    """README / api.py: a str without a line break that neither ends in `.qasm` nor names a
    file is the OpenQASM text itself."""
    one_line = "OPENQASM 3.0; qubit[1] q; bit[1] c; x q[0]; c[0] = measure q[0];"
    res = simulate(one_line, shots=10, device="cpu")
    assert res.counts == {"1": 10} and res.input_file is None


# ---------------------------------------------------------------- the command line

def test_an_internal_error_exits_6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture) -> None:
    """docs/reference.md: exit 6 is E_INTERNAL_INVARIANT, a bug, with its error record."""
    def broken(*args, **kwargs):
        raise InternalError("INTERNAL_INVARIANT", "a broken invariant, for the test")

    monkeypatch.setattr(cli_mod, "simulate", broken)
    out = tmp_path / "out.json"
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out)])
    err = capsys.readouterr().err
    assert rc == 6 and "qhubsim: error E_INTERNAL_INVARIANT [internal, exit 6]" in err, err
    assert json.loads(out.read_text(encoding="utf-8"))["error"]["exit_code"] == 6


@pytest.mark.parametrize("value", ["0x10", "1e3", "1_000", "0b101", "١٢"])
def test_cli_integers_are_decimal(tmp_path: Path, value: str,
                                  capsys: pytest.CaptureFixture) -> None:
    """docs/reference.md: integers are decimal."""
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output",
                       str(tmp_path / "o.json"), "--shots", value])
    assert rc == 2 and "E_USAGE_BAD_VALUE" in capsys.readouterr().err


def test_help_shows_method_with_its_default() -> None:
    """README: `--help` lists `--method` and its default, auto."""
    out = io.StringIO()
    cli_mod.build_parser().print_help(out)
    text = " ".join(out.getvalue().split())
    after = text.split("--method M ", 1)[1]
    assert after.split(" --", 1)[0].endswith("(default: auto)"), after[:300]


# ---------------------------------------------------------------- host memory, injected

class _Files:
    """A stand-in ``open`` over a dict of file contents; any other path is missing."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def __call__(self, path, *args, **kwargs):
        if path in self.files:
            return io.StringIO(self.files[path])
        raise FileNotFoundError(2, "No such file", path)


GIB = 1 << 30


@pytest.mark.parametrize("files,want", [
    # cgroup v2: limit 8 GiB, 2 GiB used of which 1 GiB inactive page cache; no parent limit
    ({"/proc/self/cgroup": "0::/job_1/step_0\n",
      "/sys/fs/cgroup/job_1/step_0/memory.max": f"{8 * GIB}\n",
      "/sys/fs/cgroup/job_1/step_0/memory.current": f"{2 * GIB}\n",
      "/sys/fs/cgroup/job_1/step_0/memory.stat": f"anon 5\ninactive_file {GIB}\n",
      "/sys/fs/cgroup/job_1/memory.max": "max\n"}, 7 * GIB),
    # cgroup v2: the parent's limit is the tighter one
    ({"/proc/self/cgroup": "0::/job_1/step_0\n",
      "/sys/fs/cgroup/job_1/step_0/memory.max": f"{8 * GIB}\n",
      "/sys/fs/cgroup/job_1/step_0/memory.current": f"{2 * GIB}\n",
      "/sys/fs/cgroup/job_1/memory.max": f"{4 * GIB}\n",
      "/sys/fs/cgroup/job_1/memory.current": f"{3 * GIB}\n"}, GIB),
    # cgroup v1: the memory controller's line; the root's huge limit means none
    ({"/proc/self/cgroup": "5:cpu,cpuacct:/slurm\n4:memory:/slurm/uid_1/job_2\n",
      "/sys/fs/cgroup/memory/slurm/uid_1/job_2/memory.limit_in_bytes": f"{6 * GIB}\n",
      "/sys/fs/cgroup/memory/slurm/uid_1/job_2/memory.usage_in_bytes": f"{GIB}\n",
      "/sys/fs/cgroup/memory/slurm/uid_1/job_2/memory.stat": "total_inactive_file 0\n",
      "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
      "/sys/fs/cgroup/memory/memory.usage_in_bytes": f"{GIB}\n"}, 5 * GIB),
    # no limit anywhere: the available RAM
    ({"/proc/self/cgroup": "0::/\n", "/sys/fs/cgroup/memory.max": "max\n"}, 100 * GIB),
])
def test_host_memory_is_capped_by_the_cgroup(monkeypatch: pytest.MonkeyPatch,
                                             files: dict, want: int) -> None:
    """docs/methods.md: the available RAM, within the process's memory limit (cgroup), v2 and v1,
    the tightest over the cgroup's ancestors, inactive page cache counted as free."""
    files = {"/proc/meminfo": f"MemTotal: 1 kB\nMemAvailable: {100 * GIB // 1024} kB\n",
             **files}
    monkeypatch.setattr(backend_mod, "open", _Files(files), raising=False)
    assert backend_mod.host_available_bytes() == want


def test_host_memory_falls_back_to_sysconf(monkeypatch: pytest.MonkeyPatch) -> None:
    """No /proc/meminfo (macOS, BSD): sysconf's available pages, else its total pages; no
    reading at all: 0."""
    import os

    monkeypatch.setattr(backend_mod, "open", _Files({}), raising=False)
    values = {"SC_AVPHYS_PAGES": 1000, "SC_PHYS_PAGES": 5000, "SC_PAGE_SIZE": 4096}

    def sysconf(name):
        if name not in values:
            raise ValueError(name)
        return values[name]

    monkeypatch.setattr(os, "sysconf", sysconf)
    assert backend_mod.host_available_bytes() == 1000 * 4096
    del values["SC_AVPHYS_PAGES"]                              # macOS: the total only
    assert backend_mod.host_available_bytes() == 5000 * 4096
    values.clear()
    values["SC_PAGE_SIZE"] = 4096
    assert backend_mod.host_available_bytes() == 0


# ---------------------------------------------------------------- why there is no GPU

def _fake_cupy(*, count: int | Exception = 1, probe: float | Exception = 12.0) -> types.ModuleType:
    """A stand-in ``cupy`` module: a device count (or the error getting it raises) and the
    value (or error) of the backend's test kernel."""
    m = types.ModuleType("cupy")
    m.__version__ = "99.0"
    m.float32 = np.float32

    def get_count():
        if isinstance(count, Exception):
            raise count
        return count

    class _Arr:
        def __mul__(self, other):
            return self

        def sum(self):
            if isinstance(probe, Exception):
                raise probe
            return probe

    m.arange = lambda n, dtype=None: _Arr()
    runtime = types.SimpleNamespace(getDeviceCount=get_count, is_hip=False,
                                    getDeviceProperties=lambda i: {"name": b"Stand-in GPU\x00"})
    m.cuda = types.SimpleNamespace(runtime=runtime, Device=lambda: types.SimpleNamespace(id=0))
    return m


@pytest.mark.parametrize("fake,reason", [
    (dict(count=RuntimeError("cudaErrorNoDevice: no CUDA-capable device is detected")),
     "CuPy 99.0 sees no usable GPU (RuntimeError: cudaErrorNoDevice: no CUDA-capable device"),
    (dict(count=0), "CuPy 99.0 sees no GPU"),
    (dict(probe=RuntimeError("nvrtc: error loading libnvrtc.so")),
     "CuPy 99.0 found a GPU but cannot run a kernel on it (RuntimeError: nvrtc: error loading"),
    (dict(probe=13.0), "CuPy 99.0 computed 2*(0+1+2+3) = 13.0 on the GPU"),
], ids=["no-device", "zero-devices", "kernel-fails", "kernel-wrong"])
def test_engine_not_built_says_why(monkeypatch: pytest.MonkeyPatch,
                                   caplog: pytest.LogCaptureFixture, fake: dict,
                                   reason: str) -> None:
    """README: `gpu` is E_ENGINE_NOT_BUILT with the reason and a hint when CuPy cannot run:
    no device, a test kernel that fails or computes wrong; `auto` then takes NumPy and says
    why in the log."""
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(**fake))
    with pytest.raises(EngineError) as ei:
        get_backend("gpu")
    assert ei.value.code == "ENGINE_NOT_BUILT" and ei.value.exit_code == 5
    assert ei.value.reason.startswith(reason), ei.value.reason
    assert ei.value.hint
    with caplog.at_level(logging.INFO, logger="qhubsim"):
        auto = get_backend("auto")
    assert auto.name == "numpy" and auto.device == "cpu"
    assert any("device='auto': using NumPy on the CPU, because " + reason in r.getMessage()
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_a_busy_gpu_is_not_blamed_on_the_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU in exclusive compute mode that another process holds: the hint says so."""
    busy = RuntimeError("cudaErrorDevicesUnavailable: CUDA-capable device(s) is/are busy")
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(probe=busy))
    with pytest.raises(EngineError) as ei:
        get_backend("gpu")
    assert ei.value.hint.startswith("another process may hold the GPU")


def test_a_working_stand_in_is_used_and_named() -> None:
    """The stand-in with a device and a right kernel is taken, named from its properties."""
    saved = sys.modules.get("cupy")
    sys.modules["cupy"] = _fake_cupy()
    try:
        b = get_backend("gpu")
    finally:
        if saved is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = saved
    assert (b.name, b.device) == ("cupy", "cuda:0 Stand-in GPU")


def test_cupys_import_banner_is_one_line() -> None:
    """CuPy's import error is a multi-line banner; the reason carries its original error."""
    banner = ("\n================================================================\n"
              "Failed to import CuPy.\n\nIf you installed CuPy via wheels ...\n\n"
              "Original error:\n  ImportError: libcudart.so.13: cannot open shared object file\n"
              "================================================================\n")
    text = backend_mod._describe(ImportError(banner))
    assert "\n" not in text
    banner2 = banner.replace("Original error:\n  ", "Original error: ")
    assert backend_mod._describe(ImportError(banner2)).startswith(
        "ImportError: libcudart.so.13: cannot open shared object file")
    assert backend_mod._describe(OSError("one line")) == "OSError: one line"
