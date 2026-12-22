# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line: ``python -m qhubsim`` and the ``qhubsim`` console script.

Most cases run the CLI in a subprocess (``sys.executable -m qhubsim``) on the CPU,
as a user would; one runs it on each backend; the uncaught-exception path is driven in
process, where ``simulate`` can be replaced. Errors follow ``docs/reference.md`` ("Errors
and exit codes"): the error block on stderr, the family's exit code, and the error record
in ``--output``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import qhubsim
import qhubsim.cli as cli_mod
from qhubsim.backend import Backend
from qhubsim.errors import EngineError

FIXTURES = Path(__file__).parent / "fixtures" / "circuits"
TOP_KEYS = ["qhubsim_version", "status", "engine", "seed", "shots", "input_file",
            "compute_time_s", "counts", "metadata"]
ERROR_KEYS = ["code", "family", "exit_code", "reason", "hint"]
FLAGS = ["--input", "--output", "--shots", "--seed", "--device", "--method", "--precision",
         "--fusion", "--trajectories", "--sampling-mode"]


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "qhubsim", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=600)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_error(proc: subprocess.CompletedProcess, out: Path | None, code: str,
                 family: str, exit_code: int) -> dict | None:
    """The exit code, the stderr block's first line (and no traceback: a QhubSimError prints
    none), and the error record if ``out``."""
    assert proc.returncode == exit_code, proc.stderr
    assert f"qhubsim: error E_{code} [{family}, exit {exit_code}]" in proc.stderr
    assert "  reason: " in proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    if out is None:
        return None
    blob = read_json(out)
    assert blob["status"] == "error"
    assert blob["qhubsim_version"] == qhubsim.__version__
    err = blob["error"]
    assert list(err)[:5] == ERROR_KEYS
    assert (err["code"], err["family"], err["exit_code"]) == (f"E_{code}", family, exit_code)
    assert "counts" not in blob
    return blob


def test_writes_result_json(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    src = FIXTURES / "bell3.qasm"
    proc = run_cli("--input", str(src), "--output", str(out), "--shots", "500", "--seed", "3",
                   "--device", "cpu", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    blob = read_json(out)
    assert list(blob) == TOP_KEYS
    assert blob["status"] == "ok" and blob["engine"] == "numpy"
    assert (blob["seed"], blob["shots"], blob["input_file"]) == (3, 500, str(src))
    assert set(blob["counts"]) <= {"00", "11"} and sum(blob["counts"].values()) == 500
    assert list(blob["counts"]) == sorted(blob["counts"])
    md = blob["metadata"]
    assert md["dispatch_path"] == "stabilizer" and md["backend"] == "numpy"   # Clifford
    assert md["precision"] == "complex64" and md["device"] == "cpu"
    assert blob["compute_time_s"] == md["compute_time_s"]


def test_flag_equals_form_and_options(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    proc = run_cli(f"--input={FIXTURES / 'custom_param.qasm'}", f"--output={out}",
                   "--shots=300", "--seed=9", "--device=cpu", "--precision=double",
                   "--fusion=0", "--trajectories=5", "--sampling-mode=per_trajectory",
                   cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    blob = read_json(out)
    md = blob["metadata"]
    assert (blob["seed"], blob["shots"]) == (9, 300)
    assert md["precision"] == "complex128" and md["fusion_width"] == 0
    assert md["sampling_mode"] == "per_trajectory"


def test_string_options_ignore_case_and_spaces(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                   "--device", "CPU", "--precision", " Double ", "--sampling-mode",
                   "PER_TRAJECTORY", "--shots", "20", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    md = read_json(out)["metadata"]
    assert (md["precision"], md["sampling_mode"]) == ("complex128", "per_trajectory")


def test_runs_on_each_backend(backend: Backend, tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    device = "cpu" if backend.name == "numpy" else "gpu"
    proc = run_cli("--input", str(FIXTURES / "ghz12.qasm"), "--output", str(out),
                   "--shots", "1000", "--device", device, "--method", "statevector",
                   cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    blob = read_json(out)
    assert blob["engine"] == backend.name and blob["metadata"]["backend"] == backend.name
    assert set(blob["counts"]) == {"0" * 12, "1" * 12}


def test_same_seed_same_file(tmp_path: Path) -> None:
    outs = [tmp_path / "a.json", tmp_path / "b.json"]
    for out in outs:
        proc = run_cli("--input", str(FIXTURES / "rand12x20.qasm"), "--output", str(out),
                       "--shots", "2000", "--seed", "11", "--device", "cpu", cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
    assert read_json(outs[0])["counts"] == read_json(outs[1])["counts"]


def test_bad_circuit_exits_7_with_located_record(tmp_path: Path) -> None:
    bad = tmp_path / "bad.qasm"
    bad.write_text('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\n'
                   "cx q[0], q[5];\nc = measure q;\n", encoding="utf-8")
    out = tmp_path / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")   # must be replaced
    proc = run_cli("--input", str(bad), "--output", str(out), "--device", "cpu", cwd=tmp_path)
    blob = assert_error(proc, out, "CIRCUIT_INDEX_RANGE", "circuit", 7)
    loc = blob["error"]["location"]
    assert loc["file"] == str(bad) and loc["line"] == 5 and loc["column"] >= 1
    assert (blob["seed"], blob["shots"], blob["input_file"]) == (0, 1024, str(bad))
    assert f"  where:  {bad}:5:{loc['column']}" in proc.stderr
    lines = proc.stderr.splitlines()
    i = lines.index(f"  where:  {bad}:5:{loc['column']}")
    assert lines[i + 1] == "          cx q[0], q[5];"
    assert lines[i + 2] == "          " + " " * (loc["column"] - 1) + "^"
    assert any(line.startswith("  hint:   ") for line in lines)


def test_syntax_error_exits_7(tmp_path: Path) -> None:
    bad = tmp_path / "syntax.qasm"
    bad.write_text("OPENQASM 3.0;\nqubit[2] q\nbit[2] c;\n", encoding="utf-8")
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(bad), "--output", str(out), "--device", "cpu", cwd=tmp_path)
    blob = assert_error(proc, out, "CIRCUIT_SYNTAX", "circuit", 7)
    assert blob["error"]["location"]["file"] == str(bad)


def test_missing_input_exits_2(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    missing = tmp_path / "nowhere.qasm"
    proc = run_cli("--input", str(missing), "--output", str(out), cwd=tmp_path)
    blob = assert_error(proc, out, "USAGE_INPUT_NOT_FOUND", "usage", 2)
    assert str(missing) in blob["error"]["reason"]


@pytest.mark.parametrize("args, code", [
    (["--shots", "0"], "USAGE_BAD_VALUE"),
    (["--shots", "ten"], "USAGE_BAD_VALUE"),
    (["--shots", "1.5"], "USAGE_BAD_VALUE"),
    (["--seed", "-1"], "USAGE_BAD_VALUE"),
    (["--precision", "half"], "USAGE_BAD_VALUE"),
    (["--fusion", "11"], "USAGE_BAD_VALUE"),
    (["--device", "tpu"], "USAGE_BAD_VALUE"),
    (["--sampling-mode", "mean"], "USAGE_BAD_VALUE"),
    (["--trajectories", "-2"], "USAGE_BAD_VALUE"),
    (["--bogus", "1"], "USAGE_UNKNOWN_FLAG"),
    (["--shot", "5"], "USAGE_UNKNOWN_FLAG"),          # no abbreviations
    (["extra.qasm"], "USAGE_UNKNOWN_FLAG"),
    (["--shots"], "USAGE_MISSING_FLAG"),
])
def test_usage_errors_exit_2(tmp_path: Path, args: list[str], code: str) -> None:
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out), *args,
                   cwd=tmp_path)
    assert_error(proc, out, code, "usage", 2)


@pytest.mark.parametrize("flag", ["--shots", "--seed"])
def test_a_huge_integer_flag_is_a_usage_error(tmp_path: Path, flag: str) -> None:
    """5001 digits: refused with its length, not echoed (int() would refuse it past 4300)."""
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out), flag,
                   "1" + "0" * 5000, cwd=tmp_path)
    reason = assert_error(proc, out, "USAGE_BAD_VALUE", "usage", 2)["error"]["reason"]
    assert "5001 digits" in reason and len(reason) < 200, reason


def test_leading_zeros_do_not_count_and_a_long_value_is_not_echoed(tmp_path: Path) -> None:
    """5000 leading zeros: the value is its significant digits (int() would refuse the
    5001-character string); a long non-integer is echoed shortened."""
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                   "--shots", "0" * 5000 + "25", "--seed", "-" + "0" * 5000, "--device", "cpu",
                   cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    blob = read_json(out)
    assert (blob["shots"], blob["seed"]) == (25, 0)
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                   "--shots", "x" * 5000, cwd=tmp_path)
    reason = assert_error(proc, out, "USAGE_BAD_VALUE", "usage", 2)["error"]["reason"]
    assert "5000 characters" in reason and len(reason) < 200, reason
    assert len(proc.stderr) < 2000


def test_missing_required_flag(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    proc = run_cli("--output", str(out), cwd=tmp_path)
    blob = assert_error(proc, out, "USAGE_MISSING_FLAG", "usage", 2)
    assert "--input" in blob["error"]["reason"]
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), cwd=tmp_path)
    assert_error(proc, None, "USAGE_MISSING_FLAG", "usage", 2)


def test_unwritable_output_exits_2(tmp_path: Path) -> None:
    out = tmp_path / "no" / "such" / "dir" / "out.json"
    proc = run_cli("--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                   "--device", "cpu", cwd=tmp_path)
    assert_error(proc, None, "USAGE_OUTPUT_NOT_WRITABLE", "usage", 2)
    assert not out.exists()


def test_an_empty_output_is_refused_before_the_run(monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture) -> None:
    calls = _not_run(monkeypatch)
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", ""]) == 2
    assert "E_USAGE_OUTPUT_NOT_WRITABLE" in capsys.readouterr().err and calls == []


@pytest.mark.skipif(not os.path.exists("/dev/fd"), reason="needs /dev/fd")
@pytest.mark.parametrize("name, stream", [("/dev/stdout", "stdout"), ("/dev/fd/1", "stdout"),
                                          ("/proc/self/fd/1", "stdout"),
                                          ("/dev/stderr", "stderr")])
def test_an_open_descriptor_is_appended_to(tmp_path: Path, name: str, stream: str) -> None:
    """A standard stream redirected to a file: each run, a failed one included, adds its record
    after what the file holds, and the file is never removed or replaced."""
    bad = tmp_path / "bad.qasm"
    bad.write_text("OPENQASM 3.0;\nqubit q;\nfoo q;\n", encoding="utf-8")
    log = tmp_path / "all.json"
    log.write_text("earlier\n", encoding="utf-8")
    inode = log.stat().st_ino
    streams = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    for source, code in ((FIXTURES / "bell3.qasm", 0), (bad, 7)):
        with open(log, "a", encoding="utf-8") as f:
            proc = subprocess.run([sys.executable, "-m", "qhubsim", "--input", str(source),
                                   "--output", name, "--device", "cpu"], cwd=tmp_path,
                                  timeout=600, **{**streams, stream: f})
        assert proc.returncode == code
    text = log.read_text(encoding="utf-8")
    assert text.startswith("earlier\n") and log.stat().st_ino == inode
    assert (text.count('"status": "ok"'), text.count('"status": "error"')) == (1, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["all.json", "bad.qasm"]


def test_a_descriptor_not_open_for_writing_is_refused(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    calls = _not_run(monkeypatch)
    kept = tmp_path / "kept.txt"
    kept.write_text("kept", encoding="utf-8")
    with open(kept, encoding="utf-8") as f:
        name = f"/dev/fd/{f.fileno()}"
        assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", name]) == 2
    assert "E_USAGE_OUTPUT_NOT_WRITABLE" in capsys.readouterr().err and calls == []
    assert kept.read_text(encoding="utf-8") == "kept"


needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root writes through file and directory permissions")


def _not_run(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the CLI's simulate with one that records being called."""
    calls: list[int] = []
    real = cli_mod.simulate

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "simulate", spy)
    return calls


def test_output_that_is_a_directory_is_refused(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture) -> None:
    calls = _not_run(monkeypatch)
    folder = tmp_path / "results"
    folder.mkdir()
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(folder),
                         "--device", "cpu"]) == 2
    err = capsys.readouterr().err
    assert "qhubsim: error E_USAGE_OUTPUT_NOT_WRITABLE [usage, exit 2]" in err, err
    assert "it is a directory" in err
    assert calls == [] and folder.is_dir() and list(folder.iterdir()) == []


@needs_permissions
def test_write_protected_output_is_refused_and_kept(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture) -> None:
    """A 0444 file in a writable directory: refused before the run, not deleted."""
    calls = _not_run(monkeypatch)
    out = tmp_path / "kept.json"
    out.write_text("precious", encoding="utf-8")
    out.chmod(0o444)
    try:
        rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                           "--device", "cpu"])
        assert rc == 2 and calls == []
        assert "E_USAGE_OUTPUT_NOT_WRITABLE" in capsys.readouterr().err
        assert out.read_text(encoding="utf-8") == "precious"
        assert _leftovers(tmp_path, out) == []
    finally:
        out.chmod(0o644)


def test_output_naming_the_input_is_refused(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """--output naming --input, directly, through a symbolic link or a hard link, or on a
    command line that fails to parse: refused before anything is touched, circuit kept."""
    calls = _not_run(monkeypatch)
    src = tmp_path / "circuit.qasm"
    text = (FIXTURES / "bell3.qasm").read_text(encoding="utf-8")
    src.write_text(text, encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(src)
    hard = tmp_path / "hard.json"
    os.link(src, hard)
    for out, extra in ((src, []), (link, []), (hard, []), (src, ["--shots", "ten"]),
                       (tmp_path / "." / "circuit.qasm", [])):
        rc = cli_mod.main(["--input", str(src), "--output", str(out), "--device", "cpu",
                           *extra])
        assert rc == 2 and calls == [], out
        assert src.read_text(encoding="utf-8") == text
        assert link.is_symlink() and hard.read_text(encoding="utf-8") == text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["circuit.qasm", "hard.json",
                                                         "link.json"]


def test_a_refused_command_line_replaces_a_stale_output(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown valueless flag before --output (or --output=) is one token: the replay of
    the refused command line still finds --output, and the error record replaces the stale
    file there."""
    calls = _not_run(monkeypatch)
    out = tmp_path / "out.json"
    for flags in (["--dry-run", "--output", str(out)], ["--dry-run", f"--output={out}"],
                  ["--dry-run=1", "--x", "--output", str(out)]):
        out.write_text("stale counts", encoding="utf-8")
        rc = cli_mod.main([*flags, "--input", str(FIXTURES / "bell3.qasm")])
        assert rc == 2 and calls == [], flags
        blob = read_json(out)
        assert blob["status"] == "error", flags
        assert blob["error"]["code"] == "E_USAGE_UNKNOWN_FLAG", flags


def test_a_refused_command_line_never_writes_over_its_input(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A command line argparse refuses whose --output is the --input file, or any other file
    the command line names, however the replay reads it: exit 2, the circuit intact."""
    calls = _not_run(monkeypatch)
    src = tmp_path / "c.qasm"
    text = (FIXTURES / "bell3.qasm").read_text(encoding="utf-8")
    src.write_text(text, encoding="utf-8")
    link = tmp_path / "link.qasm"
    link.symlink_to(src)
    for argv in (["--dry-run", "--input", str(src), "--output", str(src)],
                 ["--dry-run", f"--input={src}", f"--output={src}"],
                 ["--dry-run", "--input", str(src), "--output", str(link)],
                 ["--input", str(src), "--bogus", str(src), "--output", str(src)],
                 [str(src), "--output", str(src)]):
        rc = cli_mod.main(argv)
        assert rc == 2 and calls == [], argv
        assert src.read_text(encoding="utf-8") == text, argv
        assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.qasm", "link.qasm"]


def test_a_long_output_name_is_written(tmp_path: Path) -> None:
    """A 250-character --output name (a file name may have 255): the temporary file beside it
    takes a short fixed name, so the run is not refused, and none is left behind."""
    out = tmp_path / ("r" * 245 + ".json")
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                       "--device", "cpu", "--shots", "50"])
    assert rc == 0
    assert read_json(out)["status"] == "ok" and _leftovers(tmp_path, out) == []


def test_a_linked_output_is_written_through(tmp_path: Path) -> None:
    """A symbolic link to an existing file, and a dangling one: the result lands in the
    target, and the link stays a link."""
    for existing in (True, False):
        target = tmp_path / f"target-{existing}.json"
        if existing:
            target.write_text('{"counts": {"stale": 1}}', encoding="utf-8")
        link = tmp_path / f"link-{existing}.json"
        link.symlink_to(target)
        assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(link),
                             "--device", "cpu", "--shots", "40"]) == 0
        assert link.is_symlink() and os.readlink(link) == str(target)
        blob = read_json(target)
        assert blob["status"] == "ok" and sum(blob["counts"].values()) == 40
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "link-False.json", "link-True.json", "target-False.json", "target-True.json"]


@needs_permissions
def test_a_writable_file_in_a_closed_directory_is_written_in_place(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No temporary file can be made next to it: the file is truncated before the run (no
    earlier counts survive) and written in place, for a result and for an error record."""
    folder = tmp_path / "closed"
    folder.mkdir()
    out = folder / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")
    seen: list[str] = []
    real = cli_mod.simulate

    def spy(*args, **kwargs):
        seen.append(out.read_text(encoding="utf-8"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "simulate", spy)
    bad = tmp_path / "bad.qasm"
    bad.write_text("OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nx q[3];\nc = measure q;\n",
                   encoding="utf-8")
    folder.chmod(0o555)
    try:
        assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                             "--device", "cpu", "--shots", "30"]) == 0
        assert seen == [""]
        blob = read_json(out)
        assert blob["status"] == "ok" and sum(blob["counts"].values()) == 30
        assert cli_mod.main(["--input", str(bad), "--output", str(out), "--device", "cpu"]) == 7
        assert read_json(out)["error"]["code"] == "E_CIRCUIT_INDEX_RANGE"
        assert [p.name for p in folder.iterdir()] == ["out.json"]
    finally:
        folder.chmod(0o755)


def test_an_interrupted_run_in_a_closed_directory_leaves_its_output_empty(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C during a run whose --output is written in place (a writable file in a directory
    that takes no new file): the file was truncated before the run, and the discard tries to
    remove it; the directory refuses that as well (unless the user may remove files there
    anyway, as root may), so it is left empty: no earlier counts, no other file."""
    folder = tmp_path / "closed"
    folder.mkdir()
    out = folder / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "simulate", interrupted)
    folder.chmod(0o555)
    try:
        assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                             "--device", "cpu"]) == 130
        if os.access(folder, os.W_OK):                  # e.g. root: the removal went through
            assert not out.exists()
        else:
            assert out.read_text(encoding="utf-8") == ""
        assert [p.name for p in folder.iterdir()] in ([], ["out.json"])
    finally:
        folder.chmod(0o755)


def test_an_interrupted_in_place_output_is_removed_where_it_can_be(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The in-place mode in a directory that does let the file be removed: no temporary file
    can be made (``_Output._make_tmp`` raises, as in a directory that takes no new file), so
    --output is truncated and written in place; Ctrl-C during the run then removes it: no
    --output, no other file. (On the code before the discard removed it, the empty file
    stayed.)"""
    out = tmp_path / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")

    def no_tmp(self):
        raise PermissionError(13, "Permission denied")

    def interrupted(*args, **kwargs):
        assert out.read_text(encoding="utf-8") == ""         # truncated before the run
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod._Output, "_make_tmp", no_tmp)
    monkeypatch.setattr(cli_mod, "simulate", interrupted)
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                         "--device", "cpu"]) == 130
    assert not out.exists()
    assert [p.name for p in tmp_path.iterdir()] == []


def test_dynamic_circuit(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    proc = run_cli("--input", str(FIXTURES / "teleport.qasm"), "--output", str(out),
                   "--device", "cpu", "--shots", "500", "--method", "statevector",
                   cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    blob = read_json(out)
    assert blob["metadata"]["dispatch_path"] == "shot_branching"
    assert blob["metadata"]["branches"] == 4
    assert sum(blob["counts"].values()) == 500 and all(k[0] == "1" for k in blob["counts"])


def test_engine_error_exits_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                              capsys: pytest.CaptureFixture) -> None:
    def refuse(*args, **kwargs):
        raise EngineError("ENGINE_FEATURE_UNSUPPORTED", "the route cannot run this request",
                          hint="run it for counts")

    monkeypatch.setattr(cli_mod, "simulate", refuse)
    out = tmp_path / "out.json"
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                       "--device", "cpu"])
    assert rc == 5
    err = capsys.readouterr().err
    assert "qhubsim: error E_ENGINE_FEATURE_UNSUPPORTED [engine, exit 5]" in err
    assert "Traceback" not in err
    rec = read_json(out)["error"]
    assert (rec["code"], rec["family"], rec["exit_code"]) == ("E_ENGINE_FEATURE_UNSUPPORTED",
                                                              "engine", 5)


def test_help_lists_every_flag_with_default(tmp_path: Path) -> None:
    proc = run_cli("--help", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    text = " ".join(proc.stdout.split())       # argparse wraps lines at the terminal width
    for flag in FLAGS:
        assert flag in text, flag
    for default in ("default: 1024", "default: 0", "default: auto", "default: single",
                    "default: average"):
        assert default in text, default
    assert text.count("default:") >= len(FLAGS) - 2      # --input / --output are required
    assert "exit" in text.lower()


def test_uncaught_exception_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli_mod, "simulate", boom)
    out = tmp_path / "out.json"
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                       "--device", "cpu"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "qhubsim: error E_INTERNAL_UNCAUGHT [internal, exit 1]" in err
    assert "RuntimeError: kaboom" in err
    # the traceback follows the block: a bug report needs where it happened
    assert err.index("Traceback (most recent call last)") > err.index("  reason: ")
    assert "in boom" in err
    rec = read_json(out)["error"]
    assert (rec["code"], rec["exit_code"]) == ("E_INTERNAL_UNCAUGHT", 1)


def _leftovers(folder: Path, out: Path) -> list[str]:
    """Files in ``folder`` other than ``out`` and the inputs: temporary files left behind."""
    return sorted(p.name for p in folder.iterdir() if p != out and p.suffix != ".qasm")


def test_output_is_checked_and_cleared_before_the_run(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """An unwritable --output fails before the simulation starts; a writable one that
    exists is removed before it, and the result replaces it whole, leaving no temporary."""
    calls: list[bool] = []
    real = cli_mod.simulate
    out = tmp_path / "out.json"

    def spy(*args, **kwargs):
        calls.append(out.exists())
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "simulate", spy)
    bad = tmp_path / "missing-dir" / "out.json"
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(bad),
                         "--device", "cpu"]) == 2
    assert calls == [] and not bad.parent.exists()
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                         "--device", "cpu", "--shots", "50"]) == 0
    assert calls == [False]                      # the stale file was gone before the run
    blob = read_json(out)
    assert blob["status"] == "ok" and sum(blob["counts"].values()) == 50
    assert _leftovers(tmp_path, out) == []


def test_interrupt_exits_130_without_an_output(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture) -> None:
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "simulate", interrupted)
    out = tmp_path / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")   # an earlier run's
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                       "--device", "cpu"])
    assert rc == 130
    assert not out.exists() and _leftovers(tmp_path, out) == []
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err


_SLOW_CLI = """\
import sys, time
import qhubsim.cli as cli
def slow(*args, **kwargs):
    print("running", flush=True)
    time.sleep(120)
cli.simulate = slow
sys.exit(cli.main(sys.argv[1:]))
"""
"""The CLI with a simulation that takes two minutes: it prints ``running`` once --output is
prepared (its temporary file exists) and the run has started."""


def test_sigterm_exits_143_and_leaves_no_file(tmp_path: Path) -> None:
    """SIGTERM (a batch system's time limit) during the run: exit 143, the earlier --output and the
    temporary file both gone, no traceback."""
    out = tmp_path / "out.json"
    out.write_text('{"counts": {"stale": 1}}', encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-c", _SLOW_CLI, "--input",
                             str(FIXTURES / "bell3.qasm"), "--output", str(out), "--device",
                             "cpu"], cwd=tmp_path, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "running"
        assert not out.exists() and len(_leftovers(tmp_path, out)) == 1   # the temporary
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143, err
    assert "terminated; no --output was written" in err and "Traceback" not in err
    assert not out.exists() and _leftovers(tmp_path, out) == []


@pytest.mark.parametrize("name", ["out\x00.json", "out\ud800.json"])
def test_an_output_path_the_os_cannot_take_is_refused(tmp_path: Path, name: str,
                                                      monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    """A NUL or a lone surrogate in --output (reachable from Python only: a real argv
    carries neither) is USAGE_OUTPUT_NOT_WRITABLE before the run, with no temporary file
    left; on a command line argparse refuses, the usage error alone, no file either."""
    calls = _not_run(monkeypatch)
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "bell3.qasm"
    src.write_text((FIXTURES / "bell3.qasm").read_text(encoding="utf-8"), encoding="utf-8")
    rc = cli_mod.main(["--input", str(src), "--output", name, "--device", "cpu"])
    err = capsys.readouterr().err
    assert rc == 2 and calls == [], err
    assert "qhubsim: error E_USAGE_OUTPUT_NOT_WRITABLE [usage, exit 2]" in err, err
    assert "Traceback" not in err and sorted(p.name for p in tmp_path.iterdir()) == [src.name]
    rc = cli_mod.main(["--input", str(src), "--output", name, "--shots", "ten"])
    err = capsys.readouterr().err
    assert rc == 2 and "E_USAGE_BAD_VALUE" in err and "Traceback" not in err, err
    assert sorted(p.name for p in tmp_path.iterdir()) == [src.name]


def test_main_restores_the_sigterm_handler(tmp_path: Path) -> None:
    before = signal.getsignal(signal.SIGTERM)
    assert cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output",
                         str(tmp_path / "out.json"), "--device", "cpu", "--shots", "5"]) == 0
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_failed_write_leaves_no_partial_output(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture) -> None:
    """The text goes to a temporary file renamed over --output: when the rename fails, the
    run is E_RESOURCE_IO_FAILED (exit 8), the error record cannot land either, and no file
    (partial or temporary) is left."""
    def no_rename(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli_mod.os, "replace", no_rename)
    out = tmp_path / "out.json"
    rc = cli_mod.main(["--input", str(FIXTURES / "bell3.qasm"), "--output", str(out),
                       "--device", "cpu", "--shots", "10"])
    err = capsys.readouterr().err
    assert rc == 8
    assert "qhubsim: error E_RESOURCE_IO_FAILED [resource, exit 8]" in err, err
    assert "No space left on device" in err and "Traceback" not in err
    assert not out.exists() and _leftovers(tmp_path, out) == []


def test_the_parser_recursion_limit_is_resource_limit(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture) -> None:
    """A circuit whose parse reaches the interpreter's recursion limit is E_RESOURCE_LIMIT
    (exit 8) from simulate and through the CLI, with its error record. The limit is set
    120 frames above the test's own depth (and the front end's own raise to
    RECURSION_LIMIT disarmed), so 200 parentheses, within MAX_NESTING, reach it."""
    import qhubsim.qasm3.expr as expr_mod
    from qhubsim import simulate
    from qhubsim.errors import ResourceError

    depth, frame = 0, sys._getframe()
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    limit = depth + 120
    monkeypatch.setattr(expr_mod, "RECURSION_LIMIT", limit)
    deep = "(" * 200 + "0.1" + ")" * 200
    text = f"OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nrx({deep}) q[0];\nc = measure q;\n"
    src = tmp_path / "deep.qasm"
    src.write_text(text, encoding="utf-8")
    out = tmp_path / "out.json"
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(limit)
    try:
        with pytest.raises(ResourceError) as ei:
            simulate(text, device="cpu")
        rc = cli_mod.main(["--input", str(src), "--output", str(out), "--device", "cpu"])
    finally:
        sys.setrecursionlimit(old)
    assert ei.value.code == "RESOURCE_LIMIT" and ei.value.exit_code == 8
    err = capsys.readouterr().err
    assert rc == 8 and "qhubsim: error E_RESOURCE_LIMIT [resource, exit 8]" in err, err
    assert read_json(out)["error"]["code"] == "E_RESOURCE_LIMIT"
    assert sys.getrecursionlimit() == old


def test_main_in_process(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    rc = cli_mod.main(["--input", str(FIXTURES / "custom_ghz.qasm"), "--output", str(out),
                       "--device", "cpu", "--shots", "200"])
    assert rc == 0
    assert set(read_json(out)["counts"]) <= {"000", "111"}


def test_console_script(tmp_path: Path) -> None:
    script = Path(sysconfig.get_path("scripts")) / "qhubsim"
    if not script.exists():
        pytest.skip(f"console script not installed at {script} (pip install .)")
    proc = subprocess.run([str(script), "--help"], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0 and "--input" in proc.stdout
