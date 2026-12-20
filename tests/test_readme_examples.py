# SPDX-License-Identifier: AGPL-3.0-or-later
"""The examples of ``README.md``, ``README.en.md`` and ``docs/*.md``, executed, so the
documentation cannot drift from the code.

Every fenced ``python``, ``qasm``, ``console`` and ``json`` block of those files is either run
or explicitly marked as not run; a block that is neither fails
:func:`test_every_example_is_marked_and_counted`. A block is named by its file and line
(``README.md:197``, ``docs/qasm3.md:120``). Language names are matched with their
usual aliases (``py``, ``python3``; ``qasm3``, ``openqasm``; ``shell-session``) and with any
info string after them. The markers, each the block's first line:

* ``python`` — ``# doctest``: run with :func:`exec` in a fresh namespace, with
  ``get_backend`` replaced so that every device request (``"auto"`` included) gets NumPy; a
  failing ``assert`` is a failing test. ``# doctest: any backend``: run on the backend
  ``"auto"`` really picks, its printed output checked (the README's install check,
  :func:`test_install_check_example`). ``# not run``: skipped.
* ``qasm`` — ``// doctest``: parsed and run for 100 shots on NumPy. ``// doctest: name.qasm``
  also saves it under that name in the examples' working directory, where the Python blocks
  and the commands of every file read it (a name may come back in another file, the other
  README, only with the same text); ``(fails: E_CODE)`` after the name means the circuit
  must fail with that code instead. ``// not run``: skipped.
* ``console`` — every ``$ python -m qhubsim ...`` line runs in a subprocess
  (``--device cpu`` added when it names no device); its stderr and stdout must equal the
  lines shown under it, and its exit status the shown error block's ``exit N`` (else 0). A
  first line ``# not run`` skips the block, and clears the command a later ``json`` block
  would be compared with.
* ``json`` — always checked: it shows the ``--output`` file of the command before it in the
  same file, ``…`` standing for a timing that differs from run to run; keys, their order and
  every other value must match.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import qhubsim
import qhubsim.backend as backend_mod
import qhubsim.engine as engine_mod
from qhubsim import simulate
from qhubsim.errors import EngineError, QhubSimError
from qhubsim.qasm3 import parse

LITE = Path(__file__).resolve().parents[1]
README = LITE / "README.md"
README_EN = LITE / "README.en.md"
DOCS = sorted((LITE / "docs").glob("*.md"))
SOURCES = [README, README_EN, *DOCS]
"""The files whose examples run: the README (Chinese, then English), then the reference files
under ``docs/``."""

MIN_PYTHON, MIN_QASM, MIN_COMMANDS, MIN_JSON = 10, 9, 4, 2
"""At least this many examples of each kind are run, over all of ``SOURCES``: the counts when
this was written, so losing the markers (or the extraction) fails instead of passing on
nothing."""

_LANGS = {"python": "python", "py": "python", "python3": "python",
          "qasm": "qasm", "qasm3": "qasm", "openqasm": "qasm", "openqasm3": "qasm",
          "console": "console", "shell-session": "console", "json": "json"}
"""Fence language names (lower case) of the checked kinds, mapped to the kind."""

_OPEN = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})\s*(?P<lang>[^\s`{]*)")
_PY_RUN, _PY_ANY, _NOT_RUN_PY, _NOT_RUN_QASM = (
    "# doctest", "# doctest: any backend", "# not run", "// not run")
_QASM_MARK = re.compile(r"^// doctest(?::\s*(?P<name>[\w.-]+\.qasm)"
                        r"(?:\s+\(fails:\s*E_(?P<code>[A-Z_]+)\))?)?\s*$")
_ERROR_HEAD = re.compile(r"^qhubsim: error E_[A-Z_]+ \[\w+, exit (\d+)\]$")
_COMMAND = "python -m qhubsim"
_ELIDED = "…"


@dataclass(frozen=True)
class Block:
    """One fenced block: its kind (``python``, ``qasm``, ``console``, ``json``, or the
    language as written for any other), first content line, text, and the file it is in
    (relative to the repository root)."""

    kind: str
    line: int
    text: str
    source: str = "README.md"

    @property
    def first(self) -> str:
        return self.text.splitlines()[0].strip() if self.text.strip() else ""

    @property
    def where(self) -> str:
        return f"{self.source}:{self.line}"


def fenced_blocks(text: str, source: str = "README.md") -> list[Block]:
    """Every fenced block of ``text`` (the file ``source``), in order. A fence is 3 or more
    backticks or tildes, indented at most 3 spaces; it closes at a line of at least as many
    of the same character and nothing else (CommonMark)."""
    blocks: list[Block] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _OPEN.match(lines[i])
        if not m:
            i += 1
            continue
        fence = m.group("fence")
        close = re.compile(rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*$")
        j = i + 1
        while j < len(lines) and not close.match(lines[j]):
            j += 1
        if j == len(lines):
            raise AssertionError(f"{source}:{i + 1}: the fenced block is never closed")
        lang = m.group("lang").lower()
        blocks.append(Block(_LANGS.get(lang, lang), i + 2, "\n".join(lines[i + 1:j]) + "\n",
                            source))
        i = j + 1
    return blocks


BLOCKS = [b for path in SOURCES
          for b in fenced_blocks(path.read_text(encoding="utf-8"),
                                 path.relative_to(LITE).as_posix())]
PYTHON = [b for b in BLOCKS if b.kind == "python" and b.first == _PY_RUN]
PYTHON_ANY = [b for b in BLOCKS if b.kind == "python" and b.first == _PY_ANY]
QASM = [b for b in BLOCKS if b.kind == "qasm" and b.first != _NOT_RUN_QASM]
CONSOLE = [b for b in BLOCKS if b.kind == "console" and b.first != _NOT_RUN_PY]


def _qasm_mark(block: Block) -> re.Match[str]:
    m = _QASM_MARK.match(block.first)
    assert m, (f"{block.where}: a qasm block must start with '// doctest[: name.qasm]' "
               "or '// not run'")
    return m


def _ids(blocks: list[Block]) -> list[str]:
    return [b.where for b in blocks]


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The examples' working directory, holding every named qasm block as its file. The two
    READMEs show the same circuits: a name may come back in another file, with the same
    text."""
    d = tmp_path_factory.mktemp("readme")
    saved: dict[str, Block] = {}
    for b in QASM:
        name = _qasm_mark(b).group("name")
        if name:
            first = saved.setdefault(name, b)
            if first is not b:
                assert first.source != b.source, f"{b.where}: {name} is saved twice"
                assert first.text == b.text, f"{b.where}: {name} differs from {first.where}"
            (d / name).write_text(b.text, encoding="utf-8")
    return d


@pytest.fixture
def numpy_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every ``get_backend`` call, whatever device it names, returns the NumPy backend."""
    real = backend_mod.get_backend

    def cpu(device: str = "auto") -> backend_mod.Backend:
        return real("cpu")

    monkeypatch.setattr(backend_mod, "get_backend", cpu)
    monkeypatch.setattr(engine_mod, "get_backend", cpu)       # where run() starts a backend


def test_every_example_is_marked_and_counted() -> None:
    assert DOCS, f"no reference files under {LITE / 'docs'}: their examples would go unchecked"
    for b in BLOCKS:
        where = b.where
        if b.kind == "python":
            assert b.first in (_PY_RUN, _PY_ANY, _NOT_RUN_PY), \
                f"{where}: a python block must start with '# doctest', " \
                "'# doctest: any backend' or '# not run'"
        elif b.kind == "qasm" and b.first != _NOT_RUN_QASM:
            _qasm_mark(b)
    commands = [ln for b in CONSOLE for ln in b.text.splitlines() if ln.startswith("$ ")]
    assert all(ln[2:].startswith(_COMMAND) for ln in commands), commands
    assert all(b.text.startswith("$ ") for b in CONSOLE), \
        [b.where for b in CONSOLE if not b.text.startswith("$ ")]
    assert len(PYTHON) + len(PYTHON_ANY) >= MIN_PYTHON and len(QASM) >= MIN_QASM
    assert len(commands) >= MIN_COMMANDS
    assert sum(b.kind == "json" for b in BLOCKS) >= MIN_JSON


def test_fence_parsing() -> None:
    """Info strings, aliases, tildes and longer fences are recognised; text fences are not
    checked kinds."""
    text = ("```py title=x\nA\n```\n"
            "````python\nB\n```\nstill B\n````\n"
            "  ~~~ qasm3\nC\n  ~~~\n"
            "```text\nD\n```\n")
    got = [(b.kind, b.text) for b in fenced_blocks(text)]
    assert got == [("python", "A\n"), ("python", "B\n```\nstill B\n"), ("qasm", "C\n"),
                   ("text", "D\n")]


@pytest.mark.parametrize("block", PYTHON, ids=_ids(PYTHON))
def test_python_example(block: Block, workdir: Path, numpy_only: None,
                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(workdir)
    code = compile(block.text, block.where, "exec")
    exec(code, {"__name__": "__readme__"})


@pytest.mark.parametrize("block", PYTHON, ids=_ids(PYTHON))
def test_python_example_on_the_auto_backend(block: Block, workdir: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """The same examples on the backend ``auto`` really picks: CuPy on a GPU lane (the
    test above pins NumPy, so the examples' counts and asserts are those of NumPy there)."""
    if backend_mod.get_backend("auto").name == "numpy":
        pytest.skip("auto is NumPy here: test_python_example already ran this block on it")
    monkeypatch.chdir(workdir)
    code = compile(block.text, block.where, "exec")
    exec(code, {"__name__": "__readme__"})


def _tour_reference() -> np.ndarray:
    """The README's tour.qasm without its measures, composed here from written-out
    matrices (qubits q[0..3] = 0..3, anc = 4; index bit i is qubit i)."""
    from reference import apply_ref

    s = 2 ** -0.5
    h = np.array([[s, s], [s, -s]], dtype=complex)
    cx = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    rx_pi = np.array([[0, -1j], [-1j, 0]])                  # rx(pi/2) twice
    neg_h = np.eye(4, dtype=complex)                        # h on bit 1 where bit 0 is 0
    neg_h[np.ix_([0, 2], [0, 2])] = h
    sdg = np.diag([1, -1j])
    sx = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    psi = np.zeros(32, dtype=complex)
    psi[0] = 1
    for u, qs in ((h, [0]), (cx, [0, 1]), (rx_pi, [2]), (cx, [2, 3]), (neg_h, [0, 4]),
                  (sdg, [1]), (sx, [1])):
        psi = apply_ref(psi, u, qs, 5)
    return np.exp(0.25j * np.pi) * psi                      # gphase(pi / 4)


def test_tour_example_does_what_its_comments_say() -> None:
    """tour.qasm's comments ("the same as cx", "h on anc where q[0] is |0>", "the same as
    sdg", "the same as sx", gphase only a global phase) against a state composed by hand:
    the full state vector, phase included, to 1e-12 in double precision."""
    (block,) = [b for b in QASM if _qasm_mark(b).group("name") == "tour.qasm"]
    text = "\n".join(ln for ln in block.text.splitlines() if "measure" not in ln) + "\n"
    res = simulate(text, device="cpu", method="statevector", precision="double",
                   return_statevector=True)
    np.testing.assert_allclose(np.asarray(res.statevector), _tour_reference(), rtol=0,
                               atol=1e-12)
    # the counts keys are flag c[3] c[2] c[1] c[0]: qubit i's outcome is bit i of the key
    counts = simulate(block.text, shots=4000, seed=3, device="cpu").counts
    probs = np.abs(_tour_reference()) ** 2
    assert set(counts) <= {format(i, "05b") for i in range(32) if probs[i] > 1e-12}, counts


def test_install_check_example(workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The install check prints ``<version> <backend> <device>`` for the backend ``auto``
    picks; without a usable GPU, the two lines after it are the GPU request's reason and
    hint."""
    assert len(PYTHON_ANY) == 1, _ids(PYTHON_ANY)
    block = PYTHON_ANY[0]
    monkeypatch.chdir(workdir)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(block.text, block.where, "exec"),
             {"__name__": "__readme__"})
    lines = out.getvalue().splitlines()
    real = backend_mod.get_backend("auto")
    assert lines[:1] == [f"{qhubsim.__version__} {real.name} {real.device}"], lines
    if real.name == "cupy":
        assert lines[1:] == []
        return
    with pytest.raises(EngineError) as exc:
        backend_mod.get_backend("gpu")
    assert lines[1:] == [exc.value.reason, exc.value.hint]


@pytest.mark.parametrize("block", QASM, ids=_ids(QASM))
def test_qasm_example(block: Block) -> None:
    code = _qasm_mark(block).group("code")
    if code:
        with pytest.raises(QhubSimError) as exc:
            simulate(block.text, shots=100, device="cpu")
        assert exc.value.code == code
        return
    circuit = parse(block.text)
    assert circuit.num_qubits >= 1
    res = simulate(block.text, shots=100, device="cpu")
    assert sum(res.counts.values()) == 100


def _with_cpu(args: list[str]) -> list[str]:
    if any(a == "--device" or a.startswith("--device=") for a in args):
        return args
    return args + ["--device", "cpu"]


def _output_of(args: list[str]) -> str | None:
    for i, a in enumerate(args):
        if a.startswith("--output="):
            return a[len("--output="):]
        if a == "--output" and i + 1 < len(args):
            return args[i + 1]
    return None


def _compare(want: Any, got: Any, where: str) -> None:
    """``got`` equals ``want`` key by key and in key order; ``None`` in ``want`` (an elided
    timing) matches any number."""
    if want is None:
        assert isinstance(got, (int, float)) and not isinstance(got, bool), \
            f"{where}: an elided value must be a number, got {got!r}"
        return
    if isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want), \
            f"{where}: keys {list(got) if isinstance(got, dict) else got!r}, shown {list(want)}"
        for k in want:
            _compare(want[k], got[k], f"{where}.{k}")
        return
    assert got == want, f"{where}: {got!r}, shown {want!r}"


def test_console_and_json_examples(workdir: Path) -> None:
    """The commands in file order, file by file; each JSON block against the file the previous
    command of the same document wrote."""
    last_output: Path | None = None
    source = None
    ran = checked = 0
    for b in BLOCKS:
        if b.source != source:
            source, last_output = b.source, None     # a JSON block pairs within its own file
        if b.kind == "console" and b in CONSOLE:
            lines = b.text.splitlines()
            starts = [i for i, ln in enumerate(lines) if ln.startswith("$ ")]
            for k, i in enumerate(starts):
                end = starts[k + 1] if k + 1 < len(starts) else len(lines)
                shown = "\n".join(lines[i + 1:end]).rstrip()
                args = shlex.split(lines[i][2:])[len(_COMMAND.split()):]
                head = _ERROR_HEAD.match(shown.splitlines()[0]) if shown else None
                status = int(head.group(1)) if head else 0
                proc = subprocess.run([sys.executable, "-m", "qhubsim", *_with_cpu(args)],
                                      cwd=workdir, capture_output=True, text=True, timeout=600)
                where = f"{b.source}:{b.line + i}"
                assert proc.returncode == status, f"{where}: exit {proc.returncode}\n{proc.stderr}"
                assert (proc.stderr + proc.stdout).rstrip() == shown, \
                    f"{where}: printed\n{proc.stderr}{proc.stdout}\nthe file shows\n{shown}"
                out = _output_of(args)
                last_output = workdir / out if out else None
                ran += 1
        elif b.kind == "console":
            last_output = None           # a `# not run` block: its output was never written
        elif b.kind == "json":
            assert last_output is not None, f"{b.where}: no command wrote this JSON"
            want = json.loads(b.text.replace(_ELIDED, "null"))
            got = json.loads(last_output.read_text(encoding="utf-8"))
            _compare(want, got, b.where)
            checked += 1
    assert ran >= MIN_COMMANDS and checked >= MIN_JSON


def test_quickstart_cli_matches_python(workdir: Path) -> None:
    """The quickstart's claim: bell.json holds the counts of simulate("bell.qasm", shots=1000,
    seed=7) on the same backend."""
    proc = subprocess.run([sys.executable, "-m", "qhubsim", "--input", "bell.qasm",
                           "--output", "bell-check.json", "--shots", "1000", "--seed", "7",
                           "--device", "cpu"],
                          cwd=workdir, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    cli = json.loads((workdir / "bell-check.json").read_text(encoding="utf-8"))["counts"]
    py = simulate(workdir / "bell.qasm", shots=1000, seed=7, device="cpu").counts
    assert cli == py and set(py) == {"00", "11"}
