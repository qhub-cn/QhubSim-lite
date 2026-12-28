# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line: ``qhubsim --input circuit.qasm --output result.json [options]``.

Also ``python -m qhubsim``. A flag is given as ``--name value`` or ``--name=value``, with
no abbreviations; ``--help`` lists the flags with their defaults.

On success the results blob (``qhubsim.result.Result.to_json``) goes to
``--output`` and the exit code is 0. ``--output`` is checked before the run (``_Output``):
a temporary file is made next to it (an unwritable path fails there, before any work) and an
existing ``--output`` is removed; the result is written to the temporary file and renamed over
the path, so the file is complete or absent, never partial and never an earlier run's. A
symbolic link is written through to its target. Refused before the run, with
``E_USAGE_OUTPUT_NOT_WRITABLE`` and the file left as it is: an empty path, the ``--input``
file itself (also through a link), a file without write permission, a directory, a path whose
directory does not exist. A writable file in a directory where no new file can be made is
truncated before the run and written in place. ``/dev/stdout``, ``/dev/stderr``, ``/dev/fd/N`` and
``/proc/self/fd/N`` are written through the open descriptor, whose earlier output stays. On
failure (``docs/reference.md``, "Errors and exit codes"):

* the error block goes to stderr::

      qhubsim: error E_CIRCUIT_INDEX_RANGE [circuit, exit 7]
        reason: index 5 is out of range for 'q' (size 2; valid 0..1, or -2..-1 from the end)
        where:  bad.qasm:5:12
                cx q[0], q[5];
                           ^
        hint:   declare a larger register or use an index inside it

* ``--output``, when it is known (even from a command line that failed to parse), is
  replaced by an error record, ``{"qhubsim_version", "status": "error", "error":
  {code, family, exit_code, reason, hint[, location]}, "seed", "shots", "input_file"}``, so
  a failed run never leaves an earlier run's counts behind;
* the exit code is the error family's: usage 2, engine 5, internal 6, circuit 7,
  resource 8; an exception outside the typed hierarchy is reported as
  ``E_INTERNAL_UNCAUGHT``, with its traceback after the block (a ``QhubSimError`` prints none),
  and exits 1.

Ctrl-C (``KeyboardInterrupt``) exits 130 and SIGTERM (a batch system's time limit, ``kill``)
143, both with no ``--output`` file at all and no temporary file left behind; except when
``--output`` is an existing writable file in a directory that takes no new file: it is
written in place, truncated before the run, and the directory that would not take a new file
normally refuses its removal too, so an interrupted run leaves it empty.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import stat
import sys
import tempfile
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn, cast

from . import __version__
from .api import simulate
from .engine import DEFAULT_FUSION_WIDTH, MAX_SHOTS, RunOptions
from .errors import InternalError, QhubSimError, ResourceError, UsageError
from .fusion import MAX_FUSION_WIDTH

PROG = "qhubsim"
"""The program name the error block and ``--help`` print."""

_INTEGER = re.compile(r"[+-]?[0-9]+")

_EPILOG = """\
Exit codes: 0 ok, 2 usage, 5 engine, 6 internal, 7 circuit,
8 resource; 1 an exception outside the typed error hierarchy (a bug); 130 interrupted
(Ctrl-C) and 143 terminated (SIGTERM), both leaving no --output. On failure the error
block goes to stderr and --output holds the error record."""


_MAX_DIGITS = 40
"""More significant digits than any integer flag accepts (a seed has at most 20)."""

_MAX_ECHO = 40
"""The most characters of a refused value an error message repeats."""


def _echo(text: str) -> str:
    """Shorten a refused value for an error message.

    Args:
        text: The value as given.

    Returns:
        ``text`` itself when it has at most ``_MAX_ECHO`` characters, else its first 24
            characters, ``...`` and its length.
    """
    if len(text) <= _MAX_ECHO:
        return text
    return f"{text[:24]}... ({len(text)} characters)"


def _integer(flag: str) -> Callable[[str], int]:
    """Make an argparse ``type`` reading an integer.

    A value with more than ``_MAX_DIGITS`` significant digits is refused here, as out of
    every flag's range, and ``int()`` reads the digits with the leading zeros stripped:
    ``int()`` refuses a string of more than 4300 digits, leading zeros included, with a
    ``ValueError``. A refused value is echoed shortened (``_echo``), so a huge one cannot
    flood the error block. The range of each flag is checked later, with the other options
    (``qhubsim.engine.check_options``).

    Args:
        flag: The flag's name, for the messages (``"--shots"``).

    Returns:
        The ``type`` function: it takes the value's text and returns the int.
    """
    def parse(text: str) -> int:
        """Read a decimal integer, an optional sign and surrounding spaces allowed.

        Args:
            text: The flag's value as given.

        Returns:
            The integer.

        Raises:
            UsageError: ``USAGE_BAD_VALUE`` if ``text`` is not an integer, or has more
                than ``_MAX_DIGITS`` significant digits.
        """
        t = text.strip()
        if not _INTEGER.fullmatch(t):
            raise UsageError("USAGE_BAD_VALUE",
                             f"{flag} expects an integer, got '{_echo(text)}'")
        sign = "-" if t.startswith("-") else ""
        digits = t.lstrip("+-").lstrip("0") or "0"
        if len(digits) > _MAX_DIGITS:
            raise UsageError("USAGE_BAD_VALUE", f"{flag} expects an integer in its range, got "
                             f"one of {len(digits)} digits ('{t[:24]}...')",
                             hint="run with --help for each option's range")
        return int(sign + digits)
    return parse


class _ArgumentParser(argparse.ArgumentParser):
    """argparse with its errors raised as ``UsageError`` instead of printed + exit 2."""

    def error(self, message: str) -> NoReturn:
        """Raise argparse's complaint as a ``UsageError``, its code read off the text.

        Args:
            message: argparse's message, kept as the error's reason.

        Raises:
            UsageError: Always: ``USAGE_UNKNOWN_FLAG`` for an unrecognized argument or an
                ambiguous option, ``USAGE_MISSING_FLAG`` for a missing required option or
                a flag without its value, ``USAGE_BAD_VALUE`` for anything else.
        """
        if message.startswith(("unrecognized arguments", "ambiguous option")):
            code = "USAGE_UNKNOWN_FLAG"
        elif "arguments are required" in message or "expected one argument" in message:
            code = "USAGE_MISSING_FLAG"
        else:
            code = "USAGE_BAD_VALUE"
        raise UsageError(code, message)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line's argument parser.

    Its defaults are ``qhubsim.engine.RunOptions``'s, so the command line and
    ``qhubsim.simulate`` default alike; ``--help`` prints them.

    Returns:
        The parser. Its ``parse_args`` raises ``UsageError`` where argparse would
            print an error and exit 2; ``--help`` still prints and exits 0.
    """
    d = RunOptions()
    auto = ", ".join(f"{w} on {name}" for name, w in DEFAULT_FUSION_WIDTH.items())
    p = _ArgumentParser(
        prog=PROG, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Simulate an OpenQASM 3 circuit with NumPy (CPU) or CuPy (one GPU) and "
                    "write its Qiskit-compatible counts as JSON.",
        epilog=_EPILOG)
    p.add_argument("--input", required=True, metavar="FILE",
                   help="OpenQASM 3.0 input file (required)")
    p.add_argument("--output", required=True, metavar="FILE",
                   help="JSON results file (required); a failed run writes its error record "
                        "there")
    p.add_argument("--shots", type=_integer("--shots"), default=d.shots, metavar="N",
                   help=f"shots for measurement, in [1, {MAX_SHOTS}] (default: {d.shots})")
    p.add_argument("--seed", type=_integer("--seed"), default=d.seed, metavar="N",
                   help="sampler seed, in [0, 2^64-1]; the same seed on the same backend "
                        f"repeats the counts (default: {d.seed})")
    p.add_argument("--device", default="auto", metavar="D",
                   help="auto | cpu | gpu: auto takes the GPU when CuPy can use one, else "
                        "the CPU (default: auto)")
    p.add_argument("--method", default=d.method, metavar="M",
                   help="auto | statevector | density_matrix (or dm) | stabilizer: "
                        "statevector simulates the state vector (noise by trajectories), "
                        "density_matrix the exact density matrix of a static circuit, 4^N "
                        "amplitudes, stabilizer the Clifford tableau of a Clifford circuit "
                        "with Pauli noise (a tableau per shot when it is dynamic); auto "
                        "takes the tableau where it applies, "
                        f"else the state vector (default: {d.method})")
    p.add_argument("--precision", default=d.precision, metavar="P",
                   help=f"amplitude precision: single (complex64) | double (complex128) "
                        f"(default: {d.precision})")
    p.add_argument("--fusion", type=_integer("--fusion"), default=d.fusion, metavar="K",
                   help=f"largest fused gate in qubits: 0 or 1 = off (gates apply as written), "
                        f"2-{MAX_FUSION_WIDTH} = cap (default: auto, {auto})")
    p.add_argument("--trajectories", type=_integer("--trajectories"), default=d.trajectories,
                   metavar="N",
                   help="noise trajectories for noisy static circuits on the state-vector "
                        f"routes, in [0, {MAX_SHOTS}], 0 = auto; a noiseless "
                        "circuit, the density matrix and the "
                        f"tableau ignore it (default: {d.trajectories})")
    p.add_argument("--sampling-mode", dest="sampling_mode", default=d.sampling_mode,
                   metavar="M",
                   help="noise sampling on static circuits on the state-vector routes: "
                        "average | per_trajectory; no effect on noiseless circuits, the density "
                        f"matrix or the tableau (default: {d.sampling_mode})")
    return p


@dataclass(frozen=True)
class _GivenPath:
    """``--input`` as a path, spelled as given (``pathlib`` would normalise ``./a.qasm``).

    Passed to ``qhubsim.simulate`` as an ``os.PathLike``, so the value is always
    read as a file, whatever its name, and the result's ``input_file`` and the error
    locations repeat it as typed.

    Attributes:
        path: The ``--input`` value.
    """

    path: str

    def __fspath__(self) -> str:
        return self.path


def _check_input(path: str) -> None:
    """Refuse an ``--input`` that is not a regular file.

    A symbolic link is followed.

    Args:
        path: The ``--input`` value.

    Raises:
        UsageError: ``USAGE_INPUT_NOT_FOUND`` if the path does not exist, cannot be
            examined, or names something other than a regular file.
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        raise UsageError("USAGE_INPUT_NOT_FOUND", f"--input file not found: {path}") from None
    except (OSError, ValueError) as exc:
        why = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        raise UsageError("USAGE_INPUT_NOT_FOUND",
                         f"--input file cannot be read: {path} ({why})") from None
    if not stat.S_ISREG(st.st_mode):
        raise UsageError("USAGE_INPUT_NOT_FOUND",
                         f"--input file not found: {path} (not a regular file)")


def _same_file(a: str, b: str | None) -> bool:
    """Tell whether two paths name one existing file.

    Args:
        a: A path.
        b: Another path, or None.

    Returns:
        True when ``a`` and ``b`` both exist and are one file (links followed, hard links
            included); False when either does not exist, cannot be examined, or ``b`` is
            None.
    """
    if b is None:
        return False
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _why(exc: OSError | ValueError) -> str:
    """Say why a file operation failed, for a message.

    Args:
        exc: The exception it raised.

    Returns:
        An OSError's ``strerror``, else the exception's text (a ValueError has no
            strerror).
    """
    return (exc.strerror if isinstance(exc, OSError) else None) or str(exc)


_DESCRIPTOR = re.compile(r"/dev/(?:stdout|stderr)|/(?:dev|proc/self)/fd/([0-9]{1,9})")
"""An ``--output`` that names a descriptor this process already holds."""

_TMP_PREFIX = ".qhubsim-"
"""The name prefix of ``_Output``'s temporary file.

The result is written to ``<_TMP_PREFIX><random>.tmp`` in the target's directory before it
is renamed over the target.
"""


class _Output:
    """``--output``, written whole or not at all.

    ``prepare`` runs before the simulation. It refuses, touching nothing, an empty path, one
    that is the ``--input`` file (through links too), a directory, an existing file without write
    permission, and a path whose directory does not exist. Otherwise it creates the temporary
    file the result will go to, in the target's directory (so an unwritable path fails before
    any work), and removes an existing ``--output``, so an interrupted run never leaves an
    earlier run's counts behind. ``commit`` writes the text to the temporary file and
    renames it over the target; ``discard`` removes the temporary file.

    The target is the path with its symbolic links resolved, so a linked ``--output`` is
    written through to the file it names and the link stays. Three cases are written in place
    instead (``direct``): an open descriptor (``_DESCRIPTOR``: ``/dev/stdout``,
    ``/dev/fd/N``), written through a duplicate at its current position, so the file a shell
    redirected it to keeps its earlier content; a path that exists and is not a regular file
    (a FIFO); and a writable regular file in a directory where no temporary file can be made,
    which ``prepare`` truncates (so no earlier counts survive a failed run) and
    ``commit`` rewrites. ``discard`` tries to remove that truncated file; a directory
    that takes no new file normally refuses that too, and then the empty file stays: an
    interrupted run leaves an empty ``--output`` there, never earlier counts.

    Args:
        path: The ``--output`` value.
        input_path: The ``--input`` value, which ``--output`` may not name; None when
            unknown.

    Attributes:
        path: The ``--output`` value, as given (for messages).
        input_path: The ``--input`` value, or None.
        target: The file written: ``path`` with its symbolic links resolved, or ``path``
            itself for an existing path that is not a regular file (and before
            ``prepare``).
        fd: The open descriptor ``path`` names, or None (and before ``prepare``).
        tmp: The temporary file the result goes to, or None when there is none.
        direct: Whether the result is written to ``target`` in place, with no temporary
            file.
        truncated: Whether ``prepare`` emptied an existing regular file in place that
            has not been written since (``discard`` then tries to remove it).
    """

    def __init__(self, path: str, input_path: str | None = None) -> None:
        self.path = path
        self.input_path = input_path
        self.target = path
        self.fd: int | None = None
        self.tmp: str | None = None
        self.direct = False
        self.truncated = False                          # a regular file emptied, in place

    def prepare(self) -> None:
        """Check ``--output`` before the run and make the file the result will go to.

        The checks and the cases are the class docstring's: the temporary file is created
        and an existing ``--output`` removed, or the path is marked to be written in place.

        Raises:
            UsageError: ``USAGE_OUTPUT_NOT_WRITABLE`` if the path cannot be written: it is
                empty, the ``--input`` file, a descriptor not open for writing, a
                directory, a file without write permission, a path that
                cannot be examined, a new path in a directory that does not exist or
                takes no new file, or an existing file that can be neither removed nor
                emptied.
        """
        path = self.path
        if not path:
            raise UsageError("USAGE_OUTPUT_NOT_WRITABLE", "cannot write --output '': the path "
                             "is empty")
        if _same_file(path, self.input_path):
            raise UsageError("USAGE_OUTPUT_NOT_WRITABLE",
                             f"cannot write --output '{path}': it is the --input file",
                             hint="give --output another file name; writing the result there "
                                  "would replace the circuit")
        named = _DESCRIPTOR.fullmatch(path)
        if named:
            self.fd = int(named[1]) if named[1] else 1 if path == "/dev/stdout" else 2
            try:
                os.write(self.fd, b"")                  # fails unless open for writing
            except OSError as exc:
                raise self._unwritable(exc) from None
            self.direct = True
            return
        try:
            st = os.stat(path)                          # follows a symbolic link
        except FileNotFoundError:
            st = None
        except (OSError, ValueError) as exc:            # ValueError: a NUL, a lone surrogate
            raise self._unwritable(exc) from None
        if st is not None and stat.S_ISDIR(st.st_mode):
            raise UsageError("USAGE_OUTPUT_NOT_WRITABLE",
                             f"cannot write --output '{path}': it is a directory")
        if st is not None and not os.access(path, os.W_OK):
            raise UsageError("USAGE_OUTPUT_NOT_WRITABLE",
                             f"cannot write --output '{path}': permission denied")
        if st is not None and not stat.S_ISREG(st.st_mode):
            self.direct = True
            return
        self.target = os.path.realpath(path)
        try:
            self._make_tmp()
        except OSError as exc:
            if st is None:
                raise self._unwritable(exc) from None
            self._prepare_in_place()                    # the directory takes no new file
            return
        if st is not None:
            try:
                os.remove(self.target)
            except OSError as exc:
                self.discard()
                raise self._unwritable(exc) from None

    def _prepare_in_place(self) -> None:
        """Empty the existing regular file ``target`` and mark it to be written in place.

        For a directory where no temporary file can be made: the file is truncated now, so
        no earlier counts survive a failed run.

        Raises:
            UsageError: ``USAGE_OUTPUT_NOT_WRITABLE`` if the file cannot be opened for
                writing.
        """
        try:
            with open(self.target, "w", encoding="utf-8"):
                pass                                    # truncated: no earlier counts survive
        except OSError as exc:
            raise self._unwritable(exc) from None
        self.direct = True
        self.truncated = True

    def commit(self, text: str) -> None:
        """Write ``text`` as the whole ``--output`` file.

        The text goes to the temporary file, made again if a failed commit removed it, which
        is then renamed over the target; or, in place, to the target itself. On failure the
        temporary file is removed (``discard``).

        Args:
            text: The file's content: the results blob or the error record.

        Raises:
            ResourceError: ``RESOURCE_IO_FAILED`` if the write or the rename fails.
        """
        try:
            if not self.direct and self.tmp is None:     # a failed commit removed it
                self._make_tmp()
            target = self.target if self.direct else cast(str, self.tmp)   # made above
            # open() neither truncates nor rewinds a descriptor it is given
            with open(target if self.fd is None else os.dup(self.fd), "w",
                      encoding="utf-8") as f:
                f.write(text)
            self.truncated = False                      # written: no longer to remove
            if not self.direct:
                os.replace(target, self.target)
                self.tmp = None
        except (OSError, ValueError) as exc:
            self.discard()
            raise ResourceError("RESOURCE_IO_FAILED", f"writing --output '{self.path}' "
                                f"failed: {_why(exc)}") from None

    def _make_tmp(self) -> None:
        """Create the temporary file in the target's directory, with ``open()``'s usual mode.

        ``tempfile.mkstemp`` makes the file 0600; it is given ``0o666`` less the umask,
        the mode a plain ``open()`` would give the result file. An ``OSError`` (a directory
        that takes no new file) propagates.
        """
        # A short fixed prefix, not the target's name: a 250-character --output (a file name
        # may have 255) still leaves room for it.
        folder = os.path.dirname(self.target)
        fd, self.tmp = tempfile.mkstemp(prefix=_TMP_PREFIX, suffix=".tmp", dir=folder or ".")
        os.close(fd)
        mask = os.umask(0)            # mkstemp makes it 0600; give it open()'s usual mode
        os.umask(mask)
        os.chmod(self.tmp, 0o666 & ~mask)

    def discard(self) -> None:
        """Remove the temporary file, and a file ``prepare`` truncated and left unwritten.

        The truncated file is removed only when its directory allows it, which it normally
        does not: then it stays, empty. Errors are ignored: this is a best-effort cleanup.
        """
        if self.tmp is not None:
            try:  # noqa: SIM105 - best effort, written out like the rest of the module
                os.remove(self.tmp)
            except OSError:
                pass
            self.tmp = None
        if self.truncated:
            self.truncated = False
            try:  # noqa: SIM105 - best effort, written out like the rest of the module
                os.remove(self.target)
            except OSError:
                pass

    def _unwritable(self, exc: OSError | ValueError) -> UsageError:
        """Build the ``USAGE_OUTPUT_NOT_WRITABLE`` error for a failed operation on the path.

        Args:
            exc: What the operation raised; its text is the message's reason.

        Returns:
            The error to raise, a ``UsageError`` naming the path with a NUL or a lone
                surrogate escaped.
        """
        # a NUL or a lone surrogate escaped, so the message can be printed
        shown = self.path.encode("utf-8", "backslashreplace").decode("utf-8")
        shown = shown.replace("\x00", "\\x00")
        return UsageError("USAGE_OUTPUT_NOT_WRITABLE",
                          f"cannot write --output '{shown}': {_why(exc)}")


def _split_loc(loc: str) -> tuple[str, int, int] | None:
    """Split an error location into its parts.

    Args:
        loc: A location, normally ``"file:line:col"``; the file may itself hold colons.

    Returns:
        ``(file, line, col)`` with ``line`` and ``col`` as ints, or None for another form.
    """
    parts = loc.rsplit(":", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0], int(parts[1]), int(parts[2])
    return None


def error_record(err: QhubSimError) -> dict[str, Any]:
    """Build the ``error`` object of a failed run's record.

    Args:
        err: The error.

    Returns:
        ``code`` (printed form, ``E_...``), ``family``, ``exit_code``, ``reason``, ``hint``
            and, when the error has a location, ``location``: ``file``, ``line`` and
            ``column`` (``line`` and ``column`` 0, ``file`` the whole location, when it is
            not of the ``file:line:col`` form).
    """
    rec: dict[str, Any] = {"code": err.code_str, "family": err.family,
                           "exit_code": err.exit_code, "reason": err.reason, "hint": err.hint}
    if err.loc:
        where = _split_loc(err.loc)
        file, line, col = where if where else (err.loc, 0, 0)
        rec["location"] = {"file": file, "line": line, "column": col}
    return rec


def format_error(err: QhubSimError, source_line: str | None = None, prog: str = PROG) -> str:
    """Format the error block printed to stderr.

    The block is the module docstring's: a heading with the code, family and exit code,
    then ``reason:``; ``where:`` when the error has a location, followed by
    ``source_line`` and a caret under the column when the location is ``file:line:col``;
    and ``hint:`` when there is one.

    Args:
        err: The error.
        source_line: The text of the line ``err.loc`` points at, or None to print no
            source line.
        prog: The program name that starts the block.

    Returns:
        The block, each line ending in a newline.
    """
    out = [f"{prog}: error {err.code_str} [{err.family}, exit {err.exit_code}]",
           f"  reason: {err.reason}"]
    if err.loc:
        out.append(f"  where:  {err.loc}")
        where = _split_loc(err.loc)
        if source_line is not None and where:
            out.append(f"          {source_line}")
            if where[2] > 0:
                out.append("          " + " " * (where[2] - 1) + "^")
    if err.hint:
        out.append(f"  hint:   {err.hint}")
    return "\n".join(out) + "\n"


def _source_line(err: QhubSimError, input_path: str | None) -> str | None:
    """Read the line of ``--input`` that an error's location points at.

    The file is read as the parser read it (a leading byte-order mark dropped), undecodable
    bytes replaced.

    Args:
        err: The error.
        input_path: The ``--input`` value, or None.

    Returns:
        The line without its line break, or None when the location does not point into
            ``input_path``, the file cannot be read or is shorter.
    """
    where = _split_loc(err.loc) if err.loc else None
    if where is None or input_path is None or where[0] != input_path or where[1] < 1:
        return None
    try:
        with open(input_path, encoding="utf-8-sig", errors="replace") as f:   # as read
            for number, line in enumerate(f, start=1):
                if number == where[1]:
                    return line.rstrip("\r\n")
    except OSError:
        pass
    return None


def _valued_options(parser: argparse.ArgumentParser) -> frozenset[str]:
    """List the option strings of ``parser`` that take a value.

    Args:
        parser: The parser of ``build_parser``.

    Returns:
        The option strings of every action but those of ``nargs`` 0 (``--help``).
    """
    return frozenset(s for a in parser._actions if a.nargs != 0 for s in a.option_strings)


def _replay_argv(argv: Sequence[str],
                 valued: frozenset[str]) -> dict[str, list[tuple[str, int]]]:
    """Read the option values of a command line argparse refused, as argparse reads them.

    The replay follows argparse's consumption: an option of ``valued`` (the parser's own
    value-taking options, ``_valued_options``) takes the next token, so
    ``--input --output x`` gives ``--input`` the value ``--output`` and names no output;
    ``--name=value`` is one token; any other token, an unknown ``--x``
    included, is one token; ``--`` ends the options.

    Args:
        argv: The command line's arguments, after the program name.
        valued: The option strings that take a value.

    Returns:
        Each option seen mapped to its values in order, each with the index in ``argv`` of
            the token that holds it.
    """
    found: dict[str, list[tuple[str, int]]] = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            break
        if a.startswith("--") and "=" in a:
            name, _, value = a.partition("=")
            found.setdefault(name, []).append((value, i))
            i += 1
        elif a in valued:
            if i + 1 >= len(argv):
                break
            found.setdefault(a, []).append((argv[i + 1], i + 1))
            i += 2
        else:
            i += 1
    return found


def _names_another_file(path: str, argv: Sequence[str], skip: set[int]) -> bool:
    """Tell whether ``path`` is another file that the command line names.

    A refused command line's error record never goes over another file the command line
    names, its circuit above all, however the replay read it.

    Args:
        path: The ``--output`` value the replay found.
        argv: The command line's arguments.
        skip: The indices of the tokens that hold ``--output`` values.

    Returns:
        True when ``path`` is the same existing file (links followed) as a token of
            ``argv`` outside ``skip``, or as such a token's ``=value``.
    """
    for i, a in enumerate(argv):
        if i in skip:
            continue
        names = [a]
        if a.startswith("-") and "=" in a:
            names.append(a.partition("=")[2])
        if any(_same_file(path, name) for name in names if name):
            return True
    return False


def _refused_paths(argv: Sequence[str],
                   parser: argparse.ArgumentParser) -> tuple[str | None, str | None]:
    """Find ``--output`` and ``--input`` in a command line argparse refused.

    Args:
        argv: The command line's arguments.
        parser: The parser that refused them.

    Returns:
        ``(output, input)``, the last value of each (``_replay_argv``), None for one
            not given; the output is None too when it names another file of the command
            line (``_names_another_file``).
    """
    found = _replay_argv(argv, _valued_options(parser))
    outs = found.get("--output", [])
    inputs = found.get("--input", [])
    out = outs[-1][0] if outs else None
    inp = inputs[-1][0] if inputs else None
    if out and _names_another_file(out, argv, {i for _, i in outs}):
        out = None
    return out, inp


def _error_blob(err: QhubSimError, args: argparse.Namespace | None) -> str:
    """Build the JSON text of a failed run's record, for ``--output``.

    Args:
        err: The error.
        args: The parsed command line, or None when argparse refused it.

    Returns:
        The JSON text, with a trailing newline: ``qhubsim_version``, ``status``
            (``"error"``), ``error`` (``error_record``) and, when the command line was
            parsed, ``seed``, ``shots`` and ``input_file``.
    """
    blob: dict[str, Any] = {"qhubsim_version": __version__, "status": "error",
                            "error": error_record(err)}
    if args is not None:
        blob.update(seed=args.seed, shots=args.shots, input_file=args.input)
    return json.dumps(blob, indent=2) + "\n"


INTERRUPT_EXIT = 130
"""Exit code of a run stopped by Ctrl-C (SIGINT), as a shell reports one: 128 + 2."""

TERMINATE_EXIT = 143
"""Exit code of a run stopped by SIGTERM, as a shell reports one: 128 + 15. Slurm sends
SIGTERM at a job's time limit, and ``kill`` sends it by default."""


class _Terminated(BaseException):
    """Raised by the SIGTERM handler ``main`` installs, so the run unwinds like a Ctrl-C.

    It is raised in the main thread, and is a BaseException: no ``except Exception`` on the
    way stops it.
    """


def _on_sigterm(signum: int, frame: Any) -> None:
    """Handle SIGTERM by stopping the run.

    Args:
        signum: The signal number (SIGTERM).
        frame: The interrupted stack frame.

    Raises:
        _Terminated: Always.
    """
    raise _Terminated


_NOT_INSTALLED = object()
"""What ``_catch_sigterm`` returns when it installed no handler."""


def _catch_sigterm() -> Any:
    """Install ``_on_sigterm`` as the SIGTERM handler.

    Returns:
        The handler it replaced, for ``_restore_sigterm``, or ``_NOT_INSTALLED``
            when this is not the main thread (where Python allows no signal handler).
    """
    try:
        return signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        return _NOT_INSTALLED


def _restore_sigterm(previous: Any) -> None:
    """Put back the SIGTERM handler ``_catch_sigterm`` replaced.

    Args:
        previous: What ``_catch_sigterm`` returned; ``_NOT_INSTALLED`` restores
            nothing.
    """
    if previous is _NOT_INSTALLED:
        return
    # None: the previous handler was not installed from Python; the default is the best match
    signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code.

    While it runs, SIGTERM stops the run as Ctrl-C does (no ``--output``, no temporary file)
    and the exit code is 143; the previous SIGTERM handler is restored on return. ``--help``
    prints the flags and exits 0 through ``SystemExit``.

    Args:
        argv: The arguments after the program name; ``sys.argv[1:]`` when None.

    Returns:
        0 on success; the error family's exit code on failure (usage 2, engine 5,
            internal 6, circuit 7, resource 8, 1 for an exception outside the typed
            hierarchy); 130 after Ctrl-C, 143 after SIGTERM.
    """
    outputs: list[_Output] = []
    previous = _catch_sigterm()
    try:
        return _main(list(sys.argv[1:] if argv is None else argv), outputs)
    except _Terminated:                    # outside the run (while reporting an error)
        for output in outputs:
            output.discard()
        sys.stderr.write(f"{PROG}: terminated; no --output was written\n")
        return TERMINATE_EXIT
    finally:
        _restore_sigterm(previous)


def _main(raw: list[str], outputs: list[_Output]) -> int:
    """Run ``main``'s body: parse, check, simulate, write; report a failure.

    A failure prints the error block to stderr and, unless ``--output`` itself was refused,
    writes the error record to ``--output`` when it is known: from the parsed command line,
    or from a replay of a command line argparse refused (``_refused_paths``).

    Args:
        raw: The arguments after the program name.
        outputs: Every ``_Output`` made goes here, for ``main`` to discard should
            SIGTERM arrive while a failure is reported.

    Returns:
        The exit code (``main``).
    """
    def new_output(path: str, input_path: str | None) -> _Output:
        """Make an ``_Output`` and record it in ``outputs``.

        Args:
            path: The ``--output`` value.
            input_path: The ``--input`` value, or None.

        Returns:
            The new, unprepared ``_Output``.
        """
        out = _Output(path, input_path)
        outputs.append(out)
        return out

    parser = build_parser()
    args: argparse.Namespace | None = None
    output: _Output | None = None
    trace: str | None = None
    try:
        args = parser.parse_args(raw)
        _check_input(args.input)
        output = new_output(args.output, args.input)
        output.prepare()
        result = simulate(_GivenPath(args.input), shots=args.shots, seed=args.seed,
                          device=args.device, method=args.method, precision=args.precision,
                          fusion=args.fusion, trajectories=args.trajectories,
                          sampling_mode=args.sampling_mode)
        output.commit(result.to_json() + "\n")
        return 0
    except (KeyboardInterrupt, _Terminated) as stop:
        if output is None and args is not None:      # stopped before the check: clear now
            output = new_output(args.output, args.input)
            try:
                output.prepare()
            except QhubSimError:
                output = None
        if output is not None:
            output.discard()
        if isinstance(stop, _Terminated):
            sys.stderr.write(f"{PROG}: terminated; no --output was written\n")
            return TERMINATE_EXIT
        sys.stderr.write(f"{PROG}: interrupted; no --output was written\n")
        return INTERRUPT_EXIT
    except QhubSimError as exc:
        err = exc
    except Exception as exc:   # every escape becomes E_INTERNAL_UNCAUGHT
        err = InternalError("INTERNAL_UNCAUGHT", f"{type(exc).__name__}: {exc}")
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    sys.stderr.write(format_error(err, _source_line(err, args.input if args else None)))
    if trace is not None:
        sys.stderr.write(trace)       # a bug: the report needs where it happened
    if args is None and err.family == "usage":
        sys.stderr.write(parser.format_usage())
    if err.code != "USAGE_OUTPUT_NOT_WRITABLE":
        if output is None:
            if args is not None:
                out, inp = args.output, args.input
            else:                      # argparse refused: replay its reading of the tokens
                out, inp = _refused_paths(raw, parser)
            output = new_output(out, inp) if out else None
            try:
                if output is not None:
                    output.prepare()
            except QhubSimError:
                output = None          # best effort: the block on stderr is the report
        if output is not None:
            try:  # noqa: SIM105 - best effort, written out like the rest of the module
                output.commit(_error_blob(err, args))
            except QhubSimError:
                pass
    elif output is not None:
        output.discard()
    return err.exit_code


__all__ = ["PROG", "build_parser", "error_record", "format_error", "main"]
