# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run circuits from OpenQASM 3 text or a file path.

``simulate`` reads and parses the source, then calls ``qhubsim.engine.run`` for
validation and execution. To reuse a parsed circuit, call ``qhubsim.qasm3.parse`` once
and pass the circuit to ``qhubsim.engine.run`` for each run.
"""

from __future__ import annotations

import codecs
import os
import time
from typing import TypeAlias

from .backend import check_device
from .engine import RunOptions, check_options, run
from .errors import CircuitError, UsageError
from .qasm3 import parse
from .result import Result

Source: TypeAlias = str | os.PathLike[str] | os.PathLike[bytes]
"""OpenQASM 3 text or a file path accepted by ``simulate``.

A string containing a line break is source text. Otherwise, a string ending in
``.qasm`` or naming an existing file is a path; any other string is source text.
An ``os.PathLike`` is always a path and may return a string or bytes from ``__fspath__``.
"""


def _is_path(source: str) -> bool:
    """Check whether a string denotes a file path.

    Args:
        source: The string passed to ``simulate`` or ``read_source``.

    Returns:
        ``True`` if the string has no line break and either ends in ``.qasm`` or names
            an existing file; ``False`` otherwise.
    """
    if "\n" in source or "\r" in source:
        return False
    return source.endswith(".qasm") or os.path.isfile(source)


def read_source(source: Source) -> tuple[str, str | None]:
    """Read OpenQASM source from text or a UTF-8 file.

    Source text is returned unchanged. Files are decoded as UTF-8, with a leading
    UTF-8 byte-order mark removed.

    Args:
        source: OpenQASM 3 text or a file path, distinguished by the rules in ``Source``.

    Returns:
        ``(text, path)``, where ``path`` is ``None`` for source text. File paths are
            strings; bytes paths are decoded with ``os.fsdecode``.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` if ``source`` is neither a string nor an
            ``os.PathLike``, or ``__fspath__`` returns neither a string nor bytes.
            ``USAGE_INPUT_NOT_FOUND`` if the path is invalid or the file cannot be read.
        CircuitError: ``CIRCUIT_FILE`` if the file is not valid UTF-8.
    """
    if isinstance(source, os.PathLike):
        try:
            path = os.fsdecode(os.fspath(source))
        except TypeError as exc:                # __fspath__ returned neither str nor bytes
            raise UsageError("USAGE_BAD_VALUE", f"source: {exc}") from None
    elif isinstance(source, str):
        if not _is_path(source):
            return source, None
        path = source
    else:
        raise UsageError("USAGE_BAD_VALUE", f"source must be OpenQASM 3 text (str) or a file "
                         f"path, got {type(source).__name__}",
                         hint="pass the circuit as OpenQASM 3 text; for a Qiskit circuit, "
                              "qiskit.qasm3.dumps(circuit)")
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        raise UsageError("USAGE_INPUT_NOT_FOUND",
                         f"cannot read the circuit file '{path}': {exc.strerror or exc}") from None
    except ValueError as exc:                   # a NUL; UnicodeEncodeError: a lone surrogate
        why = "it holds a NUL character" if "\0" in path else f"it is not a file name ({exc})"
        raise UsageError("USAGE_INPUT_NOT_FOUND",
                         f"cannot read the circuit file {path!a}: {why}",
                         hint="pass the path of an existing file, or the OpenQASM text "
                              "itself") from None
    bom = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    try:
        return data[bom:].decode("utf-8"), path
    except UnicodeDecodeError as exc:
        at = bom + exc.start                    # an offset into the file, its mark included
        raise CircuitError("CIRCUIT_FILE", f"the circuit file '{path}' is not UTF-8 text "
                           f"(byte 0x{data[at]:02x} at offset {at})",
                           hint="save the file as UTF-8 (OpenQASM source is plain text)") from None


def simulate(source: Source, *, shots: int = 1024, seed: int = 0, device: str = "auto",
             method: str = "auto", precision: str = "single", fusion: int | None = None,
             trajectories: int = 0, sampling_mode: str = "average",
             return_statevector: bool = False) -> Result:
    """Simulate an OpenQASM 3 circuit and return measurement counts.

    All arguments after ``source`` are keyword-only. String options ignore case and
    surrounding whitespace. Integer options reject booleans, floats and strings.

    Args:
        source: OpenQASM 3 text or a file path. An ``os.PathLike`` is always a path.
            A string is a path if it has no line breaks and either ends in ``.qasm``
            or names an existing file; otherwise it is source text.
        shots: Number of measurement samples, from 1 to 10,000,000. Defaults to 1024.
        seed: Random seed from 0 to ``2**64 - 1``. Defaults to 0. Repeating the same
            circuit and options on the same backend reproduces the counts.
        device: ``"auto"`` (default), ``"cpu"`` or ``"gpu"``. Automatic selection uses
            a GPU if CuPy can run on it, otherwise the CPU. Stabilizer routes always
            use the CPU without starting a GPU; an explicit ``"gpu"`` request is
            recorded in ``metadata["requested_device"]`` on those routes.
        method: ``"auto"`` (default) selects a stabilizer route for supported Clifford
            circuits with only Pauli noise, unless ``return_statevector`` is true;
            otherwise it selects a state-vector route. ``"statevector"`` uses state vectors,
            sampling noise through trajectories. ``"density_matrix"`` (alias ``"dm"``)
            evolves a static circuit's density matrix exactly, using ``4**N`` entries.
            ``"stabilizer"`` accepts one- and two-qubit Clifford gate matrices and
            Pauli noise. Wider gate matrices must be exactly a phase times the identity.
            Both state-vector and stabilizer methods accept static and dynamic circuits.
        precision: ``"single"`` (default) uses complex64 amplitudes; ``"double"`` uses
            complex128. Stabilizer routes do not store amplitudes.
        fusion: Maximum fused block width in qubits. ``None`` (default) selects 7 on
            NumPy (6 when the CPU is not x86) and 4 on CUDA or ROCm. Values 0 and 1
            disable fusion; 2 through 10 set the cap. Density-matrix runs cap the selected
            width at 4. Stabilizer routes ignore it.
        trajectories: Number of noise trajectories, from 0 to 10,000,000, for a static
            noisy state-vector run in ``"average"`` mode. The default, 0, selects 1060.
            Other routes and ``"per_trajectory"`` mode ignore this value.
        sampling_mode: ``"average"`` (default) samples each trajectory and rescales the
            combined counts to ``shots``. ``"per_trajectory"`` uses one trajectory per
            shot. Only static noisy state-vector runs use this option.
        return_statevector: Whether to include the final state vector, with global
            phase, in ``Result.statevector``. Defaults to ``False``. Requires a static
            noiseless circuit and method ``"auto"`` or ``"statevector"``. Measurements
            are optional when this is true.

    Returns:
        A ``Result`` with counts, metadata and the requested state vector.
            ``input_file`` is the source path, or ``None`` for text. Metadata includes
            ``parse_time_s`` and ``total_time_s`` in seconds for this call.

    Raises:
        UsageError: ``USAGE_BAD_VALUE`` for invalid options or source types;
            ``USAGE_INPUT_NOT_FOUND`` for a path that cannot be read. CLI exit code 2.
        CircuitError: ``CIRCUIT_FILE`` for invalid UTF-8, or a ``CIRCUIT_*`` code for
            parsing or validation errors. A counts run without classical bits or
            measurements raises ``CIRCUIT_EMPTY``. Invalid noise widths raise
            ``CIRCUIT_NOISE`` during parsing or validation. CLI exit code 7.
        EngineError: ``ENGINE_NOT_BUILT`` if a route requires a GPU and CuPy cannot
            run on it. ``ENGINE_FEATURE_UNSUPPORTED`` for an unsupported state-vector
            request, a dynamic density-matrix circuit, or a stabilizer circuit
            with unsupported gates or non-Pauli noise. CLI exit code 5.
        ResourceError: ``RESOURCE_MEMORY_INFEASIBLE`` if the route's memory estimate
            exceeds available memory; ``RESOURCE_ALLOC_FAILED`` for an allocation
            failure during execution; ``RESOURCE_LIMIT`` if the circuit
            expands to too many operations or parsing reaches the interpreter's
            recursion limit. CLI exit code 8.

    Examples:
        Run a circuit saved as ``bell.qasm``::

            from qhubsim import simulate

            result = simulate("bell.qasm", shots=1000, seed=7)
            print(result.counts)
            print(result.metadata["dispatch_path"])
    """
    start = time.perf_counter()
    options = check_options(RunOptions(shots=shots, seed=seed, precision=precision,
                                       fusion=fusion, trajectories=trajectories,
                                       sampling_mode=sampling_mode,
                                       return_statevector=return_statevector, method=method))
    text, path = read_source(source)
    choice = check_device(device)          # the backend itself is started by run()
    t = time.perf_counter()
    circuit = parse(text, path)
    parse_time = time.perf_counter() - t
    result = run(circuit, options, choice)
    result.input_file = path
    result.metadata["parse_time_s"] = parse_time
    result.metadata["total_time_s"] = time.perf_counter() - start
    return result


__all__ = ["read_source", "simulate"]
