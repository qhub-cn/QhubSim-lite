# SPDX-License-Identifier: AGPL-3.0-or-later
"""The OpenQASM 3 front end: lexer, constant expressions, parser -> IR, and validate().

The dialect and its error codes are those ``docs/qasm3.md`` describes. Host side only (NumPy).
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import pytest

from qhubsim.errors import CircuitError, InternalError, ResourceError
from qhubsim.gates import STDGATES, adjoint, controlled, gate_matrix, param_range, power
from qhubsim.ir import Barrier, Circuit, Condition, Gate, IfElse, Measure, Reset
from qhubsim.noise import NoiseAnnotation
from qhubsim.qasm3 import parse
from qhubsim.qasm3 import parser as parser_mod
from qhubsim.qasm3.expr import evaluate
from qhubsim.qasm3.lexer import (
    ANNOTATION,
    EOF,
    IDENT,
    KEYWORD,
    NUMBER,
    PUNCT,
    STRING,
    parse_uint_text,
    tokenize,
)
from qhubsim.validate import validate

HDR = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'   # the first body line is line 3
FIXTURES = Path(__file__).parent / "fixtures"
PI = math.pi
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])


def qp(body: str, filename: str | None = None) -> Circuit:
    """Parse ``body`` after the standard header."""
    return parse(HDR + body, filename)


def perr(src: str, code: str, line: int | None = None, col: int | None = None,
         match: str | None = None, filename: str | None = None) -> CircuitError:
    """Parse ``src`` expecting CircuitError ``code`` at ``line``:``col``."""
    with pytest.raises(CircuitError) as ei:
        parse(src, filename)
    e = ei.value
    assert e.code == code, f"{e.code}: {e.reason}"
    assert e.exit_code == 7
    assert e.loc is not None, e.reason
    file, ln, cl = e.loc.rsplit(":", 2)
    assert file == (filename or "<string>")
    if line is not None:
        assert int(ln) == line, f"{e.loc}: {e.reason}"
    if col is not None:
        assert int(cl) == col, f"{e.loc}: {e.reason}"
    if match is not None:
        assert re.search(match, e.reason), e.reason
    return e


def berr(body: str, code: str, line: int | None = None, col: int | None = None,
         match: str | None = None) -> CircuitError:
    return perr(HDR + body, code, line, col, match)


def same(a: np.ndarray, b: np.ndarray, tol: float = 1e-12) -> None:
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=tol)


def lift(m: np.ndarray, qubits: tuple[int, ...], n: int) -> np.ndarray:
    """``m`` (bit i = qubits[i]) on n qubits, built index by index."""
    out = np.zeros((1 << n, 1 << n), dtype=complex)
    mask = sum(1 << q for q in qubits)
    for col in range(1 << n):
        sub_c = sum(((col >> q) & 1) << i for i, q in enumerate(qubits))
        for sub_r in range(1 << len(qubits)):
            row = (col & ~mask) | sum(((sub_r >> i) & 1) << q for i, q in enumerate(qubits))
            out[row, col] = m[sub_r, sub_c]
    return out


def unitary(ops, n: int) -> np.ndarray:
    """The product of the Gates in ``ops`` (first applied first) on n qubits."""
    u = np.eye(1 << n, dtype=complex)
    for op in ops:
        assert isinstance(op, Gate)
        u = lift(op.matrix, op.qubits, n) @ u
    return u


def kinds(ops) -> list[str]:
    return [type(op).__name__ for op in ops]


def ev(text: str, env: dict | None = None):
    v, _ = evaluate(tokenize(text), 0, env)
    return v


# ---- lexer ---------------------------------------------------------------------------------

def test_lexer_tokens_positions_and_eof():
    toks = tokenize('qubit[2] q;\n  h q[0]; // c\n"s" @noise.bit_flip')
    got = [(t.kind, t.text, t.line, t.col) for t in toks]
    assert got == [
        (KEYWORD, "qubit", 1, 1), (PUNCT, "[", 1, 6), (NUMBER, "2", 1, 7), (PUNCT, "]", 1, 8),
        (IDENT, "q", 1, 10), (PUNCT, ";", 1, 11), (IDENT, "h", 2, 3), (IDENT, "q", 2, 5),
        (PUNCT, "[", 2, 6), (NUMBER, "0", 2, 7), (PUNCT, "]", 2, 8), (PUNCT, ";", 2, 9),
        (STRING, "s", 3, 1), (ANNOTATION, "noise.bit_flip", 3, 5), (EOF, "", 3, 20)]
    # the end of file sits just past the last character of the last line
    assert (tokenize("h q;\n")[-1].line, tokenize("h q;\n")[-1].col) == (1, 5)
    assert (tokenize("")[-1].line, tokenize("")[-1].col) == (1, 1)
    toks = tokenize("a->b == c != d <= e >= f ** g ++ h && i")[:-1]
    assert [t.text for t in toks][1::2] == ["->", "==", "!=", "<=", ">=", "**", "++", "&&"]


@pytest.mark.parametrize("text, value", [
    ("1", 1.0), ("1.5", 1.5), (".5", 0.5), ("2e-3", 2e-3), ("1E+2", 100.0), ("1.", 1.0),
    ("1_000", 1000.0), ("0x1F", 31.0), ("0X_ff", 255.0), ("0b101", 5.0), ("0B1_0", 2.0),
    ("0o17", 15.0), ("1e-400", 0.0), ("4.9e-324", 4.9e-324)])
def test_lexer_numbers(text, value):
    toks = tokenize(text)
    assert [t.kind for t in toks] == [NUMBER, EOF]
    assert toks[0].text == text and toks[0].value == value


@pytest.mark.parametrize("text, match", [
    ("1__0", "separator"), ("1_", "separator"), ("1_.5", "separator"), ("1e", "exponent"),
    ("2.5e+", "exponent"), ("0x", "invalid integer literal"), ("0b12", "invalid integer literal"),
    ("0x1__2", "invalid integer literal"), ("1e309", "out of range")])
def test_lexer_bad_numbers(text, match):
    e = perr("rx(" + text + ") q;", "CIRCUIT_EXPRESSION", 1, 4)
    assert re.search(match, e.reason)


def test_lexer_comments_strings_and_unclosed():
    assert [t.text for t in tokenize("a /* x\n y */ b // z\nc")] == ["a", "b", "c", ""]
    assert tokenize("a /* x\n y */ b")[1].line == 2
    perr("h q;\n  /* never closed", "CIRCUIT_SYNTAX", 2, 3, "never closed")
    perr('include "stdgates.inc;\n', "CIRCUIT_SYNTAX", 1, 9, "never closed")
    assert tokenize(r'"a\"b"')[0].text == 'a"b'


def test_lexer_at_after_modifier_is_the_separator():
    def kinds_texts(src):
        return [(t.kind, t.text) for t in tokenize(src)[:-1]]
    assert kinds_texts("inv @s") == [(KEYWORD, "inv"), (PUNCT, "@"), (IDENT, "s")]
    assert kinds_texts("ctrl(2)@x") == [(KEYWORD, "ctrl"), (PUNCT, "("), (NUMBER, "2"),
                                        (PUNCT, ")"), (PUNCT, "@"), (IDENT, "x")]
    assert kinds_texts("pow(1/2) @x")[-2:] == [(PUNCT, "@"), (IDENT, "x")]
    assert kinds_texts("@noise.a(1) @noise.b") == [
        (ANNOTATION, "noise.a"), (PUNCT, "("), (NUMBER, "1"), (PUNCT, ")"), (ANNOTATION, "noise.b")]
    assert kinds_texts("@ x") == [(PUNCT, "@"), (IDENT, "x")]
    assert kinds_texts("pow((1)+(2))@x")[-2:] == [(PUNCT, "@"), (IDENT, "x")]
    for src in ("rx(1)@x", ")@x", "ctrl(1))@x", "(ctrl)@x", "pow(sin(1)@x"):
        assert kinds_texts(src)[-1] == (ANNOTATION, "x"), src


def test_lexer_is_linear_in_closing_parentheses():
    start = time.perf_counter()
    assert len(tokenize(")@" * 20000)) == 40001
    assert time.perf_counter() - start < 5      # 4e8 steps when each `@` walks back


def test_parse_uint_text():
    assert parse_uint_text("0") == 0
    assert parse_uint_text("1_180_591_620_717_411_303_425") == 1180591620717411303425
    assert parse_uint_text("0x_FF") == 255 and parse_uint_text("0o17") == 15
    assert parse_uint_text("9" * 5000) == 10 ** 5000 - 1     # past int()'s digit limit
    for bad in ("", "0x", "_1", "1_", "1__2", "1.5", "1e3", "0O17", "0b2", "12a"):
        assert parse_uint_text(bad) is None, bad


# ---- constant expressions -------------------------------------------------------------------

@pytest.mark.parametrize("text, value", [
    ("1/2", 0), ("7/2", 3), ("-7/2", -4), ("1.0/2", 0.5), ("2**-1", 0.5), ("-2**2", -4),
    ("(-2)**2", 4), ("2**3**2", 512), ("2**3**2 / 512", 1), ("pi/2", PI / 2), ("1 - - 1", 2),
    ("tan(pi/4) + exp(0) + ln(1) + log(1) + sqrt(4) - sin(0) - cos(0)", 3.0),
    ("-(1+2)*pi", -3 * PI), ("1/(1.0/0)", 0.0), ("0x10 + 0b1", 17), ("2**62", 2 ** 62),
    ("(-2)**63", -(2 ** 63)), ("9223372036854775807 + 1", 9.223372036854775807e18),
    ("2**63", 9.223372036854775808e18), ("9223372036854775808", 9.223372036854775808e18)])
def test_expression_values_and_types(text, value):
    v = ev(text)
    assert v == pytest.approx(value, rel=1e-15, abs=1e-15)
    assert type(v) is type(value), (text, v)


def test_expression_env_position_and_signs():
    assert ev("t / 2", {"t": 1.0}) == 0.5           # a formal parameter is a float
    assert ev("- " * 1001 + "3") == -3              # a run of signs does not nest
    toks = tokenize("1 + 2, 3")
    v, pos = evaluate(toks, 0)
    assert v == 3 and toks[pos].text == ","


def test_expression_nesting_limit():
    assert ev("(" * 256 + "1" + ")" * 256) == 1
    assert ev("sin(" * 256 + "0" + ")" * 256) == 0.0
    perr("rx(" + "(" * 257 + "1" + ")" * 257 + ") q;", "CIRCUIT_EXPRESSION", 1, 260,
         "nesting level 257")


@pytest.mark.parametrize("text, code, match", [
    ("1/0", "CIRCUIT_EXPRESSION", "integer division by zero"),
    ("1.0/0", "CIRCUIT_EXPRESSION", "not finite"),
    ("ln(0)", "CIRCUIT_EXPRESSION", "not finite"),
    ("sqrt(-1)", "CIRCUIT_EXPRESSION", "not finite"),
    ("2**100000000000", "CIRCUIT_EXPRESSION", "not finite"),
    ("exp(1000)", "CIRCUIT_EXPRESSION", "not finite"),
    ("x", "CIRCUIT_UNKNOWN_IDENTIFIER", "unknown identifier 'x'"),
    ("foo(1)", "CIRCUIT_UNKNOWN_IDENTIFIER", "unknown function 'foo'"),
    ("(1", "CIRCUIT_SYNTAX", "expected '\\)'"),
    ("sin(1 2", "CIRCUIT_SYNTAX", "after the argument of 'sin', found '2'"),
    ("*", "CIRCUIT_SYNTAX", "expected a constant expression, found '\\*'"),
    ("measure", "CIRCUIT_SYNTAX", "expected a constant expression")])
def test_expression_errors(text, code, match):
    perr(HDR + "qubit q;\nrx(" + text + ") q;\n", code, 4, None, match)


# ---- header and registers ---------------------------------------------------------------

def test_header_is_optional_and_versioned():
    assert parse("qubit[1] q;\nh q[0];\n").num_qubits == 1
    assert parse("OPENQASM 3;\nqubit q;\n").num_qubits == 1
    assert parse("OPENQASM 3.1;\nqubit q;\n").num_qubits == 1
    e = perr("OPENQASM 2.0;\nqubit[1] q;\n", "CIRCUIT_VERSION", 1, 10)
    assert "qasm3.dumps" in e.hint
    perr("OPENQASM 4;\n", "CIRCUIT_VERSION", 1, 10)
    perr('OPENQASM 3.0;\ninclude "qelib1.inc";\n', "CIRCUIT_UNSUPPORTED", 2, 9, "qelib1")
    perr("OPENQASM 3.0;\nqreg q[2];\n", "CIRCUIT_VERSION", 2, 1, "OpenQASM 2")
    perr("qubit q;\nOPENQASM 3.0;\n", "CIRCUIT_SYNTAX", 2, 1, "cannot start with 'OPENQASM'")


def test_header_order():
    """``OPENQASM`` only as the first statement; ``include`` only among the header lines,
    after it and before any other statement (docs/qasm3.md, "Statements")."""
    assert parse('include "stdgates.inc";\ninclude "stdgates.inc";\nqubit q;\n').num_qubits == 1
    perr('include "stdgates.inc";\nOPENQASM 3.0;\nqubit q;\n', "CIRCUIT_SYNTAX", 2, 1,
         "cannot start with 'OPENQASM'")
    perr('OPENQASM 3.0;\nqubit q;\ninclude "stdgates.inc";\n', "CIRCUIT_SYNTAX", 3, 1,
         "cannot start with 'include'")
    perr('OPENQASM 3.0;\nOPENQASM 3.0;\n', "CIRCUIT_SYNTAX", 2, 1, "cannot start with 'OPENQASM'")


def test_registers_flatten_in_declaration_order():
    c = qp("qubit[2] a;\nqubit[3] b;\nbit[2] x;\nbit y;\nqubit s;\nh b[0];\ncx a[1], b[2];\nx s;\n")
    assert (c.num_qubits, c.num_clbits) == (6, 3)
    assert [op.qubits for op in c.ops] == [(2,), (1, 4), (5,)]
    assert c.global_phase == 0.0 and not c.has_noise and not c.is_dynamic


@pytest.mark.parametrize("body, code, line, col", [
    ("qubit[0] q;", "CIRCUIT_REGISTER_SIZE", 3, 7),
    ("qubit[1.5] q;", "CIRCUIT_REGISTER_SIZE", 3, 7),
    ("qubit[5000] q;", "CIRCUIT_REGISTER_SIZE", 3, 7),
    ("qubit[n] q;", "CIRCUIT_REGISTER_SIZE", 3, 7),
    ("qubit[4000] a;\nqubit[97] b;", "CIRCUIT_REGISTER_SIZE", 4, 11),
    ("qubit[1] q;\nbit[1] q;", "CIRCUIT_REDECLARED", 4, 8),
    ("qubit[2 q;", "CIRCUIT_SYNTAX", 3, 9),
    ("qubit[2] measure;", "CIRCUIT_SYNTAX", 3, 10)])
def test_register_errors(body, code, line, col):
    berr(body + "\n", code, line, col)


def test_a_number_past_a_double_is_a_typed_error_everywhere():
    """A prefixed literal past a double's range reads as inf. Each place a number token
    becomes an integer refuses it with its circuit code (never an OverflowError): a register
    size is over the limit; an index, ctrl(n) or bits= is not a finite
    expression; a condition value, read exactly, does not fit."""
    huge = "0x" + "f" * 300
    berr(f"qubit[{huge}] q;\n", "CIRCUIT_REGISTER_SIZE", 3, 7, "exceeds the limit of 4096")
    berr(f"bit[{huge}] c;\n", "CIRCUIT_REGISTER_SIZE", 3, 5, "exceeds the limit of 4096")
    pre = "qubit[2] q;\nbit[2] c;\n"
    berr(pre + f"h q[{huge}];\n", "CIRCUIT_EXPRESSION", 5, 5, "not finite")
    berr(pre + f"ctrl({huge}) @ x q[0], q[1];\n", "CIRCUIT_EXPRESSION", 5, 6, "not finite")
    berr(pre + f"@noise.depolarizing(0.1, {huge}) x q[0];\n", "CIRCUIT_EXPRESSION", 5, 26,
         "not finite")
    berr(pre + f"if (c == {huge}) x q[0];\n", "CIRCUIT_CONDITION", 5, 10, "does not fit")


# ---- gate calls ---------------------------------------------------------------------------

SAMPLE = (0.3, -0.7, 1.1, 0.45)


@pytest.mark.parametrize("name", sorted(STDGATES))
def test_every_stdgate_parses_to_its_matrix(name):
    np_, nq = STDGATES[name]
    params = SAMPLE[:np_]
    call = name + (f"({', '.join(map(repr, params))})" if params else "")
    c = qp(f"qubit[3] q;\n{call} {', '.join(f'q[{2 - i}]' for i in range(nq))};\n")
    (g,) = c.ops
    assert isinstance(g, Gate) and g.name == name and g.noise == ()
    assert g.qubits == tuple(2 - i for i in range(nq))
    same(g.matrix, gate_matrix(name, params))


def test_cu_takes_three_or_four_parameters():
    four = qp("qubit[2] q;\ncu(0.3, 0.4, 0.5, 1.1) q[0], q[1];\n").ops[0]
    same(four.matrix, gate_matrix("cu", [0.3, 0.4, 0.5, 1.1]))
    assert param_range("cu") == (3, 4)
    berr("qubit[2] q;\ncu(1, 2) q[0], q[1];\n", "CIRCUIT_ARITY", 4, 1, "takes 3 to 4 parameter")
    berr("qubit[2] q;\ncu(1, 2, 3, 4, 5) q[0], q[1];\n", "CIRCUIT_ARITY", 4, 1, "3 to 4")


def test_angles_are_folded_with_integer_division():
    c = qp("qubit[1] q;\nrz(pi/2) q[0];\nu(pi/2, -pi/4, 3*pi) q[0];\nrx(1/2) q[0];\n")
    same(c.ops[0].matrix, gate_matrix("rz", [PI / 2]))
    same(c.ops[1].matrix, gate_matrix("u", [PI / 2, -PI / 4, 3 * PI]))
    same(c.ops[2].matrix, np.eye(2))              # 1/2 is the integer 0


def test_register_broadcast():
    c = qp("qubit[2] a;\nqubit[2] b;\ncx a, b;\n")
    assert [g.qubits for g in c.ops] == [(0, 2), (1, 3)]
    c = qp("qubit[1] a;\nqubit[3] b;\ncx a[0], b;\n")
    assert [g.qubits for g in c.ops] == [(0, 1), (0, 2), (0, 3)]
    c = qp("qubit[4] q;\ncx q;\nh q;\n")              # one register cut into columns
    assert [g.qubits for g in c.ops] == [(0, 2), (1, 3), (0,), (1,), (2,), (3,)]
    c = qp("qubit[3] q;\nlet pair = q[1:2];\ncx pair;\n")   # exactly the gate's width: one call
    assert [g.qubits for g in c.ops] == [(1, 2)]


@pytest.mark.parametrize("body, code, line, col, match", [
    ("qubit[2] a;\nqubit[3] b;\ncx a, b;", "CIRCUIT_ARITY", 5, 1,
     "mixes registers of size 2 and 3"),
    ("qubit[3] q;\ncx q;", "CIRCUIT_ARITY", 4, 1, "acts on 2 qubit\\(s\\), got 3"),
    ("qubit[2] a;\nqubit[1] b;\nccx a, b;", "CIRCUIT_ARITY", 5, 1, "got 2 operands"),
    ("qubit[2] q;\ncx q[0], q[0];", "CIRCUIT_DUPLICATE_QUBIT", 4, 1, "names qubit 0 twice"),
    ("qubit[2] q;\ncx q[0], q;", "CIRCUIT_DUPLICATE_QUBIT", 4, 1, "qubit 0"),
    ("qubit[1] q;\nfoo q[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 1, "unknown gate 'foo'"),
    ("qubit[1] q;\nh r[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 3, "unknown register 'r'"),
    ("qubit[1] q;\nbit[1] c;\nh c[0];", "CIRCUIT_SYNTAX", 5, 3, "is a classical bit register"),
    ("qubit[1] q;\nbit[1] c;\nc = 1;", "CIRCUIT_UNSUPPORTED", 5, 1,
     "cannot start with the register"),
    ("qubit[1] q;\nrz q[0];", "CIRCUIT_ARITY", 4, 1, "takes 1 parameter"),
    ("qubit[2] q;\ncx q[0];", "CIRCUIT_ARITY", 4, 1, "acts on 2 qubit"),
    ("qubit[1] q;\nh q[0]\nx q[0];", "CIRCUIT_SYNTAX", 4, 7,
     "expected ';' to end the 'h' gate call, found 'x'"),
    ("qubit[1] q;\nh q[0]", "CIRCUIT_SYNTAX", 4, 7, "found end of file"),
    ("qubit[1] q;\n} h q;", "CIRCUIT_SYNTAX", 4, 1, "cannot start with '}'")])
def test_gate_call_errors(body, code, line, col, match):
    berr(body + "\n", code, line, col, match)


def test_filename_in_the_location():
    e = perr(HDR + "qubit[4] q;\n  cx q[7], q[1];\n", "CIRCUIT_INDEX_RANGE", 4, 8,
             r"index 7 is out of range for 'q' \(size 4; valid 0\.\.3", filename="bad.qasm")
    assert e.loc == "bad.qasm:4:8"


# ---- measure / reset / barrier ----------------------------------------------------------

def test_measure_forms():
    c = qp("qubit[2] q;\nbit[2] c;\nmeasure q -> c;\nc[1] = measure q[1];\nc = measure q;\n")
    assert kinds(c.ops) == ["Measure"] * 5
    assert [(m.qubit, m.clbit) for m in c.ops] == [(0, 0), (1, 1), (1, 1), (0, 0), (1, 1)]
    assert c.is_dynamic                                 # q[1] measured again


@pytest.mark.parametrize("body, code, line, col, match", [
    ("measure q -> c[0];", "CIRCUIT_ARITY", 5, 1, "2 qubit\\(s\\) but 1 classical bit"),
    ("c[0] = measure q;", "CIRCUIT_ARITY", 5, 1, "assignment-measure"),
    ("measure q[0];", "CIRCUIT_MEASURE", 5, 13, "without a '-> c' target"),
    ("measure q -> c[0], c[0];", "CIRCUIT_MEASURE", 5, 1, "writes classical bit 0 twice"),
    ("measure q[0], q[0] -> c;", "CIRCUIT_DUPLICATE_QUBIT", 5, 1, "names qubit 0 twice"),
    ("c = measure;", "CIRCUIT_SYNTAX", 5, 12, "expected a qubit register name"),
    ("reset q[0], q[0];", "CIRCUIT_DUPLICATE_QUBIT", 5, 1, "the reset statement"),
    ("barrier q[1], q;", "CIRCUIT_DUPLICATE_QUBIT", 5, 1, "the barrier statement")])
def test_measure_reset_barrier_errors(body, code, line, col, match):
    berr("qubit[2] q;\nbit[2] c;\n" + body + "\n", code, line, col, match)


def test_reset_and_barrier():
    c = qp("qubit[2] q;\nreset q[0];\nreset q;\nbarrier q;\nbarrier q[1];\n")
    assert c.ops == (Reset(0), Reset(0), Reset(1), Barrier((0, 1)), Barrier((1,)))
    assert c.is_dynamic
    c = qp("qubit[2] a;\nbarrier;\nqubit[1] b;\n")    # every qubit declared so far
    assert c.ops == (Barrier((0, 1)),)


def test_readout_noise_on_measures():
    c = qp("qubit[2] q;\nbit[2] c;\n@noise.bit_flip(0.05) measure q[0] -> c[0];\n"
           "c[1] = measure q[1];\n")
    m0, m1 = c.ops
    assert isinstance(m0, Measure) and m0.noise[0].name == "bit_flip"
    assert m0.noise[0].loc == "<string>:5:1" and m1.noise == ()
    # a channel on a measure of two qubits spans both: an identity gate carries it
    c = qp("qubit[2] q;\nbit[2] c;\n@noise.depolarizing(0.1, 2) c = measure q;\n")
    g, *ms = c.ops
    assert isinstance(g, Gate) and g.name == "id" and g.qubits == (0, 1)
    same(g.matrix, np.eye(4))
    assert [n.name for n in g.noise] == ["depolarizing"]
    assert [(m.qubit, m.clbit, m.noise) for m in ms] == [(0, 0, ()), (1, 1, ())]
    assert not c.is_dynamic
    validate(c)
    # a 1-qubit channel on a whole-register measure is refused, at the annotation
    berr("qubit[4] q;\nbit[4] c;\n@noise.bit_flip(0.1) measure q -> c;\n", "CIRCUIT_NOISE", 5, 1,
         "spans 1 qubit\\(s\\) but decorates an op acting on 4")
    berr("qubit[2] q;\nbit[2] c;\n@noise.bit_flip(1.5) measure q -> c;\n", "CIRCUIT_NOISE", 5, 1)


def test_two_qubit_kraus_readout_keeps_operand_order():
    flip_q0 = ("[[[0,0],[1,0],[0,0],[0,0]], [[1,0],[0,0],[0,0],[0,0]], "
               "[[0,0],[0,0],[0,0],[1,0]], [[0,0],[0,0],[1,0],[0,0]]]")
    c = qp(f"qubit[2] q;\nbit[2] c;\n@noise.kraus(krauses=[{flip_q0}]) measure q -> c;\n")
    (k,) = c.ops[0].noise[0].args["krauses"]
    same(k, np.kron(I2, X))                          # nested rows: row-major, bit 0 = q[0]
    validate(c)


# ---- let aliases and index forms --------------------------------------------------------

def test_aliases_ranges_and_sets():
    c = qp("qubit[5] q;\nqubit[2] r;\nlet a = q[1:2];\nlet b = q[3] ++ r;\n"
           "cx a[0], a[1];\nh b;\nx q[0:2:4];\ny q[4:-1:2];\nz q[-1];\ns q[{0, 3}];\nt q[3/2];\n")
    qs = [g.qubits for g in c.ops]
    assert qs == [(1, 2), (3,), (5,), (6,), (0,), (2,), (4,), (4,), (3,), (2,), (4,), (0,), (3,),
                  (1,)]
    c = qp("qubit[2] q;\nbit[4] c;\nlet lo = c[0:1];\nlo = measure q;\n")
    assert [(m.qubit, m.clbit) for m in c.ops] == [(0, 0), (1, 1)]
    c = qp("qubit[2] q;\nqubit[1] r;\nbarrier q, r;\nh q;\n")     # a list leaves q as it is
    assert [op.qubits for op in c.ops] == [(0, 1, 2), (0,), (1,)]


@pytest.mark.parametrize("body, code, line, col, match", [
    ("h q[4];", "CIRCUIT_INDEX_RANGE", 4, 5, "index 4 is out of range"),
    ("h q[-5];", "CIRCUIT_INDEX_RANGE", 4, 5, "-4..-1 from the end"),
    ("h q[0:0:2];", "CIRCUIT_INDEX_RANGE", 4, 7, "step"),
    ("h q[2:0];", "CIRCUIT_INDEX_RANGE", 4, 5, "selects nothing"),
    ("h q[0:9];", "CIRCUIT_INDEX_RANGE", 4, 7, "range bound 9"),
    ("h q[1.5];", "CIRCUIT_INDEX_RANGE", 4, 5, "must be an integer"),
    ("h q[];", "CIRCUIT_SYNTAX", 4, 5, "expected an index"),
    ("h q[{0, 9}];", "CIRCUIT_INDEX_RANGE", 4, 9, "index 9"),
    ("let h = q;", "CIRCUIT_REDECLARED", 4, 5, "gate name"),
    ("let q = q;", "CIRCUIT_REDECLARED", 4, 5, "already a register"),
    ("let a = r;", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 9, "unknown register 'r'"),
    ("bit[1] c;\nlet a = q ++ c;", "CIRCUIT_SYNTAX", 5, 14, "mixes qubits and classical bits"),
    ("qubit[4000] r;\nlet a = r ++ q ++ r;", "CIRCUIT_REGISTER_SIZE", 5, 19, "more than 4096")])
def test_index_and_alias_errors(body, code, line, col, match):
    berr("qubit[4] q;\n" + body + "\n", code, line, col, match)


# ---- if / else ---------------------------------------------------------------------------

def test_conditions_encode_as_the_ir_documents():
    pre = "qubit[3] q;\nbit[3] c;\n"
    cond = lambda text: qp(pre + f"if ({text}) x q[0];\n").ops[0].cond   # noqa: E731
    assert cond("c[0]") == Condition("==", (0,), 1)
    assert cond("!c[1]") == Condition("==", (1,), 0)
    assert cond("c") == Condition("!=", (0, 1, 2), 0)
    assert cond("!c") == Condition("==", (0, 1, 2), 0)
    assert cond("c == 2") == Condition("==", (0, 1, 2), 2)
    assert cond("c[1] != 0") == Condition("!=", (1,), 0)
    assert cond("c[0:1] == 3") == Condition("==", (0, 1), 3)
    assert cond("c[{2, 0}] == 0b01") == Condition("==", (2, 0), 1)
    for rel in ("==", "!=", "<", "<=", ">", ">="):
        assert cond(f"c {rel} 1") == Condition(rel, (0, 1, 2), 1)
    c = qp("qubit[1] q;\nbit[2] a;\nbit[3] b;\nif (b[1]) x q[0];\n")
    assert c.ops[0].cond == Condition("==", (3,), 1) and c.num_clbits == 5


def test_wide_condition_value_is_exact():
    c = qp("qubit[1] q;\nbit[70] c;\nif (c == 1180591620717411303423) x q[0];\n")
    assert c.ops[0].cond.value == (1 << 70) - 1 and len(c.ops[0].cond.bits) == 70
    c = qp("qubit[1] q;\nbit[60] c;\nif (c == 0x0800_0000_0000_0001) x q[0];\n")
    assert c.ops[0].cond.value == (1 << 59) + 1


def test_if_else_nesting_and_chains():
    pre = "qubit[3] q;\nbit[3] c;\n"
    (node,) = qp(pre + "if (c[0]) x q[1]; else z q[1];\n").ops
    assert isinstance(node, IfElse)
    assert [g.name for g in node.then_ops] == ["x"] and [g.name for g in node.else_ops] == ["z"]
    (node,) = qp(pre + "if (c[0]) { if (c[1]) x q[2]; }\n").ops
    (inner,) = node.then_ops
    assert inner.cond == Condition("==", (1,), 1) and inner.else_ops == ()
    (node,) = qp(pre + "if (c[0]) x q[0]; else if (c[1]) x q[1]; else { y q[2]; z q[2]; }\n").ops
    (elif_,) = node.else_ops
    assert isinstance(elif_, IfElse) and elif_.cond.bits == (1,)
    assert [g.name for g in elif_.else_ops] == ["y", "z"]
    (node,) = qp(pre + "if (c[0]) if (c[1]) x q[0]; else y q[0];\n").ops   # else binds inner
    assert node.else_ops == () and len(node.then_ops[0].else_ops) == 1
    body = qp(pre + "if (c == 1) { measure q[0] -> c[0]; reset q[1]; barrier q; "
              "@noise.bit_flip(0.1) x q[2]; }\n").ops[0].then_ops
    assert kinds(body) == ["Measure", "Reset", "Barrier", "Gate"] and body[3].noise


def test_if_nesting_limit_and_long_else_if_chain():
    pre = "qubit[1] q;\nbit[1] c;\n"
    node = qp(pre + "if (c[0]) " * 256 + "x q[0];\n").ops[0]
    depth = 0
    while isinstance(node, IfElse):
        node, depth = node.then_ops[0], depth + 1
    assert depth == 256
    berr(pre + "if (c[0]) " * 257 + "x q[0];\n", "CIRCUIT_UNSUPPORTED", 5, 2561, "nested 257 deep")
    chain = qp(pre + "if (c[0]) x q[0]; " + "else if (c[0]) x q[0]; " * 400 + "\n").ops[0]
    n = 0
    while chain.else_ops:
        chain, n = chain.else_ops[0], n + 1
    assert n == 400


@pytest.mark.parametrize("body, code, line, col, match", [
    ("if (q) x q[0];", "CIRCUIT_CONDITION", 5, 5, "qubit register"),
    ("if (!c == 1) x q[0];", "CIRCUIT_CONDITION", 5, 6, "cannot be combined"),
    ("if (c == 8) x q[0];", "CIRCUIT_CONDITION", 5, 10,
     "does not fit register 'c' \\(3 bits, maximum 7\\)"),
    ("if (c[0] == 2) x q[0];", "CIRCUIT_CONDITION", 5, 13, "single bit"),
    ("if (c[0:1] == 4) x q[0];", "CIRCUIT_CONDITION", 5, 15, "the selected bits of 'c'"),
    ("if (c == -1) x q[0];", "CIRCUIT_CONDITION", 5, 10, "non-negative"),
    ("if (c == 1.5) x q[0];", "CIRCUIT_CONDITION", 5, 10, "must be an integer"),
    ("if (c == true) x q[0];", "CIRCUIT_CONDITION", 5, 10, "compare against 1 or 0"),
    ("if (c[0] && c[1]) x q[0];", "CIRCUIT_UNSUPPORTED", 5, 10, "'&&'"),
    ("if (d) x q[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 5, 5, "unknown register 'd'"),
    ("if (c[{0, 0}]) x q[0];", "CIRCUIT_CONDITION", 5, 5, "lists classical bit 0 twice"),
    ("if (1) x q[0];", "CIRCUIT_CONDITION", 5, 5, "expected a classical bit register"),
    ("if (c[0]) { qubit[1] r; }", "CIRCUIT_UNSUPPORTED", 5, 13, "declaration"),
    ("if (c[0]) { gate g a { x a; } }", "CIRCUIT_UNSUPPORTED", 5, 13, "`gate` declaration"),
    ("if (c[0]) let a = q;", "CIRCUIT_UNSUPPORTED", 5, 11, "`let` declaration"),
    ("if (c[0]) { x q[0];", "CIRCUIT_SYNTAX", 5, 11, "never closed"),
    ("else x q[0];", "CIRCUIT_SYNTAX", 5, 1, "'else' without a preceding 'if'")])
def test_if_errors(body, code, line, col, match):
    berr("qubit[2] q;\nbit[3] c;\n" + body + "\n", code, line, col, match)


# ---- gphase and gate modifiers ----------------------------------------------------------

def test_gphase_is_the_global_phase():
    c = qp("qubit[1] q;\nbit[1] c;\ngphase(0.5);\ngphase(pi);\ninv @ gphase(0.25);\n"
           "pow(2) @ gphase(0.1);\nif (c[0]) gphase(7);\n")
    # reduced to [-π, π] as it accumulates: 3.59 is -2.69
    assert c.global_phase == pytest.approx(0.5 + PI - 0.25 + 0.2 - 2 * PI, abs=1e-14)
    assert len(c.ops) == 1 and c.ops[0].then_ops == ()
    (g,) = qp("qubit[1] q;\nctrl @ gphase(0.7) q[0];\n").ops     # a phase on the control
    assert g.name == "p" and g.qubits == (0,)
    same(g.matrix, gate_matrix("p", [0.7]))
    (g,) = qp("qubit[2] q;\nnegctrl(2) @ gphase(0.7) q[0], q[1];\n").ops
    same(g.matrix, np.diag([np.exp(0.7j), 1, 1, 1]))
    berr("qubit[1] q;\ngphase(0.1) q[0];\n", "CIRCUIT_SYNTAX", 4, 13, "no qubit operands")
    berr("qubit[1] q;\ninv @ gphase(0.1) q[0];\n", "CIRCUIT_ARITY", 4, 7, "no qubit operands")
    berr("qubit[1] q;\n@noise.bit_flip(0.1) gphase(0.1);\n", "CIRCUIT_NOISE", 4, 22,
         "found 'gphase'")
    berr("qubit[1] q;\n@noise.bit_flip(0.1) inv @ gphase(0.1);\n", "CIRCUIT_NOISE", 4, 28,
         "acts on no qubit")


def one_gate(body: str, nq: int = 3) -> Gate:
    (g,) = qp(f"qubit[{nq}] q;\n" + body + "\n").ops
    return g


def test_ctrl_keeps_stdgate_names():
    for call, name, params in [
            ("ctrl @ x q[0], q[1];", "cx", []), ("ctrl(2) @ x q[0], q[1], q[2];", "ccx", []),
            ("ctrl @ ctrl @ x q[0], q[1], q[2];", "ccx", []), ("ctrl @ h q[0], q[1];", "ch", []),
            ("ctrl @ swap q[0], q[1], q[2];", "cswap", []),
            ("ctrl @ rz(0.3) q[0], q[1];", "crz", [0.3]),
            ("ctrl @ u(1, 2, 3) q[0], q[1];", "cu", [1, 2, 3]),
            ("ctrl @ inv @ rz(0.3) q[0], q[1];", "crz", [-0.3]),
            ("ctrl @ u1(0.4) q[0], q[1];", "cp", [0.4])]:
        g = one_gate(call)
        assert g.name == name, call
        same(g.matrix, gate_matrix(name, params))
    g = one_gate("ctrl @ x q[2], q[0];")
    assert g.qubits == (2, 0)                        # controls first: the low matrix bits
    g = one_gate("ctrl(2) @ h q[0], q[1], q[2];")    # no stdgate: a dense matrix
    assert g.name == "ctrl(2) @ h"
    same(g.matrix, controlled(H, 2))
    g = one_gate("negctrl @ x q[0], q[1];")
    assert g.name == "negctrl @ x"
    same(g.matrix, controlled(X, 1, [True]))
    g = one_gate("ctrl @ negctrl @ x q[0], q[1], q[2];")
    same(g.matrix, controlled(controlled(X, 1, [True]), 1))
    gs = qp("qubit[1] a;\nqubit[2] r;\nctrl @ x a[0], r;\n").ops   # modifiers broadcast too
    assert [(g.name, g.qubits) for g in gs] == [("cx", (0, 1)), ("cx", (0, 2))]
    assert one_gate("ctrl@x q[0], q[1];").name == "cx"


def test_inv_is_exact_and_named():
    cu4 = "inv @ cu(0.3, 0.4, 0.5, 0.6) q[0], q[1];"
    for call, name, params in [("inv @ s q[0];", "sdg", []), ("inv @ sdg q[0];", "s", []),
                               ("inv @ t q[0];", "tdg", []), ("inv @sx q[0];", "sxdg", []),
                               ("inv @ h q[0];", "h", []), ("inv @ rz(0.3) q[0];", "rz", [-0.3]),
                               ("inv @ inv @ ry(0.3) q[0];", "ry", [0.3]),
                               ("inv @ u(0.3, 0.4, 0.5) q[0];", "u", [-0.3, -0.5, -0.4]),
                               ("inv @ u2(0.4, 0.5) q[0];", "u2", [-0.5 - PI, -0.4 + PI]),
                               (cu4, "cu", [-0.3, -0.5, -0.4, -0.6])]:
        g = one_gate(call)
        assert g.name == name, call
        same(g.matrix, gate_matrix(name, params))
    for call, base, params in [("inv @ u2(0.4, 0.5) q[0];", "u2", [0.4, 0.5]),
                               (cu4, "cu", [0.3, 0.4, 0.5, 0.6]),
                               ("inv @ ecr q[0], q[1];", "ecr", [])]:
        same(one_gate(call).matrix, adjoint(gate_matrix(base, params)))
    g = one_gate("inv @ ctrl @ h q[0], q[1];")
    assert g.name == "ch"
    g = one_gate("inv @ ctrl(2) @ sx q[0], q[1], q[2];")
    same(g.matrix, adjoint(controlled(SX, 2)))


def test_pow_follows_qiskit_gate_power():
    g = one_gate("pow(0.5) @ x q[0];")               # the principal root of x is sx
    assert g.name == "pow(0.5) @ x"
    same(g.matrix, SX)
    same(one_gate("pow(2) @ x q[0];").matrix, np.eye(2))
    # rx, ry, rz, p and cp scale the angle for any k: not the principal root
    g = one_gate("pow(0.5) @ p(3*pi) q[0];")
    assert g.name == "p"
    same(g.matrix, gate_matrix("p", [1.5 * PI]))
    assert not np.allclose(g.matrix, power(gate_matrix("p", [3 * PI]), 0.5))
    g = one_gate("pow(2) @ rz(0.3) q[0];")
    assert g.name == "rz"
    same(g.matrix, gate_matrix("rz", [0.6]))
    g = one_gate("pow(0.25) @ rx(5) q[0];")
    same(g.matrix, gate_matrix("rx", [1.25]))
    # z, s, sdg, t, tdg become p(k * angle)
    for base, angle in [("z", PI), ("s", PI / 2), ("sdg", -PI / 2), ("t", PI / 4),
                        ("tdg", -PI / 4)]:
        g = one_gate(f"pow(3.5) @ {base} q[0];")
        assert g.name == "p"
        same(g.matrix, gate_matrix("p", [3.5 * angle]))
    # u1, crx, cry, crz take the principal power: pow(0.5) @ u1(3*pi) is p(pi/2)
    g = one_gate("pow(0.5) @ u1(3*pi) q[0];")
    same(g.matrix, gate_matrix("p", [PI / 2]))
    same(one_gate("pow(0.5) @ crz(5) q[0], q[1];").matrix, power(gate_matrix("crz", [5]), 0.5))
    # integer k on an angle-scaled gate scales the angle
    same(one_gate("pow(3) @ crx(1.2) q[0], q[1];").matrix, gate_matrix("crx", [3.6]))
    # the decision follows Qiskit's name for the gate: ctrl @ p is cp (scaled), ctrl @ u1 is
    # cu1 (principal power), although both are the stdgate cp
    same(one_gate("pow(0.5) @ ctrl @ p(4) q[0], q[1];").matrix, gate_matrix("cp", [2]))
    same(one_gate("pow(0.5) @ ctrl @ u1(4) q[0], q[1];").matrix, power(gate_matrix("cp", [4]), 0.5))
    # pow(2) @ ctrl @ u1 is a Qiskit "unitary": an outer pow(0.5) takes the principal root
    same(one_gate("pow(0.5) @ pow(2) @ ctrl @ u1(2) q[0], q[1];").matrix,
         power(gate_matrix("cp", [4]), 0.5))
    same(one_gate("pow(0.5) @ pow(2) @ ctrl @ p(2) q[0], q[1];").matrix, gate_matrix("cp", [2]))
    same(one_gate("pow(1/2) @ x q[0];").matrix, np.eye(2))    # 1/2 is 0


@pytest.mark.parametrize("body, code, line, col, match", [
    ("ctrl(11) @ x q[0], q[1];", "CIRCUIT_UNSUPPORTED", 4, 6, "limited to 10"),
    ("ctrl(0) @ x q[0], q[1];", "CIRCUIT_ARITY", 4, 6, "between 1 and 10, got 0"),
    ("ctrl(1.5) @ x q[0], q[1];", "CIRCUIT_ARITY", 4, 6, "got 1.5"),
    ("ctrl(8) @ ccx q[0], q[1];", "CIRCUIT_UNSUPPORTED", 4, 1, "would act on 11 qubits"),
    ("ctrl x q[0], q[1];", "CIRCUIT_SYNTAX", 4, 6, "expected '@' after the gate modifier 'ctrl'"),
    ("ctrl @ x q[0];", "CIRCUIT_ARITY", 4, 8, "'ctrl @ x' acts on 2 qubit\\(s\\), got 1"),
    ("ctrl @ foo q[0], q[1];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 8, "unknown gate 'foo'"),
    ("pow(2) @ rx(1e308) q[0];", "CIRCUIT_EXPRESSION", 4, 1, "overflows"),
    ("@ x q[0];", "CIRCUIT_SYNTAX", 4, 1, "must follow a gate modifier"),
    ("inv @ rz q[0];", "CIRCUIT_ARITY", 4, 7, "takes 1 parameter"),
    ('inv @ "s" q[0];', "CIRCUIT_SYNTAX", 4, 7, 'expected a gate name .* found "s"'),
    ("ctrl @ @x q[0], q[1];", "CIRCUIT_SYNTAX", 4, 8, "found '@x'"),
    ("gate g a { inv @ \"s\" a; }\ng q[0];", "CIRCUIT_SYNTAX", 4, 18, "expected a gate name")])
def test_modifier_errors(body, code, line, col, match):
    berr("qubit[2] q;\n" + body + "\n", code, line, col, match)


# ---- custom gates -----------------------------------------------------------------------

def test_custom_gate_is_inlined():
    c = qp("gate bell a, b { h a; cx a, b; }\nqubit[2] q;\nbell q[1], q[0];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("h", (1,)), ("cx", (1, 0))]
    same(c.ops[1].matrix, gate_matrix("cx", []))
    c = qp("gate bell a, b { h a; cx a, b; }\ngate ent3 a, b, c { bell a, b; cx b, c; }\n"
           "qubit[3] q;\nent3 q[0], q[1], q[2];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("h", (0,)), ("cx", (0, 1)), ("cx", (1, 2))]
    c = qp("gate inner(t) q { rz(t) q; }\ngate outer(t) a, b { inner(t) a; inner(2 * t) b; }\n"
           "qubit[2] q;\nouter(0.5) q[0], q[1];\n")
    same(c.ops[0].matrix, gate_matrix("rz", [0.5]))
    same(c.ops[1].matrix, gate_matrix("rz", [1.0]))
    c = qp("gate g(t) q { rx(t / 2) q; ry(2 * t) q; barrier q; }\nqubit[1] q;\ng(1) q[0];\n")
    same(c.ops[0].matrix, gate_matrix("rx", [0.5]))   # a formal parameter is a float
    same(c.ops[1].matrix, gate_matrix("ry", [2.0]))
    c = qp("gate flip q { x q; }\ngate pair a, b { flip a; flip b; }\nqubit[2] q;\nflip q;\n"
           "pair q[0], q[1];\n")
    assert [g.qubits for g in c.ops] == [(0,), (1,), (0,), (1,)]
    c = qp("gate flip q { x q; }\nqubit[2] q;\nbit[2] c;\nc[0] = measure q[0];\n"
           "if (c[0]) flip q[1];\n")
    assert [(g.name, g.qubits) for g in c.ops[1].then_ops] == [("x", (1,))] and c.is_dynamic


def test_global_phase_sums_never_overflow():
    """gphase(1e308) twice: a phase in [-π, π] whose e^{iγ} is e^{i·1e308} squared, at top
    level, through an inlined body, and composed under a control."""
    want = complex(np.exp(1e308j)) ** 2
    for body in ("gphase(1e308);\ngphase(1e308);\n",
                 "gate ph a { gphase(1e308); gphase(1e308); x a; }\nph q[0];\n",
                 "pow(1) @ gphase(1e308);\ninv @ gphase(-1e308);\n"):
        c = qp("qubit[2] q;\n" + body)
        assert math.isfinite(c.global_phase) and abs(c.global_phase) <= PI, body
        assert np.exp(1j * c.global_phase) == pytest.approx(want, abs=1e-12), body
    (g,) = qp("gate ph a { gphase(1e308); gphase(1e308); }\nqubit[2] q;\n"
              "ctrl @ ph q[0], q[1];\n").ops
    assert np.isfinite(g.matrix).all()
    same(g.matrix, np.diag([1, want, 1, want]))


@pytest.mark.parametrize("stmt, shown, line, col", [
    ("U(0, 1e308, 1e308) q[0];", "gate 'U(0, 1e+308, 1e+308)'", 4, 1),
    ("u3(0, -1e308, -1e308) q[0];", "gate 'u3(", 4, 1),
    ("u2(1e308, 1e308) q[0];", "gate 'u2(", 4, 1),
    ("cu(0, 1e308, 1e308) q[0], q[1];", "gate 'cu(", 4, 1),
    ("inv @ U(0, 1e308, 1e308) q[0];", "'inv @ U': gate 'U(", 4, 7),
    ("ctrl @ U(0, 1e308, 1e308) q[0], q[1];", "'ctrl @ U': gate 'cu(", 4, 8),
    ("ctrl @ inv @ u2(1e308, 1e308) q[0], q[1];", "'ctrl @ inv @ u2': gate 'u2(", 4, 14),
    ("gate g a { U(0, 1e308, 1e308) a; }\ng q[0];", "gate 'U(", 4, 12),
    ("gate g a { U(0, 1e308, 1e308) a; }\nctrl @ g q[0], q[1];", "gate 'U(", 4, 12),
])
def test_a_gate_whose_matrix_is_not_finite_is_refused(stmt: str, shown: str, line: int,
                                                      col: int):
    """Finite angles whose sum overflows give e^{i·inf}: refused at the gate's name, never
    built into a NaN matrix."""
    e = perr(HDR + "qubit[2] q;\n" + stmt + "\n", "CIRCUIT_EXPRESSION", line, col,
             match="not a finite number")
    assert shown in e.reason, e.reason


def test_pow_of_a_huge_integer_keeps_a_gate_of_finite_order_exact():
    (g, h) = qp("qubit[1] q;\npow(1000000000000000) @ h q[0];\n"
                "pow(1000000000000001) @ h q[0];\n").ops
    same(g.matrix, I2)
    same(h.matrix, H)
    for name in ("z", "s", "sdg", "t", "tdg"):       # orders 2, 4 and 8 divide 10^15
        g, up, down = qp(f"qubit[1] q;\npow(1000000000000000) @ {name} q[0];\n"
                         f"pow(1000000000000001) @ {name} q[0];\n"
                         f"pow(-1000000000000001) @ {name} q[0];\n").ops
        same(g.matrix, I2)
        same(up.matrix, gate_matrix(name, []))
        same(down.matrix, adjoint(gate_matrix(name, [])))


def test_repeated_modified_calls_share_one_matrix():
    a, b, c, d = qp("qubit[4] q;\nctrl(3) @ x q;\nctrl(3) @ x q[3], q[2], q[1], q[0];\n"
                    "ctrl(3) @ y q;\nnegctrl(3) @ x q;\n").ops
    assert np.shares_memory(a.matrix, b.matrix)
    same(a.matrix, controlled(X, 3))
    same(c.matrix, controlled(gate_matrix("y", []), 3))
    same(d.matrix, controlled(X, 3, [True] * 3))
    # a name keeps the gate it names at the call: the built-in, then its redefinition
    a, b = qp("qubit[3] q;\nctrl @ ecr q[0], q[1], q[2];\ngate ecr a, b { cx a, b; }\n"
              "ctrl @ ecr q[0], q[1], q[2];\n").ops
    same(a.matrix, controlled(gate_matrix("ecr", []), 1))
    same(b.matrix, controlled(gate_matrix("cx", []), 1))


def test_one_large_angle_is_a_finite_phase():
    (g,) = qp("qubit[2] q;\ncu(0, 0, 0, 1e308) q[0], q[1];\n").ops
    assert np.isfinite(g.matrix).all()


def test_custom_gate_global_phase_and_controls():
    c = qp("gate ph(t) a { gphase(t); x a; }\nqubit[2] q;\nbit[1] c;\nph(0.4) q[0];\n"
           "if (c[0]) ph(9) q[1];\n")
    assert c.global_phase == pytest.approx(0.4)
    (g,) = qp("gate ph(t) a { gphase(t); }\nqubit[2] q;\nctrl @ ph(0.4) q[0], q[1];\n").ops
    assert g.name == "ctrl @ ph" and g.qubits == (0, 1)
    same(g.matrix, np.diag([1, np.exp(0.4j), 1, np.exp(0.4j)]))   # p(0.4) on the control


def test_modified_custom_gate_is_one_composed_gate():
    src = "gate bell a, b { h a; cx a, b; }\nqubit[3] q;\n"
    bell = unitary([Gate("h", (0,), H), Gate("cx", (0, 1), gate_matrix("cx", []))], 2)
    (g,) = qp(src + "ctrl @ bell q[2], q[0], q[1];\n").ops
    assert g.name == "ctrl @ bell" and g.qubits == (2, 0, 1)
    same(g.matrix, controlled(bell, 1))
    same(qp(src + "inv @ bell q[0], q[1];\n").ops[0].matrix, adjoint(bell))
    same(qp(src + "pow(2) @ bell q[0], q[1];\n").ops[0].matrix, bell @ bell)
    # a body using modifiers and nested custom gates composes like its expansion
    src = ("gate r(t) a { rz(t) a; }\ngate g(t) a, b, c { ctrl @ r(t) a, c; h b; r(2 * t) b; "
           "cx b, a; }\nqubit[3] q;\n")
    inlined = qp(src + "g(0.3) q[0], q[1], q[2];\n").ops
    (composed,) = qp(src + "inv @ inv @ g(0.3) q[0], q[1], q[2];\n").ops
    same(composed.matrix, unitary(inlined, 3))


def test_noise_on_a_custom_gate_call_spans_the_call():
    c = qp("gate bell a, b { h a; cx a, b; }\nqubit[2] q;\n"
           "@noise.depolarizing(0.1, bits=2) bell q[0], q[1];\n")
    (g,) = c.ops
    assert g.name == "bell" and g.qubits == (0, 1) and g.noise[0].name == "depolarizing"
    same(g.matrix, unitary([Gate("h", (0,), H), Gate("cx", (0, 1), gate_matrix("cx", []))], 2))
    validate(c, for_counts=False)


def test_large_expansion_is_composed_not_inlined():
    defs = "gate g0 a { h a; }\n" + "".join(f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}\n"
                                            for i in range(1, 16))
    (g,) = qp(defs + "qubit[1] q;\ng15 q[0];\n").ops     # 2^15 gates > 2^14: one Gate
    assert g.name == "g15"
    same(g.matrix, np.eye(2), 1e-9)
    assert len(qp(defs + "qubit[1] q;\ng13 q[0];\n").ops) == 1 << 13


def test_nested_bodies_without_gates_count_towards_the_expansion():
    defs = "gate g0 a { }\n" + "".join(f"gate g{i} a {{ g{i - 1} a; g{i - 1} a; }}\n"
                                      for i in range(1, 21))
    (g,) = qp(defs + "qubit[1] q;\ng20 q[0];\n").ops     # 2^20 empty bodies: composed
    assert g.name == "g20"
    same(g.matrix, I2)
    assert qp(defs + "qubit[1] q;\ng3 q[0];\n").ops == ()


def test_a_gate_too_large_to_inline_is_walked_once(monkeypatch: pytest.MonkeyPatch):
    walks: list[str] = []
    real = parser_mod._Parser.walk_body

    def counting(self, g, *args) -> None:
        walks.append(g.name)
        real(self, g, *args)

    monkeypatch.setattr(parser_mod._Parser, "walk_body", counting)
    monkeypatch.setattr(parser_mod, "MAX_INLINE_EXPANSION", 4)
    c = qp("gate g a { h a; h a; h a; h a; h a; }\nqubit[8] q;\ng q;\ng q;\n")
    assert [op.name for op in c.ops] == ["g"] * 16
    assert walks == ["g", "g"]                      # the inlining that stops, the composition


@pytest.mark.parametrize("stmt, col", [
    ("h q;", 1), ("reset q;", 1), ("c = measure q;", 1), ("if (c[0]) { h q; }", 13),
    ("two q[0:1];", 1), ("ctrl @ x q[0], q[1:3];", 8)])
def test_the_operations_of_a_circuit_are_bounded(monkeypatch: pytest.MonkeyPatch, stmt: str,
                                                 col: int):
    assert parser_mod.MAX_CIRCUIT_OPS == 1 << 22
    monkeypatch.setattr(parser_mod, "MAX_CIRCUIT_OPS", 10)
    head = HDR + "qubit[4] q;\nbit[4] c;\ngate two a { h a; x a; }\n"
    assert len(parse(head + "h q;\nh q;\nh q[0:1];\n").ops) == 10
    with pytest.raises(ResourceError) as ei:
        parse(head + "h q;\nh q;\n" + stmt + "\n")
    assert ei.value.code == "RESOURCE_LIMIT" and ei.value.loc == f"<string>:8:{col}"


def test_gate_expansion_depth_limit():
    defs = "gate g0 a { x a; }\n" + "".join(f"gate g{i} a {{ g{i - 1} a; }}\n"
                                            for i in range(1, 65))
    (g,) = qp(defs + "qubit[1] q;\ng63 q[0];\n").ops     # 64 nested definitions
    assert g.name == "x"
    # the 65th expansion fails at the call that opens it: `g0 a;` in g1's body (line 4)
    berr(defs + "qubit[1] q;\ng64 q[0];\n", "CIRCUIT_GATE_DEFINITION", 4, 13, "more than 64 deep")
    berr(defs + "qubit[1] q;\ninv @ g64 q[0];\n", "CIRCUIT_GATE_DEFINITION", 4, 13, "64 deep")


@pytest.mark.parametrize("body, code, line, col, match", [
    ("gate g a { foo a; }\ng q[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 12,
     "unknown gate 'foo' in the body of gate 'g'"),
    ("gate bell a, b { h a; cx a, b; }\nbell q[0];", "CIRCUIT_ARITY", 5, 1, "acts on 2 qubit"),
    ("gate r(t) a { rz(t) a; }\nr q[0];", "CIRCUIT_ARITY", 5, 1,
     "takes 1 parameter\\(s\\) \\(defined at line 4\\), got 0"),
    ("gate h a { x a; }", "CIRCUIT_REDECLARED", 4, 6, "built-in gate 'h'"),
    ("gate g a { x a; }\ngate g a { y a; }", "CIRCUIT_REDECLARED", 5, 6, "defined twice"),
    ("gate q a { x a; }", "CIRCUIT_REDECLARED", 4, 6, "already a register"),
    ("gate g a { x b; }\ng q[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 14,
     "'b' is not a formal qubit"),
    ("gate g a { x a[0]; }\ng q[0];", "CIRCUIT_GATE_DEFINITION", 4, 15, "cannot be indexed"),
    ("gate g a { x a;", "CIRCUIT_GATE_DEFINITION", 4, 10, "never closed"),
    ("gate g a { g a; }\ng q[0];", "CIRCUIT_GATE_DEFINITION", 4, 12,
     "in terms of itself \\(g -> g\\)"),
    ("gate a1 q { b1 q; }\ngate b1 q { a1 q; }\na1 q[0];", "CIRCUIT_GATE_DEFINITION", 5, 13,
     "a1 -> b1 -> a1"),
    ("gate g a, a { x a; }", "CIRCUIT_GATE_DEFINITION", 4, 11, "formal qubit 'a' is listed twice"),
    ("gate g(t, t) a { x a; }", "CIRCUIT_GATE_DEFINITION", 4, 11, "formal parameter 't'"),
    ("gate g(a) a { x a; }", "CIRCUIT_GATE_DEFINITION", 4, 11, "formal qubit 'a'"),
    ("gate g a x a; }", "CIRCUIT_GATE_DEFINITION", 4, 10, "expected '\\{'"),
    ("gate g a { @noise.bit_flip(0.1) x a; }\ng q[0];", "CIRCUIT_NOISE", 4, 12,
     "not allowed inside the body"),
    ("bit[1] c;\ngate g a { measure a -> c[0]; }\ng q[0];", "CIRCUIT_GATE_DEFINITION", 5, 12,
     "found 'measure'"),
    ("gate g a, b { cx a, a; }\ng q[0], q[1];", "CIRCUIT_DUPLICATE_QUBIT", 4, 15,
     "in the body of gate 'g'"),
    ("gate g a { rx(t) a; }\ng q[0];", "CIRCUIT_UNKNOWN_IDENTIFIER", 4, 15,
     "unknown identifier 't'"),
    # the gate call's own ';' check: CIRCUIT_SYNTAX in a body too
    ("gate g a { h a }\ng q[0];", "CIRCUIT_SYNTAX", 4, 16, "found '}'$"),
    ("gate g a { h }\ng q[0];", "CIRCUIT_GATE_DEFINITION", 4, 14, "found '}'$"),
    ("gate w a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 { x a0; }\nqubit[11] r;\n"
     "w r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10];",
     "CIRCUIT_ARITY", 6, 1, "acts on 11 qubits")])
def test_gate_definition_errors(body, code, line, col, match):
    berr("qubit[2] q;\n" + body + "\n", code, line, col, match)


# ---- redefining a built-in gate stdgates.inc does not declare ------------------------------
# OpenQASM 3's stdgates.inc (the copy qiskit 2.5.2 vendors) declares p x y z h s sdg t tdg sx
# rx ry rz cx cy cz cp crx cry crz ch swap ccx cswap cu CX phase cphase id u1 u2 u3. Of the
# built-ins it leaves out sxdg, ecr, u, toffoli and fredkin, which a `gate` statement may
# define; qiskit.qasm3.dumps writes `gate sxdg` and `gate ecr` for SXdgGate and ECRGate
# (tests/fixtures/qiskit). U is the language's own gate and stays reserved.

REDEFINABLE = {"sxdg", "ecr", "u", "toffoli", "fredkin"}
QISKIT_FIXTURES = FIXTURES / "qiskit"
_R = math.sqrt(0.5)
ECR = np.array([[0, _R, 0, 1j * _R], [_R, 0, -1j * _R, 0], [0, 1j * _R, 0, _R],
                [-1j * _R, 0, _R, 0]])                       # 1/sqrt(2) (IX - XY), Qiskit's
SXDG = 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]])
CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)


def ctrl1(u: np.ndarray, state: int = 1) -> np.ndarray:
    """``u`` under one control, the first operand (bit 0), firing on ``state``."""
    from reference import controlled_matrix
    return controlled_matrix(u, 1, state)


def op_stream(c: Circuit) -> list[tuple]:
    """The ops of ``c`` in a comparable form: names, qubits, matrix bytes, noise."""
    out: list[tuple] = []
    for op in c.ops:
        if isinstance(op, Gate):
            out.append(("gate", op.name, op.qubits, op.matrix.tobytes(), len(op.noise)))
        elif isinstance(op, Measure):
            out.append(("measure", op.qubit, op.clbit))
        else:
            out.append((type(op).__name__,))
    return out


@pytest.mark.parametrize("name", sorted(STDGATES))
def test_only_the_builtins_stdgates_inc_leaves_out_may_be_redefined(name):
    src = HDR + f"gate {name} a {{ }}\n"
    if name in REDEFINABLE:
        assert parse(src).ops == ()
    else:
        e = perr(src, "CIRCUIT_REDECLARED", 3, 6, f"cannot redefine the built-in gate '{name}'$")
        assert e.hint == "pick another name for the custom gate"


def test_gphase_is_no_gate_name():
    berr("gate gphase a { }\n", "CIRCUIT_SYNTAX", 3, 6, "expected a gate name")


def test_qiskit_exported_ecr_and_sxdg_are_the_builtins():
    """qiskit.qasm3.dumps of a circuit with ECRGate and SXdgGate (qiskit 2.5.2: bodies e^{i pi/4}
    times the gates; qiskit 1.4.6: an ecr built from rzx(pi/4), phase 0) reads as the same
    circuit exported with basis_gates=["sxdg", "ecr"], which calls the built-ins, with each
    call's phase in the global phase."""
    def load(name: str) -> Circuit:
        return parse((QISKIT_FIXTURES / name).read_text(encoding="utf-8"), name)

    for circ, n_ecr, n_sxdg in (("redef_mix3", 3, 3), ("redef_clifford3", 2, 2)):
        builtin = load(f"qiskit_{circ}_builtin.qasm")
        assert builtin.global_phase == 0.0
        names = [op.name for op in builtin.ops if isinstance(op, Gate)]
        assert (names.count("ecr"), names.count("sxdg")) == (n_ecr, n_sxdg)
        for prefix, phase in (("qiskit_", (n_ecr + n_sxdg) * PI / 4),
                              ("qiskit1_", n_sxdg * PI / 4)):
            c = load(f"{prefix}{circ}.qasm")
            assert op_stream(c) == op_stream(builtin), (prefix, circ)
            assert np.exp(1j * c.global_phase) == pytest.approx(np.exp(1j * phase), abs=1e-12)
            validate(c)


def test_a_redefinition_that_differs_from_the_builtin_is_the_gate():
    c = qp("qubit[2] q;\nx q[0];\ngate ecr a, b { cx a, b; }\necr q[0], q[1];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("x", (0,)), ("cx", (0, 1))]   # its body
    same(unitary(c.ops, 2) @ np.eye(4)[:, 0], np.eye(4)[:, 3])                  # |11>
    (g,) = qp("qubit[3] q;\ngate ecr a, b { cx a, b; }\nctrl @ ecr q[2], q[0], q[1];\n").ops
    assert g.name == "ctrl @ ecr"
    same(g.matrix, ctrl1(CX))
    # a parameterised name (u) is always its definition, even one equal to the built-in
    c = qp("qubit[1] q;\ngate u(t, f, l) a { U(t, f, l) a; }\nu(0.1, 0.2, 0.3) q[0];\n")
    assert [g.name for g in c.ops] == ["U"]                          # the body's gate
    same(c.ops[0].matrix, gate_matrix("u", [0.1, 0.2, 0.3]))
    # an error in the definition's body is found at the call, where it is written
    berr("gate ecr a, b { nope a; }\nqubit[2] q;\necr q[0], q[1];\n", "CIRCUIT_UNKNOWN_IDENTIFIER",
         3, 17, "unknown gate 'nope' in the body of gate 'ecr'")


def test_before_its_definition_the_name_is_the_builtin():
    c = qp("qubit[2] q;\n"
           "gate early a, b { ecr a, b; }\n"          # defined before the redefinition
           "ecr q[0], q[1];\n"                        # called before it
           "gate ecr a, b { cx a, b; }\n"
           "ecr q[0], q[1];\n"
           "early q[0], q[1];\n"
           "gate late a, b { ecr a, b; }\n"
           "late q[0], q[1];\n")
    assert [g.name for g in c.ops] == ["ecr", "cx", "ecr", "cx"]
    same(c.ops[0].matrix, ECR)
    same(c.ops[2].matrix, ECR)                     # early's ecr: the built-in
    same(c.ops[3].matrix, CX)                      # late's ecr: the definition
    # inside its own body the name is still the built-in: this sxdg is e^{0.3i} sxdg
    c = qp("qubit[2] q;\ngate sxdg a { gphase(0.3); sxdg a; }\nsxdg q[0];\n")
    assert [g.name for g in c.ops] == ["sxdg"] and c.global_phase == pytest.approx(0.3)
    same(c.ops[0].matrix, SXDG)
    (g,) = qp("qubit[2] q;\ngate sxdg a { gphase(0.3); sxdg a; }\nctrl @ sxdg q[0], q[1];\n").ops
    same(g.matrix, ctrl1(np.exp(0.3j) * SXDG))


def test_the_definition_s_arity_and_parameters_are_the_gate_s():
    berr("qubit[2] q;\ngate ecr a { x a; }\necr q[0], q[1];\n", "CIRCUIT_ARITY", 5, 1,
         "'ecr' acts on 1 qubit\\(s\\), got 2 operands")
    berr("qubit[2] q;\ngate ecr a, b, c { ccx a, b, c; }\necr q;\n", "CIRCUIT_ARITY", 5, 1,
         "gate 'ecr' acts on 3 qubit\\(s\\) \\(defined at line 4\\), got 2")
    berr("qubit[1] q;\ngate sxdg(t) a { rx(t) a; }\nsxdg q[0];\n", "CIRCUIT_ARITY", 5, 1,
         "gate 'sxdg' takes 1 parameter\\(s\\) \\(defined at line 4\\), got 0")
    berr("qubit[3] q;\ngate ecr a { x a; }\nctrl @ ecr q[0], q[1], q[2];\n", "CIRCUIT_ARITY", 5, 8,
         "'ctrl @ ecr' acts on 2 qubit\\(s\\), got 3")
    c = qp("qubit[1] q;\ngate ecr a { x a; }\necr q[0];\ngate sxdg(t) a { rx(t) a; }\n"
           "sxdg(0.4) q[0];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("x", (0,)), ("rx", (0,))]
    same(c.ops[1].matrix, gate_matrix("rx", [0.4]))


def test_a_second_definition_of_a_redefined_name_is_refused():
    berr("gate ecr a, b { cx a, b; }\ngate ecr a, b { cx b, a; }\n", "CIRCUIT_REDECLARED", 4, 6,
         "gate 'ecr' is defined twice")
    berr("gate toffoli a, b, c { ccx a, b, c; }\ngate toffoli a, b, c { ccx a, b, c; }\n",
         "CIRCUIT_REDECLARED", 4, 6, "gate 'toffoli' is defined twice")


def test_a_redefinition_equal_to_the_builtin_is_the_builtin_with_its_phase():
    """Qiskit's ecr body (s, sx, cx, x) is e^{i pi/4} ECR; with the gphase the definition is
    e^{i phi} ECR, phi = 0.3 + pi/4. Each call is the built-in ECR and the body's phase, as
    the body {gphase(phi); ecr a, b;} would be: unmodified, under every modifier, inside
    other gates."""
    defs = ("gate ecr a, b { gphase(0.3); s a; sx b; cx a, b; x a; }\n"
            "gate myecr a, b { gphase(0.3); s a; sx b; cx a, b; x a; }\n")
    phi = 0.3 + PI / 4
    u = np.exp(1j * phi) * ECR
    c = qp("qubit[3] q;\n" + defs + "ecr q[1], q[2];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("ecr", (1, 2))]
    same(c.ops[0].matrix, ECR)
    assert np.exp(1j * c.global_phase) == pytest.approx(np.exp(1j * phi), abs=1e-12)
    for call, want in (("ctrl @ ecr q[0], q[1], q[2];", ctrl1(u)),
                       ("negctrl @ ecr q[0], q[1], q[2];", ctrl1(u, 0)),
                       ("ctrl @ inv @ ecr q[0], q[1], q[2];", ctrl1(u.conj().T)),
                       ("ctrl @ pow(2) @ ecr q[0], q[1], q[2];",
                        ctrl1(np.exp(2j * phi) * np.eye(4)))):
        (g,) = qp("qubit[3] q;\n" + defs + call + "\n").ops
        same(g.matrix, want)
    (a,) = qp("qubit[3] q;\n" + defs + "ctrl @ pow(0.5) @ ecr q[0], q[1], q[2];\n").ops
    (b,) = qp("qubit[3] q;\n" + defs + "ctrl @ pow(0.5) @ myecr q[0], q[1], q[2];\n").ops
    same(a.matrix, b.matrix)                       # as the same body under another name
    c = qp("qubit[3] q;\n" + defs + "inv @ ecr q[1], q[2];\n@noise.depolarizing(0.01, bits=2) "
           "ecr q[1], q[2];\n")
    assert [(g.name, len(g.noise)) for g in c.ops] == [("ecr", 0), ("ecr", 1)]
    assert np.exp(1j * c.global_phase) == pytest.approx(1.0, abs=1e-12)   # -phi + phi
    # inside other gates: modified, unmodified, inlined, and the two phases cancelling
    bodies = ("gate wrap a, b, c { ctrl @ ecr a, b, c; }\ngate pair a, b { ecr a, b; }\n"
              "gate undo a, b { pair a, b; inv @ ecr a, b; }\n")
    src = "qubit[3] q;\n" + defs + bodies
    (g,) = qp(src + "wrap q[0], q[1], q[2];\n").ops
    same(g.matrix, ctrl1(u))
    (g,) = qp(src + "ctrl @ pair q[0], q[1], q[2];\n").ops
    same(g.matrix, ctrl1(u))
    (g,) = qp(src + "ctrl @ undo q[0], q[1], q[2];\n").ops
    same(g.matrix, np.eye(8))
    c = qp(src + "pair q[1], q[2];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("ecr", (1, 2))]
    assert np.exp(1j * c.global_phase) == pytest.approx(np.exp(1j * phi), abs=1e-12)
    # the whole state, global phase included, is that of the same body under another name
    calls = ("h q[0];\nh q[2];\nNAME q[0], q[1];\nctrl @ NAME q[2], q[0], q[1];\n"
             "inv @ NAME q[1], q[2];\npow(0.5) @ NAME q[0], q[2];\n"
             "negctrl @ NAME q[1], q[2], q[0];\n")
    from qhubsim import simulate
    psi = [simulate(HDR + "qubit[3] q;\n" + defs + calls.replace("NAME", name), shots=1,
                    method="statevector", precision="double",
                    return_statevector=True).statevector for name in ("ecr", "myecr")]
    same(psi[0], psi[1])
    # sxdg as inv @ sx with a phase; toffoli and fredkin as ccx and cswap
    c = qp("qubit[3] q;\ngate sxdg a { gphase(-0.4); inv @ sx a; }\n"
           "gate toffoli a, b, c { ccx a, b, c; }\ngate fredkin a, b, c { cswap a, b, c; }\n"
           "sxdg q[0];\ntoffoli q[0], q[1], q[2];\nfredkin q[2], q[0], q[1];\n")
    assert [(g.name, g.qubits) for g in c.ops] == [("sxdg", (0,)), ("toffoli", (0, 1, 2)),
                                                   ("fredkin", (2, 0, 1))]
    same(c.ops[0].matrix, SXDG)
    same(c.ops[1].matrix, gate_matrix("ccx", []))
    assert c.global_phase == pytest.approx(-0.4)
    (g,) = qp("qubit[2] q;\ngate sxdg a { gphase(-0.4); inv @ sx a; }\n"
              "ctrl @ sxdg q[1], q[0];\n").ops
    same(g.matrix, ctrl1(np.exp(-0.4j) * SXDG))


def test_validate_probes_each_distinct_hand_built_matrix_once(
        monkeypatch: pytest.MonkeyPatch):
    """Two fixed probe vectors per distinct matrix of a hand-built circuit; none for a
    parsed circuit, whose gates are unitary by construction; a Circuit rebuilt from a
    parsed one's ops is hand-built."""
    import qhubsim.validate as validate_mod
    calls: list[int] = []
    real = validate_mod._probes

    def counting(dim: int) -> np.ndarray:
        calls.append(dim)
        return real(dim)

    monkeypatch.setattr(validate_mod, "_probes", counting)
    h, cx = gate_matrix("h", []), gate_matrix("cx", [])
    ops = [Gate("h", (0,), h), Gate("h", (1,), h.copy()), Gate("cx", (0, 1), cx),
           Measure(0, 0)]
    validate(Circuit(2, 1, ops))
    assert calls == [2, 4]                          # h once (by content), cx once
    calls.clear()
    parsed = qp("qubit[2] q;\nbit[2] c;\nh q;\ncx q[0], q[1];\nc = measure q;\n")
    validate(parsed)
    assert calls == []
    validate(Circuit(parsed.num_qubits, parsed.num_clbits, parsed.ops))
    assert sorted(calls) == [2, 4]


def test_validate_bounds_a_hand_built_nesting_as_the_parser_does():
    """IfElse nested MAX_IF_NESTING deep is accepted; one more is CIRCUIT_UNSUPPORTED from
    validate, before any RecursionError; an else-if chain of any length does not nest."""
    from qhubsim.ir import MAX_IF_NESTING

    def nested(depth: int) -> Circuit:
        node: list = [Measure(0, 0)]
        for _ in range(depth):
            node = [IfElse(Condition("==", (0,), 1), node, [])]
        return Circuit(1, 1, [Measure(0, 0), *node])

    validate(nested(MAX_IF_NESTING))
    for depth in (MAX_IF_NESTING + 1, 5000):
        assert vcode(nested(depth)) == "CIRCUIT_UNSUPPORTED"
    chain: list = [Measure(0, 0)]
    for _ in range(5000):
        chain = [IfElse(Condition("==", (0,), 1), [Measure(0, 0)], chain)]
    validate(Circuit(1, 1, [Measure(0, 0), *chain]))


# ---- noise annotations -------------------------------------------------------------------

def test_noise_annotation_shapes():
    c = qp("qubit[2] q;\n@noise.bit_flip(probability=0.1)\nx q[0];\n@noise.bit_flip(0.25) x q[1];\n"
           "@noise.depolarizing(0.05, 1) x q[0];\n@noise.pauli(0.01, 0.02, 0.03) x q[0];\n"
           "@noise.phase_flip(probability=pi/100) x q[0];\n"
           "@noise.bit_flip(0.1)\n@noise.phase_flip(0.2) @noise.reset(p2=0.1, p1=0.2) x q[0];\n"
           "@noise.depolarizing(bits=2, probability=0.1) cx q[0], q[1];\n")
    a = [op.noise for op in c.ops]
    assert all(isinstance(n, NoiseAnnotation) for ns in a for n in ns)
    assert (a[0][0].name, dict(a[0][0].args), a[0][0].loc) == ("bit_flip", {"probability": 0.1},
                                                                "<string>:4:1")
    assert dict(a[1][0].args) == {"probability": 0.25}
    assert dict(a[2][0].args) == {"probability": 0.05, "bits": 1.0}
    assert dict(a[3][0].args) == {"p1": 0.01, "p2": 0.02, "p3": 0.03}
    assert a[4][0].args["probability"] == pytest.approx(PI / 100)
    assert [n.name for n in a[5]] == ["bit_flip", "phase_flip", "reset"]
    assert dict(a[5][2].args) == {"p1": 0.2, "p2": 0.1}
    assert dict(a[6][0].args) == {"bits": 2.0, "probability": 0.1}
    assert c.has_noise
    validate(c, for_counts=False)
    gs = qp("qubit[3] q;\n@noise.bit_flip(0.1) h q;\n").ops     # each broadcast op carries it
    assert len(gs) == 3 and all(g.noise[0].name == "bit_flip" for g in gs)


def test_kraus_list_forms():
    c = qp("qubit[1] q;\n@noise.kraus(krauses=[[[1,0],[0,0],[0,0],[sqrt(0.7),0]], "
           "[[0,0],[sqrt(0.3),0],[0,0],[0,0]]]) x q[0];\n"
           "@noise.kraus([[[[1,0],[0,0]],[[0,0],[1,0]]]]) x q[0];\n"
           "@noise.kraus(krauses=[[[[sqrt(0.5), 0], [0, 0]], [[0, 0], [sqrt(0.5), 0]]],"
           " [[[0, sqrt(0.5)], [0, 0]], [[0, 0], [0, -sqrt(0.5)]]]]) x q[0];\n")
    k0, k1 = c.ops[0].noise[0].args["krauses"]
    same(k0, [[1, 0], [0, math.sqrt(0.7)]])
    same(k1, [[0, math.sqrt(0.3)], [0, 0]])
    (ident,) = c.ops[1].noise[0].args["krauses"]
    same(ident, np.eye(2))
    a, b = c.ops[2].noise[0].args["krauses"]
    same(a, np.sqrt(0.5) * np.eye(2))
    same(b, np.sqrt(0.5) * np.diag([1j, -1j]))
    validate(c, for_counts=False)


@pytest.mark.parametrize("body, code, line, col, match", [
    ("@noise.bogus(0.1) x q[0];", "CIRCUIT_NOISE", 5, 1, "unknown noise channel 'bogus'"),
    ("@foo.bar x q[0];", "CIRCUIT_UNSUPPORTED", 5, 1, "annotation '@foo.bar' is not recognised"),
    ("@noise.bit_flip(0.1) reset q[0];", "CIRCUIT_NOISE", 5, 22, "not supported on reset"),
    ("@noise.bit_flip(0.1) barrier q;", "CIRCUIT_NOISE", 5, 22, "found 'barrier'"),
    ("@noise.bit_flip(0.1) if (c[0]) x q[0];", "CIRCUIT_NOISE", 5, 22, "found 'if'"),
    ("@noise.bit_flip(0.1) qubit[1] r;", "CIRCUIT_NOISE", 5, 22, "found 'qubit'"),
    ("@noise.bit_flip(0.1) gate g a { x a; }", "CIRCUIT_NOISE", 5, 22, "found 'gate'"),
    ("x q[0];\n@noise.bit_flip(0.1)", "CIRCUIT_NOISE", 6, 1, "followed by nothing"),
    ("@noise.bit_flip(prob=0.1) x q[0];", "CIRCUIT_NOISE", 5, 17, "has no argument 'prob'"),
    ("@noise.bit_flip(0.1, probability=0.2) x q[0];", "CIRCUIT_NOISE", 5, 22,
     "argument 'probability' of @noise.bit_flip is given twice"),
    ("@noise.pauli(0.1, 0.1, 0.1, 0.1) x q[0];", "CIRCUIT_NOISE", 5, 29,
     "too many arguments to @noise.pauli: it takes 3 \\(p1, p2, p3\\)"),
    ("@noise.kraus(0.1) x q[0];", "CIRCUIT_NOISE", 5, 14, "not a scalar"),
    ("@noise.kraus x q[0];", "CIRCUIT_NOISE", 5, 1, "needs its operators"),
    ("@noise.bit_flip(krauses=[[[1,0]]]) x q[0];", "CIRCUIT_NOISE", 5, 17,
     "only valid on @noise.kraus"),
    ("@noise.bit_flip([[1,0]]) x q[0];", "CIRCUIT_NOISE", 5, 17, "only valid on @noise.kraus"),
    ("@noise.kraus([[[1,0],[0,0],[0,0]]]) x q[0];", "CIRCUIT_NOISE", 5, 15,
     "square number of entries"),
    ("@noise.kraus([[[[1,0],[0,0]],[[1,0]]]]) x q[0];", "CIRCUIT_NOISE", 5, 15, "ragged"),
    ("@noise.kraus([[[1,0],[0,0],[0,0],[1,0]] 5]) x q[0];", "CIRCUIT_NOISE", 5, None,
     "closing ']' of the operator list, found '5'"),
    ("@noise.kraus([[[1,0] [0,0]]]) x q[0];", "CIRCUIT_SYNTAX", 5, 22, "expected '\\]'"),
    ("@noise.kraus([[[1 0]]]) x q[0];", "CIRCUIT_NOISE", 5, 19, "after the real part")])
def test_noise_annotation_errors(body, code, line, col, match):
    berr("qubit[2] q;\nbit[1] c;\n" + body + "\n", code, line, col, match)


# ---- what the dialect refuses ----------------------------------------------------------

@pytest.mark.parametrize("stmt, code", [
    ("for int i in [0:2] { x q[0]; }", "CIRCUIT_UNSUPPORTED"),
    ("while (c == 0) { x q[0]; }", "CIRCUIT_UNSUPPORTED"),
    ("break;", "CIRCUIT_UNSUPPORTED"), ("continue;", "CIRCUIT_UNSUPPORTED"),
    ("switch (c) { case 0 { } }", "CIRCUIT_UNSUPPORTED"),
    ("def f() { }", "CIRCUIT_UNSUPPORTED"), ("extern g();", "CIRCUIT_UNSUPPORTED"),
    ("return;", "CIRCUIT_UNSUPPORTED"), ("delay[10ns] q[0];", "CIRCUIT_UNSUPPORTED"),
    ("duration d = 10ns;", "CIRCUIT_UNSUPPORTED"), ("stretch s;", "CIRCUIT_UNSUPPORTED"),
    ("box { x q[0]; }", "CIRCUIT_UNSUPPORTED"), ("defcal x q[0] { }", "CIRCUIT_UNSUPPORTED"),
    ('defcalgrammar "openpulse";', "CIRCUIT_UNSUPPORTED"), ("cal { }", "CIRCUIT_UNSUPPORTED"),
    ("int i = 0;", "CIRCUIT_UNSUPPORTED"), ("uint j = 0;", "CIRCUIT_UNSUPPORTED"),
    ("float f = 0.5;", "CIRCUIT_UNSUPPORTED"), ("angle a = 0.1;", "CIRCUIT_UNSUPPORTED"),
    ("bool b = true;", "CIRCUIT_UNSUPPORTED"), ("const int k = 1;", "CIRCUIT_UNSUPPORTED"),
    ("input int n;", "CIRCUIT_UNSUPPORTED"), ("output bit o;", "CIRCUIT_UNSUPPORTED"),
    ("array[int[8], 2] a;", "CIRCUIT_UNSUPPORTED"), ("x $0;", "CIRCUIT_UNSUPPORTED"),
    ("#pragma foo", "CIRCUIT_UNSUPPORTED"), ("creg c2[1];", "CIRCUIT_VERSION"),
    ("if (c[0]) for i in [0:1] { }", "CIRCUIT_UNSUPPORTED")])
def test_constructs_outside_the_dialect(stmt, code):
    e = berr("qubit[1] q;\nbit[1] c;\n" + stmt + "\n", code, 5)
    assert e.hint


# ---- the dynamic verdict and the overwritten-measure rewrite -----------------------------

def test_reused_measured_qubit_is_dynamic(caplog):
    with caplog.at_level(logging.INFO, logger="qhubsim.qasm3"):
        c = qp("qubit[2] q;\nbit[2] c;\nh q[1];\nmeasure q[1] -> c[1];\nz q[1];\n"
               "measure q[0] -> c[0];\n")
    assert c.is_dynamic and len(c.ops) == 4
    assert "qubit 1 is used after it is measured" in caplog.text
    assert not qp("qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nmeasure q -> c;\n").is_dynamic


def test_static_overwritten_measure_keeps_the_last_write(caplog):
    with caplog.at_level(logging.INFO, logger="qhubsim.qasm3"):
        c = qp("qubit[3] q;\nbit[2] c;\nmeasure q[0] -> c[0];\n"
               "@noise.bit_flip(0.1) measure q[1] -> c[1];\nmeasure q[2] -> c[0];\n")
    assert [(m.qubit, m.clbit) for m in c.ops] == [(1, 1), (2, 0)]
    assert c.ops[0].noise[0].name == "bit_flip"
    assert "1 overwritten measurement(s) dropped" in caplog.text
    validate(c)
    # the noise of a dropped measure is checked before it goes
    berr("qubit[2] q;\nbit[1] c;\n@noise.bit_flip(2) measure q[0] -> c[0];\n"
         "measure q[1] -> c[0];\n",
         "CIRCUIT_NOISE", 5, 1, "must be in \\[0, 1\\]")
    # a dynamic circuit keeps every write
    c = qp("qubit[2] q;\nbit[2] c;\nmeasure q[0] -> c[0];\nif (c[0]) x q[1];\n"
           "measure q[1] -> c[0];\n")
    assert len(c.ops) == 3


# ---- fixtures ----------------------------------------------------------------------------

FIXTURE_FILES = sorted(FIXTURES.glob("*/*.qasm"))


def test_fixtures_are_present():
    assert len(list(FIXTURES.glob("circuits/*.qasm"))) == 13
    assert len(list(FIXTURES.glob("noise/*.qasm"))) == 7
    names = {p.name for p in FIXTURE_FILES}
    assert {"teleport.qasm", "rand12x20.qasm", "07_feedback_with_noise.qasm"} <= names


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_fixture_parses_and_validates(path):
    c = parse(path.read_text(), str(path))
    validate(c)
    assert c.num_qubits >= 2 and c.ops


def test_fixture_spot_checks():
    load = lambda rel: parse((FIXTURES / rel).read_text(), rel)   # noqa: E731
    tele = load("circuits/teleport.qasm")
    assert tele.is_dynamic and kinds(tele.ops).count("IfElse") == 2
    rand = load("circuits/rand12x20.qasm")
    assert not rand.is_dynamic and len(rand.ops) == 20 * (12 + 11) + 12
    ghz = load("circuits/custom_ghz.qasm")
    assert [g.name for g in ghz.ops if isinstance(g, Gate)] == ["h", "cx", "cx"]
    layers = load("noise/06_noisy_layers_nonclifford.qasm")
    first = layers.ops[0]
    assert [n.name for n in first.noise] == ["depolarizing", "phase_damping"]
    assert sum(isinstance(op, Measure) and bool(op.noise) for op in layers.ops) == 6
    kraus = load("noise/05_kraus_custom.qasm")
    assert len(kraus.ops[1].noise[0].args["krauses"]) == 2
    assert load("noise/07_feedback_with_noise.qasm").is_dynamic
    readme = (FIXTURES / "noise" / "README.md").read_text()
    assert "07_feedback_with_noise.qasm" in readme


# ---- validate() ----------------------------------------------------------------------------

def test_validate_noise_width_on_a_parsed_circuit():
    c = qp("qubit[2] q;\nbit[2] c;\n@noise.depolarizing(0.01, bits=1) cx q[0], q[1];\n"
           "c = measure q;\n")
    with pytest.raises(CircuitError) as ei:
        validate(c)
    e = ei.value
    assert e.code == "CIRCUIT_NOISE" and e.loc == "<string>:5:1"
    assert "spans 1 qubit(s) but decorates an op acting on 2 qubit(s)" in e.reason
    c = qp("qubit[1] q;\nbit[1] c;\n@noise.bit_flip(1.5) x q[0];\nmeasure q[0] -> c[0];\n")
    with pytest.raises(CircuitError, match=r"probability must be in \[0, 1\] \(got 1.5\)") as ei:
        validate(c)
    assert ei.value.loc == "<string>:5:1"
    c = qp("qubit[1] q;\nbit[1] c;\n@noise.depolarizing(probability=0.05) x q[0];\n"
           "measure q[0] -> c[0];\n")
    with pytest.raises(CircuitError, match="missing argument 'bits'"):
        validate(c)


def vcode(circuit: Circuit, **kw) -> str:
    with pytest.raises(CircuitError) as ei:
        validate(circuit, **kw)
    assert ei.value.loc is None
    return ei.value.code


def test_validate_hand_built_circuits():
    h = gate_matrix("h", [])
    m = Measure(0, 0)
    validate(Circuit(2, 1, [Gate("h", (1,), h), m]))
    assert vcode(Circuit(0, 1, [m])) == "CIRCUIT_EMPTY"
    assert vcode(Circuit(1, 0, [Gate("h", (0,), h)])) == "CIRCUIT_EMPTY"
    validate(Circuit(1, 0, [Gate("h", (0,), h)]), for_counts=False)
    assert vcode(Circuit(1, 1, [Gate("h", (0,), h)])) == "CIRCUIT_EMPTY"
    assert vcode(Circuit(2, 1, [Gate("h", (5,), h), m])) == "CIRCUIT_INDEX_RANGE"
    assert vcode(Circuit(2, 1, [Measure(0, 9)])) == "CIRCUIT_INDEX_RANGE"
    assert vcode(Circuit(2, 1, [Reset(2), m])) == "CIRCUIT_INDEX_RANGE"
    assert vcode(Circuit(2, 1, [Gate("cx", (1, 1), np.eye(4)), m])) == "CIRCUIT_DUPLICATE_QUBIT"
    assert vcode(Circuit(2, 1, [Barrier((0, 0)), m])) == "CIRCUIT_DUPLICATE_QUBIT"
    assert vcode(Circuit(2, 1, [Gate("g", (), np.eye(1)), m])) == "CIRCUIT_ARITY"
    assert vcode(Circuit(2, 1, [Measure(0, 0), Measure(1, 0)])) == "CIRCUIT_MEASURE"
    validate(Circuit(2, 1, [Measure(0, 0), Measure(0, 0)]))   # dynamic: a re-measure
    for cond in (Condition("==", (3,), 1), Condition("==", (0, 0), 1), Condition("==", (), 0),
                 Condition("==", (0,), 2)):
        assert vcode(Circuit(1, 2, [m, IfElse(cond, [], [])])) == "CIRCUIT_CONDITION"
    validate(Circuit(1, 2, [m, IfElse(Condition("<", (0, 1), 3), [Measure(0, 1)], [])]))
    bad = NoiseAnnotation("depolarizing", {"probability": 0.01, "bits": 1})
    assert vcode(Circuit(2, 1, [Gate("cx", (0, 1), np.eye(4), (bad,)), m])) == "CIRCUIT_NOISE"
    assert vcode(Circuit(2, 1, [Measure(0, 0, (NoiseAnnotation("kraus", {}),))])) == "CIRCUIT_NOISE"
    in_branch = IfElse(Condition("==", (0,), 1), [Gate("x", (3,), np.eye(2))], [])
    assert vcode(Circuit(1, 1, [m, in_branch])) == "CIRCUIT_INDEX_RANGE"
    for phase in (math.inf, -math.inf, math.nan):
        assert vcode(Circuit(1, 1, [m], phase)) == "CIRCUIT_EXPRESSION"
    with pytest.raises(InternalError):
        validate(Circuit(1, 1, [m, "not an op"]))
    ok_h = Circuit(1, 1, [Gate("h", (0,), np.full((2, 2), 0.7071068) * [[1, 1], [1, -1]]), m])
    validate(ok_h)                                   # 7 digits: within UNITARY_TOL
    for bad in (np.full((2, 2), 0.7071) * [[1, 1], [1, -1]], np.diag([1, 0]), 1.1 * np.eye(2),
                [[0, 1], [0, 1]]):
        assert vcode(Circuit(1, 1, [Gate("u", (0,), bad), m])) == "CIRCUIT_GATE_DEFINITION"
    in_body = IfElse(Condition("==", (0,), 1), [Gate("u", (0,), np.diag([1, 2]))], [])
    assert vcode(Circuit(1, 1, [m, in_body])) == "CIRCUIT_GATE_DEFINITION"
    nan = np.array([[1, 0], [0, np.nan]])
    assert vcode(Circuit(1, 1, [Gate("u", (0,), nan), m])) == "CIRCUIT_EXPRESSION"
    with pytest.raises(InternalError):
        validate(Circuit(1, 1, [Measure(0, 0, ("bit_flip",))]))
