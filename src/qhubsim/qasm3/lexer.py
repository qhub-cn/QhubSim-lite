# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenQASM 3 lexer: source text -> a list of ``Token``, ending in an ``eof`` token.

A hand-rolled lexer. The rules:

* whitespace is space, tab, CR and LF; ``//`` and ``/* */`` comments are skipped, and an
  unclosed block comment is an error located at its ``/*``;
* identifiers are ``[A-Za-z_][A-Za-z0-9_]*`` (ASCII); the reserved words (``KEYWORDS``) are
  ``keyword`` tokens, so the parser can tell ``measure`` from a register name;
* numbers: decimal integers and floats (``1``, ``1.5``, ``.5``, ``2e-3``), single ``_``
  separators between the digits of the integer part, and the prefixed integers ``0x``,
  ``0X``, ``0b``, ``0B``, ``0o``; an exponent with no digits, a misplaced ``_`` and a literal
  that overflows a double are ``CIRCUIT_EXPRESSION`` errors (an underflow reads as 0 or a
  subnormal, a valid angle);
* strings in ``"`` or ``'`` with backslash escapes; an unclosed one is an error;
* ``@name.kind`` is an annotation token, except right after a gate modifier (``ctrl``,
  ``negctrl``, ``inv``, or the ``)`` closing ``ctrl(n)``, ``negctrl(n)`` or ``pow(k)``), where
  ``@`` is the modifier separator, so ``inv @s q[0];`` reads as ``inv @ s q[0];``;
* the two-character operators are matched before single characters; any other character
  becomes a one-character ``punct`` token for the parser to reject.

Positions are 1-based line and column, counted in characters. The end-of-file token sits
just past the last character of the last line, so an error at the end points at a line
that exists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NoReturn, cast

from qhubsim.errors import CircuitError

IDENT = "ident"
KEYWORD = "keyword"
NUMBER = "number"
STRING = "string"
PUNCT = "punct"
ANNOTATION = "annotation"
EOF = "eof"

KEYWORDS = frozenset({
    "OPENQASM", "include", "qubit", "bit", "gate", "measure", "barrier", "pi", "if", "else",
    "for", "while", "def", "extern", "reset", "return", "let", "break", "continue", "delay",
    "box", "int", "uint", "float", "angle", "bool", "const", "input", "output", "duration",
    "stretch", "gphase", "ctrl", "negctrl", "inv", "pow", "defcal", "defcalgrammar", "cal",
    "qreg", "creg", "opaque", "array", "switch", "case", "default",
})
"""The reserved words, lexed as ``keyword`` tokens."""

_TWO_CHAR = frozenset({"==", "!=", "<=", ">=", "&&", "||", "**", "->", "<<", ">>", "++"})

_SPACE = re.compile(r"[ \t\r\n]+")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PREFIXED = re.compile(r"0[xXbBo][A-Za-z0-9_]*")
_DECIMAL = re.compile(r"[0-9][0-9_]*(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?|\.[0-9]+(?:[eE][+-]?[0-9]*)?")
_ANNOTATION_NAME = re.compile(r"[A-Za-z0-9_.]*")
_DIGITS = {c: i for i, c in enumerate("0123456789")}
_DIGITS.update({c: 10 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")})
_DIGITS.update({c: 10 + i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")})


@dataclass(frozen=True)
class Token:
    """One token: its kind, its source text and its 1-based position.

    For a ``number`` token ``value`` holds the literal as a double; the exact integer, when
    the literal is one, comes from ``parse_uint_text`` on ``text``.

    Attributes:
        kind: One of the module constants ``IDENT``, ``KEYWORD``, ``NUMBER``, ``STRING``,
            ``PUNCT``, ``ANNOTATION`` and ``EOF``.
        text: The source text. A string token holds its contents without the quotes, each
            backslash escape replaced by the escaped character; an annotation token holds
            the name after the ``@``; the lexer's end-of-file token holds ``""``.
        line: The 1-based line of the token's first character.
        col: The 1-based column of the token's first character, counted in characters.
        value: For a ``number`` token, the literal as a double (``inf`` for a prefixed
            integer too large for one); 0.0 for every other kind.
    """

    kind: str
    text: str
    line: int
    col: int
    value: float = 0.0

    def describe(self) -> str:
        """Render the token for the "found X" part of an error message.

        A gate body's end token, at its closing brace, holds the text ``}`` and reads
        ``'}'``.

        Returns:
            ``end of file`` for the lexer's end-of-file token, ``"text"`` in double quotes
            for a string, ``'@name'`` for an annotation, and ``'text'`` in single quotes
            for every other token.
        """
        if self.kind == EOF:
            return f"'{self.text}'" if self.text else "end of file"
        if self.kind == STRING:
            return f'"{self.text}"'
        if self.kind == ANNOTATION:
            return f"'@{self.text}'"
        return f"'{self.text}'"

    def is_punct(self, text: str) -> bool:
        """Test for the punctuation token ``text``.

        Args:
            text: The punctuation to compare with, such as ``";"`` or ``"=="``.

        Returns:
            True when this is a ``punct`` token whose text is ``text``.
        """
        return self.kind == PUNCT and self.text == text

    def is_keyword(self, text: str) -> bool:
        """Test for the reserved word ``text``.

        Args:
            text: The keyword to compare with, such as ``"measure"``.

        Returns:
            True when this is a ``keyword`` token whose text is ``text``.
        """
        return self.kind == KEYWORD and self.text == text


def make_loc(filename: str | None, line: int, col: int) -> str:
    """Format a source position as the ``"file:line:col"`` location string.

    Args:
        filename: The source file name; None or ``""`` reads ``<string>``.
        line: The 1-based line.
        col: The 1-based column.

    Returns:
        The location, such as ``"bell.qasm:3:7"`` or ``"<string>:1:1"``.
    """
    return f"{filename or '<string>'}:{line}:{col}"


def raise_at(code: str, filename: str | None, line: int, col: int, reason: str,
             hint: str | None = None) -> NoReturn:
    """Raise ``CircuitError`` ``code`` located at ``line``:``col`` of ``filename``.

    Args:
        code: The error code, a ``CIRCUIT_*`` row of ``qhubsim.errors.CODES``.
        filename: The source file name, or None for source given as a string.
        line: The 1-based line of the offending text.
        col: The 1-based column of the offending text.
        reason: What is wrong, naming the offending value.
        hint: The remedy; None takes the code's default hint.

    Raises:
        CircuitError: Always, carrying ``code``, ``reason``, ``hint`` and the location
            from ``make_loc``.
    """
    raise CircuitError(code, reason, hint, make_loc(filename, line, col))


def parse_uint_text(text: str) -> int | None:
    """The exact value of an OpenQASM 3 integer literal, or None when ``text`` is not one.

    Decimal, ``0x``/``0X`` hex, ``0b``/``0B`` binary and ``0o`` octal, with single ``_``
    separators between digits (after a prefix also before the first digit); a float literal, a
    bad digit or a misplaced ``_`` is None. A decimal literal is converted 4000 digits at a
    time, so a literal longer than Python's 4300-digit ``int()`` limit still reads exactly.

    Args:
        text: The literal's source text, prefix and separators included.

    Returns:
        The non-negative integer the literal spells, or None when ``text`` is not an
        integer literal.
    """
    i, base = 0, 10
    if len(text) >= 2 and text[0] == "0":
        p = text[1]
        if p in "xX":
            base, i = 16, 2
        elif p in "bB":
            base, i = 2, 2
        elif p == "o":
            base, i = 8, 2
    if i >= len(text):
        return None
    prev_sep = base == 10          # '_' may follow a prefix, never lead a decimal
    digits: list[str] = []
    for c in text[i:]:
        if c == "_":
            if prev_sep:
                return None
            prev_sep = True
            continue
        d = _DIGITS.get(c, 99)
        if d >= base:
            return None
        prev_sep = False
        digits.append(c)
    if prev_sep:
        return None
    s = "".join(digits)
    if base != 10:
        return int(s, base)
    value = 0                      # in chunks: int() refuses > 4300 decimal digits at once
    for k in range(0, len(s), 4000):
        chunk = s[k:k + 4000]
        value = value * 10 ** len(chunk) + int(chunk)
    return value


def _follows_gate_modifier(out: list[Token], closes_modifier: bool) -> bool:
    """Tell whether the tokens so far end in a gate modifier.

    After a modifier a following ``@`` is the modifier separator, not an annotation: the
    modifier is ``ctrl``, ``negctrl``, ``inv``, or the ``)`` that closes ``ctrl(n)``,
    ``negctrl(n)`` or ``pow(k)``.

    Args:
        out: The tokens emitted so far, in source order.
        closes_modifier: Whether the ``(`` matching the last ``)`` follows ``ctrl``,
            ``negctrl`` or ``pow``.

    Returns:
        True when the last token ends a gate modifier.
    """
    if not out:
        return False
    last = out[-1]
    if last.kind == KEYWORD and last.text in ("ctrl", "negctrl", "inv"):
        return True
    return closes_modifier and last.is_punct(")")


def tokenize(src: str, filename: str | None = None) -> list[Token]:
    """Split ``src`` into tokens; the last one is always the ``eof`` token.

    Args:
        src: The OpenQASM 3 source text.
        filename: The file name used in error locations, or None for ``<string>``.

    Returns:
        The tokens in source order, ending in the ``eof`` token.

    Raises:
        CircuitError: ``CIRCUIT_SYNTAX`` for an unclosed block comment or string,
            ``CIRCUIT_EXPRESSION`` for a malformed numeric literal; located at its start.
    """
    out: list[Token] = []
    n = len(src)
    pos = 0
    line = 1
    line_start = 0                 # index of the first character of the current line
    parens: list[bool] = []        # per open "(": whether it follows ctrl, negctrl or pow
    closes_modifier = False        # the entry of the "(" that the last ")" closed

    def consume(end: int) -> None:
        """Advance ``pos`` to ``end``, keeping ``line`` and ``line_start`` current.

        Args:
            end: The index to advance to; the newlines in ``src[pos:end]`` are counted.
        """
        nonlocal pos, line, line_start
        nl = src.count("\n", pos, end)
        if nl:
            line += nl
            line_start = src.rindex("\n", pos, end) + 1
        pos = end

    while True:
        # whitespace and comments
        while pos < n:
            c = src[pos]
            if c in " \t\r\n":
                consume(cast(re.Match[str], _SPACE.match(src, pos)).end())  # c is a space
            elif src.startswith("//", pos):
                end = src.find("\n", pos)
                consume(n if end < 0 else end)
            elif src.startswith("/*", pos):
                end = src.find("*/", pos + 2)
                if end < 0:
                    raise_at("CIRCUIT_SYNTAX", filename, line, pos - line_start + 1,
                             "block comment opened here is never closed", "add the closing */")
                consume(end + 2)
            else:
                break
        col = pos - line_start + 1
        if pos >= n:
            eof_line, eof_col = line, col
            if col == 1 and line > 1:  # just past the last character of the last line
                prev_start = src.rfind("\n", 0, pos - 1) + 1
                eof_line, eof_col = line - 1, pos - prev_start
            out.append(Token(EOF, "", eof_line, eof_col))
            return out
        c = src[pos]
        if c == "@":
            nxt = src[pos + 1] if pos + 1 < n else ""
            if (_follows_gate_modifier(out, closes_modifier)
                    or not (nxt == "_" or (nxt.isascii() and nxt.isalpha()))):
                out.append(Token(PUNCT, "@", line, col))
                consume(pos + 1)
                continue
            # the name pattern ends in `*`, so it always matches
            end = cast(re.Match[str], _ANNOTATION_NAME.match(src, pos + 1)).end()
            out.append(Token(ANNOTATION, src[pos + 1:end], line, col))
            consume(end)
            continue
        m = _IDENT.match(src, pos)
        if m:
            text = m.group()
            out.append(Token(KEYWORD if text in KEYWORDS else IDENT, text, line, col))
            consume(m.end())
            continue
        if "0" <= c <= "9" or (c == "." and pos + 1 < n and "0" <= src[pos + 1] <= "9"):
            out.append(_read_number(src, pos, line, col, filename))
            consume(pos + len(out[-1].text))
            continue
        if c in "\"'":
            j = pos + 1
            chars: list[str] = []
            while j < n and src[j] != c:
                if src[j] == "\\" and j + 1 < n:
                    j += 1                 # keep the escaped character
                chars.append(src[j])
                j += 1
            if j >= n:
                raise_at("CIRCUIT_SYNTAX", filename, line, col,
                         "string literal opened here is never closed")
            out.append(Token(STRING, "".join(chars), line, col))
            consume(j + 1)
            continue
        two = src[pos:pos + 2]
        if two in _TWO_CHAR:
            out.append(Token(PUNCT, two, line, col))
            consume(pos + 2)
            continue
        if c == "(":
            parens.append(bool(out) and out[-1].kind == KEYWORD
                          and out[-1].text in ("ctrl", "negctrl", "pow"))
        elif c == ")":
            closes_modifier = bool(parens) and parens.pop()
        out.append(Token(PUNCT, c, line, col))
        consume(pos + 1)


def _read_number(src: str, pos: int, line: int, col: int, filename: str | None) -> Token:
    """Read the number token at ``pos``.

    Args:
        src: The source text.
        pos: The index of the literal's first character, a digit or a ``.`` before one.
        line: The 1-based line of ``pos``.
        col: The 1-based column of ``pos``.
        filename: The file name used in error locations, or None.

    Returns:
        The ``number`` token, its ``value`` the literal as a double.

    Raises:
        CircuitError: ``CIRCUIT_EXPRESSION`` for an invalid prefixed integer, an exponent
            with no digits, a misplaced ``_`` separator, or a decimal literal that
            overflows a double.
    """
    m = _PREFIXED.match(src, pos)
    if m:
        text = m.group()
        v = parse_uint_text(text)
        if v is None:
            raise_at("CIRCUIT_EXPRESSION", filename, line, col, f"invalid integer literal '{text}'",
                     "write hex as 0x1F, binary as 0b101, octal as 0o17, with single '_' "
                     "separators between digits")
        try:
            value = float(v)
        except OverflowError:
            value = float("inf")   # as UIntLiteral::to_double; the expression reports it
        return Token(NUMBER, text, line, col, value)
    text = cast(re.Match[str], _DECIMAL.match(src, pos)).group()  # src[pos] starts a number
    if text[-1] in "eE+-":
        raise_at("CIRCUIT_EXPRESSION", filename, line, col,
                 f"malformed numeric literal '{text}' (exponent has no digits)")
    if "_" in text:
        int_part = re.split(r"[.eE]", text, maxsplit=1)[0]
        if parse_uint_text(int_part) is None:
            raise_at("CIRCUIT_EXPRESSION", filename, line, col,
                     f"invalid numeric literal '{text}' (a '_' separator must sit between "
                     "two digits)")
    value = float(text.replace("_", ""))
    if value in (float("inf"), float("-inf")):
        raise_at("CIRCUIT_EXPRESSION", filename, line, col,
                 f"invalid numeric literal '{text}' (out of range or malformed)")
    return Token(NUMBER, text, line, col, value)


__all__ = [
    "ANNOTATION", "EOF", "IDENT", "KEYWORD", "KEYWORDS", "NUMBER", "PUNCT", "STRING", "Token",
    "make_loc", "parse_uint_text", "raise_at", "tokenize",
]
