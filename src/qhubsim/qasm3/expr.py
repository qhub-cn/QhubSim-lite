# SPDX-License-Identifier: Apache-2.0
"""Constant expressions: a precedence-climbing evaluator of OpenQASM 3 constants.

Grammar (constants only; there are no classical variables):

* literals and ``pi``; binary ``+ - * /`` and ``**``; unary ``+ -``; parentheses;
* the functions ``sin cos tan exp ln log sqrt`` (``log`` is ``ln``);
* identifiers bound in ``env``: a custom gate's formal parameters (empty at top level).

``**`` binds tighter than unary minus and is right-associative, and its exponent is itself
a unary expression: ``-2**2`` is -4, ``2**-1`` is 0.5, ``2**3**2`` is 512.

Values are typed as OpenQASM 3 and Qiskit's importer type them. An integer literal is an
``int``; a float literal, ``pi``, a function result and a formal parameter (an angle) are
``float``. ``+ - * **`` between two ints give an int and ``/`` between two ints is integer
division floored as Python's ``//`` (``1/2`` is 0, ``-7/2`` is -4); a float operand makes
the operation a float one. An int result outside int64 continues as a float computed from
the float operands. Float arithmetic follows IEEE 754 (``1.0/0`` is inf)
and only the final value must be finite.

Parentheses, function calls and ``**`` exponents nest at most ``MAX_NESTING`` deep
(``E_CIRCUIT_EXPRESSION`` at the token that opens the next level); a run of unary signs is
read in a loop and does not nest.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import NoReturn

from qhubsim.qasm3.lexer import IDENT, KEYWORD, NUMBER, Token, parse_uint_text, raise_at

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
MAX_NESTING = 256
"""Deepest nesting of parentheses, function calls and ``**`` exponents."""

Value = int | float
"""A typed constant: an ``int`` within int64, or a ``float``."""

RECURSION_LIMIT = 10_000
"""Python frames the front end may need: the deepest input the limits accept (256 nested
ifs around a 64-deep gate expansion around a 256-level expression) takes about 3,000."""


@contextmanager
def deep_recursion() -> Iterator[None]:
    """Raise the interpreter's recursion limit to ``RECURSION_LIMIT`` for the block.

    The front end is recursive descent; its own depth limits stop runaway input, so the
    raised limit only has to cover the deepest input they accept. A limit already at or
    above ``RECURSION_LIMIT`` is left as it is; a raised one is restored on exit.
    """
    old = sys.getrecursionlimit()
    if old < RECURSION_LIMIT:
        sys.setrecursionlimit(RECURSION_LIMIT)
    try:
        yield
    finally:
        if old < RECURSION_LIMIT:
            sys.setrecursionlimit(old)


def _ieee(fn: Callable[[float], float], x: float) -> float:
    """``fn(x)`` with the IEEE result C's libm gives where Python's ``math`` raises.

    Args:
        fn: The function, a value of ``_FUNCS``.
        x: The argument.

    Returns:
        ``fn(x)``; inf where it overflows; on a domain error -inf for ``log(0)`` and NaN
        otherwise (``sqrt(-1)``, ``ln(-1)``, ``sin(inf)``).
    """
    try:
        return fn(x)
    except OverflowError:
        return math.inf
    except ValueError:             # a domain error: log(0) is -inf, everything else NaN
        return -math.inf if fn is math.log and x == 0 else math.nan


_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
    "ln": math.log, "log": math.log, "sqrt": math.sqrt,
}


def _fdiv(a: float, b: float) -> float:
    """Divide as IEEE 754 does where Python raises on a zero divisor.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        ``a / b``. For a zero ``b``: NaN when ``a`` is zero or NaN, otherwise an infinity
        whose sign is the product of the signs of ``a`` and ``b`` (``1.0/-0.0`` is -inf).
    """
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _fpow(a: float, b: float) -> float:
    """Raise ``a`` to the power ``b``, with C's ``pow`` result where ``math.pow`` raises.

    Args:
        a: The base.
        b: The exponent.

    Returns:
        ``a ** b``. Where it overflows, an infinity, negative for a negative base and an
        odd integer exponent. A zero base with a negative exponent (a pole) gives an
        infinity, signed as ``a`` for an odd integer exponent (``(-0.0) ** -1`` is -inf)
        and positive otherwise; a negative base with a non-integer exponent gives NaN.
    """
    try:
        return math.pow(a, b)
    except OverflowError:
        odd = b.is_integer() and int(b) % 2 == 1
        return -math.inf if a < 0 and odd else math.inf
    except ValueError:             # 0 ** negative is a pole, a negative base ** fraction NaN
        if a == 0:
            odd = b.is_integer() and int(b) % 2 == 1
            return math.copysign(math.inf, a) if odd else math.inf
        return math.nan


def _int_or(exact: int, fallback: Callable[..., float]) -> Value:
    """Keep an integer result that fits int64; otherwise continue as a float.

    Args:
        exact: The exact result of the operation on two ints.
        fallback: Computes the same operation on the operands as floats; called with no
            arguments, and only when ``exact`` is outside int64.

    Returns:
        ``exact`` when it lies within int64, otherwise ``fallback()``.
    """
    return exact if I64_MIN <= exact <= I64_MAX else fallback()


class _ExprParser:
    """Precedence-climbing evaluator over ``tokens`` from ``pos`` (advanced in place).

    One method per precedence level, loosest first: ``parse_add`` (``+ -``),
    ``parse_mul`` (``* /``), ``parse_unary`` (a run of signs), ``parse_pow``
    (``**``) and ``parse_atom``. Constructed from the token sequence, the start index,
    the formal parameters in scope and the file name for error locations.

    Attributes:
        toks: The token sequence; it ends in an ``eof`` token.
        pos: The index of the next token to read, advanced as the expression is read.
        env: The formal parameters in scope, name to value.
        filename: The file name used in error locations, or None.
        depth: The open levels of parentheses, function calls and ``**`` exponents,
            bounded by ``MAX_NESTING``.
    """

    def __init__(self, tokens: Sequence[Token], pos: int, env: Mapping[str, float],
                 filename: str | None) -> None:
        self.toks = tokens
        self.pos = pos
        self.env = env
        self.filename = filename
        self.depth = 0

    # ---- helpers
    def peek(self) -> Token:
        """Look at the next token without consuming it.

        Returns:
            ``toks[pos]``, or the last token (the ``eof``) once ``pos`` is past the end.
        """
        return self.toks[self.pos] if self.pos < len(self.toks) else self.toks[-1]

    def advance(self) -> Token:
        """Consume the next token; past the end the position stops moving.

        Returns:
            The token consumed, as ``peek`` returned it.
        """
        t = self.peek()
        if self.pos < len(self.toks):
            self.pos += 1
        return t

    def match(self, text: str) -> bool:
        """Consume the next token if it is the punctuation ``text``.

        Args:
            text: The punctuation to look for.

        Returns:
            True when the next token was ``text`` and has been consumed.
        """
        if self.peek().is_punct(text):
            self.pos += 1
            return True
        return False

    def fail(self, code: str, t: Token, reason: str, hint: str | None = None) -> NoReturn:
        """Raise ``CircuitError`` ``code`` located at token ``t``.

        Args:
            code: The error code.
            t: The token the error points at.
            reason: What is wrong, naming the offending value.
            hint: The remedy; None takes the code's default hint.

        Raises:
            CircuitError: Always.
        """
        raise_at(code, self.filename, t.line, t.col, reason, hint)

    def enter(self, at: Token) -> None:
        """Open one more level of parentheses, a function call or a ``**`` exponent.

        The caller decrements ``depth`` when the level closes.

        Args:
            at: The token that opens the level; an error points at it.

        Raises:
            CircuitError: ``E_CIRCUIT_EXPRESSION`` when the level would be deeper than
                ``MAX_NESTING``.
        """
        self.depth += 1
        if self.depth > MAX_NESTING:
            self.fail("CIRCUIT_EXPRESSION", at,
                      f"{at.describe()} opens nesting level {self.depth} of the constant "
                      f"expression; at most {MAX_NESTING} levels of parentheses, function "
                      "calls and `**` exponents are accepted",
                      "simplify the expression; see QhubSim-lite's docs/qasm3.md, 'Expressions'")

    # ---- grammar
    def parse_typed(self) -> Value:
        """Read a whole expression and check that its value is finite.

        Returns:
            The value: an ``int`` within int64 or a finite ``float``.

        Raises:
            CircuitError: ``E_CIRCUIT_EXPRESSION`` at the expression's first token when the
                value is an infinite or NaN float; the errors of the grammar methods.
        """
        start = self.peek()
        v = self.parse_add()
        if isinstance(v, float) and not math.isfinite(v):
            self.fail("CIRCUIT_EXPRESSION", start,
                      "the constant expression is not finite (division by zero or overflow)",
                      "angles must evaluate to a finite number")
        return v

    def parse_add(self) -> Value:
        """Read a sum, ``mul (('+' | '-') mul)*``, left to right.

        Between two ints the result is an int, continuing as a float outside int64; a
        float operand makes the operation a float one.

        Returns:
            The value of the sum.
        """
        v = self.parse_mul()
        while True:
            if self.match("+"):
                r = self.parse_mul()
                v = (_int_or(v + r, lambda a=v, b=r: float(a) + float(b))
                     if isinstance(v, int) and isinstance(r, int) else float(v) + float(r))
            elif self.match("-"):
                r = self.parse_mul()
                v = (_int_or(v - r, lambda a=v, b=r: float(a) - float(b))
                     if isinstance(v, int) and isinstance(r, int) else float(v) - float(r))
            else:
                return v

    def parse_mul(self) -> Value:
        """Read a product, ``unary (('*' | '/') unary)*``, left to right.

        Between two ints ``*`` gives an int and ``/`` is integer division floored as
        Python's ``//``, both continuing as a float outside int64; a float operand makes
        the operation a float one, with ``/`` by zero as in ``_fdiv``.

        Returns:
            The value of the product.

        Raises:
            CircuitError: ``E_CIRCUIT_EXPRESSION`` at the ``/`` of an integer division by
                zero.
        """
        v = self.parse_unary()
        while True:
            if self.match("*"):
                r = self.parse_unary()
                v = (_int_or(v * r, lambda a=v, b=r: float(a) * float(b))
                     if isinstance(v, int) and isinstance(r, int) else float(v) * float(r))
            elif self.peek().is_punct("/"):
                at = self.advance()
                r = self.parse_unary()
                if isinstance(v, int) and isinstance(r, int):
                    if r == 0:
                        self.fail("CIRCUIT_EXPRESSION", at, "integer division by zero",
                                  "between two integers `/` is integer division; write 1.0/2 "
                                  "for 0.5")
                    v = _int_or(v // r, lambda a=v, b=r: float(a) / float(b))
                else:
                    v = _fdiv(float(v), float(r))
            else:
                return v

    def parse_unary(self) -> Value:
        """Read a run of unary signs and the power expression they apply to.

        The signs are read in a loop, so a long run does not nest. Negating the int64
        minimum continues as a float.

        Returns:
            The value of the power expression, negated once per ``-``.
        """
        negations = 0
        while True:
            if self.match("-"):
                negations += 1
            elif not self.match("+"):
                break
        v = self.parse_pow()
        for _ in range(negations):
            v = (-v if v != I64_MIN else -float(v)) if isinstance(v, int) else -v
        return v

    def parse_pow(self) -> Value:
        """Read an atom and an optional ``** unary`` exponent.

        The exponent is a unary expression read by ``parse_unary``, so ``**`` is
        right-associative and takes a signed exponent; each exponent opens a nesting
        level.

        Returns:
            The atom's value, raised to the exponent when there is one.
        """
        v = self.parse_atom()
        if self.peek().is_punct("**"):
            at = self.advance()
            self.enter(at)
            rhs = self.parse_unary()   # right-associative; a signed exponent is allowed
            self.depth -= 1
            v = self._pow(v, rhs)
        return v

    @staticmethod
    def _pow(a: Value, b: Value) -> Value:
        """Raise ``a`` to the power ``b``, keeping an int result while it fits int64.

        Args:
            a: The base.
            b: The exponent.

        Returns:
            An ``int`` when both operands are ints, ``b >= 0`` and every partial product
            fits int64; otherwise ``_fpow`` of the operands as floats.
        """
        if isinstance(a, int) and isinstance(b, int) and b >= 0:
            # squaring with an int64 bound at every step (pow_values): any exponent costs
            # O(log b) and an overflow continues as a float
            res, base, e = 1, a, b
            while e > 0:
                if e & 1:
                    res *= base
                    if not I64_MIN <= res <= I64_MAX:
                        break
                e >>= 1
                if e > 0:
                    base *= base
                    if not I64_MIN <= base <= I64_MAX:
                        break
            else:
                return res
        return _fpow(float(a), float(b))

    def parse_atom(self) -> Value:
        """Read an atom: a literal, ``pi``, ``(expr)``, a function call or a formal parameter.

        A number literal is an ``int`` when it is an integer literal within int64 and its
        double ``value`` otherwise; ``pi``, a function result and a formal parameter are
        floats.

        Returns:
            The value of the atom.

        Raises:
            CircuitError: ``E_CIRCUIT_SYNTAX`` for a missing ``)`` or a token that cannot
                start an expression; ``E_CIRCUIT_UNKNOWN_IDENTIFIER`` for an unknown function
                or identifier; ``E_CIRCUIT_EXPRESSION`` past ``MAX_NESTING``.
        """
        t = self.peek()
        if t.kind == NUMBER:
            self.advance()
            iv = parse_uint_text(t.text)
            if iv is not None and iv <= I64_MAX:
                return iv
            return t.value
        if t.kind == KEYWORD and t.text == "pi":
            self.advance()
            return math.pi
        if t.is_punct("("):
            self.advance()
            self.enter(t)
            v = self.parse_add()
            self.depth -= 1
            if not self.match(")"):
                p = self.peek()
                self.fail("CIRCUIT_SYNTAX", p,
                          f"expected ')' to close the expression, found {p.describe()}")
            return v
        if t.kind == IDENT:
            self.advance()
            if self.peek().is_punct("("):
                self.advance()
                self.enter(t)
                a = float(self.parse_add())
                self.depth -= 1
                if not self.match(")"):
                    p = self.peek()
                    self.fail("CIRCUIT_SYNTAX", p, f"expected ')' after the argument of "
                              f"'{t.text}', found {p.describe()}")
                fn = _FUNCS.get(t.text)
                if fn is None:
                    self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", t,
                              f"unknown function '{t.text}' in a constant expression",
                              "the functions are sin, cos, tan, exp, ln, log, sqrt")
                return _ieee(fn, a)
            if t.text in self.env:     # a formal parameter is an angle: a float
                return float(self.env[t.text])
            self.fail("CIRCUIT_UNKNOWN_IDENTIFIER", t,
                      f"unknown identifier '{t.text}' in a constant expression",
                      "only numbers, pi, the math functions and a gate's formal parameters "
                      "may appear in an angle")
        self.fail("CIRCUIT_SYNTAX", t, f"expected a constant expression, found {t.describe()}")


def evaluate(tokens: Sequence[Token], pos: int, env: Mapping[str, float] | None = None,
             filename: str | None = None) -> tuple[Value, int]:
    """Evaluate the constant expression starting at ``tokens[pos]``.

    ``tokens`` must end in an ``eof`` token (the lexer's output and a captured gate body
    do), so a truncated expression stops there.

    Args:
        tokens: The token sequence, ending in an ``eof`` token.
        pos: The index of the expression's first token.
        env: The formal parameters in scope, name to value; None or empty at top level.
        filename: The file name used in error locations, or None.

    Returns:
        ``(value, next_pos)``: an ``int`` within int64 or a finite ``float``, and the index
        of the first token after the expression.

    Raises:
        CircuitError: ``E_CIRCUIT_SYNTAX``, ``E_CIRCUIT_EXPRESSION`` or
            ``E_CIRCUIT_UNKNOWN_IDENTIFIER``, located at the offending token.
    """
    p = _ExprParser(tokens, pos, env or {}, filename)
    with deep_recursion():
        v = p.parse_typed()
    return v, p.pos


__all__ = ["I64_MAX", "I64_MIN", "MAX_NESTING", "RECURSION_LIMIT", "Value", "deep_recursion",
           "evaluate"]
