# SPDX-License-Identifier: AGPL-3.0-or-later
"""The documentation's cross-references hold.

Links between ``README.md``, ``README.en.md``, ``docs/``, ``CHANGELOG.md`` and the other
Markdown files of the repository name files that exist and headings that are there, and every
Markdown file that an error hint in the package names ("QhubSim-lite's docs/qasm3.md")
exists and has the section the hint names.

An anchor is matched as GitHub makes it from a heading: lower case, every character that is
not a letter, a digit, a space, ``-`` or ``_`` dropped, each space turned into ``-``, and
``-1``, ``-2``, ... appended to repeats. A full URL of a file on this repository's ``main`` is
checked as the file it names; other links that leave the repository are not followed.
"""

from __future__ import annotations

import re
from pathlib import Path

LITE = Path(__file__).resolve().parents[1]
DOCUMENTS = [LITE / "README.md", LITE / "README.en.md", LITE / "CHANGELOG.md",
             *sorted((LITE / "docs").rglob("*.md")),
             *sorted((LITE / "tests" / "fixtures").glob("*/README.md"))]
"""The Markdown files whose links are checked."""

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
_CODE_SPAN = re.compile(r"`[^`]*`")
_LINK = re.compile(r"\[[^\]\[]*\]\(([^)\s]+)\)")
_OWN = re.compile(r"^https://(?:github\.com/qhub-cn/QhubSim-lite/blob|"
                  r"raw\.githubusercontent\.com/qhub-cn/QhubSim-lite)/main/")
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_HINT = re.compile(r"QhubSim-lite's ((?:docs/)?[\w.-]+\.md)(?:, '([^']+)')?")


def prose(text: str) -> str:
    """``text`` with the lines of fenced code blocks blanked, so line numbers still count."""
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        m = _FENCE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
            out.append("" if m else line)
            continue
        if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                and line.strip() == m.group(1):
            fence = None
        out.append("")
    return "\n".join(out)


def headings(text: str) -> list[str]:
    """The ATX headings outside fenced code, in order."""
    return [m.group(1) for line in prose(text).splitlines() if (m := _HEADING.match(line))]


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def anchors(text: str) -> set[str]:
    seen: dict[str, int] = {}
    out: set[str] = set()
    for h in headings(text):
        base = slug(h)
        n = seen.get(base, 0)
        out.add(base if n == 0 else f"{base}-{n}")
        seen[base] = n + 1
    return out


def links(text: str) -> list[tuple[int, str]]:
    """``(line, target)`` of every inline link outside code, the link text possibly spanning
    lines."""
    body = _CODE_SPAN.sub(lambda m: "code" + "\n" * m.group(0).count("\n"), prose(text))
    return [(body.count("\n", 0, m.start()) + 1, m.group(1)) for m in _LINK.finditer(body)]


def test_slug_follows_github() -> None:
    assert slug("Errors, exit codes & hints") == "errors-exit-codes--hints"
    assert slug("Layout of `src/qhubsim/`") == "layout-of-srcqhubsim"
    assert slug("Dynamic circuits: how they run") == "dynamic-circuits-how-they-run"
    assert anchors("# A\n## A\n```\n# not a heading\n```\n## A\n") == {"a", "a-1", "a-2"}
    assert links("[x](a.md#b) `[y](c.md)`\n```\n[z](d.md)\n```\n[w\nv](e.md)\n") == [
        (1, "a.md#b"), (5, "e.md")]


def test_relative_links_resolve() -> None:
    bad: list[str] = []
    checked = 0
    cache: dict[Path, set[str]] = {}
    for doc in DOCUMENTS:
        for line, target in links(doc.read_text(encoding="utf-8")):
            own = _OWN.match(target)
            if _SCHEME.match(target) and not own:       # https:, mailto: and the like
                continue
            path, _, anchor = target[own.end() if own else 0:].partition("#")
            dest = ((LITE if own else doc.parent) / path).resolve() if path else doc
            if not dest.is_relative_to(LITE):
                continue
            where = f"{doc.relative_to(LITE).as_posix()}:{line}: ({target})"
            checked += 1
            if not dest.exists():
                bad.append(f"{where}: no such file")
            elif anchor and dest.suffix != ".md":
                bad.append(f"{where}: an anchor into a file that is not Markdown")
            elif anchor:
                if dest not in cache:
                    cache[dest] = anchors(dest.read_text(encoding="utf-8"))
                if anchor not in cache[dest]:
                    bad.append(f"{where}: no heading there has this anchor")
    assert not bad, "\n".join(bad)
    assert checked >= 50, f"only {checked} links checked: is the extraction broken?"


def test_the_pypi_page_has_no_relative_link() -> None:
    """``README.md`` is the project page on PyPI, which does not resolve relative links; its
    images come from the raw address, since a ``blob`` page is not an image."""
    text = (LITE / "README.md").read_text(encoding="utf-8")
    assert [t for _, t in links(text) if not _SCHEME.match(t)] == []
    images = [t for t in re.findall(r"!\[[^\]\[]*\]\(([^)\s]+)\)", text) if _OWN.match(t)]
    assert len(images) == 4
    assert all(t.startswith("https://raw.githubusercontent.com/") for t in images)


def test_hints_name_documented_sections() -> None:
    """An error hint that sends the user to "QhubSim-lite's <file>.md" or
    "QhubSim-lite's <file>.md, '<section>'" names a Markdown file of the repository and,
    where it names a section, a heading of that file."""
    named = {(m.group(1), m.group(2)): p.relative_to(LITE).as_posix()
             for p in sorted((LITE / "src").rglob("*.py"))
             for m in _HINT.finditer(p.read_text(encoding="utf-8"))}
    assert sum(section is not None for _, section in named) >= 3, named
    bad: dict[str, str] = {}
    for (doc, section), where in named.items():
        path = LITE / doc
        if not path.is_file():
            bad[doc] = f"{where}: no such file"
        elif section is not None and section not in headings(path.read_text(encoding="utf-8")):
            bad[f"{doc}, '{section}'"] = f"{where}: no such heading"
    assert not bad, f"hints that name a file or section that is not there: {bad}"
