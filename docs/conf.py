# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sphinx configuration of the QhubSim-lite documentation.

Build the site with ``sphinx-build -W -b html docs docs/_build/html`` after
``pip install -e ".[docs]"``. The pages are Markdown (MyST); the API reference is generated
from the docstrings of ``src/qhubsim`` (autodoc with napoleon for the Google style).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from pygments.lexers import get_lexer_by_name
from sphinx.highlighting import lexers

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))   # autodoc imports the package from the source tree
_INIT = (_ROOT / "src" / "qhubsim" / "__init__.py").read_text(encoding="utf-8")

project = "QhubSim-lite"
author = "Shusen Liu"
copyright = "2025-2026, Beijing Zhongke Liangshu Technology Co., Ltd."
release = re.search(r'^__version__ = "([^"]+)"', _INIT, re.MULTILINE).group(1)  # type: ignore[union-attr]
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build"]
source_suffix = {".md": "markdown"}
root_doc = "index"

# ---- Markdown: anchors as GitHub makes them, so one link works there and on the site.
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 4

# ---- API reference
# A constant's value is left out: its docstring says what it holds, and a long table or
# text would otherwise be printed in full. Types are added to the arguments a docstring
# describes, so a class does not list its fields a second time without descriptions.
autodoc_default_options = {"members": True, "member-order": "bysource", "no-value": True}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_type_aliases = {"Op": "qhubsim.ir.Op"}
autodoc_class_signature = "mixed"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True     # a class's Attributes section, not a second entry per field
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# ---- HTML
html_theme = "furo"
html_title = "QhubSim-lite"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False
html_theme_options = {
    "source_repository": "https://github.com/qhub-cn/QhubSim-lite",
    "source_branch": "main",
    "source_directory": "docs/",
    "top_of_page_buttons": ["view", "edit"],
    "navigation_with_keys": True,
    "light_css_variables": {
        "color-brand-primary": "#1f5fd1",
        "color-brand-content": "#1f5fd1",
        "font-stack": "Inter, -apple-system, 'Segoe UI', 'PingFang SC', "
                      "'Microsoft YaHei', sans-serif",
        "font-stack--monospace": "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, "
                                 "monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#7aa7ff",
        "color-brand-content": "#7aa7ff",
    },
}
pygments_style = "friendly"
pygments_dark_style = "monokai"
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

# ---- OpenQASM has no Pygments lexer; C's handles its comments, numbers and punctuation.
lexers["qasm"] = get_lexer_by_name("c")
lexers["jsonc"] = get_lexer_by_name("json")
# A JSON example that elides a timing with an ellipsis is shown without highlighting.
suppress_warnings = ["misc.highlighting_failure"]


def _escape_bars(app: Any, what: str, name: str, obj: Any, options: Any,
                 lines: list[str]) -> None:
    """Adapt a docstring to reStructuredText before autodoc parses it.

    A ``|`` outside inline literals is escaped, so a ket such as |0> is not read as a
    substitution, and an underlined heading becomes a rubric, so the same heading in two
    modules does not make two sections of one name.

    Args:
        app: The Sphinx application.
        what: The kind of object the docstring belongs to.
        name: Its full name.
        obj: The object.
        options: The autodoc options.
        lines: The docstring's lines, edited in place.
    """
    for i, line in enumerate(lines):
        parts = line.split("``")
        parts[::2] = [part.replace("|", "\\|") for part in parts[::2]]
        lines[i] = "``".join(parts)
    for i in range(len(lines) - 1):
        rule = lines[i + 1].strip()
        if lines[i].strip() and len(rule) >= 3 and set(rule) <= {"-"} | {"="} | {"~"} \
                and len(set(rule)) == 1:
            lines[i], lines[i + 1] = f".. rubric:: {lines[i].strip()}", ""


def setup(app: Any) -> None:
    """Register the docstring hook.

    Args:
        app: The Sphinx application.
    """
    app.connect("autodoc-process-docstring", _escape_bars)
