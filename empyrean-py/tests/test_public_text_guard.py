"""Guard: public text carries no em dash, en dash, `AU` or tracker id.

The Python package's docstrings, its runtime strings and the repository's
public documents (README files, the changelog, the C header, the docs
sources, the agent skill) are read by users, so none of them may hold
U+2014, U+2013, the unit written ``AU`` outside a code span (it is ``au``), or
an issue-tracker id (``empyrean-`` followed by an id, or a ``bd ...``
command). The Rust side has the same guard over its string literals and doc
comments (``empyrean/tests/test_runtime_text_guard.rs``).

Python source is scanned token by token: strings (docstrings included) and
comments. Documents are scanned whole. Tests and generated bindings are not
public text and are not scanned.
"""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = ROOT / "empyrean-py" / "python" / "empyrean"

DOC_FILES = [
    "README.md",
    "CHANGELOG.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "empyrean/README.md",
    "empyrean-c/README.md",
    "empyrean-cli/README.md",
    "empyrean-py/README.md",
    "empyrean-sys/README.md",
    "include/empyrean.h",
]
DOC_DIRS = ["empyrean-py/docs", "plugins"]
DOC_SUFFIXES = {".md", ".rst", ".txt"}

AU_WORD = re.compile(r"(?<![\w<.:])AU(?![\w>:])")
ID_TAG = re.compile(r"empyrean-([a-z0-9]+)")


def violation(text: str) -> str | None:
    """Why `text` may not appear in public copy, or None."""
    for ch, name in (("\u2014", "em dash U+2014"), ("\u2013", "en dash U+2013")):
        if ch in text:
            return name
    # `AU` is a unit name here only outside a code span: `Orbits<AU>` is a type.
    outside = "".join(part for i, part in enumerate(text.split("`")) if i % 2 == 0)
    if AU_WORD.search(outside):
        return "`AU` (write `au`)"
    for m in ID_TAG.finditer(text):
        suffix = m.group(1)
        after = text[m.end() : m.end() + 2]
        dotted = after[:1] == "." and after[1:2].isdigit()
        if (3 <= len(suffix) <= 5 and any(c.isdigit() for c in suffix)) or (
            dotted and len(suffix) >= 3
        ):
            return f"tracker id `empyrean-{suffix}`"
    if re.search(r"(?<![\w])bd [a-z]", text):
        return "tracker command `bd ...`"
    return None


def python_text(path: Path):
    """(line, text) of every string and comment token in a Python file."""
    src = path.read_text(encoding="utf-8")
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.STRING, tokenize.COMMENT):
            yield tok.start[0], tok.string


def doc_paths() -> list[Path]:
    out = [ROOT / f for f in DOC_FILES if (ROOT / f).exists()]
    for d in DOC_DIRS:
        out += sorted(
            p
            for p in (ROOT / d).rglob("*")
            if p.is_file()
            and p.suffix in DOC_SUFFIXES
            and "_build" not in p.parts
            and ".venv" not in p.parts
        )
    return out


def test_python_strings_docstrings_and_comments_carry_no_forbidden_text() -> None:
    files = sorted(PYTHON_SRC.rglob("*.py"))
    assert len(files) > 40, f"found only {len(files)} package files"
    bad = []
    for f in files:
        for line, text in python_text(f):
            why = violation(text)
            if why:
                bad.append(f"{f.relative_to(ROOT)}:{line}: {why}")
    assert not bad, f"public Python text has {len(bad)} violation(s):\n" + "\n".join(bad)


def test_public_documents_carry_no_forbidden_text() -> None:
    paths = doc_paths()
    assert len(paths) > 10, f"found only {len(paths)} documents"
    assert ROOT / "include" / "empyrean.h" in paths and ROOT / "CHANGELOG.md" in paths
    bad = []
    for p in paths:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            why = violation(line)
            if why:
                bad.append(f"{p.relative_to(ROOT)}:{n}: {why}")
    assert not bad, f"public documents have {len(bad)} violation(s):\n" + "\n".join(bad)


def test_the_guard_detects_what_it_forbids() -> None:
    assert violation("a \u2014 b") == "em dash U+2014"
    assert violation("1\u20132") == "en dash U+2013"
    assert "AU" in violation("distance in AU")
    assert "AU" in violation("speed 1 AU/day")
    assert "tracker id" in violation("see empyrean-6m1j5 for")
    assert "tracker id" in violation("see empyrean-ort.1 for")
    assert "bd" in violation("run bd show x")


def test_the_guard_passes_what_it_must() -> None:
    assert violation("`Orbits<AU>` is a type") is None
    assert violation("AUTO and AUX and NAU and au") is None
    assert violation("pip install empyrean-py") is None
    assert violation("the empyrean-cli binary and empyrean-core") is None
    assert violation("abd show") is None


def test_the_guard_reads_docstrings_and_comments(tmp_path: Path) -> None:
    f = tmp_path / "m.py"
    f.write_text('"""Doc \u2014 bad."""\n\ndef g():\n    x = 1  # AU here\n    return "fine"\n')
    found = [(ln, violation(t)) for ln, t in python_text(f)]
    assert (1, "em dash U+2014") in found
    assert any(ln == 4 and why and "AU" in why for ln, why in found)
    assert not any(ln == 5 and why for ln, why in found)
