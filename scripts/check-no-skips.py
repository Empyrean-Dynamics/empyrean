#!/usr/bin/env python3
"""Fail when a pytest run's summary reports a skipped test.

A test of this suite never skips: what it needs is there, or it fails and
names it. Pass the saved pytest output (`pytest ... 2>&1 | tee pytest.log`);
the final summary line is read, so a new `pytest.skip`, `skipif` or
`importorskip` that takes effect turns the job red instead of passing
quietly. A log with no summary line fails too: nothing was proved.

Usage: check-no-skips.py <pytest-output-file>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_SUMMARY = re.compile(r"\bin \d+(?:\.\d+)?s\b")
_WORDS = re.compile(
    r"\b\d+ (?:passed|failed|skipped|error|errors|xfailed|xpassed|deselected)\b"
)
_SKIPPED = re.compile(r"\b(\d+) skipped\b")


def skipped_count(text: str) -> int | None:
    """The skipped count of the last summary line, or None with no summary."""
    for line in reversed(text.splitlines()):
        if _SUMMARY.search(line) and _WORDS.search(line):
            found = _SKIPPED.search(line)
            return int(found.group(1)) if found else 0
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[1])
    if not path.is_file():
        print(f"::error::no pytest output at {path}: nothing to check", file=sys.stderr)
        return 1
    count = skipped_count(path.read_text(errors="replace"))
    if count is None:
        print(
            f"::error::no pytest summary line in {path}: nothing was proved",
            file=sys.stderr,
        )
        return 1
    if count:
        print(
            f"::error::{count} test(s) skipped: a test of this suite never skips; "
            "what it needs must be there, or it must fail naming it",
            file=sys.stderr,
        )
        return 1
    print("no skipped tests")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
