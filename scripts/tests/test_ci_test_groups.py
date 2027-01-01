"""The Rust test groups of ci.yml cover every workspace member exactly once.

A crate added to the workspace and to no group would never be tested in CI;
one named in two groups would run twice. The listing proof of the test names
themselves is scripts/check-test-groups.sh.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def members() -> list[str]:
    text = (ROOT / "Cargo.toml").read_text()
    block = re.search(r"members\s*=\s*\[(.*?)\]", text, re.S).group(1)
    return sorted(re.findall(r'"([^"]+)"', block))


def grouped() -> list[str]:
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    packages: list[str] = []
    for line in re.findall(r'^\s+packages: "(.*)"$', text, re.M):
        packages += re.findall(r"-p (\S+)", line)
    return sorted(packages)


class TestGroups(unittest.TestCase):
    def test_every_member_is_in_exactly_one_group(self) -> None:
        self.assertEqual(grouped(), members())


if __name__ == "__main__":
    unittest.main()
