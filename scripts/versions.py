"""Every written version in the distribution, with its source.

The distribution's version is written in more places than the manifest, and
each one declares a source. This module
is the one table of them. `set-version.py` writes the surfaces whose source is
the manifest; `check-versions.py` compares every surface with its source.

Sources:

* ``manifest``: the version in `empyrean/Cargo.toml`, exactly (`0.12.0-rc.0`).
* ``manifest-pep440``: the same number in PEP 440 form (`0.12.0rc0`).
* ``manifest-base``: the number without its state (`0.12.0` for `0.12.0-dev`,
  `0.12.0-rc.0` and `0.12.0` alike).
* ``abi``: the C ABI constant, which encodes the manifest's major and minor
  only: `(major * 100 + minor) * 100`.
* ``last-tag``: the most recent version tag reachable from HEAD; the cut sets
  these, all of them, just before its tag exists (`is_untagged_cut`), and they
  do not move while the manifest reads `-dev`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MEMBERS = ["empyrean", "empyrean-sys", "empyrean-c", "empyrean-cli", "empyrean-py"]

VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-(dev|rc\.(\d+)))?$")


class VersionError(Exception):
    """A version string or surface that the rule does not admit."""


def parse(version: str) -> tuple[int, int, int, str | None, int | None]:
    m = VERSION_RE.match(version)
    if not m:
        raise VersionError(
            f"{version!r} is not a distribution version: expected X.Y.Z, X.Y.Z-dev or X.Y.Z-rc.N"
        )
    major, minor, patch = (int(m.group(i)) for i in (1, 2, 3))
    state = m.group(4)
    rc = int(m.group(5)) if m.group(5) is not None else None
    return major, minor, patch, ("rc" if rc is not None else state), rc


def base(version: str) -> str:
    major, minor, patch, _, _ = parse(version)
    return f"{major}.{minor}.{patch}"


def pep440(version: str) -> str:
    major, minor, patch, state, rc = parse(version)
    core = f"{major}.{minor}.{patch}"
    if state == "rc":
        return f"{core}rc{rc}"
    if state == "dev":
        return f"{core}.dev0"
    return core


def abi(version: str) -> int:
    major, minor, _, _, _ = parse(version)
    return (major * 100 + minor) * 100


@dataclass
class Surface:
    """One place a version is written."""

    name: str
    path: str
    source: str  # manifest | manifest-pep440 | manifest-base | abi | last-tag
    read: Callable[[str], str | None]
    write: Callable[[str, str], str] | None  # (text, value) -> text; None: check only


def _find(pattern: str, text: str, flags: int = re.M) -> str | None:
    m = re.search(pattern, text, flags)
    return m.group(1) if m else None


def _cargo_package_version() -> tuple[Callable[[str], str | None], Callable[[str, str], str]]:
    pat = r'(\A.*?^\[package\].*?^version = ")([^"]+)(")'

    def read(text: str) -> str | None:
        m = re.search(r'^\[package\].*?^version = "([^"]+)"', text, re.M | re.S)
        return m.group(1) if m else None

    def write(text: str, value: str) -> str:
        new, n = re.subn(
            r'(^\[package\].*?^version = ")([^"]+)(")',
            lambda m: m.group(1) + value + m.group(3),
            text,
            count=1,
            flags=re.M | re.S,
        )
        if n != 1:
            raise VersionError("Cargo.toml [package] version not found")
        return new

    return read, write


def _member_requirements(member: str):
    """`version = "..."` on dependency lines that name a sibling by path."""
    line_re = re.compile(
        r'^(?P<head>[A-Za-z0-9_-]+ = \{[^}\n]*path = "\.\./(?P<dep>' + "|".join(MEMBERS) + r')"[^}\n]*version = ")(?P<v>[^"]+)(?P<tail>")',
        re.M,
    )

    def read(text: str) -> str | None:
        vs = {m.group("v") for m in line_re.finditer(text)}
        if not vs:
            return None
        if len(vs) > 1:
            return "mixed:" + ",".join(sorted(vs))
        return vs.pop()

    def write(text: str, value: str) -> str:
        return line_re.sub(lambda m: m.group("head") + value + m.group("tail"), text)

    return read, write


def surfaces(root: Path) -> list[Surface]:
    out: list[Surface] = []
    cread, cwrite = _cargo_package_version()
    for m in MEMBERS:
        out.append(Surface(f"{m} package version", f"{m}/Cargo.toml", "manifest", cread, cwrite))
    for m in MEMBERS:
        text = (root / m / "Cargo.toml").read_text()
        rread, rwrite = _member_requirements(m)
        if rread(text) is not None:
            out.append(Surface(f"{m} requirements on its siblings", f"{m}/Cargo.toml", "manifest", rread, rwrite))
    out.append(
        Surface(
            "pyproject.toml version",
            "empyrean-py/pyproject.toml",
            "manifest-pep440",
            lambda t: _find(r'^\[project\].*?^version = "([^"]+)"', t, re.M | re.S),
            lambda t, v: re.sub(
                r'(^\[project\].*?^version = ")([^"]+)(")',
                lambda m: m.group(1) + v + m.group(3),
                t,
                count=1,
                flags=re.M | re.S,
            ),
        )
    )
    out.append(
        Surface(
            "plugin manifest version",
            "plugins/empyrean/.claude-plugin/plugin.json",
            "manifest",
            lambda t: json.loads(t).get("version"),
            lambda t, v: re.sub(r'("version":\s*")[^"]+(")', lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "README version of the tree",
            "README.md",
            "manifest-base",
            lambda t: _find(r"In\s+development: \*\*([^*]+)\*\*", t),
            lambda t, v: re.sub(r"(In\s+development: \*\*)[^*]+(\*\*)", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "skill documented version",
            "plugins/empyrean/skills/empyrean/SKILL.md",
            "manifest-pep440",
            lambda t: _find(r"This skill documents empyrean (\S+)\.", t),
            lambda t, v: re.sub(r"(This skill documents empyrean )\S+?(\.\s)", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "C ABI constant (empyrean-c)",
            "empyrean-c/src/od.rs",
            "abi",
            lambda t: _find(r"pub const EMPYREAN_ABI_VERSION: u32 = (\d+);", t),
            lambda t, v: re.sub(r"(pub const EMPYREAN_ABI_VERSION: u32 = )\d+(;)", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "C ABI constant (empyrean-sys bindings)",
            "empyrean-sys/src/bindings.rs",
            "abi",
            lambda t: _find(r"pub const EMPYREAN_ABI_VERSION: u32 = (\d+);", t),
            lambda t, v: re.sub(r"(pub const EMPYREAN_ABI_VERSION: u32 = )\d+(;)", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "C ABI constant (header)",
            "include/empyrean.h",
            "abi",
            lambda t: _find(r"#define EMPYREAN_ABI_VERSION (\d+)", t),
            lambda t, v: re.sub(r"(#define EMPYREAN_ABI_VERSION )\d+()", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "C ABI constant (empyrean-c README)",
            "empyrean-c/README.md",
            "abi",
            lambda t: _find(r"in the \d+\.\d+\.\d+ cycle, reports\s+`(\d+)`", t),
            lambda t, v: re.sub(r"(cycle, reports\s+`)\d+(`)", lambda m: m.group(1) + v + m.group(2), t, count=1),
        )
    )
    out.append(
        Surface(
            "citation version",
            "CITATION.cff",
            "last-tag",
            lambda t: _find(r"^version: (\S+)", t),
            lambda t, v: re.sub(r"(^version: )\S+()", lambda m: m.group(1) + v + m.group(2), t, count=1, flags=re.M),
        )
    )
    for name, path in [
        ("README current release", "README.md"),
        ("README current release (empyrean-py)", "empyrean-py/README.md"),
        ("README current release (empyrean-cli)", "empyrean-cli/README.md"),
    ]:
        out.append(
            Surface(
                name,
                path,
                "last-tag",
                lambda t: _find(r"Current release: \*\*([^*]+)\*\*", t),
                lambda t, v: re.sub(r"(Current release: \*\*)[^*]+(\*\*)", lambda m: m.group(1) + v + m.group(2), t, count=1),
            )
        )
    # The line a reader copies into their own Cargo.toml.
    for crate in ["empyrean", "empyrean-sys"]:
        out.append(
            Surface(
                f"README dependency line ({crate})",
                f"{crate}/README.md",
                "last-tag",
                lambda t, c=crate: _find(rf'^{c} = "([^"]+)"', t),
                lambda t, v, c=crate: re.sub(rf'(^{c} = ")[^"]+(")', lambda m: m.group(1) + v + m.group(2), t, count=1, flags=re.M),
            )
        )
    return out


def manifest_version(root: Path) -> str:
    v = _find(r'^\[package\].*?^version = "([^"]+)"', (root / "empyrean/Cargo.toml").read_text(), re.M | re.S)
    if v is None:
        raise VersionError("empyrean/Cargo.toml has no [package] version")
    parse(v)
    return v


def last_tag(root: Path) -> str:
    """The version of the most recent `v*` tag reachable from HEAD, no `v`."""
    r = subprocess.run(
        ["git", "-C", str(root), "describe", "--tags", "--abbrev=0", "--match", "v*"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise VersionError(
            "no version tag is reachable from HEAD (fetch tags: `git fetch --tags`): "
            + r.stderr.strip()
        )
    return r.stdout.strip().removeprefix("v")


def is_untagged_cut(root: Path, manifest: str, tag: str) -> bool:
    """Whether the tree is a cut whose tag is not pushed yet.

    The cut sets every ``last-tag`` surface to the version about to be tagged,
    so on that commit, and until the tag lands, all of them read the manifest
    and the last reachable tag is the release before. A ``-dev`` manifest is
    never a cut.
    """
    if parse(manifest)[3] == "dev" or manifest == tag:
        return False
    reads = {s.read((root / s.path).read_text()) for s in surfaces(root) if s.source == "last-tag"}
    return reads == {manifest}


def expected(source: str, manifest: str, tag: str | None) -> str:
    if source == "manifest":
        return manifest
    if source == "manifest-pep440":
        return pep440(manifest)
    if source == "manifest-base":
        return base(manifest)
    if source == "abi":
        return str(abi(manifest))
    if source == "last-tag":
        if tag is None:
            raise VersionError("a last-tag surface was asked for without a tag")
        return tag
    raise VersionError(f"unknown source {source!r}")


def lockfile_members(text: str, value: str) -> str:
    """Move the member crates' own entries in Cargo.lock to `value`."""
    for m in MEMBERS:
        text, n = re.subn(
            rf'(\[\[package\]\]\nname = "{re.escape(m)}"\nversion = ")[^"]+(")',
            lambda mm: mm.group(1) + value + mm.group(2),
            text,
            count=1,
        )
        if n != 1:
            raise VersionError(f"Cargo.lock has no entry for {m}")
    return text


def lockfile_versions(text: str) -> dict[str, str | None]:
    return {
        m: _find(rf'\[\[package\]\]\nname = "{re.escape(m)}"\nversion = "([^"]+)"', text) for m in MEMBERS
    }
