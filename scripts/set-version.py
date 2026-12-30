#!/usr/bin/env python3
"""Set the distribution's version on every surface whose source is the manifest.

    python3 scripts/set-version.py X.Y.Z[-dev|-rc.N] [--cut --date YYYY-MM-DD]

Writes the five member manifests and their requirements on each other, the
Cargo.lock entries of the members, `pyproject.toml` (PEP 440 form), the plugin
manifest, the skill's documented version, the README line that names the
tree's version, and the C ABI constant and its mirrors (the manifest's major
and minor). With `--cut` it also writes the surfaces whose source is the last
tag (the citation version and date, and the current release and the dependency
lines the READMEs state), which the cut sets on the commit that is tagged and
nothing else moves.

The script refuses a version the rule does not admit, a surface it cannot
find, and a `--cut` of a `-dev` version. It prints every file it changed.
`scripts/check-versions.py` compares the result.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import versions as V  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("--cut", action="store_true", help="also write the last-tag surfaces (the cut)")
    ap.add_argument("--date", help="date-released for --cut, YYYY-MM-DD")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        _, _, _, state, _ = V.parse(args.version)
        if args.cut and state == "dev":
            raise V.VersionError("a cut sets a tagged version; a -dev version is never tagged")
        if args.cut and not args.date:
            raise V.VersionError("--cut needs --date YYYY-MM-DD for the citation")
        if args.date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date):
            raise V.VersionError(f"--date {args.date!r} is not YYYY-MM-DD")
        texts: dict[str, str] = {}
        changed: list[str] = []
        for s in V.surfaces(root):
            if s.source == "last-tag" and not args.cut:
                continue
            value = V.expected(s.source, args.version, args.version if s.source == "last-tag" else None)
            p = root / s.path
            text = texts.get(s.path, p.read_text())
            new = s.write(text, value) if s.write else text
            if s.read(new) != value:
                raise V.VersionError(f"{s.name} ({s.path}): wrote {value!r} but reads back {s.read(new)!r}")
            if new != text:
                changed.append(s.path)
            texts[s.path] = new
        if args.cut:
            c = texts["CITATION.cff"]
            new = re.sub(r"(^date-released: )\S+()", lambda m: m.group(1) + args.date + m.group(2), c, count=1, flags=re.M)
            if new == c and f"date-released: {args.date}" not in c:
                raise V.VersionError("CITATION.cff has no date-released line")
            texts["CITATION.cff"] = new
        lock = root / "Cargo.lock"
        if lock.exists():
            lt = lock.read_text()
            new = V.lockfile_members(lt, args.version)
            if new != lt:
                changed.append("Cargo.lock")
            texts["Cargo.lock"] = new
        for path, text in texts.items():
            p = root / path
            if p.read_text() != text:
                p.write_text(text)
    except V.VersionError as e:
        print(f"set-version: {e}", file=sys.stderr)
        return 2
    for path in dict.fromkeys(changed):
        print(f"set {path}")
    if not changed:
        print("nothing to change: every surface already reads this version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
