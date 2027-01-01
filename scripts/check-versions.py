#!/usr/bin/env python3
"""Compare every written version with its source.

    python3 scripts/check-versions.py [--tag X.Y.Z] [--root DIR]

Reads the manifest version from `empyrean/Cargo.toml`, finds the last version
tag reachable from HEAD (or takes `--tag`), and checks every surface in
`scripts/versions.py` against the source it declares. Prints one line per
surface and exits 1 when any differs, naming the surface, its file, what it
reads and what its source says. Exits 2 on a malformed tree.

The cut is committed before its tag exists. When every last-tag surface
already names the manifest's version, and that version is one that is tagged
(never `-dev`), the tree is read as that cut and the surfaces are compared
with the manifest. A cut that moved only some of them fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import versions as V  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", help="the last tag's version, without the v (default: git describe)")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        manifest = V.manifest_version(root)
        tag = args.tag if args.tag is not None else V.last_tag(root)
        bad = 0
        print(f"manifest {manifest}; last tag {tag}")
        if args.tag is None and V.is_untagged_cut(root, manifest, tag):
            print(f"the cut of {manifest}, not tagged yet")
            tag = manifest
        for s in V.surfaces(root):
            want = V.expected(s.source, manifest, tag)
            got = s.read((root / s.path).read_text())
            ok = got == want
            bad += not ok
            print(f"  {'OK ' if ok else 'BAD'} {s.name} [{s.path}] reads {got!r}, {s.source} says {want!r}")
        lock = root / "Cargo.lock"
        if lock.exists():
            for m, got in V.lockfile_versions(lock.read_text()).items():
                ok = got == manifest
                bad += not ok
                print(f"  {'OK ' if ok else 'BAD'} Cargo.lock entry {m} reads {got!r}, manifest says {manifest!r}")
    except V.VersionError as e:
        print(f"check-versions: {e}", file=sys.stderr)
        return 2
    if bad:
        print(f"{bad} surface(s) disagree with their source", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
