#!/usr/bin/env python3
"""The GitHub release page of a tag: fill it as a draft, then make it public.

    python3 scripts/release-page.py draft v0.12.0 artifacts libempyrean-dist
    python3 scripts/release-page.py publish v0.12.0

`draft` runs before anything is published. It writes the whole page, the tag's
message and every file below the given folders, and compares each file's digest
with the one GitHub computed. It can be run again while the page is a draft.

`publish` makes the draft public. Each publish job runs it first, so the page is
public before PyPI or crates.io holds anything: the crates download their engine
library from it, and from then on its files are the release's files. A public
page is never changed, and `draft` fails when this run built other files. That
happens when every job is run again after the page is public; run the failed
jobs again instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CHECKSUMS = Path("empyrean-sys/checksums.txt")


class PageError(Exception):
    """The page is not in the state the release needs."""


def run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise PageError(f"{' '.join(command[:4])} failed: {done.stderr.strip()}")
    return done.stdout


def view(tag: str) -> dict | None:
    """The page's state, or None when the tag has no page.

    `gh release view` looks a draft and a public page up separately and reports
    "release not found" when one lookup fails and the other finds nothing. The
    list holds both kinds and is one request.
    """
    repository = os.environ["GITHUB_REPOSITORY"]
    path = f"repos/{repository}/releases?per_page=100"
    pages = json.loads(run("gh", "api", "--paginate", "--slurp", path))
    found = [page for part in pages for page in part if page["tag_name"] == tag]
    if len(found) > 1:
        raise PageError(f"{tag} has {len(found)} release pages; delete the drafts that are not needed")
    return found[0] if found else None


def message(tag: str) -> str:
    """The annotated tag's message."""
    ref = f"refs/tags/{tag}"
    if run("git", "cat-file", "-t", ref).strip() != "tag":
        raise PageError(f"{tag} is not an annotated tag, so it has no message for the page")
    text = run("git", "for-each-ref", "--format=%(contents)", ref).strip()
    if not text:
        raise PageError(f"{tag} has an empty message")
    return text + "\n"


def release_files(folders: list[Path]) -> list[Path]:
    """Every wheel and archive of the release: three for each platform."""
    files = sorted(
        f
        for d in folders
        for f in d.rglob("*")
        if f.is_file() and f.name.endswith((".whl", ".tar.gz"))
    )
    platforms = re.findall(r"^libempyrean-(\S+) ", CHECKSUMS.read_text(), re.M)
    wanted = sorted(f"{kind}-{p}.tar.gz" for kind in ("empyrean", "libempyrean") for p in platforms)
    archives = sorted(f.name for f in files if f.name.endswith(".tar.gz"))
    if not platforms or archives != wanted:
        raise PageError(f"expected the archives {wanted}, found {archives}")
    wheels = {f.name for f in files if f.name.endswith(".whl")}
    if len(wheels) != len(platforms) or len(files) != 3 * len(platforms):
        raise PageError(f"expected a wheel for each of {platforms}, found {sorted(wheels)}")
    return files


def differing(page: dict, files: list[Path]) -> list[str]:
    """The names whose bytes on the page are not this run's."""
    here = {f.name: "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    there = {a["name"]: a["digest"] for a in page["assets"]}
    return sorted(n for n in here.keys() | there.keys() if here.get(n) != there.get(n))


def draft(tag: str, folders: list[Path]) -> None:
    text = message(tag)
    files = release_files(folders)
    page = view(tag)
    if page is not None and not page["draft"]:
        if wrong := differing(page, files):
            raise PageError(
                f"the page of {tag} is public and these files differ from this run's: "
                f"{', '.join(wrong)}. Run only the failed jobs again."
            )
        print(f"The page of {tag} is already public and holds this run's files.")
        return

    notes = Path(os.environ.get("RUNNER_TEMP", ".")) / "release-notes.md"
    notes.write_text(text)
    # A pre-release tag carries a `-` (v0.12.0-rc.0).
    prerelease = f"--prerelease={'true' if '-' in tag else 'false'}"
    options = ["--title", tag, "--notes-file", str(notes), prerelease]
    if page is None:
        run("gh", "release", "create", tag, "--draft", "--verify-tag", *options)
    else:
        run("gh", "release", "edit", tag, *options)
    run("gh", "release", "upload", tag, "--clobber", *map(str, files))

    page = view(tag)
    if page is None or not page["draft"]:
        raise PageError(f"{tag} has no draft page after it was written")
    if wrong := differing(page, files):
        raise PageError(f"these files differ between this run and the page: {', '.join(wrong)}")
    print(f"The draft page of {tag} holds {len(files)} files, all matching this run's.")


def publish(tag: str) -> None:
    page = view(tag)
    if page is None:
        raise PageError(f"{tag} has no release page")
    if page["draft"]:
        run("gh", "release", "edit", tag, "--draft=false")
        page = view(tag)
        if page is None or page["draft"]:
            raise PageError(f"the page of {tag} is still a draft")
    print(f"The page of {tag} is public.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    d = actions.add_parser("draft")
    d.add_argument("tag")
    d.add_argument("folders", type=Path, nargs="+")
    p = actions.add_parser("publish")
    p.add_argument("tag")
    args = parser.parse_args()
    try:
        if args.action == "draft":
            draft(args.tag, args.folders)
        else:
            publish(args.tag)
    except PageError as e:
        print(f"::error::{e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
