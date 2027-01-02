#!/usr/bin/env python3
"""Publish crates to crates.io, in order, so that a failed run can be resumed.

    python3 scripts/publish-crates.py empyrean-sys empyrean empyrean-cli

crates.io never accepts a version twice, so a plain `cargo publish` chain that
stops half way cannot be run again. For each crate this script asks crates.io
first:

* the version is absent: publish it;
* the version is there and was built from this commit: skip it;
* the version is there and was built from another commit: stop.

The commit is the one cargo records in every package
(`.cargo_vcs_info.json`).

A server error (5xx) or a broken connection is retried after a wait. An upload
can be stored although the answer was an error, so crates.io is asked again
after every failure, before anything else is decided. Every other failure stops
the script at once. The next crate starts only when the index lists this one,
because its build resolves it from there.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import versions as V

ROOT = Path(__file__).resolve().parents[1]

API = "https://crates.io/api/v1/crates"
DOWNLOADS = "https://static.crates.io/crates"
INDEX = "https://index.crates.io"
# crates.io refuses requests that carry no User-Agent.
USER_AGENT = "release-workflow (publish-crates.py)"

# Seconds to wait before each further attempt.
WAITS = (30.0, 60.0, 120.0, 240.0)

# cargo's own words for a failure on the server's side or on the way to it: the
# two forms of a 5xx answer, its timeouts, and curl's codes for an unresolved
# host, a refused, broken or timed-out connection and a short or empty reply.
TRANSIENT = re.compile(
    r"\(status 5\d\d\b"
    r"|failed to get a 200 OK response, got 5\d\d\b"
    r"|failed to get successful HTTP response from .*, got 5\d\d\b"
    r"|Request timed out after \d+ seconds"
    r"|transfer too slow: "
    r"|^\s*\[(?:5|6|7|16|18|28|35|52|55|56|92)\] ",
    re.M,
)


def is_transient(output: str) -> bool:
    """Whether cargo stopped for a reason that another attempt can outlast.

    Only the closing error counts: cargo also warns about network errors that
    it has already recovered from.
    """
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    _, error, reason = ("\n" + plain).rpartition("\nerror: ")
    return bool(error and TRANSIENT.search(reason))


class PublishError(Exception):
    """A failure that another attempt cannot repair."""


class Unavailable(Exception):
    """crates.io did not give a usable answer."""


def fetch(url: str) -> bytes | None:
    """The body at `url`, or None when the server says there is no such thing."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise Unavailable(f"{url}: HTTP {e.code}") from e
    except (OSError, http.client.HTTPException) as e:
        raise Unavailable(f"{url}: {e}") from e


def patiently(ask, waits):
    """`ask()`, asked again after each wait while crates.io is unavailable."""
    for wait in (*waits, None):
        try:
            return ask()
        except Unavailable as e:
            if wait is None:
                raise PublishError(f"crates.io is unavailable: {e}. Re-run this job later.") from e
            print(f"crates.io is unavailable ({e}); asking again in {wait:g} s", flush=True)
            time.sleep(wait)


def recorded_commit(package: bytes, name: str, version: str) -> str:
    """The commit cargo recorded in a `.crate` file."""
    member = f"{name}-{version}/.cargo_vcs_info.json"
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as tar:
        try:
            info = json.load(tar.extractfile(member))
        except KeyError:
            raise PublishError(
                f"{name} {version} is on crates.io and does not record its commit"
            ) from None
    git = info.get("git", {})
    if git.get("dirty"):
        raise PublishError(f"{name} {version} is on crates.io and was built from a modified tree")
    return git.get("sha1", "")


class Publisher:
    def __init__(self, version: str, commit: str, *, api: str, downloads: str, index: str, waits):
        self.version = version
        self.commit = commit
        self.api = api
        self.downloads = downloads
        self.index = index
        self.waits = tuple(waits)

    def is_published(self, name: str) -> bool:
        """Whether crates.io holds this version, built from this commit."""
        label = f"{name} {self.version}"

        def ask() -> bytes | None:
            if fetch(f"{self.api}/{name}/{self.version}") is None:
                return None
            package = fetch(f"{self.downloads}/{name}/{name}-{self.version}.crate")
            if package is None:
                raise Unavailable(f"{label} is registered and its package cannot be downloaded yet")
            return package

        package = patiently(ask, self.waits)
        if package is None:
            return False
        commit = recorded_commit(package, name, self.version)
        if commit != self.commit:
            raise PublishError(
                f"{label} is on crates.io, built from {commit or 'an unnamed commit'}, "
                f"and this is {self.commit}"
            )
        return True

    def wait_for_index(self, name: str) -> None:
        """Return once cargo can resolve this version."""
        url = f"{self.index}/{index_path(name)}"

        def ask() -> None:
            lines = (fetch(url) or b"").decode().splitlines()
            if self.version not in (json.loads(line)["vers"] for line in lines):
                raise Unavailable(f"the index does not list {name} {self.version} yet")

        patiently(ask, self.waits)

    def publish(self, name: str) -> None:
        label = f"{name} {self.version}"
        if self.is_published(name):
            print(f"{label}: already on crates.io from this commit, skipped", flush=True)
            self.wait_for_index(name)
            return
        for wait in (*self.waits, None):
            code, output = cargo_publish(name)
            if code == 0:
                break
            if self.is_published(name):
                print(f"{label}: cargo reported an error, and crates.io has the version", flush=True)
                break
            if not is_transient(output):
                raise PublishError(f"{label}: cargo publish failed (exit {code})")
            if wait is None:
                raise PublishError(
                    f"{label}: crates.io kept failing. Nothing is lost: re-run this job later."
                )
            print(f"{label}: crates.io failed; trying again in {wait:g} s", flush=True)
            time.sleep(wait)
        self.wait_for_index(name)
        print(f"{label}: published", flush=True)


def index_path(name: str) -> str:
    """Where the sparse index keeps a crate."""
    if len(name) <= 2:
        return f"{len(name)}/{name}"
    if len(name) == 3:
        return f"3/{name[0]}/{name}"
    return f"{name[:2]}/{name[2:4]}/{name}"


def cargo_publish(name: str) -> tuple[int, str]:
    """Run `cargo publish`, showing its output as it comes and returning it.

    cargo refuses a package with uncommitted changes. That has to happen on the
    first attempt: a later one could not tell such a package from a wrong one.
    """
    command = ["cargo", "publish", "-p", name]
    with subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    return process.returncode, "".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("crates", nargs="+", help="crates to publish, dependencies first")
    parser.add_argument("--api", default=API)
    parser.add_argument("--downloads", default=DOWNLOADS)
    parser.add_argument("--index", default=INDEX)
    parser.add_argument("--waits", type=float, nargs="*", default=WAITS)
    args = parser.parse_args()

    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD^{commit}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    publisher = Publisher(
        V.manifest_version(ROOT),
        commit,
        api=args.api,
        downloads=args.downloads,
        index=args.index,
        waits=args.waits,
    )
    try:
        for name in args.crates:
            publisher.publish(name)
    except PublishError as e:
        print(f"::error::{e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
