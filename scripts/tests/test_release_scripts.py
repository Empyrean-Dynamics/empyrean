"""Tests of `publish-crates.py`, `release-page.py` and the order of release.yml.

The scripts run as the workflow runs them, against a registry served from this
process and stand-ins for `cargo` and `gh` on PATH. Run with
`python3 -m unittest discover -s scripts/tests`.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import versions as V  # noqa: E402

VERSION = V.manifest_version(ROOT)
CRATES = ["empyrean-sys", "empyrean", "empyrean-cli"]
OTHER_COMMIT = "0" * 40


def head() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD^{commit}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def load(script: str):
    spec = importlib.util.spec_from_file_location(script.replace("-", "_"), SCRIPTS / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# What cargo 1.101.0 prints for each failed upload, recorded against a local
# registry that gave these answers.
CARGO_SAYS = {
    "500": "the remote server responded with an error (status 500 Internal Server Error): Internal Server Error",
    "500 text": "failed to get a 200 OK response, got 500\n  headers:\n  \tcontent-type: text/plain",
    "503": "failed to get a 200 OK response, got 503\n  headers:\n  \tcontent-type: text/html",
    "empty": "[52] Server returned nothing (no headers, no data) (Empty reply from server)",
    "connect": "[7] Couldn't connect to server (Failed to connect to 127.0.0.1 port 18999 after 0 ms)",
    "short": "[18] Transferred a partial file (transfer closed with 100 bytes remaining to read)",
    "slow": "transfer too slow: failed to transfer more than 10 bytes in 30s",
    "403": "the remote server responded with an error (status 403 Forbidden): must be logged in",
    "429": "the remote server responded with an error (status 429 Too Many Requests): You have published too many versions",
    "400": f"the remote server responded with an error (status 400 Bad Request): crate version `{VERSION}` is already uploaded",
    "build": "error[E0425]: cannot find value `x` in this scope\n --> src/lib.rs:503:5",
}


class FakeRegistry:
    """crates.io, its downloads and its index, with planned upload answers."""

    def __init__(self) -> None:
        self.stored: dict[str, dict] = {}
        self.plan: dict[str, list[str]] = {}
        self.uploads: list[str] = []
        self.api_failures = 0
        self.api_answer = 503
        self.without_package = False
        self.index_lag = 0
        registry = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def answer(self, code: int, body: bytes = b"") -> None:
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self.answer(*registry.get(self.path))

            def do_POST(self) -> None:
                self.answer(200, registry.upload(self.path.rsplit("/", 1)[1]).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def store(self, name: str, commit: str, **git) -> None:
        self.stored[name] = {"git": {"sha1": commit, **git}, "path_in_vcs": name}

    def get(self, path: str) -> tuple[int, bytes]:
        kind, rest = path.strip("/").split("/", 1)
        if kind == "api":
            if self.api_failures:
                self.api_failures -= 1
                return self.api_answer, b""
            name, version = rest.split("/")
            return (200, b"{}") if name in self.stored and version == VERSION else (404, b"")
        if kind == "downloads":
            if self.without_package:
                return 404, b""
            name = rest.split("/")[0]
            data = json.dumps(self.stored[name]).encode()
            out = io.BytesIO()
            with tarfile.open(fileobj=out, mode="w:gz") as tar:
                member = tarfile.TarInfo(f"{name}-{VERSION}/.cargo_vcs_info.json")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
            return 200, out.getvalue()
        name = rest.rsplit("/", 1)[1]
        assert rest == f"em/py/{name}", rest
        versions = ["0.0.1"]
        if name in self.stored:
            if self.index_lag:
                self.index_lag -= 1
            else:
                versions.append(VERSION)
        return 200, "\n".join(json.dumps({"vers": v}) for v in versions).encode()

    def upload(self, name: str) -> str:
        """Take one upload; the reply is what the stand-in cargo prints."""
        self.uploads.append(name)
        answer = (self.plan.get(name) or ["ok"]).pop(0)
        if answer == "ok" or answer.endswith(" stored"):
            self.store(name, head())
        return "" if answer == "ok" else CARGO_SAYS[answer.removesuffix(" stored")]


FAKE_CARGO = """#!{python}
import os, sys, urllib.request
print("warning: spurious network error (3 tries remaining): [7] Couldn't connect to server", file=sys.stderr)
assert sys.argv[1:3] == ["publish", "-p"] and len(sys.argv) == 4, sys.argv
url = os.environ["FAKE_REGISTRY"] + "/upload/" + sys.argv[3]
says = urllib.request.urlopen(urllib.request.Request(url, data=b"", method="POST")).read().decode()
if says:
    print("\\x1b[1m\\x1b[91merror\\x1b[0m: failed to publish\\n\\nCaused by:\\n  " + says, file=sys.stderr)
    sys.exit(101)
"""


class Stub(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.env = {**os.environ, "PATH": f"{self.dir / 'bin'}{os.pathsep}{os.environ['PATH']}"}
        (self.dir / "bin").mkdir()

    def stand_in(self, name: str, source: str) -> None:
        path = self.dir / "bin" / name
        path.write_text(source.replace("{python}", sys.executable, 1))
        path.chmod(0o755)

    def script(self, name: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPTS / name), *args],
            capture_output=True,
            text=True,
            env=self.env,
            cwd=self.dir,
        )


class PublishCrates(Stub):
    def setUp(self) -> None:
        super().setUp()
        self.registry = FakeRegistry()
        self.addCleanup(self.registry.close)
        self.env["FAKE_REGISTRY"] = self.registry.url
        self.stand_in("cargo", FAKE_CARGO)

    def publish(self, *, ok: bool, waits: tuple[str, ...] = ("0", "0", "0")) -> str:
        url = self.registry.url
        done = self.script(
            "publish-crates.py", *CRATES,
            "--api", f"{url}/api", "--downloads", f"{url}/downloads", "--index", f"{url}/index",
            "--waits", *waits,
        )  # fmt: skip
        self.assertEqual(done.returncode, 0 if ok else 1, done.stdout + done.stderr)
        return done.stdout

    def test_publishes_every_crate_in_order(self) -> None:
        self.publish(ok=True)
        self.assertEqual(self.registry.uploads, CRATES)

    def test_a_run_that_stopped_half_way_is_finished_by_running_it_again(self) -> None:
        self.registry.plan["empyrean-cli"] = ["403"]
        self.publish(ok=False)
        self.assertEqual(sorted(self.registry.stored), ["empyrean", "empyrean-sys"])
        self.registry.uploads.clear()
        out = self.publish(ok=True)
        self.assertEqual(self.registry.uploads, ["empyrean-cli"])
        self.assertEqual(out.count("already on crates.io from this commit, skipped"), 2)

    def test_server_and_connection_errors_are_retried(self) -> None:
        for answer in ("500", "500 text", "503", "empty", "connect", "short", "slow"):
            with self.subTest(answer):
                self.registry.stored.clear()
                self.registry.uploads.clear()
                self.registry.plan = {"empyrean-cli": [answer, answer, "ok"]}
                self.publish(ok=True)
                self.assertEqual(self.registry.uploads, CRATES + ["empyrean-cli"] * 2)

    def test_an_upload_stored_behind_an_error_is_not_sent_again(self) -> None:
        for answer in ("500 stored", "400 stored"):
            with self.subTest(answer):
                self.registry.stored.clear()
                self.registry.uploads.clear()
                self.registry.plan = {"empyrean": [answer]}
                self.publish(ok=True)
                self.assertEqual(self.registry.uploads, CRATES)

    def test_other_failures_stop_at_once(self) -> None:
        for answer in ("400", "403", "429", "build"):
            with self.subTest(answer):
                self.registry.stored.clear()
                self.registry.uploads.clear()
                self.registry.plan = {"empyrean": [answer]}
                self.publish(ok=False)
                self.assertEqual(self.registry.uploads, ["empyrean-sys", "empyrean"])

    def test_a_server_that_keeps_failing_stops_the_chain(self) -> None:
        self.registry.plan["empyrean-sys"] = ["500"] * 9
        out = self.publish(ok=False)
        self.assertEqual(self.registry.uploads, ["empyrean-sys"] * 4)
        self.assertIn("re-run this job later", out)

    def test_a_version_from_another_commit_or_a_modified_tree_is_refused(self) -> None:
        for commit, git, reason in (
            (OTHER_COMMIT, {}, f"built from {OTHER_COMMIT}"),
            (head(), {"dirty": True}, "modified tree"),
        ):
            with self.subTest(reason):
                self.registry.store("empyrean-sys", commit, **git)
                self.assertIn(reason, self.publish(ok=False))
                self.assertEqual(self.registry.uploads, [])

    def test_nothing_is_uploaded_while_crates_io_does_not_answer(self) -> None:
        self.registry.api_failures = 99
        self.assertIn("unavailable", self.publish(ok=False))
        self.assertEqual(self.registry.uploads, [])
        self.registry.api_failures = 2
        self.publish(ok=True)
        self.assertEqual(self.registry.uploads, CRATES)

    def test_waits_until_the_index_lists_a_crate(self) -> None:
        self.registry.index_lag = 2
        self.assertEqual(self.publish(ok=True).count("the index does not list"), 2)
        self.registry.stored.clear()
        self.registry.uploads.clear()
        self.registry.index_lag = 99
        self.publish(ok=False)
        self.assertEqual(self.registry.uploads, ["empyrean-sys"])

    def test_an_index_that_lags_is_waited_for_after_a_skip_too(self) -> None:
        self.registry.store("empyrean-sys", head())
        self.registry.index_lag = 99
        self.publish(ok=False)
        self.assertEqual(self.registry.uploads, [])

    def test_only_a_404_means_that_a_version_is_absent(self) -> None:
        for code in (400, 403, 429):
            with self.subTest(code):
                self.registry.api_failures, self.registry.api_answer = 99, code
                self.assertIn(f"HTTP {code}", self.publish(ok=False))
                self.assertEqual(self.registry.uploads, [])

    def test_a_registered_version_without_its_package_is_not_absent(self) -> None:
        self.registry.store("empyrean-sys", head())
        self.registry.without_package = True
        self.assertIn("cannot be downloaded yet", self.publish(ok=False))
        self.assertEqual(self.registry.uploads, [])

    def test_each_attempt_waits_longer_than_the_last(self) -> None:
        module = load("publish-crates")
        publisher = module.Publisher(VERSION, head(), api="", downloads="", index="", waits=module.WAITS)
        failure = (101, f"error: failed\n\nCaused by:\n  {CARGO_SAYS['500']}\n")
        with (
            mock.patch.object(module, "cargo_publish", side_effect=[failure] * 4 + [(0, "")]),
            mock.patch.object(publisher, "is_published", return_value=False),
            mock.patch.object(publisher, "wait_for_index"),
            mock.patch.object(module.time, "sleep") as sleep,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            publisher.publish("empyrean")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [30, 60, 120, 240])

    def test_only_the_closing_error_decides_on_a_retry(self) -> None:
        transient = load("publish-crates").is_transient
        for code in (5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92):
            self.assertTrue(transient(f"error: failed\n\nCaused by:\n  [{code}] reason (detail)\n"), code)
        for reason in (
            "Request timed out after 30 seconds",
            "failed to get successful HTTP response from `https://index.crates.io/a` (1.1.1.1), got 503",
        ):
            self.assertTrue(transient(f"error: failed\n\nCaused by:\n  {reason}\n"), reason)
        recovered = "warning: spurious network error: [7] Couldn't connect\n  (status 503 Service Unavailable)\n"
        self.assertFalse(transient(recovered + "error: failed\n\nCaused by:\n  (status 403 Forbidden)\n"))
        self.assertFalse(transient(recovered))

    def test_a_broken_answer_counts_as_unavailable(self) -> None:
        module = load("publish-crates")
        for reply in (b"HTTP/1.1 200 OK\r\nContent-Length: 99\r\n\r\nshort", b"nonsense\r\n\r\n", b""):
            with self.subTest(reply), socket.create_server(("127.0.0.1", 0)) as server:

                def answer() -> None:
                    connection, _ = server.accept()
                    with connection:
                        connection.recv(4096)
                        connection.sendall(reply)

                thread = threading.Thread(target=answer)
                thread.start()
                with self.assertRaises(module.Unavailable):
                    module.fetch(f"http://127.0.0.1:{server.getsockname()[1]}/")
                thread.join()

    def test_index_paths(self) -> None:
        path = load("publish-crates").index_path
        self.assertEqual(
            [path(n) for n in ("a", "ab", "abc", "empyrean")],
            ["1/a", "2/ab", "3/a/abc", "em/py/empyrean"],
        )


FAKE_GH = """#!{python}
import hashlib, json, os, sys
state = os.environ["FAKE_GH_STATE"]
pages = json.load(open(state)) if os.path.exists(state) else []
broken = os.environ.get("FAKE_GH_BROKEN")
if sys.argv[1] == "api":
    assert sys.argv[2:] == ["--paginate", "--slurp", "repos/owner/name/releases?per_page=100"], sys.argv
    if broken == "api":
        sys.exit("HTTP 502: Bad Gateway")
    print(json.dumps([pages[:1], pages[1:]]))
    sys.exit()
verb, tag, *rest = sys.argv[2:]
with open(state + ".calls", "a") as f:
    f.write(verb + chr(10))
if broken == verb:
    sys.exit("HTTP 502: Bad Gateway")
if verb == "create":
    assert "--verify-tag" in rest
    pages.append({"tag_name": tag, "draft": "--draft" in rest, "assets": []})
page = [p for p in pages if p["tag_name"] == tag][0]
if verb in ("create", "edit"):
    if "--draft=false" in rest and broken != "silently":
        page["draft"] = False
    if "--notes-file" in rest:
        page["body"] = open(rest[rest.index("--notes-file") + 1]).read()
        page["prerelease"] = "--prerelease=true" in rest
if verb == "upload":
    assert rest[0] == "--clobber"
    kept = {a["name"]: a for a in page["assets"]}
    for path in rest[1:]:
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if os.environ.get("FAKE_GH_CORRUPTS") == os.path.basename(path):
            digest = "0" * 64
        kept[os.path.basename(path)] = {"name": os.path.basename(path), "digest": "sha256:" + digest}
    page["assets"] = list(kept.values())
json.dump(pages, open(state, "w"))
"""


class ReleasePage(Stub):
    TAG = "v1.2.3-rc.0"
    MESSAGE = "v1.2.3-rc.0: the message.\n\nNew\n- one\n"

    def setUp(self) -> None:
        super().setUp()
        self.stand_in("gh", FAKE_GH)
        self.state = self.dir / "pages.json"
        self.env |= {
            "FAKE_GH_STATE": str(self.state),
            "GITHUB_REPOSITORY": "owner/name",
            "RUNNER_TEMP": str(self.dir),
        }
        (self.dir / "empyrean-sys").mkdir()
        (self.dir / "empyrean-sys/checksums.txt").write_text(
            "# Format: <asset-stem> <sha256>\nlibempyrean-linux 11\nlibempyrean-macos 22\n"
        )
        for name in ("a-linux.whl", "a-macos.whl", "empyrean-linux.tar.gz", "empyrean-macos.tar.gz"):
            self.write(f"artifacts/{name}/{name}")
        for name in ("libempyrean-linux.tar.gz", "libempyrean-macos.tar.gz"):
            self.write(f"libs/{name}/{name}")
        self.git("init", "-q")
        self.git("commit", "-q", "--allow-empty", "-m", "the commit's own message")
        self.git("tag", "-a", self.TAG, "-m", self.MESSAGE)
        self.git("tag", "-a", "v1.2.3", "-m", "v1.2.3: final.")

    def git(self, *args: str) -> None:
        who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "tag.gpgsign=false"]
        subprocess.run(["git", *who, *args], cwd=self.dir, check=True, capture_output=True)

    def write(self, path: str, text: str = "") -> None:
        file = self.dir / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text or f"bytes of {path}")

    def pages(self) -> list[dict]:
        return json.loads(self.state.read_text()) if self.state.exists() else []

    def page(self) -> dict:
        (page,) = self.pages()
        return page

    def calls(self) -> list[str]:
        """What was asked of `gh release` since the last time."""
        log = Path(f"{self.state}.calls")
        calls = log.read_text().split() if log.exists() else []
        log.unlink(missing_ok=True)
        return calls

    def draft(self, *, ok: bool, tag: str = TAG) -> str:
        done = self.script("release-page.py", "draft", tag, "artifacts", "libs")
        self.assertEqual(done.returncode, 0 if ok else 1, done.stdout + done.stderr)
        return done.stdout

    def publish(self, *, ok: bool) -> str:
        done = self.script("release-page.py", "publish", self.TAG)
        self.assertEqual(done.returncode, 0 if ok else 1, done.stdout + done.stderr)
        return done.stdout

    def test_the_draft_is_complete_before_it_is_made_public(self) -> None:
        self.draft(ok=True)
        page = self.page()
        self.assertTrue(page["draft"] and page["prerelease"])
        self.assertEqual(page["body"], self.MESSAGE)
        files = [f for d in ("artifacts", "libs") for f in (self.dir / d).rglob("*") if f.is_file()]
        self.assertEqual(len(files), 6)
        self.assertEqual(
            {a["name"]: a["digest"] for a in page["assets"]},
            {f.name: "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        )
        self.publish(ok=True)
        self.assertFalse(self.page()["draft"])
        self.calls()
        self.publish(ok=True)
        self.assertEqual(self.calls(), [])

    def test_a_final_tag_is_not_a_pre_release(self) -> None:
        self.draft(ok=True, tag="v1.2.3")
        self.assertFalse(self.page()["prerelease"])

    def test_a_draft_is_written_again_by_a_second_run(self) -> None:
        self.draft(ok=True)
        self.write("artifacts/a-linux.whl/a-linux.whl", "rebuilt")
        self.calls()
        self.draft(ok=True)
        self.assertEqual(self.calls(), ["edit", "upload"])

    def test_a_public_page_is_never_changed(self) -> None:
        self.draft(ok=True)
        self.publish(ok=True)
        before = self.page()
        self.calls()
        self.draft(ok=True)
        self.write("artifacts/a-linux.whl/a-linux.whl", "rebuilt")
        self.assertIn("differ from this run's: a-linux.whl", self.draft(ok=False))
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.page(), before)

    def test_a_damaged_or_foreign_file_fails_the_draft(self) -> None:
        self.env["FAKE_GH_CORRUPTS"] = "a-macos.whl"
        self.assertIn("a-macos.whl", self.draft(ok=False))
        del self.env["FAKE_GH_CORRUPTS"]
        pages = self.pages()
        pages[0]["assets"].append({"name": "old.whl", "digest": "sha256:1"})
        self.state.write_text(json.dumps(pages))
        self.assertIn("old.whl", self.draft(ok=False))

    def test_a_missing_or_extra_file_is_refused_before_the_page_is_touched(self) -> None:
        for path, extra in (
            ("artifacts/a-linux.whl/a-linux.whl", False),
            ("artifacts/empyrean-linux.tar.gz/empyrean-linux.tar.gz", False),
            ("libs/libempyrean-macos.tar.gz/libempyrean-macos.tar.gz", False),
            ("artifacts/b.whl", True),
            ("libs/libempyrean-windows.tar.gz", True),
            ("libs/a-linux.whl", True),
        ):
            with self.subTest(path):
                if extra:
                    self.write(path)
                else:
                    (self.dir / path).unlink()
                self.assertIn("expected", self.draft(ok=False))
                if extra:
                    (self.dir / path).unlink()
                else:
                    self.write(path)
        # The right number of files, one under a name nobody asks for.
        archive = self.dir / "artifacts/empyrean-linux.tar.gz/empyrean-linux.tar.gz"
        renamed = archive.rename(archive.with_name("empyrean-windows.tar.gz"))
        self.assertIn("empyrean-windows", self.draft(ok=False))
        renamed.rename(archive)
        (self.dir / "empyrean-sys/checksums.txt").write_text("# nothing pinned\n")
        self.assertIn("expected", self.draft(ok=False))
        self.assertEqual(self.calls(), [])

    def test_a_failed_lookup_is_not_taken_for_a_missing_page(self) -> None:
        self.env["FAKE_GH_BROKEN"] = "api"
        self.assertIn("502", self.draft(ok=False))
        self.assertIn("502", self.publish(ok=False))
        self.assertEqual(self.calls(), [])

    def test_a_failed_step_fails_the_script(self) -> None:
        self.env["FAKE_GH_BROKEN"] = "upload"
        self.assertIn("502", self.draft(ok=False))
        self.env["FAKE_GH_BROKEN"] = "silently"
        self.draft(ok=True)
        self.assertIn("still a draft", self.publish(ok=False))

    def test_two_pages_for_one_tag_are_refused(self) -> None:
        self.draft(ok=True)
        self.state.write_text(json.dumps(self.pages() * 2))
        self.calls()
        self.assertIn("2 release pages", self.draft(ok=False))
        self.assertIn("2 release pages", self.publish(ok=False))
        self.assertEqual(self.calls(), [])

    def test_a_tag_without_its_own_message_is_refused(self) -> None:
        self.assertIn("has no release page", self.publish(ok=False))
        self.git("tag", "v9.0.0")
        self.assertIn("not an annotated tag", self.draft(ok=False, tag="v9.0.0"))
        self.git("tag", "-a", "v9.0.1", "--cleanup=verbatim", "-m", " ")
        self.assertIn("empty message", self.draft(ok=False, tag="v9.0.1"))


class WorkflowOrder(unittest.TestCase):
    """Nothing is published before every build passed and the page is ready."""

    def setUp(self) -> None:
        text = (ROOT / ".github/workflows/release.yml").read_text()
        self.top, _, body = text.partition("\njobs:\n")
        parts = re.split(r"^  ([a-z-]+):\n", body, flags=re.M)
        self.jobs = dict(zip(parts[1::2], parts[2::2]))

    def before(self, job: str) -> set[str]:
        """Every job that has to succeed before `job` starts."""
        found = re.search(r"^    needs: \[?([^\]\n]*)\]?$", self.jobs[job], re.M)
        direct = re.findall(r"[a-z-]+", found.group(1)) if found else []
        return set(direct).union(*(self.before(j) for j in direct))

    def test_publishing_waits_for_every_build_and_the_page(self) -> None:
        last = {"publish-pypi", "publish-crates", "release-branch"}
        first = set(self.jobs) - last
        self.assertLessEqual({"verify", "cli", "wheels-macos", "wheels-linux", "release-page"}, first)
        for job in ("publish-pypi", "publish-crates"):
            self.assertEqual(self.before(job), first)
        self.assertEqual(self.before("release-branch"), set(self.jobs) - {"release-branch"})

    def test_no_setting_lets_a_job_run_or_pass_out_of_order(self) -> None:
        for job, text in self.jobs.items():
            self.assertNotRegex(text, r"continue-on-error|always\(\)|failure\(\)", job)
            condition = re.findall(r"^    if: (.*)$", text, re.M)
            self.assertEqual(
                condition,
                ["${{ !contains(github.ref_name, '-') }}"] if job == "release-branch" else [],
                job,
            )

    def test_each_publish_job_is_gated_and_opens_the_page_first(self) -> None:
        for job, environment, upload in (
            ("publish-pypi", "pypi", "uses: pypa/gh-action-pypi-publish@"),
            ("publish-crates", "crates-io", "python3 scripts/publish-crates.py"),
        ):
            text = self.jobs[job]
            self.assertRegex(text, rf"(?m)^    environment: {environment}$")
            steps = [
                "*required_reviewers*",
                "uses: actions/checkout@",
                'run: python3 scripts/release-page.py publish "${GITHUB_REF_NAME}"\n',
                upload,
            ]
            places = [text.index(step) for step in steps]
            self.assertEqual(places, sorted(places), job)
        self.assertRegex(self.jobs["publish-pypi"], r"(?m)^          skip-existing: true$")
        self.assertRegex(self.jobs["publish-pypi"], r"(?m)^      contents: write$")
        self.assertRegex(self.top, r"(?m)^  contents: write$")
        self.assertRegex(
            self.jobs["release-page"],
            r'(?m)^          python3 scripts/release-page\.py draft "\$\{GITHUB_REF_NAME\}" artifacts libempyrean-dist$',
        )

    def test_every_published_crate_goes_through_the_script(self) -> None:
        run = re.search(r"^        run: python3 scripts/publish-crates\.py (.*)$", self.jobs["publish-crates"], re.M)
        crates = run.group(1).split()
        self.assertEqual(crates, CRATES)
        public = [
            m for m in V.MEMBERS
            if not re.search(r"^publish = false$", (ROOT / m / "Cargo.toml").read_text(), re.M)
        ]  # fmt: skip
        self.assertEqual(sorted(crates), sorted(public))
        for job, text in self.jobs.items():
            self.assertNotRegex(text, r"run: .*cargo publish", job)


if __name__ == "__main__":
    unittest.main()
