"""Tests of `set-version.py` and `check-versions.py`.

Each test works on a copy of the real surface files in a temporary git
repository, so the scripts run exactly as they do in the tree. Run with
`python3 -m unittest discover -s scripts/tests`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import versions as V  # noqa: E402

FILES = sorted({s.path for s in V.surfaces(ROOT)})


def run(script: str, *args: str, root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args, "--root", str(root)],
        capture_output=True,
        text=True,
    )


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for f in FILES:
            dst = self.root / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, dst)
        # Cargo.lock is not in the repository, so a fresh checkout has none:
        # write one that holds the members' own entries.
        self.manifest = V.manifest_version(self.root)
        (self.root / "Cargo.lock").write_text(
            "version = 4\n"
            + "".join(f'\n[[package]]\nname = "{m}"\nversion = "{self.manifest}"\n' for m in V.MEMBERS)
        )
        git(self.root, "init", "-q")
        git(self.root, "config", "user.email", "t@example.invalid")
        git(self.root, "config", "user.name", "t")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "tree")
        # The last tag is the one the citation names: the release before, or
        # on the cut itself the version the cut is about to tag.
        self.tag = self.reads("citation version")
        git(self.root, "tag", f"v{self.tag}")
        # The copy starts consistent with its own manifest.
        run("set-version.py", self.manifest, root=self.root)

    def reads(self, name: str) -> str:
        (s,) = [s for s in V.surfaces(self.root) if s.name == name]
        return s.read((self.root / s.path).read_text())

    def tearDown(self) -> None:
        self.tmp.cleanup()


class SetAndCheck(Tree):
    def test_the_tree_as_copied_passes_the_check(self) -> None:
        r = run("check-versions.py", root=self.root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_dev_version_moves_every_manifest_source_surface_and_leaves_the_tag_ones(self) -> None:
        r = run("set-version.py", "9.8.0-dev", root=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        c = run("check-versions.py", root=self.root)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        self.assertIn('version = "9.8.0-dev"', (self.root / "empyrean/Cargo.toml").read_text())
        self.assertIn('version = "9.8.0.dev0"', (self.root / "empyrean-py/pyproject.toml").read_text())
        self.assertIn("90800", (self.root / "include/empyrean.h").read_text())
        self.assertIn("In development: **9.8.0**", (self.root / "README.md").read_text().replace("\n", " "))
        # last-tag surfaces did not move
        self.assertIn(f"version: {self.tag}", (self.root / "CITATION.cff").read_text())

    def test_every_manifest_requirement_and_lock_entry_moves(self) -> None:
        run("set-version.py", "9.8.1", root=self.root)
        text = (self.root / "empyrean-cli/Cargo.toml").read_text()
        self.assertIn('path = "../empyrean", version = "9.8.1"', text)
        lock = (self.root / "Cargo.lock").read_text()
        for name, got in V.lockfile_versions(lock).items():
            self.assertEqual(got, "9.8.1", name)

    def test_a_cut_sets_the_citation_and_the_readme_release(self) -> None:
        r = run("set-version.py", "9.8.0", "--cut", "--date", "2027-01-02", root=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        cff = (self.root / "CITATION.cff").read_text()
        self.assertIn("version: 9.8.0\n", cff)
        self.assertIn("date-released: 2027-01-02", cff)
        for readme in ["README.md", "empyrean-py/README.md", "empyrean-cli/README.md"]:
            self.assertIn("Current release: **9.8.0**", (self.root / readme).read_text(), readme)
        for crate in ["empyrean", "empyrean-sys"]:
            self.assertIn(f'\n{crate} = "9.8.0"\n', (self.root / crate / "README.md").read_text())
        c = run("check-versions.py", "--tag", "9.8.0", root=self.root)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)

    def test_a_cut_passes_before_and_after_its_tag(self) -> None:
        for version in ["9.8.0-rc.0", "9.8.0"]:
            with self.subTest(version):
                r = run("set-version.py", version, "--cut", "--date", "2027-01-02", root=self.root)
                self.assertEqual(r.returncode, 0, r.stderr)
                c = run("check-versions.py", root=self.root)
                self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
                self.assertIn(f"the cut of {version}, not tagged yet", c.stdout)
                git(self.root, "add", "-A")
                git(self.root, "commit", "-q", "-m", "cut")
                git(self.root, "tag", f"v{version}")
                c = run("check-versions.py", root=self.root)
                self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
                self.assertNotIn("not tagged yet", c.stdout)

    def test_a_cut_of_a_dev_version_is_refused(self) -> None:
        r = run("set-version.py", "9.8.0-dev", "--cut", "--date", "2027-01-02", root=self.root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("never tagged", r.stderr)

    def test_a_version_outside_the_rule_is_refused_and_nothing_is_written(self) -> None:
        before = (self.root / "empyrean/Cargo.toml").read_text()
        for bad in ["0.12", "v0.12.0", "0.12.0rc0", "0.12.0-beta.1", "0.12.0-rc"]:
            r = run("set-version.py", bad, root=self.root)
            self.assertEqual(r.returncode, 2, bad)
        self.assertEqual((self.root / "empyrean/Cargo.toml").read_text(), before)


class CheckCanFail(Tree):
    """The check goes red on each kind of drift, naming the surface."""

    def drift(self, path: str, old: str, new: str) -> subprocess.CompletedProcess:
        p = self.root / path
        text = p.read_text()
        self.assertIn(old, text, f"fixture: {old!r} not in {path}")
        p.write_text(text.replace(old, new, 1))
        return run("check-versions.py", root=self.root)

    def test_a_member_manifest_drifts(self) -> None:
        r = self.drift("empyrean-cli/Cargo.toml", f'version = "{self.manifest}"', 'version = "9.9.9"')
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD empyrean-cli package version", r.stdout)

    def test_a_sibling_requirement_drifts(self) -> None:
        r = self.drift("empyrean/Cargo.toml", f'path = "../empyrean-sys", version = "{self.manifest}"', 'path = "../empyrean-sys", version = "9.9.9"')
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD empyrean requirements on its siblings", r.stdout)

    def test_pyproject_drifts(self) -> None:
        r = self.drift("empyrean-py/pyproject.toml", f'version = "{V.pep440(self.manifest)}"', 'version = "9.9.9"')
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD pyproject.toml version", r.stdout)

    def test_the_plugin_manifest_drifts(self) -> None:
        r = self.drift("plugins/empyrean/.claude-plugin/plugin.json", f'"version": "{self.manifest}"', '"version": "9.9.9"')
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD plugin manifest version", r.stdout)

    def test_the_abi_constant_drifts_in_each_mirror(self) -> None:
        abi = V.abi(self.manifest)
        for path, constant, name in [
            ("empyrean-c/src/od.rs", "EMPYREAN_ABI_VERSION: u32 = ", "(empyrean-c)"),
            ("empyrean-sys/src/bindings.rs", "EMPYREAN_ABI_VERSION: u32 = ", "(empyrean-sys bindings)"),
            ("include/empyrean.h", "#define EMPYREAN_ABI_VERSION ", "(header)"),
        ]:
            old, new = f"{constant}{abi}", f"{constant}90900"
            with self.subTest(path):
                r = self.drift(path, old, new)
                self.assertEqual(r.returncode, 1)
                self.assertIn(f"BAD C ABI constant {name}", r.stdout)
                (self.root / path).write_text((self.root / path).read_text().replace(new, old, 1))

    def test_the_citation_must_follow_the_last_tag(self) -> None:
        r = self.drift("CITATION.cff", f"version: {self.tag}", "version: 0.99.0")
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD citation version", r.stdout)

    def test_a_cut_that_moved_only_the_citation_fails(self) -> None:
        run("set-version.py", "9.8.0-rc.0", root=self.root)
        r = self.drift("CITATION.cff", f"version: {self.tag}", "version: 9.8.0-rc.0")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("BAD citation version", r.stdout)

    def test_a_dev_manifest_is_never_read_as_a_cut(self) -> None:
        run("set-version.py", "9.8.0-rc.0", "--cut", "--date", "2027-01-02", root=self.root)
        run("set-version.py", "9.8.0-dev", root=self.root)
        r = run("check-versions.py", root=self.root)
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("BAD citation version", r.stdout)

    def test_a_lock_entry_drifts(self) -> None:
        lock = self.root / "Cargo.lock"
        t = lock.read_text()
        old = f'name = "empyrean-py"\nversion = "{self.manifest}"'
        self.assertIn(old, t)
        lock.write_text(t.replace(old, 'name = "empyrean-py"\nversion = "9.9.9"', 1))
        r = run("check-versions.py", root=self.root)
        self.assertEqual(r.returncode, 1)
        self.assertIn("BAD Cargo.lock entry empyrean-py", r.stdout)

    def test_a_tree_without_a_reachable_tag_is_malformed_not_green(self) -> None:
        git(self.root, "tag", "-d", f"v{self.tag}")
        r = run("check-versions.py", root=self.root)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no version tag", r.stderr)


if __name__ == "__main__":
    unittest.main()
