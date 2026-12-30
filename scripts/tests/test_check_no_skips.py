"""Tests of `check-no-skips.py`: a summary that reports a skip fails the job.

Run with `python3 -m unittest discover -s scripts/tests`. The last test runs
pytest itself (so it must be installed) on a planted skip, as the workflow does.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check-no-skips.py"


def check(log: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pytest.log"
        path.write_text(log)
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True
        )


class NoSkips(unittest.TestCase):
    def test_a_clean_summary_passes(self) -> None:
        self.assertEqual(check("....\n12 passed in 3.41s\n").returncode, 0)

    def test_xfail_and_deselected_are_not_skips(self) -> None:
        self.assertEqual(
            check("1 xfailed, 12 passed, 2 deselected in 3.41s\n").returncode, 0
        )

    def test_a_skip_fails_and_is_counted(self) -> None:
        for line in (
            "1 skipped in 0.01s",
            "12 passed, 1 skipped in 3s",
            "== 2 failed, 3 skipped in 1.2s ==",
        ):
            result = check(f"..s\n{line}\n")
            self.assertEqual(result.returncode, 1, line)
            self.assertIn("skipped", result.stderr)

    def test_only_the_last_summary_line_counts(self) -> None:
        self.assertEqual(check("1 skipped in 1.0s\n5 passed in 2.0s\n").returncode, 0)

    def test_a_log_without_a_summary_fails(self) -> None:
        self.assertEqual(check("collected 0 items\n").returncode, 1)
        self.assertEqual(check("").returncode, 1)

    def test_a_missing_log_fails(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "/nonexistent/pytest.log"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1)

    def test_a_planted_skip_in_a_real_pytest_run_turns_it_red(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            test = Path(tmp) / "test_planted.py"
            test.write_text(
                "import pytest\n\ndef test_ok():\n    pass\n\n"
                "def test_planted():\n    pytest.skip('planted')\n"
            )
            log = Path(tmp) / "pytest.log"
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    str(test),
                ],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
            log.write_text(run.stdout)
            if "no module named pytest" in (run.stdout + run.stderr).lower():
                self.fail(
                    "pytest is not installed: this test runs it (pip install pytest)"
                )
            self.assertEqual(run.returncode, 0, "a skip alone leaves pytest green")
            red = subprocess.run(
                [sys.executable, str(SCRIPT), str(log)], capture_output=True, text=True
            )
            self.assertEqual(red.returncode, 1)
            test.write_text("def test_ok():\n    pass\n")
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    str(test),
                ],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
            log.write_text(run.stdout)
            green = subprocess.run(
                [sys.executable, str(SCRIPT), str(log)], capture_output=True, text=True
            )
            self.assertEqual(green.returncode, 0)


if __name__ == "__main__":
    unittest.main()
