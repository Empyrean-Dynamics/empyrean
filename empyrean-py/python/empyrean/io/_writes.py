"""One writer for a directory of files: write every file that can be written.

A result directory holds several tables. One that cannot be written (a full
disk, a path that is a directory, a format that refuses a value) must not take
the others with it. :class:`WriteSet` runs every write, keeps each failure
with the file it belongs to, and raises once at the end naming all of them.
"""

from __future__ import annotations

from collections.abc import Callable


class WriteSet:
    """Run writes to completion, then raise once naming every failure."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def attempt(self, name: str, write: Callable[[], None]) -> None:
        """Run ``write``; a failure is kept under ``name``, not raised."""
        try:
            write()
        except Exception as exc:  # noqa: BLE001 - every failure is collected and named
            self.failures.append(f"{name}: {exc}")

    def finish(self) -> None:
        """Raise one ``OSError`` naming each failed file, or return."""
        if self.failures:
            n = len(self.failures)
            raise OSError(f"{n} file(s) failed to write:\n  - " + "\n  - ".join(self.failures))
