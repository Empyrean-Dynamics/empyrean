"""``empyrean.initialize(spk=[...])`` attaches spacecraft kernels.

The context is process-global, so each case runs in a fresh interpreter. The
kernels are the registered data directory's own (``EMPYREAN_DATA_DIR``); a
missing file fails the test loudly, never skips it.
"""

from __future__ import annotations

import inspect
import os
import struct
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from empyrean import Observers

_FILES = {
    "274": "jwst_rec.bsp",
    "250": "hst_edited.bsp",
    "258": "gaia_flp_20131219_21250328_v01.bsp",
}


def _data_dir() -> Path:
    path = Path(os.environ["EMPYREAN_DATA_DIR"])
    for name in _FILES.values():
        assert (path / name).is_file(), f"the registered data must hold {name}"
    return path


def _run(body: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize("code", ["274", "258"])
def test_a_spacecraft_code_works_with_its_file(code: str) -> None:
    data = _data_dir()
    done = _run(
        f"""
        import empyrean
        from empyrean import Epochs, Observers
        empyrean.initialize(spk=[{str(data / _FILES[code])!r}])
        obs = Observers.from_codes([{code!r}], Epochs.from_mjd([60000.0], scale="tdb"))
        assert obs.obs_code.to_pylist() == [{code!r}]
        print("ok")
        """
    )
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-1500:]


def test_hst_attaches_but_its_type_10_segments_are_refused_by_name() -> None:
    """The engine reads SPK types 2 and 13; the registered HST file stores the
    body as type 10, so the kernel loads and the observer is refused naming the
    segment type, never replaced by another source."""
    data = _data_dir()
    done = _run(
        f"""
        import empyrean
        from empyrean import Epochs, Observers
        empyrean.initialize(spk=[{str(data / _FILES["250"])!r}])
        Observers.from_codes(["250"], Epochs.from_mjd([60000.0], scale="tdb"))
        """
    )
    assert done.returncode != 0
    assert "segment type 10" in done.stderr and "250" in done.stderr


def test_a_spacecraft_code_without_its_file_is_refused_by_name() -> None:
    _data_dir()
    done = _run(
        """
        import empyrean
        from empyrean import Epochs, Observers
        empyrean.initialize()
        Observers.from_codes(["274"], Epochs.from_mjd([60000.0], scale="tdb"))
        """
    )
    assert done.returncode != 0
    assert "274" in done.stderr


def test_a_missing_file_is_refused_by_name(tmp_path: Path) -> None:
    done = _run(f"import empyrean; empyrean.initialize(spk=[{str(tmp_path / 'nope.bsp')!r}])")
    assert done.returncode != 0 and "nope.bsp" in done.stderr


def test_a_file_that_is_not_an_spk_is_refused_by_name(tmp_path: Path) -> None:
    bad = tmp_path / "not_a_kernel.bsp"
    bad.write_bytes(b"this is not a DAF file" * 100)
    done = _run(f"import empyrean; empyrean.initialize(spk=[{str(bad)!r}])")
    assert done.returncode != 0 and "not_a_kernel.bsp" in done.stderr


def test_a_bare_string_is_refused() -> None:
    done = _run("import empyrean; empyrean.initialize(spk='jwst_rec.bsp')")
    assert done.returncode != 0 and "TypeError" in done.stderr


def test_a_file_covering_no_known_body_is_refused_by_name(tmp_path: Path) -> None:
    # A well-formed little-endian DAF/SPK with one segment whose target is
    # NAIF id 424242, a body the engine does not know.
    nd, ni = 2, 6
    record = bytearray(1024)
    record[0:8] = b"DAF/SPK "
    struct.pack_into("<ii", record, 8, nd, ni)
    record[16:76] = b"test".ljust(60)
    struct.pack_into("<iii", record, 76, 2, 2, 1000)
    record[88:96] = b"LTL-IEEE"
    summary = bytearray(1024)
    struct.pack_into("<ddd", summary, 0, 0.0, 1, 1)
    struct.pack_into("<dd", summary, 24, -1e9, 1e9)
    struct.pack_into("<6i", summary, 40, 424242, 0, 1, 2, 1025, 1026)
    path = tmp_path / "unknown_body.bsp"
    path.write_bytes(bytes(record) + bytes(summary) + bytes(1024))
    done = _run(f"import empyrean; empyrean.initialize(spk=[{str(path)!r}])")
    assert done.returncode != 0 and "unknown_body.bsp" in done.stderr, done.stderr[-800:]


def test_a_second_initialize_with_other_files_is_refused_by_name() -> None:
    data = _data_dir()
    done = _run(
        f"""
        import empyrean
        empyrean.initialize(spk=[{str(data / _FILES["274"])!r}])
        empyrean.initialize(spk=[{str(data / _FILES["250"])!r}])
        """
    )
    assert done.returncode != 0
    assert "hst_edited.bsp" in done.stderr and "already initialized" in done.stderr


def test_a_second_initialize_with_the_same_files_changes_nothing() -> None:
    data = _data_dir()
    jwst = str(data / _FILES["274"])
    done = _run(
        f"""
        import empyrean
        empyrean.initialize(spk=[{jwst!r}])
        empyrean.initialize(spk=[{jwst!r}])
        empyrean.initialize()
        print("ok")
        """
    )
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-800:]


def test_the_from_codes_example_runs_as_written(tmp_path: Path) -> None:
    """The docstring's own lines, with only the doctest marker removed, run in
    a directory that holds the kernel under the name the example gives."""
    data = _data_dir()
    (tmp_path / "jwst_rec.bsp").symlink_to(data / "jwst_rec.bsp")
    lines = [
        line.strip()[4:].replace("  # doctest: +SKIP", "")
        for line in inspect.getdoc(Observers.from_codes).splitlines()  # type: ignore[union-attr]
        if line.strip().startswith(">>> ")
    ]
    script = "from empyrean import Epochs, Observers\nimport empyrean\n" + "\n".join(lines)
    done = _run(script + "\nprint('ok')", cwd=tmp_path)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-1500:]


def test_the_data_setup_page_example_runs_as_written(tmp_path: Path) -> None:
    page = Path(__file__).parent.parent / "docs" / "cookbook" / "data-setup.md"
    text = page.read_text()
    section = text.split("## Attaching a spacecraft kernel", 1)[1].split("\n## ", 1)[0]
    block = section.split("```python\n", 1)[1].split("```", 1)[0]
    data = _data_dir()
    (tmp_path / "jwst_rec.bsp").symlink_to(data / "jwst_rec.bsp")
    done = _run(block + "\nassert len(jwst) == 2\nprint('ok')", cwd=tmp_path)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-1500:]
