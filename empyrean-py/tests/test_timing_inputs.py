"""ADES ``rmsTime`` and ``precTime`` through Python.

The fit carries a row's stated clock error (``rms_time``, seconds) and its
stamp's precision (``prec_time``, millionths of a day) into the row's weight
through the object's sky rate. Both are read from PSV into
:class:`ADESObservations`, survive a written and re-read table, reach the
engine unchanged, come back on every residual row with the sigmas before the
timing terms, and are refused by name, with the row, when not positive. The
Python fit equals the CLI's fit of the same file.

The arc is the weights arc with the two columns appended by the test: data row
0 states 0.5 s and 10 millionths of a day; after it every even row states a
30 s clock error and every third row a stamp of 1000 millionths of a day.
"""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from empyrean import ODConfig, determine, read_ades
from empyrean.io.orbits import read_orbits_json
from empyrean.io.residuals import write_residuals_parquet
from empyrean.od.ades_observations import ADESObservations

ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"
OBJECT = "SYNWTS1"


def _timing_arc(first: tuple[str, str]) -> str:
    out = []
    for i, line in enumerate(ARC.read_text().splitlines()):
        if i == 0:
            out.append(line)
        elif i == 1:
            out.append(f"{line}|rmsTime|precTime")
        elif i == 2:
            out.append(f"{line}|{first[0]}|{first[1]}")
        else:
            k = i - 2
            rms = "30" if k % 2 == 0 else ""
            prec = "1000" if k % 3 == 0 else ""
            out.append(f"{line}|{rms}|{prec}")
    return "\n".join(out) + "\n"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _state(orbit) -> list[float]:
    c = orbit.coordinates
    return [float(np.asarray(getattr(c, k))[0]) for k in ("x", "y", "z", "vx", "vy", "vz")]


def test_both_columns_are_read_and_survive_a_written_table(tmp_path: Path) -> None:
    optical, _radar = read_ades(_write(tmp_path, "timing.psv", _timing_arc(("0.5", "10"))))
    assert optical.rms_time.to_pylist()[:4] == [0.5, None, 30.0, None]
    assert optical.prec_time.to_pylist()[:4] == [10.0, None, None, 1000.0]
    optical.to_parquet(tmp_path / "obs.parquet")
    back = ADESObservations.from_parquet(tmp_path / "obs.parquet")
    assert back.rms_time.to_pylist() == optical.rms_time.to_pylist()
    assert back.prec_time.to_pylist() == optical.prec_time.to_pylist()


@pytest.mark.slow
def test_a_stated_time_error_moves_the_fit_and_agrees_with_the_cli(tmp_path: Path) -> None:
    psv = _write(tmp_path, "timing.psv", _timing_arc(("0.5", "10")))
    optical, _radar = read_ades(psv)
    timed = determine(optical, config=ODConfig()).single()
    plain = determine(read_ades(ARC)[0], config=ODConfig()).single()

    r = timed.observations
    assert r.rms_time_s.to_pylist()[:2] == [0.5, None]
    assert r.stamp_resolution_s.to_pylist()[0] == 10.0 * 0.0864
    used = r.sigma_ra_used_arcsec.to_numpy(zero_copy_only=False)[2]
    assert used > r.sigma_ra_pre_timing_arcsec.to_numpy(zero_copy_only=False)[2], (
        "a 30 s clock error widens it"
    )
    assert r.sigma_radar_pre_timing.null_count == len(r)
    assert plain.observations.rms_time_s.null_count == len(plain.observations)

    a, b = _state(timed.orbit), _state(plain.orbit)
    moved = max(abs(a[k] - b[k]) for k in range(3))
    assert moved > 1e-9, f"the stated time errors move the fit by {moved} au"

    # A written and re-read table fits to the same bits.
    optical.to_parquet(tmp_path / "obs.parquet")
    again = determine(ADESObservations.from_parquet(tmp_path / "obs.parquet"), config=ODConfig())
    assert [_bits(v) for v in _state(again.single().orbit)] == [_bits(v) for v in a]

    # The residual file carries the five columns as the rows state them.
    write_residuals_parquet(str(tmp_path / "residuals.parquet"), r)
    table = pq.read_table(tmp_path / "residuals.parquet")
    for name in (
        "rms_time_s",
        "stamp_resolution_s",
        "sigma_ra_pre_timing_arcsec",
        "sigma_dec_pre_timing_arcsec",
        "sigma_radar_pre_timing",
    ):
        assert table.column(name).to_pylist() == getattr(r, name).to_pylist(), name

    # The CLI's fit of the same file is the same orbit, bit for bit.
    cli = os.environ.get("EMPYREAN_CLI")
    assert cli and Path(cli).exists(), "EMPYREAN_CLI must name the built empyrean binary"
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(Path(cli).parent), EMPYREAN_OFFLINE="1")
    env["LD_LIBRARY_PATH"] = str(Path(cli).parent)
    out = tmp_path / "out"
    json_out = ["--out-dir", str(out), "--format", "json"]
    proc = subprocess.run(
        [cli, "--data-dir", os.environ["EMPYREAN_DATA_DIR"], "determine", str(psv), *json_out],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    back = read_orbits_json(str(out / "fitted_orbits.json"))
    assert [_bits(v) for v in _state(back)] == [_bits(v) for v in a]


@pytest.mark.parametrize(
    ("first", "needle"),
    [
        (("0", ""), "reported rmsTime must be > 0"),
        (("-1", ""), "reported rmsTime must be > 0"),
        (("", "0"), "reported precTime must be > 0"),
        (("", "-2"), "reported precTime must be > 0"),
    ],
)
def test_a_time_error_that_is_not_positive_is_refused_with_its_row(
    tmp_path: Path, first: tuple[str, str], needle: str
) -> None:
    optical, _radar = read_ades(_write(tmp_path, "bad.psv", _timing_arc(first)))
    failure = determine(optical, config=ODConfig()).failures[OBJECT]
    assert "observation row 0" in failure.message, failure.message
    assert needle in failure.message, failure.message
    assert failure.category["code"] == -1


def test_a_non_finite_time_error_is_refused_with_its_row(tmp_path: Path) -> None:
    optical, _radar = read_ades(_write(tmp_path, "arc.psv", _timing_arc(("", ""))))
    rms = optical.rms_time.to_pylist()
    rms[0] = float("inf")
    bad = optical.set_column("rms_time", pa.array(rms, type=pa.float64()))
    failure = determine(bad, config=ODConfig()).failures[OBJECT]
    assert "observation row 0" in failure.message, failure.message
    assert "reported rmsTime is non-finite" in failure.message, failure.message
