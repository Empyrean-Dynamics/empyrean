"""Observations from before 1960 through every fit, in Python and the CLI.

UTC does not exist before 1960-01-01, so an old observation time is read as
Universal Time. A fit returns every time in TDB, which holds for any date, and
each row keeps the time as the record stated it in ``time_scale`` and
``obs_time_mjd``.

The observations are synthetic and noise-free: a distant made-up orbit seen
from one observatory on three stamps before 1960 and on seven stamps a year
from 1987 to 2023. The reader takes them from a PSV file the test writes, as a
user's file would arrive.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    Epochs,
    KeplerianCoordinates,
    KeplerianOrbits,
    Observers,
    determine,
    evaluate,
    generate_ephemeris,
    read_ades,
    refine,
)
from empyrean.io.residuals import write_residuals_json

STATION = "568"
OLD = [28897.03, 34835.25, 34835.30]
RECENT = [y + d for y in range(47000, 60500, 370) for d in (0.0, 0.05, 3.0, 3.05, 9.0, 9.05, 30.0)]


def _iso(mjd: float) -> str:
    t = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=round(mjd * 86400))
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


@pytest.fixture(scope="module")
def truth() -> KeplerianOrbits:
    return KeplerianOrbits.from_kwargs(
        orbit_id=["OLD"],
        object_id=["OLD"],
        coordinates=KeplerianCoordinates.from_kwargs(
            epochs=Epochs.from_mjd([45000.0], scale="tdb"),
            a=[40.0],
            e=[0.1],
            i=[10.0],
            raan=[50.0],
            ap=[20.0],
            ma=[30.0],
            origin=["Sun"],
            frame="eclipticj2000",
        ),
    )


@pytest.fixture(scope="module")
def arc(truth: KeplerianOrbits, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Object OLD with its three old rows, object NEW with the recent rows only."""
    sky: list[tuple[str, float, float]] = []
    for stamps, scale in ((OLD, "ut"), (RECENT, "utc")):
        mjd = np.round(np.array(stamps) * 86400) / 86400
        seen = generate_ephemeris(truth, Observers.from_stamps([STATION], mjd, scale)).ephemeris
        lon = np.array(seen.coordinates.lon.to_pylist()) % 360.0
        lat = np.array(seen.coordinates.lat.to_pylist())
        sky += [(_iso(t), x, y) for t, x, y in zip(mjd, lon, lat, strict=True)]
    lines = ["# version=2022", "trkSub|obsID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat"]
    for name, rows in (("OLD", sky), ("NEW", sky[len(OLD) :])):
        for k, (when, ra, dec) in enumerate(rows):
            lines.append(
                f"{name}|{name}{k:021d}|CCD|{STATION}|{when}|{ra:.10f}|{dec:.10f}|0.5|0.5|Gaia2"
            )
    path = tmp_path_factory.mktemp("old") / "arc.psv"
    path.write_text("\n".join(lines) + "\n")
    return path


def _check(rows, n: int) -> None:
    """Every row fitted to its place, in TDB, with the time as it was stated."""
    assert len(rows) == n
    assert rows.epochs.scale == "tdb"
    order = np.argsort(rows.obs_time_mjd.to_numpy(zero_copy_only=False))
    stated = rows.obs_time_mjd.to_numpy(zero_copy_only=False)[order]
    scale = [rows.time_scale.to_pylist()[i] for i in order]
    tdb = rows.epochs.mjd.to_numpy(zero_copy_only=False)[order]
    assert scale == ["ut" if t < 36934.0 else "utc" for t in stated]
    np.testing.assert_allclose(stated[:3], OLD, atol=1e-5)
    # TDB is ahead of the stated time by 24 s in 1937 and 31 s in 1954, and by
    # 55 to 70 s across the recent rows.
    ahead = (tdb - stated) * 86400.0
    assert 23.0 < ahead[0] < 25.0
    assert np.all((30.0 < ahead[1:3]) & (ahead[1:3] < 32.0))
    assert np.all((55.0 < ahead[3:]) & (ahead[3:] < 70.0))
    for residual in (rows.ra_residual, rows.dec_residual):
        assert np.abs(residual.to_numpy(zero_copy_only=False)).max() < 1e-3


def test_an_object_with_old_rows_is_fitted_and_its_batch_with_it(arc: Path) -> None:
    optical, _radar = read_ades(arc)
    fits = determine(optical)
    assert sorted(fits.delivered) == ["NEW", "OLD"]
    _check(fits["OLD"].observations, len(OLD) + len(RECENT))
    recent = fits["NEW"].observations
    assert set(recent.time_scale.to_pylist()) == {"utc"}
    # One table holds both objects, so both are in one scale.
    assert fits.residuals.epochs.scale == "tdb"
    assert len(fits.residuals) == len(OLD) + 2 * len(RECENT)
    assert fits["OLD"].orbit.coordinates.epochs.scale == "tdb"


def test_refine_and_evaluate_take_old_rows(arc: Path, truth: KeplerianOrbits) -> None:
    optical, _radar = read_ades(arc)
    obs = optical.apply_mask([name == "OLD" for name in optical.trk_sub.to_pylist()])
    n = len(OLD) + len(RECENT)
    fit = determine(obs)["OLD"]
    _check(refine(fit.orbit, obs).observations, n)
    _check(evaluate(truth, obs).observations, n)


def test_the_stated_time_reaches_the_files_and_the_command_line(arc: Path, tmp_path: Path) -> None:
    optical, _radar = read_ades(arc)
    fits = determine(optical)
    write_residuals_json(str(tmp_path / "py.json"), fits["OLD"].observations)
    mine = json.loads((tmp_path / "py.json").read_text())

    cli = os.environ.get("EMPYREAN_CLI")
    assert cli and Path(cli).exists(), "EMPYREAN_CLI must name the built empyrean binary"
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(Path(cli).parent), EMPYREAN_OFFLINE="1")
    env["LD_LIBRARY_PATH"] = str(Path(cli).parent)
    out = ["--out-dir", str(tmp_path / "out"), "--format", "json"]
    run = subprocess.run(
        [cli, "--data-dir", os.environ["EMPYREAN_DATA_DIR"], "determine", str(arc), *out],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    rows = json.loads((tmp_path / "out" / "residuals.json").read_text())
    theirs = [r for r in rows if r["object_id"] == "OLD"]
    assert len(theirs) == len(mine) == len(OLD) + len(RECENT)
    for a, b in zip(mine, theirs, strict=True):
        for name in ("time_scale", "obs_time_mjd", "epoch_mjd_tdb"):
            assert a[name] == b[name], name
    assert [r["time_scale"] for r in theirs].count("ut") == len(OLD)
