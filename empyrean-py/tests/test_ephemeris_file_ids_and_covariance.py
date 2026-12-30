"""The ephemeris files carry the orbit's own id, its object id and the sky
covariance with its kind, in every format, where they carried `orbit_0`, no
object and no covariance. An ephemeris batch whose orbits share an id is
refused, as propagate refuses it.
"""

from __future__ import annotations

import json
from pathlib import Path

import empyrean
import numpy as np
import pyarrow.parquet as pq
import pytest
from empyrean import CartesianOrbits, Epochs, Origin, generate_ephemeris
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.io.ephemeris import (
    write_ephemeris_csv,
    write_ephemeris_json,
    write_ephemeris_parquet,
)
from empyrean.observers.observers import Observers

_STATE = [1.2, -0.3, 0.05, 0.004, 0.014, -0.001]


def _orbits(ids: list[str], objects: list[str | None], covariance: bool = False) -> CartesianOrbits:
    n = len(ids)
    kwargs: dict = {}
    if covariance:
        cov = np.zeros((n, 6, 6))
        for k, d in enumerate([1e-10] * 3 + [1e-16] * 3):
            cov[:, k, k] = d
        kwargs["covariance"] = CartesianCovariance.from_matrix(cov)
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[61000.0] * n, scale="tdb"),
        x=[_STATE[0] + 0.01 * i for i in range(n)],
        y=[_STATE[1]] * n,
        z=[_STATE[2]] * n,
        vx=[_STATE[3]] * n,
        vy=[_STATE[4]] * n,
        vz=[_STATE[5]] * n,
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)] * n,
        **kwargs,
    )
    return CartesianOrbits.from_kwargs(orbit_id=ids, object_id=objects, coordinates=coords)


def _observers() -> Observers:
    return Observers.from_code("500", Epochs.from_mjd([61000.5, 61010.5], scale="tdb"))


def test_every_ephemeris_file_carries_ids_and_the_sky_covariance(tmp_path) -> None:
    empyrean.initialize()
    result = generate_ephemeris(
        _orbits(["A1", "B2"], ["objA", "objB"], covariance=True), _observers()
    )
    eph = result.ephemeris
    sky = eph.coordinates.covariance.to_matrix()
    paths = {
        "parquet": (write_ephemeris_parquet, str(tmp_path / "e.parquet")),
        "json": (write_ephemeris_json, str(tmp_path / "e.json")),
        "csv": (write_ephemeris_csv, str(tmp_path / "e.csv")),
    }
    for name, (write, path) in paths.items():
        write(path, eph)
        if name == "parquet":
            rows = pq.read_table(path).to_pylist()
        elif name == "json":
            rows = json.loads(Path(path).read_text())
        else:
            import csv

            with Path(path).open() as f:
                rows = list(csv.DictReader(f))
        assert [r["orbit_id"] for r in rows] == eph.orbit_id.to_pylist(), name
        assert [r["object_id"] for r in rows] == eph.object_id.to_pylist(), name
        for i, r in enumerate(rows):
            assert float(r["sky_cov_11"]) == sky[i][1][1], name
            assert float(r["sky_cov_21"]) == sky[i][2][1], name
            assert r["expansion_verdict"] not in (None, "") or name == "csv"


def test_an_ephemeris_without_a_covariance_writes_it_null_not_zero(tmp_path) -> None:
    empyrean.initialize()
    eph = generate_ephemeris(_orbits(["A1"], ["objA"]), _observers()).ephemeris
    path = str(tmp_path / "e.parquet")
    write_ephemeris_parquet(path, eph)
    rows = pq.read_table(path).to_pylist()
    assert all(r["sky_cov_00"] is None for r in rows)


def test_an_ephemeris_batch_with_a_shared_orbit_id_is_refused() -> None:
    empyrean.initialize()
    with pytest.raises(Exception, match="share orbit_id"):
        generate_ephemeris(_orbits(["same", "same"], ["a", "b"]), _observers())
