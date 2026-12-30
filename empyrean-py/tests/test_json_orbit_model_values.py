"""The JSON orbit file carries the non-grav delay, the SRP slot and the photometric
block, as parquet does. The row dropped `srp_amrat`, `srp_cr` and `non_grav_dt`,
so a JSON round trip changed the fit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from empyrean import CartesianOrbits, Epochs, NonGravParams, Origin, SRPParams
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.io.orbits import read_orbits_json, write_orbits_json

_STATE = [1.2, -0.3, 0.05, 0.004, 0.014, -0.001]


def _orbits(ids: list[str], objects: list[str | None], covariance: bool = False) -> CartesianOrbits:
    n = len(ids)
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
    )
    return CartesianOrbits.from_kwargs(orbit_id=ids, object_id=objects, coordinates=coords)


def test_json_carries_the_srp_slot_and_the_non_grav_delay(tmp_path) -> None:
    """The JSON row dropped `srp_amrat`, `srp_cr` and `non_grav_dt`: a JSON
    round trip changed the fit."""
    orbits = _orbits(["a"], ["a"])
    orbits = orbits.set_column("srp", SRPParams.from_kwargs(amrat=[3.0e-3], cr=[1.2]))
    orbits = orbits.set_column(
        "non_grav",
        NonGravParams.from_kwargs(
            a1=[1e-10],
            a2=[2e-10],
            a3=[0.0],
            model=["marsden"],
            alpha=[0.1112620426],
            r0=[2.808],
            m=[2.15],
            n=[5.093],
            k=[4.6142],
            dt=[12.5],
        ),
    )
    path = str(tmp_path / "o.json")
    write_orbits_json(path, orbits)
    row = json.loads(Path(path).read_text())[0]
    assert row["srp_amrat"] == pytest.approx(3.0e-3)
    assert row["srp_cr"] == pytest.approx(1.2)
    assert row["non_grav_dt"] == pytest.approx(12.5)
    back = read_orbits_json(path)
    assert back.srp.amrat.to_pylist() == pytest.approx([3.0e-3])
    assert back.srp.cr.to_pylist() == pytest.approx([1.2])
    assert back.non_grav.dt.to_pylist() == pytest.approx([12.5])
