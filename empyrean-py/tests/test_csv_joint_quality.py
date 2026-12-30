"""An orbit file states the definiteness of the joint it holds.

A joint wider than the state (the Marsden A1, A2 and A3 solved beside it)
whose A3 variance is exactly zero is positive semidefinite of rank 8 with the
A3 axis null. The CSV file used to state the definiteness of its 6x6 columns
instead, positive definite with no rank, beside a triangle that has another.
Every format now writes and reads back what the joint says.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from empyrean import CartesianCoordinates, CartesianOrbits, NonGravParams, Origin
from empyrean.coordinates.epoch import Epochs
from empyrean.io.orbits import (
    read_orbits_csv,
    read_orbits_json,
    read_orbits_parquet,
    write_orbits_csv,
    write_orbits_json,
    write_orbits_parquet,
)
from empyrean.orbits.joint import (
    CovarianceKind,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)

WRITE = {"parquet": write_orbits_parquet, "json": write_orbits_json, "csv": write_orbits_csv}
READ = {"parquet": read_orbits_parquet, "json": read_orbits_json, "csv": read_orbits_csv}


def _orbit_with_a3_held(quality: JointQuality = JointQuality.POSITIVE_DEFINITE) -> CartesianOrbits:
    """A width-9 joint, A3 held exactly (zero variance); ``quality`` is what the
    caller states, which the file must not copy."""
    d = np.diag([1e-10] * 3 + [1e-16] * 3 + [1e-18, 4e-19, 0.0])
    d[0, 6] = d[6, 0] = 3e-15
    tri = np.array([d[i, j] for i in range(9) for j in range(i + 1)])
    joint = PackedJoint(
        layout_present=0b111,
        layout_considered=0,
        layout_marginalized=0,
        width=9,
        tri=tri,
        kind=CovarianceKind.LINEAR,
        quality=quality,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.DERIVED,
        asserted_source=None,
    )
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[60000.0], scale="tdb"),
        x=[1.0],
        y=[0.1],
        z=[0.05],
        vx=[-0.005],
        vy=[0.015],
        vz=[0.001],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    non_grav = NonGravParams.from_kwargs(a1=[1e-10], a2=[2e-11], a3=[0.0], model=["inverse_square"])
    return CartesianOrbits.from_kwargs(
        orbit_id=["WIDE"],
        object_id=["WIDE"],
        coordinates=coords,
        non_grav=non_grav,
        covariance=PackedJoints.from_joints([joint]),
    )


@pytest.mark.parametrize("fmt", ["parquet", "json", "csv"])
def test_every_format_reads_back_the_definiteness_of_the_whole_joint(
    fmt: str, tmp_path: Path
) -> None:
    path = tmp_path / f"wide.{fmt}"
    WRITE[fmt](str(path), _orbit_with_a3_held())
    joint = READ[fmt](str(path)).covariance.joint(0)
    assert joint.width == 9
    assert joint.quality == JointQuality.POSITIVE_SEMIDEFINITE, fmt
    assert (joint.cov_rank, joint.cov_null_axes) == (8, 0b100), fmt


def test_the_csv_columns_state_the_rank_and_null_axes(tmp_path: Path) -> None:
    path = tmp_path / "wide.csv"
    write_orbits_csv(str(path), _orbit_with_a3_held())
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert (rows[0]["cov_quality"], rows[0]["cov_rank"], rows[0]["cov_null_axes"]) == (
        "1",
        "8",
        "4",
    )
