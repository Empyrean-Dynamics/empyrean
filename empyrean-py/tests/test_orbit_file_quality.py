"""An orbit file whose stored covariance quality contradicts its matrix is
refused, by name, in every format.

The quality tag (positive definite, or positive semidefinite with its rank and
null axes) is derived from the stored triangle on every read. A file whose tag
disagrees is corrupt or foreign: parquet, JSON and CSV all refuse it, naming
the orbit, and none re-tags it in silence or keeps the false tag. A file this
product wrote reads back, a matrix singular to rounding included.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from empyrean import CartesianCoordinates, CartesianOrbits, Origin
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

FORMATS = ["parquet", "json", "csv"]
WRITE = {"parquet": write_orbits_parquet, "json": write_orbits_json, "csv": write_orbits_csv}
READ = {"parquet": read_orbits_parquet, "json": read_orbits_json, "csv": read_orbits_csv}


def _orbit(rho: float = 0.0) -> CartesianOrbits:
    """One orbit with a state-only covariance: a diagonal, the last two axes
    correlated at ``rho`` (singular to rounding when ``rho`` is within an ulp
    of 1)."""
    m = np.diag([1e-10] * 3 + [1e-16] * 3)
    m[4, 5] = m[5, 4] = rho * 1e-16
    tri = np.array([m[i, j] for i in range(6) for j in range(i + 1)])
    joint = PackedJoint(
        layout_present=0,
        layout_considered=0,
        layout_marginalized=0,
        width=6,
        tri=tri,
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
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
    return CartesianOrbits.from_kwargs(
        orbit_id=["QUAL1"],
        object_id=["QUAL1"],
        coordinates=coords,
        covariance=PackedJoints.from_joints([joint]),
    )


def _tamper(fmt: str, path: Path) -> None:
    """State a false tag in the file: positive semidefinite, rank 5, one null axis."""
    if fmt == "json":
        rows = json.loads(path.read_text())
        rows[0].update(cov_quality=1, cov_rank=5, cov_null_axes=32)
        path.write_text(json.dumps(rows))
    elif fmt == "csv":
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
        head = rows[0]
        for row in rows[1:]:
            row[head.index("cov_quality")] = "1"
            row[head.index("cov_rank")] = "5"
            row[head.index("cov_null_axes")] = "32"
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
    else:
        table = pq.read_table(path)
        for name, value in (("cov_quality", 1), ("cov_rank", 5), ("cov_null_axes", 32)):
            i = table.schema.get_field_index(name)
            table = table.set_column(
                i,
                table.schema.field(i),
                pa.array([value] * table.num_rows, type=table.schema.field(i).type),
            )
        pq.write_table(table, path)


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_tag_that_contradicts_its_matrix_is_refused_by_name(fmt: str, tmp_path: Path) -> None:
    path = tmp_path / f"orbit.{fmt}"
    WRITE[fmt](str(path), _orbit())
    READ[fmt](str(path))  # the untouched file reads
    _tamper(fmt, path)
    with pytest.raises(Exception, match=r"QualityMismatch.*QUAL1|QUAL1.*QualityMismatch"):
        READ[fmt](str(path))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("ulps", range(-6, 7))
def test_a_matrix_singular_to_rounding_reads_back(fmt: str, ulps: int, tmp_path: Path) -> None:
    rho = 1.0 + ulps * float(np.finfo(float).eps) / 2.0
    path = tmp_path / f"orbit.{fmt}"
    WRITE[fmt](str(path), _orbit(rho))
    READ[fmt](str(path))
