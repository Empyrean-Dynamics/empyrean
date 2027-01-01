"""A CSV orbit file holds the whole packed covariance.

The 6x6 columns stay, for the person who reads or edits the file; the
``cov_tri`` text column beside them carries the whole packed triangle (state,
solved axes and cross terms) at full precision with its three layout
bitsets, so a fit with solved parameters comes back bit for bit. The two must
agree on read; an earlier file with no ``cov_tri`` still reads.
"""

from __future__ import annotations

import csv
from pathlib import Path

import empyrean
import numpy as np
import pytest
from empyrean.io.orbits import read_orbits_csv, write_orbits_csv
from empyrean.orbits.joint import (
    AssertedSource,
    CovarianceKind,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)
from empyrean.orbits.orbits import CartesianOrbits
from test_results_feed_back import _batch


def _wide(n: int, present: int) -> CartesianOrbits:
    """Orbits with a joint of width ``6 + popcount(present)`` and cross terms
    between the state and every solved axis."""
    width = 6 + present.bit_count()
    rng = np.random.default_rng(7)
    joints = []
    for k in range(n):
        a = rng.normal(size=(width, width)) * 1e-4
        m = a @ a.T + np.eye(width) * 1e-6 * (k + 1)
        m /= 3.0 + k  # arbitrary scale so no entry is a round number
        joints.append(
            PackedJoint(
                layout_present=present,
                layout_considered=present,
                layout_marginalized=0,
                width=width,
                tri=np.array([m[i, j] for i in range(width) for j in range(i + 1)]),
                kind=CovarianceKind.LINEAR,
                quality=JointQuality.POSITIVE_DEFINITE,
                cov_rank=0,
                cov_null_axes=0,
                cov_min_eig_corr=float("nan"),
                functional=JointFunctional.STATE,
                provenance=JointProvenance.ASSERTED,
                asserted_source=AssertedSource.EXTERNAL_FILE,
            )
        )
    return _batch().set_column("covariance", PackedJoints.from_joints(joints))


def _tri(orbits: CartesianOrbits) -> list[np.ndarray]:
    return [np.asarray(j.tri) for j in orbits.covariance.joints()]


@pytest.mark.parametrize("present", [0, 0b1, 0b1011])
def test_a_joint_with_solved_axes_round_trips_bit_for_bit(present: int, tmp_path: Path) -> None:
    empyrean.initialize()
    orbits = _wide(len(_batch()), present)
    path = str(tmp_path / "wide.csv")
    write_orbits_csv(path, orbits)
    back = read_orbits_csv(path)
    for sent, got in zip(_tri(orbits), _tri(back), strict=True):
        assert np.array_equal(sent, got), "the triangle must come back as the same bits"
    assert back.covariance.width.to_pylist() == orbits.covariance.width.to_pylist()
    assert back.covariance.layout_present.to_pylist() == [present] * len(orbits)
    assert back.covariance.functional.to_pylist() == orbits.covariance.functional.to_pylist()


def test_the_file_keeps_its_6x6_columns_and_adds_the_whole_triangle(tmp_path: Path) -> None:
    orbits = _wide(len(_batch()), 0b1)
    path = tmp_path / "wide.csv"
    write_orbits_csv(str(path), orbits)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert "covt_55" in rows[0] and "covt_00" in rows[0]
    triangle = [float(v) for v in rows[0]["cov_tri"].split(";")]
    assert len(triangle) == 28 and rows[0]["cov_layout_present"] == "1"
    # The 6x6 columns are the leading block of the same triangle.
    assert float(rows[0]["covt_00"]) == triangle[0]
    assert float(rows[0]["covt_55"]) == triangle[20]


def test_a_file_whose_6x6_columns_and_triangle_disagree_is_refused_by_name(
    tmp_path: Path,
) -> None:
    orbits = _wide(len(_batch()), 0b1)
    path = tmp_path / "edited.csv"
    write_orbits_csv(str(path), orbits)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    rows[0]["covt_00"] = str(float(rows[0]["covt_00"]) * 2.0)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(Exception, match=r"cov_tri.*disagree|disagree.*cov_tri"):
        read_orbits_csv(str(path))


def test_an_earlier_file_without_the_whole_triangle_still_reads(tmp_path: Path) -> None:
    orbits = _wide(len(_batch()), 0)
    path = tmp_path / "old.csv"
    write_orbits_csv(str(path), orbits)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    drop = {"cov_tri", "cov_layout_present", "cov_layout_considered", "cov_layout_marginalized"}
    keep = [c for c in rows[0] if c not in drop]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    back = read_orbits_csv(str(path))
    assert back.covariance.width.to_pylist() == [6] * len(orbits)
    for sent, got in zip(_tri(orbits), _tri(back), strict=True):
        assert np.array_equal(sent[:21], got)


def test_a_file_with_part_of_the_columns_is_refused_by_name(tmp_path: Path) -> None:
    orbits = _wide(len(_batch()), 0)
    path = tmp_path / "part.csv"
    write_orbits_csv(str(path), orbits)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keep = [c for c in rows[0] if c != "cov_layout_considered"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(Exception, match="not all four"):
        read_orbits_csv(str(path))
