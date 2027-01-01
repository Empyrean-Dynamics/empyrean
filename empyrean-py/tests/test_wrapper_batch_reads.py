"""The wrapper reads a table column by column, and hands back what a row-by-row
read hands back.

A transform of one row spends most of its time in the wrapper, so what the
wrapper does per call and per row is part of the speed a caller sees. Each
shortcut below is compared with the plain reading it stands in for.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
import quivr as qv
from empyrean import (
    CartesianCoordinates,
    Epochs,
    Frame,
    KeplerianCoordinates,
    Origin,
    transform_coordinates,
)
from empyrean._convert import coordinates_to_arrays, origin_to_naif, origins_to_naif
from empyrean._tables import empty_table
from empyrean.orbits.joint import (
    AssertedSource,
    CovarianceKind,
    ExpansionIndex,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)
from empyrean.propagation.auto import AutoDecisions, AutoRowBases, AutoWindows
from empyrean.propagation.row_refusals import RowRefusals
from empyrean.propagation.warnings import PropagationWarnings, build_propagation_warnings

ORIGINS = [str(Origin.SUN), str(Origin.SSB), "asteroid_433", str(Origin.SUN), str(Origin.EARTH)]


def _joint(width: int, seed: int, *, asserted: bool, index: ExpansionIndex | None) -> PackedJoint:
    return PackedJoint(
        layout_present=(1 << width) - 1,
        layout_considered=0,
        layout_marginalized=0,
        width=width,
        tri=np.random.default_rng(seed).uniform(-1.0, 1.0, width * (width + 1) // 2),
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=width,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.ASSERTED if asserted else JointProvenance.DERIVED,
        asserted_source=AssertedSource.SBDB if asserted else None,
        expansion_index=index,
    )


def _joints() -> PackedJoints:
    """Rows of different widths, with and without an index, around empty rows."""
    formed = ExpansionIndex("formed", "state_expansion_whitened", 0.25, 0.5)
    refused = ExpansionIndex("no_curvature_propagated", None, None, None)
    return PackedJoints.from_joints(
        [
            None,
            _joint(6, 1, asserted=True, index=None),
            _joint(9, 2, asserted=False, index=formed),
            None,
            _joint(7, 3, asserted=False, index=refused),
            None,
        ]
    )


def _same(a: PackedJoint | None, b: PackedJoint | None) -> None:
    assert (a is None) == (b is None)
    if a is None or b is None:
        return
    x, y = dict(a.__dict__), dict(b.__dict__)
    assert np.array_equal(x.pop("tri"), y.pop("tri"))
    assert np.isnan(x.pop("cov_min_eig_corr")) and np.isnan(y.pop("cov_min_eig_corr"))
    assert x == y


@pytest.mark.parametrize("window", [slice(None), slice(1, 5), slice(2, 3), slice(0, 0)])
def test_reading_every_joint_at_once_is_reading_each_row(window) -> None:
    table = _joints()[window]
    joints = table.joints()
    assert len(joints) == len(table)
    for i, joint in enumerate(joints):
        _same(joint, table.joint(i))


def test_every_joint_reads_back_as_it_was_written() -> None:
    written = [
        None,
        _joint(6, 1, asserted=True, index=None),
        _joint(9, 2, asserted=False, index=ExpansionIndex("formed", "a_kind", 0.25, 0.5)),
    ]
    for read, put in zip(PackedJoints.from_joints(written).joints(), written, strict=True):
        _same(read, put)


@pytest.mark.parametrize("window", [slice(None), slice(1, 5), slice(3, 4), slice(0, 0)])
def test_the_state_blocks_are_each_rows_state_block(window) -> None:
    table = _joints()[window]
    blocks = table.state_blocks()
    assert blocks.shape == (len(table), 6, 6)
    for i in range(len(table)):
        joint = table.joint(i)
        if joint is None:
            assert np.isnan(blocks[i]).all()
        else:
            assert np.array_equal(blocks[i], joint.state_block())


def test_a_joint_too_narrow_for_a_state_block_is_refused_in_a_batch() -> None:
    table = PackedJoints.from_joints(
        [_joint(6, 1, asserted=False, index=None), _joint(3, 2, asserted=False, index=None)]
    )
    with pytest.raises(ValueError, match="width 3 and 6 triangle entries"):
        table.state_blocks()


def test_a_joint_read_in_a_batch_is_the_callers_own() -> None:
    table = _joints()
    first = table.joints()[1]
    assert first is not None
    first.tri[0] = 1e9
    second = table.joints()[1]
    assert second is not None and second.tri[0] != 1e9


def test_origins_are_read_row_by_row_whatever_their_order() -> None:
    ids = origins_to_naif(pa.array(ORIGINS, type=pa.large_string()))
    assert ids.dtype == np.int32
    assert ids.tolist() == [origin_to_naif(o) for o in ORIGINS]


@pytest.mark.parametrize("bad", ["PLUTO_AND_FRIENDS", None])
def test_one_unknown_origin_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="unknown origin"):
        origins_to_naif(pa.array([*ORIGINS, bad], type=pa.large_string()))


@pytest.mark.parametrize(
    "cls", [PropagationWarnings, RowRefusals, AutoDecisions, AutoWindows, AutoRowBases]
)
def test_the_shared_empty_table_is_the_empty_table(cls) -> None:
    ours, plain = empty_table(cls), cls.empty()
    assert type(ours) is cls and len(ours) == 0
    assert ours.table.equals(plain.table, check_metadata=True)
    assert empty_table(cls) is not ours


def test_no_warning_builds_no_new_table() -> None:
    """Building the columns of an empty warnings table took as long as the
    transform it came back with."""
    first, second = build_propagation_warnings([]), build_propagation_warnings([])
    assert first.table is second.table


def _states(covariance=None) -> CartesianCoordinates:
    n = 3
    columns = {} if covariance is None else {"covariance": covariance}
    return CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=np.full(n, 60200.0), scale="tdb"),
        x=[0.5, 0.6, 0.7],
        y=[-0.8, -0.7, -0.6],
        z=[-0.1, 0.0, 0.1],
        vx=[0.012, 0.011, 0.010],
        vy=[0.005, 0.006, 0.007],
        vz=[0.002, 0.001, 0.000],
        frame=Frame.ECLIPTICJ2000.value,
        origin=[str(Origin.SUN)] * n,
        **columns,
    )


def test_a_table_without_covariance_carries_none_to_the_engine() -> None:
    _, _, matrices, present, *_ = coordinates_to_arrays(_states())
    assert matrices.shape == (3, 6, 6) and not matrices.any()
    assert present.dtype == bool and not present.any()


def test_one_covariance_among_empty_rows_is_still_read() -> None:
    """A single row with a covariance keeps the whole column out of the
    shortcut, so the row is marshaled and the transform refuses it by name."""
    from empyrean import PushError
    from empyrean.coordinates.covariance import CartesianCovariance

    blocks = np.full((3, 6, 6), np.nan)
    blocks[1] = np.diag([1e-12] * 6)
    table = _states(CartesianCovariance.from_matrix(blocks))
    _, _, matrices, present, *_ = coordinates_to_arrays(table)
    assert present.tolist() == [False, True, False]
    assert np.array_equal(matrices[1], blocks[1])
    with pytest.raises(PushError, match="transform_orbits"):
        transform_coordinates(table, KeplerianCoordinates)


def test_rows_without_a_covariance_beside_one_with_it_are_told_apart() -> None:
    """Joining a table that has no covariance column to one that has leaves
    some rows null and some not."""
    from empyrean.coordinates.covariance import CartesianCovariance

    block = np.diag([1e-12] * 6)
    joined = qv.concatenate(
        [_states(), _states(CartesianCovariance.from_matrix(np.stack([block] * 3)))]
    )
    assert 0 < joined.table.column("covariance").null_count < len(joined)
    _, _, matrices, present, *_ = coordinates_to_arrays(joined)
    assert present.tolist() == [False] * 3 + [True] * 3
    assert not matrices[:3].any() and np.array_equal(matrices[3], block)
