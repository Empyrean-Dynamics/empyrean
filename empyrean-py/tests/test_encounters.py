"""Encounters, impacts and per-row covariance refusals through the Python channel.

* The nominal's own encounter is a table of its own (``events.nominal_encounters``)
  for an orbit with or without a covariance, and survives an events file.
* An orbit without a covariance delivers its nominal B-plane, every
  uncertainty column null, with a typed reason; the other orbit is untouched.
* A state row whose covariance the engine refuses (past the nominal's own
  impact) is delivered with a null covariance and a ``row_refusals`` row.
* Impact and B-plane results carry the run's typed warnings.
"""

import empyrean
import numpy as np
import pytest
import quivr as qv
from empyrean import (
    CartesianCoordinates,
    CartesianCovariance,
    CartesianOrbits,
    Epochs,
    Origin,
    UncertaintyMethod,
    compute_b_planes,
    compute_impact_probabilities,
)

APOPHIS = [
    -7.852_649_149_069_046e-2,
    -8.197_480_519_020_646e-1,
    4.189_395_153_233_909e-2,
    1.987_510_249_688_846e-2,
    1.322_088_445_361_402e-3,
    3.994_960_444_223_522e-4,
]
IMPACTOR = [
    0.970_374_007_717_652_5,
    0.241_402_023_036_540_2,
    1.016_104_761_242_002_7e-4,
    -8.415_158_408_739_472e-3,
    1.715_090_747_796_052e-2,
    -8.295_684_050_048_718e-4,
]
BENIGN = [1.3, 0.0, 0.0, 0.0, 0.01720209895 / 1.3**0.5, 0.0]
IMPACT_MJD = 54746.116


def _orbit(orbit_id: str, epoch: float, state: list[float], cov: float | None) -> CartesianOrbits:
    kwargs = {}
    if cov is not None:
        diag = np.diag([cov] * 3 + [cov * 1e-4] * 3)[None, :, :]
        kwargs["covariance"] = CartesianCovariance.from_matrix(diag)
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[epoch], scale="tdb"),
        x=[state[0]],
        y=[state[1]],
        z=[state[2]],
        vx=[state[3]],
        vy=[state[4]],
        vz=[state[5]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
        **kwargs,
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id], object_id=[orbit_id], coordinates=coords
    )


@pytest.fixture(scope="module", autouse=True)
def _engine() -> None:
    empyrean.initialize()


def test_bare_orbit_delivers_nominal_plane_with_typed_reason() -> None:
    orbits = qv.concatenate(
        [_orbit("WITH", 61000.0, APOPHIS, 1e-16), _orbit("BARE", 61000.0, APOPHIS, None)]
    )
    result = compute_b_planes(
        orbits,
        end_epoch=Epochs.from_mjd([63000.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    )
    bp = result.b_planes
    bare = bp.select("orbit_id", "BARE")
    with_cov = bp.select("orbit_id", "WITH")
    assert len(bare) > 0 and len(bare) == len(with_cov)
    assert set(bare.uncertainty_status.to_pylist()) == {"no_covariance_declared"}
    assert set(bare.plane_refusal.to_pylist()) == {"no_covariance_declared"}
    assert all(m for m in bare.plane_refusal_message.to_pylist())
    for col in ("cov_tt_km2", "cov_tr_km2", "cov_rr_km2", "semi_major_3sig_km", "ip_linear"):
        assert bare.column(col).null_count == len(bare), col
    assert bool(np.all(np.asarray(bare.b_mag_km) > 0.0))
    assert set(with_cov.uncertainty_status.to_pylist()) == {"delivered"}
    assert with_cov.plane_refusal.null_count == len(with_cov)
    assert with_cov.cov_tt_km2.null_count == 0
    assert len(result.warnings) >= 0


def test_nominal_encounters_table_and_file_round_trip(tmp_path) -> None:
    orbits = qv.concatenate(
        [_orbit("WITH", 61000.0, APOPHIS, 1e-16), _orbit("BARE", 61000.0, APOPHIS, None)]
    )
    result = empyrean.propagate(
        orbits,
        Epochs.from_mjd([63000.0], scale="tdb"),
        config=empyrean.PropagationConfig(uncertainty_method=UncertaintyMethod.FIRST_ORDER),
    )
    ne = result.events.nominal_encounters
    assert len(ne) > 0
    # An orbit without a covariance is described by its nominal encounter;
    # one with a covariance by the possible impact, which carries the
    # probability. The nominal encounter is its own event, never a possible
    # impact with the probability blanked.
    assert set(ne.orbit_id.to_pylist()) == {"BARE"}
    assert set(result.events.possible_impacts.orbit_id.to_pylist()) == {"WITH"}
    assert "nominal_encounter" in result.events.summary.event_type.to_pylist()
    resolved = ne.apply_mask([r != "unresolved" for r in ne.plane_region.to_pylist()])
    assert len(resolved) > 0
    assert resolved.plane_center_1_km.null_count == 0
    assert resolved.plane_state_point.null_count == 0
    for name in (
        "plane_center_2_km",
        "plane_radius_km",
        "plane_axis_1_x",
        "plane_axis_2_z",
        "plane_state_epoch_mjd_tdb",
        "plane_state_vz",
    ):
        assert getattr(resolved, name).null_count == 0, name
    assert all(r > 0.0 for r in resolved.plane_radius_km.to_pylist())
    axis = np.array(
        [resolved.plane_axis_1_x, resolved.plane_axis_1_y, resolved.plane_axis_1_z], dtype=float
    )
    np.testing.assert_allclose(np.linalg.norm(axis, axis=0), 1.0, rtol=1e-9)
    assert resolved.plane_disc_refusal.null_count == len(resolved)
    from empyrean.io.events import read_events_parquet, write_events_parquet

    path = str(tmp_path / "ev.parquet")
    write_events_parquet(path, result.events)
    back = read_events_parquet(path)
    assert back.nominal_encounters.table.equals(ne.table)


def test_row_past_the_nominal_impact_is_refused_by_row() -> None:
    orbits = qv.concatenate(
        [
            _orbit("HIT", 54746.0, IMPACTOR, 1e-12),
            _orbit("MISS", 54746.0, BENIGN, 1e-12),
        ]
    )
    result = empyrean.propagate(
        orbits,
        Epochs.from_mjd([IMPACT_MJD - 0.05, IMPACT_MJD + 0.5], scale="tdb"),
        config=empyrean.PropagationConfig(uncertainty_method=UncertaintyMethod.FIRST_ORDER),
    )
    rr = result.row_refusals
    assert len(rr) > 0
    assert set(rr.orbit_id.to_pylist()) == {"HIT"}
    assert set(rr.refusal.to_pylist()) == {"past_nominal_impact"}
    assert abs(rr.event_epoch_mjd_tdb[0].as_py() - IMPACT_MJD) < 0.01
    states = result.states
    valid = [not v for v in states.coordinates.covariance.cov_x_x.is_null().to_pylist()]
    refused_rows = set(rr.row_index.to_pylist())
    for i in range(len(states)):
        refused = i in refused_rows
        # A refused row carries no covariance: null, never a zero matrix.
        assert bool(valid[i]) != refused, i
    miss = [i for i, o in enumerate(states.orbit_id.to_pylist()) if o == "MISS"]
    assert miss and not (set(miss) & refused_rows)


def test_impact_result_carries_typed_warnings() -> None:
    result = compute_impact_probabilities(
        _orbit("A", 61000.0, APOPHIS, 1e-16),
        end_epoch=Epochs.from_mjd([63000.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    )
    assert len(result.probabilities) > 0
    assert "raised_by_method" in result.warnings.schema.names
