"""A result can be fed back without losing anything it carried.

``propagate(...).states`` is an orbit table: every function that takes an
orbit takes it, so a second leg flown from the states of a first must be the
same flight as one leg. An orbit carries its forces (the Marsden
accelerations and their law, a time delay, radiation pressure) and its
photometry beside the state; a result that kept the state alone would fly the
second leg on gravity only, with no warning, and predict no magnitude.

The cases are made-up orbits, one per kind of value and all of them in one
batch, chained through memory, a parquet file and a JSON file.
"""

from __future__ import annotations

import math
from pathlib import Path

import empyrean
import numpy as np
import pytest
import quivr as qv
from empyrean import Epochs, Observers, Origin
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.io.orbits import (
    read_orbits_json,
    read_orbits_parquet,
    write_orbits_json,
    write_orbits_parquet,
)
from empyrean.orbits.nongrav import NonGravParams
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.orbits.photometry import PhotometricParams
from empyrean.orbits.srp import SRPParams

_EPOCH0 = 60000.0
_EPOCH1 = 60400.0
_EPOCH2 = 60900.0
_K = 0.01720209895  # Gauss constant (au^1.5 / day)

# The integrator's own tolerance: two legs and one leg are the same flight
# up to the step controller's accuracy, a few metres here, so the bound is
# three orders below the smallest force effect of the cases (kilometres).
_POSITION_TOLERANCE_AU = 1e-9  # 150 m
_MAGNITUDE_TOLERANCE = 1e-6


def _epochs(mjd: float) -> Epochs:
    return Epochs.from_mjd([mjd], scale="tdb")


def _orbit(
    orbit_id: str,
    r: float,
    *,
    epoch: float = _EPOCH0,
    non_grav: NonGravParams | None = None,
    srp: SRPParams | None = None,
    photometric: PhotometricParams | None = None,
) -> CartesianOrbits:
    """One heliocentric orbit, near circular at ``r`` au, inclined 0.1 rad."""
    v = _K / math.sqrt(r)
    kwargs: dict[str, object] = {}
    if non_grav is not None:
        kwargs["non_grav"] = non_grav
    if srp is not None:
        kwargs["srp"] = srp
    if photometric is not None:
        kwargs["photometric"] = photometric
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[f"object {orbit_id}"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=_epochs(epoch),
            x=[r],
            y=[0.0],
            z=[0.0],
            vx=[0.0],
            vy=[v * math.cos(0.1)],
            vz=[v * math.sin(0.1)],
            frame="icrf",
            origin=[str(Origin.SUN)],
        ),
        **kwargs,
    )


def _gravity_only() -> CartesianOrbits:
    return _orbit("gravity", 1.6)


def _marsden() -> CartesianOrbits:
    return _orbit(
        "a1a2a3",
        1.4,
        non_grav=NonGravParams.from_kwargs(
            a1=[1.0e-9], a2=[-4.0e-10], a3=[2.0e-10], model=["inverse_square"]
        ),
    )


def _delay() -> CartesianOrbits:
    return _orbit(
        "dt",
        1.2,
        non_grav=NonGravParams.from_kwargs(
            a1=[1.0e-9], a2=[0.0], a3=[0.0], model=["marsden_water"], dt=[45.689]
        ),
    )


def _radiation_pressure() -> CartesianOrbits:
    return _orbit("srp", 1.8, srp=SRPParams.from_kwargs(amrat=[0.5], cr=[1.3]))


def _photometry() -> CartesianOrbits:
    return _orbit(
        "photometry",
        2.1,
        photometric=PhotometricParams.from_kwargs(
            model=["hg"],
            h=[17.5],
            g=[0.15],
            g1=[None],
            g2=[None],
            g12=[None],
            covariance=[[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ),
    )


def _everything() -> CartesianOrbits:
    return _orbit(
        "everything",
        1.5,
        non_grav=NonGravParams.from_kwargs(
            a1=[5.0e-10], a2=[-2.0e-10], a3=[1.0e-10], model=["marsden_water"], dt=[20.0]
        ),
        srp=SRPParams.from_kwargs(amrat=[0.3], cr=[1.1]),
        photometric=PhotometricParams.from_kwargs(
            model=["hg"],
            h=[16.0],
            g=[0.2],
            g1=[None],
            g2=[None],
            g12=[None],
            covariance=[None],
        ),
    )


_CASES = {
    "gravity_only": _gravity_only,
    "a1_a2_a3": _marsden,
    "time_delay": _delay,
    "radiation_pressure": _radiation_pressure,
    "photometry": _photometry,
    "everything": _everything,
}


def _batch() -> CartesianOrbits:
    return qv.concatenate([make() for make in _CASES.values()])


def _through(kind: str, states: CartesianOrbits, tmp_path: Path) -> CartesianOrbits:
    if kind == "memory":
        return states
    if kind == "parquet":
        path = str(tmp_path / "states.parquet")
        write_orbits_parquet(path, states)
        return read_orbits_parquet(path)
    path = str(tmp_path / "states.json")
    write_orbits_json(path, states)
    return read_orbits_json(path)


def _positions(orbits: CartesianOrbits) -> dict[str, np.ndarray]:
    table = orbits.coordinates
    xyz = np.column_stack([table.column(c).to_numpy(zero_copy_only=False) for c in "xyz"])
    return dict(zip(orbits.orbit_id.to_pylist(), xyz, strict=True))


@pytest.mark.parametrize("kind", ["memory", "parquet", "json"])
@pytest.mark.parametrize("case", [*_CASES, "one batch"])
def test_two_legs_equal_one_leg(kind: str, case: str, tmp_path: Path) -> None:
    orbits = _batch() if case == "one batch" else _CASES[case]()
    one_leg = empyrean.propagate(orbits, _epochs(_EPOCH2)).states
    first = empyrean.propagate(orbits, _epochs(_EPOCH1)).states
    fed_back = _through(kind, first, tmp_path)
    two_legs = empyrean.propagate(fed_back, _epochs(_EPOCH2)).states

    expected, got = _positions(one_leg), _positions(two_legs)
    assert got.keys() == expected.keys()
    for orbit_id, position in expected.items():
        miss = float(np.linalg.norm(got[orbit_id] - position))
        assert miss < _POSITION_TOLERANCE_AU, (
            f"{orbit_id} through {kind}: two legs end {miss:.3e} au "
            f"({miss * 149597870.7:.1f} km) from one leg"
        )


def _delay_or_none(value: float | None) -> float | None:
    """A file states "no delay" as NaN where the table states it as null."""
    return None if value is None or math.isnan(value) else value


def _rows(table: qv.Table) -> list[dict[str, object]]:
    """The rows of a sub-table, a NaN (a file's absence mark) read as null."""
    return [
        {k: _delay_or_none(v) if isinstance(v, float) else v for k, v in row.items()}
        for row in table.table.to_pylist()
    ]


@pytest.mark.parametrize("kind", ["memory", "parquet", "json"])
def test_states_carry_the_values_of_their_orbit(kind: str, tmp_path: Path) -> None:
    orbits = _batch()
    states = _through(kind, empyrean.propagate(orbits, _epochs(_EPOCH1)).states, tmp_path)
    assert states.orbit_id.to_pylist() == orbits.orbit_id.to_pylist()
    assert _rows(states.srp) == _rows(orbits.srp)
    assert _rows(states.photometric) == _rows(orbits.photometric)
    if kind == "memory":
        # The law and the delay as stated, row for row.
        assert states.non_grav.table.to_pylist() == orbits.non_grav.table.to_pylist()
        return
    # A file writes the law out as its constants, so compare the values that
    # are the force: the accelerations and the delay. The flight tests above
    # hold the law itself to the integrator's tolerance.
    for field in ("a1", "a2", "a3"):
        assert (
            getattr(states.non_grav, field).to_pylist()
            == getattr(orbits.non_grav, field).to_pylist()
        ), field
    assert [_delay_or_none(v) for v in states.non_grav.dt.to_pylist()] == (
        orbits.non_grav.dt.to_pylist()
    )


@pytest.mark.parametrize("kind", ["memory", "parquet", "json"])
def test_magnitudes_from_states_equal_magnitudes_from_the_orbit(kind: str, tmp_path: Path) -> None:
    orbits = _batch()
    observers = Observers.from_codes(["500"], _epochs(_EPOCH2))
    expected = empyrean.generate_ephemeris(orbits, observers).ephemeris
    first = empyrean.propagate(orbits, _epochs(_EPOCH1)).states
    fed_back = _through(kind, first, tmp_path)
    got = empyrean.generate_ephemeris(fed_back, observers).ephemeris

    want = dict(zip(expected.orbit_id.to_pylist(), expected.mag.to_pylist(), strict=True))
    have = dict(zip(got.orbit_id.to_pylist(), got.mag.to_pylist(), strict=True))
    assert have.keys() == want.keys()
    predicted = [k for k, v in want.items() if v is not None]
    assert {"photometry", "everything"} <= set(predicted)
    for orbit_id, magnitude in want.items():
        if magnitude is None:
            assert have[orbit_id] is None, f"{orbit_id} predicts a magnitude from states only"
        else:
            assert have[orbit_id] is not None, f"{orbit_id} lost its photometry in {kind}"
            assert abs(have[orbit_id] - magnitude) < _MAGNITUDE_TOLERANCE


def _with_covariance(orbits: CartesianOrbits) -> CartesianOrbits:
    """The same orbits with a diagonal state covariance on every row."""
    from empyrean.coordinates.covariance import CartesianCovariance

    cov = np.zeros((len(orbits), 6, 6))
    for k, variance in enumerate([1e-10] * 3 + [1e-16] * 3):
        cov[:, k, k] = variance
    c = orbits.coordinates
    return orbits.set_column(
        "coordinates",
        CartesianCoordinates.from_kwargs(
            epochs=c.epochs,
            x=c.x,
            y=c.y,
            z=c.z,
            vx=c.vx,
            vy=c.vy,
            vz=c.vz,
            frame=c.frame,
            origin=c.origin,
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


_LAW_FIELDS = ("model", "alpha", "r0", "m", "n", "k")


def _row_values(
    orbits: qv.Table, *, accelerations_only: bool = False
) -> list[tuple[object, object, object]]:
    """Each row's force and photometry values.

    ``accelerations_only`` leaves out the name and constants of the law: a
    transform states ``inverse_square`` as the Marsden constants it is
    (alpha = 1, r0 = 1, m = 2, n = k = 0), the same force written another
    way, which the flight tests hold to the integrator's tolerance.
    """
    non_grav, srp, photometric = (
        _rows(getattr(orbits, slot)) for slot in ("non_grav", "srp", "photometric")
    )
    if accelerations_only:
        non_grav = [{k: v for k, v in row.items() if k not in _LAW_FIELDS} for row in non_grav]
    return list(zip(non_grav, srp, photometric, strict=True))


def _assert_rows_carry_their_orbit(
    states: CartesianOrbits, orbits: CartesianOrbits, *, accelerations_only: bool = False
) -> None:
    """Every state row holds the values of the input orbit of its own id."""
    want = dict(
        zip(
            orbits.orbit_id.to_pylist(),
            _row_values(orbits, accelerations_only=accelerations_only),
            strict=True,
        )
    )
    ids = states.orbit_id.to_pylist()
    assert set(ids) <= set(want)
    for row, (orbit_id, have) in enumerate(
        zip(ids, _row_values(states, accelerations_only=accelerations_only), strict=True)
    ):
        assert have == want[orbit_id], f"state row {row} of {orbit_id} carries other values"


_METHODS = {
    "first order": empyrean.UncertaintyMethod.FIRST_ORDER,
    "second order": empyrean.UncertaintyMethod.SECOND_ORDER,
    "sigma point": empyrean.UncertaintyMethod.SIGMA_POINT,
    "monte carlo": empyrean.MonteCarlo(n_samples=50, seed=3),
    "auto": empyrean.Auto(),
    "gaussian mixture": empyrean.UncertaintyMethod.GAUSSIAN_MIXTURE,
}


@pytest.mark.parametrize("method", list(_METHODS))
def test_every_uncertainty_method_and_several_epochs_per_orbit(method: str) -> None:
    orbits = _with_covariance(_batch())
    epochs = Epochs.from_mjd([_EPOCH0 + 100.0, _EPOCH1, _EPOCH2], scale="tdb")
    result = empyrean.propagate(orbits, epochs, uncertainty_method=_METHODS[method])
    assert len(result.states) == 3 * len(orbits)
    _assert_rows_carry_their_orbit(result.states, orbits)


def test_a_failed_orbit_leaves_the_other_rows_matched_to_their_orbits() -> None:
    """Orbits that fail are not in the states; the rows after them must not
    take the values of the orbit that stood where they now are."""
    good = _batch()
    # An epoch far outside the ephemeris span fails that orbit alone.
    failing = _orbit(
        "failing",
        1.4,
        epoch=400000.0,
        non_grav=NonGravParams.from_kwargs(
            a1=[1.0e-9], a2=[0.0], a3=[0.0], model=["inverse_square"]
        ),
    )
    mixed = qv.concatenate([failing, good.take([0, 1]), failing, good.take([2, 3, 4, 5])])
    result = empyrean.propagate(mixed, Epochs.from_mjd([_EPOCH1, _EPOCH2], scale="tdb"))
    assert not result.status.all_delivered
    assert result.status.outcome.to_pylist().count("failed") == 2
    assert len(result.states) == 2 * len(good)
    assert "failing" not in result.states.orbit_id.to_pylist()
    _assert_rows_carry_their_orbit(result.states, good)


@pytest.mark.parametrize("representation", ["keplerian", "cometary", "spherical"])
def test_every_input_representation(representation: str) -> None:
    from empyrean import transform_orbits

    orbits = _batch()
    elements = transform_orbits(orbits, representation).orbits
    states = empyrean.propagate(elements, _epochs(_EPOCH1)).states
    _assert_rows_carry_their_orbit(states, orbits, accelerations_only=True)
    # The same flight as from the Cartesian orbits.
    direct = _positions(empyrean.propagate(orbits, _epochs(_EPOCH1)).states)
    for orbit_id, position in _positions(states).items():
        assert np.linalg.norm(position - direct[orbit_id]) < _POSITION_TOLERANCE_AU, orbit_id


# ── The functions that return an orbit from a fit ───────────────────

_ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"


def test_a_fit_started_from_an_orbit_delivers_the_photometry_of_that_orbit() -> None:
    """``refine`` and ``determine`` with ``initial_orbits`` solve no
    photometry, so the orbit they deliver carries the seed's H, G and their
    covariance; a fit that dropped them left the next ephemeris with no
    magnitude and nothing to say why."""
    from empyrean import determine, read_ades, refine

    empyrean.initialize()
    obs, _ = read_ades(str(_ARC))
    seed = determine(obs).single().orbit
    photometric = PhotometricParams.from_kwargs(
        model=["hg"],
        h=[18.0],
        g=[0.15],
        g1=[None],
        g2=[None],
        g12=[None],
        covariance=[[0.01, 0, 0, 0, 0, 0, 0, 0, 0]],
    )
    seed = seed.set_column("photometric", photometric)

    refined = refine(seed, obs)
    for table in (refined.orbit, refined.posterior):
        assert table.photometric.h.to_pylist() == [18.0]
        assert table.photometric.covariance.to_pylist() == photometric.covariance.to_pylist()

    key = seed.object_id.to_pylist()[0]
    fits = determine(obs, initial_orbits={key: seed})
    assert fits.orbits.photometric.h.to_pylist() == [18.0]


# ── A covariance stated on the coordinates alone ────────────────────
#
# An orbit built by hand carries its covariance on its coordinates and has
# no packed joint. A state covariance IS a joint of width six, so every
# function that takes an orbit must treat the one as the other: the two
# routes below hold the same numbers, and a writer or a transform that
# gave NaN for the first (as it once did, without a word) fails here.


def _correlated_covariance(n: int) -> np.ndarray:
    """A symmetric positive-definite 6x6 with cross terms, one per row."""
    sigma = np.array([1e-5, 2e-5, 3e-5, 1e-7, 2e-7, 3e-7])
    corr = np.eye(6)
    corr[0, 4] = corr[4, 0] = 0.3
    corr[1, 3] = corr[3, 1] = -0.2
    corr[2, 5] = corr[5, 2] = 0.1
    matrix = corr * np.outer(sigma, sigma)
    return np.stack([matrix * (1.0 + 0.5 * k) for k in range(n)])


def _declared_on_coordinates(orbits: CartesianOrbits, matrices: np.ndarray) -> CartesianOrbits:
    from empyrean.coordinates.covariance import CartesianCovariance

    c = orbits.coordinates
    return orbits.set_column(
        "coordinates",
        CartesianCoordinates.from_kwargs(
            epochs=c.epochs,
            x=c.x,
            y=c.y,
            z=c.z,
            vx=c.vx,
            vy=c.vy,
            vz=c.vz,
            frame=c.frame,
            origin=c.origin,
            covariance=CartesianCovariance.from_matrix(matrices),
        ),
    )


def _declared_as_joint(orbits: CartesianOrbits, matrices: np.ndarray) -> CartesianOrbits:
    """The same orbits with the matrices as packed joints of width six."""
    from empyrean.orbits.joint import (
        AssertedSource,
        CovarianceKind,
        JointFunctional,
        JointProvenance,
        JointQuality,
        PackedJoint,
        PackedJoints,
    )

    joints = [
        PackedJoint(
            layout_present=0,
            layout_considered=0,
            layout_marginalized=0,
            width=6,
            tri=np.array([m[i, j] for i in range(6) for j in range(i + 1)]),
            kind=CovarianceKind.LINEAR,
            quality=JointQuality.POSITIVE_DEFINITE,
            cov_rank=0,
            cov_null_axes=0,
            cov_min_eig_corr=float("nan"),
            functional=JointFunctional.STATE,
            provenance=JointProvenance.ASSERTED,
            asserted_source=AssertedSource.EXTERNAL_FILE,
        )
        for m in matrices
    ]
    return orbits.set_column("covariance", PackedJoints.from_joints(joints))


def _state_blocks(orbits: qv.Table) -> np.ndarray:
    return np.asarray(orbits.coordinates.covariance.to_matrix())  # type: ignore[attr-defined]


def _hand_built_with_cross_terms() -> tuple[CartesianOrbits, np.ndarray]:
    batch = _batch()
    matrices = _correlated_covariance(len(batch))
    return _declared_on_coordinates(batch, matrices), matrices


@pytest.mark.parametrize("kind", ["parquet", "json", "csv"])
def test_a_covariance_on_the_coordinates_alone_is_written_and_read_back(
    kind: str, tmp_path: Path
) -> None:
    from empyrean.io.orbits import read_orbits_csv, write_orbits_csv

    declared, matrices = _hand_built_with_cross_terms()
    assert declared.covariance.width.null_count == len(declared)  # no joint at all
    path = str(tmp_path / f"declared.{kind}")
    writer, reader = {
        "parquet": (write_orbits_parquet, read_orbits_parquet),
        "json": (write_orbits_json, read_orbits_json),
        "csv": (write_orbits_csv, read_orbits_csv),
    }[kind]
    writer(path, declared)
    back = reader(path)
    # Every cell, cross terms included, comes back as the bits that went in.
    assert np.array_equal(_state_blocks(back), matrices)
    assert back.covariance.width.to_pylist() == [6] * len(declared)


def _eccentric_orbits() -> CartesianOrbits:
    """Eccentric, inclined orbits: every angle of every representation is
    defined, so no covariance cell is NaN by geometry."""
    rows = []
    for k, r in enumerate((1.4, 2.2, 3.1)):
        v = 0.8 * _K / math.sqrt(r)
        rows.append(
            CartesianOrbits.from_kwargs(
                orbit_id=[f"eccentric {k}"],
                object_id=[f"object {k}"],
                coordinates=CartesianCoordinates.from_kwargs(
                    epochs=_epochs(_EPOCH0),
                    x=[r],
                    y=[0.1 * r],
                    z=[0.05 * r],
                    vx=[0.1 * v],
                    vy=[v * math.cos(0.3)],
                    vz=[v * math.sin(0.3)],
                    frame="icrf",
                    origin=[str(Origin.SUN)],
                ),
            )
        )
    return qv.concatenate(rows)


def test_a_covariance_on_the_coordinates_alone_survives_a_transform() -> None:
    from empyrean import transform_orbits

    orbits = _eccentric_orbits()
    matrices = _correlated_covariance(len(orbits))
    declared = _declared_on_coordinates(orbits, matrices)
    as_joint = _declared_as_joint(declared, matrices)
    for representation in ("keplerian", "cometary", "spherical"):
        got = transform_orbits(declared, representation).orbits
        want = transform_orbits(as_joint, representation).orbits
        assert not np.isnan(_state_blocks(got)).any(), representation
        assert np.array_equal(_state_blocks(got), _state_blocks(want)), representation


def test_the_two_routes_give_the_same_propagation_and_ephemeris() -> None:
    declared, matrices = _hand_built_with_cross_terms()
    as_joint = _declared_as_joint(declared, matrices)
    end = _epochs(_EPOCH1)
    a = empyrean.propagate(declared, end).states
    b = empyrean.propagate(as_joint, end).states
    assert np.array_equal(_state_blocks(a), _state_blocks(b))
    observers = Observers.from_codes(["500"] * 1, Epochs.from_mjd([_EPOCH1], scale="utc"))
    ea = empyrean.generate_ephemeris(declared, observers).ephemeris
    eb = empyrean.generate_ephemeris(as_joint, observers).ephemeris
    assert np.array_equal(_state_blocks(ea), _state_blocks(eb))


def test_a_covariance_in_another_representation_and_frame_is_kept(tmp_path: Path) -> None:
    from empyrean import transform_orbits

    orbits = _eccentric_orbits()
    matrices = _correlated_covariance(len(orbits))
    declared = _declared_on_coordinates(orbits, matrices)
    # The covariance of Keplerian elements is stated in degrees on the
    # angles: it travels in the coordinates' own representation and frame.
    kep = transform_orbits(_declared_as_joint(declared, matrices), "keplerian").orbits
    from empyrean.orbits.joint import PackedJoints

    kep_only = kep.set_column("covariance", PackedJoints.from_joints([None] * len(kep)))
    assert kep_only.covariance.width.null_count == len(kep_only)
    path = str(tmp_path / "kep.parquet")
    write_orbits_parquet(path, kep_only)
    back = read_orbits_parquet(path)
    # The file holds the radian basis the engine works in, so the degrees
    # come back to within the rounding of that conversion (a few ulp).
    np.testing.assert_allclose(_state_blocks(back), _state_blocks(kep), rtol=1e-13, atol=0.0)
    assert type(back.coordinates) is type(kep.coordinates)


def test_a_joint_and_a_coordinate_covariance_that_disagree_are_refused_by_name(
    tmp_path: Path,
) -> None:
    declared, matrices = _hand_built_with_cross_terms()
    both = _declared_as_joint(declared, matrices * 2.0)  # the joint says 2x
    first = both.orbit_id.to_pylist()[0]
    with pytest.raises(ValueError, match=rf"orbit '{first}' carries two covariances"):
        write_orbits_parquet(str(tmp_path / "both.parquet"), both)
    with pytest.raises(ValueError, match="two covariances that disagree"):
        empyrean.propagate(both, _epochs(_EPOCH1))
    # The same matrix on both routes is not a disagreement.
    same = _declared_as_joint(declared, matrices)
    write_orbits_parquet(str(tmp_path / "same.parquet"), same)
