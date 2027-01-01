"""Names the channels owe: observer stamps, split refusals, ephemeris failures.

The observer rows are the ones the C ABI proves equal to core's observers,
live, and the Rust wrapper's test holds too.
"""

from __future__ import annotations

import types

import empyrean
import numpy as np
import pytest
from empyrean import Observers
from empyrean.ephemeris.result import EphemerisFailure, EphemerisResult
from empyrean.math import GaussianSplitError, GaussianSplitRefusal, split_gaussian

# The observer rows, where the C ABI test proves them equal to core's: the TDB epoch, the
# position in au and velocity in au/day, and the observing night (None for none).
_ROWS = [
    (
        60000.500800755704,
        [
            -0.9152945633437611,
            0.3646560724294418,
            0.15831172118448186,
            -0.007190189286948115,
            -0.014526013479596641,
            -0.006297510036051347,
        ],
        None,
    ),
    (
        35000.25035868326,
        [
            1.0020820285676262,
            -0.12313047052717459,
            -0.053586163375907055,
            0.001975824618138014,
            0.015586901257447376,
            0.00675966503436229,
        ],
        None,
    ),
    (
        60001.0,
        [
            -0.918849261150356,
            0.35739104578257935,
            0.15516209479405108,
            -0.007051340419033184,
            -0.014580513040921932,
            -0.006321118676136755,
        ],
        None,
    ),
    (
        60000.500800755704,
        [
            -0.9152984737574575,
            0.3646193706085406,
            0.1582904222877536,
            -0.0069589584250087655,
            -0.014550351077151247,
            -0.006298025282595389,
        ],
        20230224,
    ),
    (
        35000.25035868326,
        [
            1.00211801480649,
            -0.1231218940549995,
            -0.05360731503617387,
            0.0019217913712256752,
            0.01581304406194645,
            0.0067594312059280764,
        ],
        19540914,
    ),
    (
        60001.0,
        [
            -0.9188455763768612,
            0.3574277597600575,
            0.1551407766258226,
            -0.007282656374267883,
            -0.014556997848365763,
            -0.006320603183951775,
        ],
        20230225,
    ),
]

# How far a coordinate may sit from the recorded one, relative: another processor or math
# library rounds the last digits differently. The same for an epoch, in days.
_BAND = 1e-9
_EPOCH_BAND = 1e-10


def test_observers_at_stamps_are_core_s_and_keep_the_stamp() -> None:
    empyrean.initialize()
    rows = []
    for code in ("500", "W84"):
        utc = Observers.from_stamps([code], [60000.5], "utc")
        ut = Observers.from_stamps([code], [35000.25], "ut")
        tdb = Observers.from_codes(
            [code], empyrean.Epochs.from_mjd(np.array([60001.0]), scale="tdb")
        )
        assert utc.stamp_scale.to_pylist() == ["utc"]
        assert utc.stamp_mjd.to_pylist() == [60000.5]
        assert ut.stamp_scale.to_pylist() == ["ut"]
        assert tdb.stamp_scale.to_pylist() == [None]
        rows += [utc, ut, tdb]
    for i, (observer, (epoch, state, night)) in enumerate(zip(rows, _ROWS, strict=True)):
        c = observer.coordinates
        assert abs(c.epochs.mjd[0].as_py() - epoch) <= _EPOCH_BAND, f"row {i}"
        got = [getattr(c, name)[0].as_py() for name in ("x", "y", "z", "vx", "vy", "vz")]
        assert got == pytest.approx(state, rel=_BAND, abs=0.0), f"row {i}"
        assert observer.observing_night[0].as_py() == night, f"row {i}"


@pytest.mark.parametrize(
    "scale, mjd, needle",
    [
        ("utc", 35000.0, "UTC stamp"),
        ("ut", 60000.0, "UT stamp"),
        ("utc", float("nan"), "UTC stamp"),
    ],
)
def test_an_unfit_stamp_is_refused_by_name(scale: str, mjd: float, needle: str) -> None:
    empyrean.initialize()
    with pytest.raises(Exception, match=needle):
        Observers.from_stamps(["500"], [mjd], scale)


def test_an_unknown_stamp_scale_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown stamp scale"):
        Observers.from_stamps(["500"], [60000.0], "tai")


def _cov() -> np.ndarray:
    return np.diag([1e-6, 2e-6, 3e-6, 1e-12, 2e-12, 3e-12])


def test_the_split_is_the_engines_tabulated_split() -> None:
    empyrean.initialize()
    parts = split_gaussian(np.zeros(6), _cov(), 3)
    w = np.array([p.weight for p in parts])
    assert len(parts) == 3
    assert abs(w.sum() - 1.0) < 1e-12
    # The engine's table is unequal-weight; the equal-weight reimplementation
    # this replaces gave 1/3 each.
    assert not np.allclose(w, 1.0 / 3.0)
    mean = sum(p.weight * p.mean for p in parts)
    assert np.allclose(mean, 0.0, atol=1e-12)


def test_a_split_refusal_is_typed() -> None:
    empyrean.initialize()
    with pytest.raises(GaussianSplitError) as e:
        split_gaussian(np.zeros(6), _cov(), 10_000_000)
    assert e.value.kind is GaussianSplitRefusal.K_ABOVE_LIBRARY
    assert e.value.k == 10_000_000
    assert e.value.max > 0
    nan = np.zeros(6)
    nan[0] = float("nan")
    with pytest.raises(GaussianSplitError) as e2:
        split_gaussian(nan, _cov(), 3)
    assert e2.value.kind is GaussianSplitRefusal.NON_FINITE_INPUT
    with pytest.raises(GaussianSplitError) as e3:
        split_gaussian(np.zeros(6), _cov(), 0)
    assert e3.value.kind is GaussianSplitRefusal.INVALID_K


def test_the_light_time_pad_failure_is_named() -> None:
    assert EphemerisFailure(10) is EphemerisFailure.NO_FINITE_LIGHT_TIME_PAD
    assert EphemerisFailure(1) is EphemerisFailure.PROPAGATION

    class _Status:
        error_code = tuple(types.SimpleNamespace(as_py=lambda v=v: v) for v in (None, 10, 77))

        def __len__(self) -> int:
            return 3

    fake = types.SimpleNamespace(status=_Status())
    assert EphemerisResult.failure(fake, 0) is None
    assert EphemerisResult.failure(fake, 1) is EphemerisFailure.NO_FINITE_LIGHT_TIME_PAD
    assert EphemerisResult.failure(fake, 2) == 77
    assert EphemerisResult.failure(fake, 3) is None


def test_an_ephemeris_warning_names_the_callers_orbit_id() -> None:
    from empyrean import CartesianCoordinates, CartesianCovariance, CartesianOrbits, Epochs

    empyrean.initialize()
    # Apophis across the 2029 encounter: a Gaussian whose tail below the loss surface
    # is too large at the encounter warns, by orbit.
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([1e-10] * 3 + [1e-16] * 3):
        cov[0, k, k] = d
    orbit = CartesianOrbits.from_kwargs(
        orbit_id=["caller-orbit"],
        object_id=["99942"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([61000.0]), scale="tdb"),
            x=[-0.07852649149069046],
            y=[-0.8197480519020646],
            z=[0.04189395153233909],
            vx=[0.01987510249688846],
            vy=[0.001322088445361402],
            vz=[0.0003994960444223522],
            frame="ecliptic_j2000",
            origin=["Sun"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )
    observers = empyrean.get_observer_states(
        ["500"], Epochs.from_mjd(np.array([62300.0]), scale="tdb")
    )
    eph = empyrean.generate_ephemeris(orbit, observers)
    ids = [i for i in eph.warnings.orbit_id.to_pylist() if i is not None]
    assert ids, "the run must raise a warning that names its orbit"
    assert set(ids) == {"caller-orbit"}, ids
    messages = eph.warnings.message.to_pylist()
    assert not any("orbit_0" in m for m in messages), messages


def test_an_ades_refusal_is_a_named_error() -> None:
    empyrean.initialize()
    with pytest.raises(Exception, match=r"(?i)ades|PSV"):
        empyrean.read_ades("not an ADES file\nat all\n")
