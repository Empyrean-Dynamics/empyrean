"""The non-gravitational g(r) law of an orbit is the same law in every call.

A comet's accelerations scale with its distance from the Sun by a law the
orbit names (``model``) or states (``alpha``, ``r0``, ``m``, ``n``, ``k``).
0.11.0 read it differently from call to call: ``generate_ephemeris`` flew every
law as 1/r^2, and no call read the ``marsden_water`` label, which flew as 1/r^2
too. Each case here holds two calls, or two spellings of one law, against each
other, so a call that loses the law fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    Frame,
    NonGravParams,
    Origin,
    generate_ephemeris,
    propagate,
)
from empyrean._convert import WATER_ICE_LAW, extract_non_grav, orbits_to_orbit_batch_dict
from empyrean.coordinates.transform import transform_coordinates, transform_orbits
from empyrean.impact import _common_orbit_args
from empyrean.io import orbits as orbit_files
from empyrean.observers.observers import Observers
from empyrean.od.determine import _orbits_to_dict

_AU_KM = 149597870.7
_EPOCH = 60000.0
_LATER = 60700.0
_LAW = ("alpha", "r0", "m", "n", "k")
_CO_LAW = (0.0408373333, 5.0, 2.0, 3.0, 2.6)
_INVERSE_SQUARE = (1.0, 1.0, 2.0, 0.0, 0.0)


def _comet(
    model: str = "marsden_water",
    law: tuple[float | None, ...] | None = None,
    *,
    a: tuple[float, float, float] = (1.0e-8, -1.5e-9, 1.0e-9),
    dt: float | None = None,
) -> CartesianOrbits:
    """A comet from 2.0 au, with accelerations of a strongly active one."""
    constants = {name: [v] for name, v in zip(_LAW, law or (None,) * 5, strict=True)}
    return CartesianOrbits.from_kwargs(
        orbit_id=["comet"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=[_EPOCH], scale="tdb"),
            x=[2.0],
            y=[0.0],
            z=[0.0],
            vx=[0.0],
            vy=[0.0135],
            vz=[0.001],
            frame="icrf",
            origin=[str(Origin.SUN)],
        ),
        non_grav=NonGravParams.from_kwargs(
            a1=[a[0]], a2=[a[1]], a3=[a[2]], model=[model], dt=[dt], **constants
        ),
    )


def _position(coordinates: CartesianCoordinates) -> np.ndarray:
    """The heliocentric ICRF position, whatever the state came back in."""
    c = transform_coordinates(
        coordinates, CartesianCoordinates, frame=Frame.ICRF, origin=Origin.SUN
    ).coordinates
    return np.array([getattr(c, axis)[0].as_py() for axis in "xyz"])


def _propagated(orbits: CartesianOrbits, epochs: Epochs | None = None) -> np.ndarray:
    epochs = epochs or Epochs.from_mjd(np.array([_LATER]), scale="tdb")
    return _position(propagate(orbits, epochs).states.coordinates)


def _observed(orbits: CartesianOrbits) -> CartesianCoordinates:
    """The state the sky position is made from, at its own emission epoch."""
    at = Epochs.from_mjd(np.array([_LATER]), scale="tdb")
    result = generate_ephemeris(orbits, Observers.from_codes(["500"], at))
    return result.ephemeris.aberrated_state


@pytest.mark.parametrize(
    "orbits",
    [
        pytest.param(_comet("inverse_square"), id="inverse_square"),
        pytest.param(_comet("marsden_water"), id="water_ice_by_name"),
        pytest.param(_comet("marsden", WATER_ICE_LAW), id="water_ice_by_constants"),
        pytest.param(_comet("marsden", _CO_LAW), id="carbon_monoxide"),
        pytest.param(_comet("marsden", _CO_LAW, dt=45.7), id="carbon_monoxide_delayed"),
    ],
)
def test_the_ephemeris_flies_the_law_the_propagation_flies(orbits: CartesianOrbits) -> None:
    seen = _observed(orbits)
    flown = _propagated(orbits, seen.epochs)
    apart_km = float(np.linalg.norm(_position(seen) - flown)) * _AU_KM
    assert apart_km < 1.0e-3, f"the ephemeris is {apart_km:.6f} km from the propagation"


@pytest.mark.parametrize("column", ["a1", "a2", "a3", *_LAW, "dt"])
def test_every_column_moves_the_propagation_and_the_ephemeris(column: str) -> None:
    base = {"a1": 1.0e-8, "a2": -1.5e-9, "a3": 1.0e-9, "dt": 10.0}
    base |= dict(zip(_LAW, _CO_LAW, strict=True))
    moved = base | {column: base[column] * 1.1}

    def build(v: dict[str, float]) -> CartesianOrbits:
        law = tuple(v[name] for name in _LAW)
        return _comet("marsden", law, a=(v["a1"], v["a2"], v["a3"]), dt=v["dt"])

    before, after = build(base), build(moved)
    for name, position in (
        ("propagate", _propagated),
        ("generate_ephemeris", lambda o: _position(_observed(o))),
    ):
        km = float(np.linalg.norm(position(after) - position(before))) * _AU_KM
        assert km > 1.0, f"{name} does not read {column}: moved {km:.6f} km"


def test_the_water_ice_label_is_the_water_ice_law() -> None:
    named, stated = _comet("marsden_water"), _comet("marsden", WATER_ICE_LAW)
    other = _comet("inverse_square")
    np.testing.assert_array_equal(_propagated(named), _propagated(stated))
    np.testing.assert_array_equal(_position(_observed(named)), _position(_observed(stated)))
    km = float(np.linalg.norm(_propagated(named) - _propagated(other))) * _AU_KM
    assert km > 1.0e4, f"water ice and 1/r^2 end {km:.1f} km apart"


def test_every_call_hands_the_engine_one_law() -> None:
    orbits = _comet("marsden", _CO_LAW, dt=45.7)
    want = [*(1.0e-8, -1.5e-9, 1.0e-9), *_CO_LAW, 45.7]
    fit = _orbits_to_dict(orbits)
    impact = _common_orbit_args(orbits)
    file = orbits_to_orbit_batch_dict(orbits)
    many = ("a1s", "a2s", "a3s", "ng_alphas", "ng_r0s", "ng_ms", "ng_ns", "ng_ks", "non_grav_dts")
    one = ("a1", "a2", "a3", "ng_alpha", "ng_r0", "ng_m", "ng_n", "ng_k", "non_grav_dt")
    assert [float(fit[key][0]) for key in many] == want
    assert [float(impact[key][0]) for key in many] == want
    assert [float(file[key][0]) for key in one] == want


@pytest.mark.parametrize("suffix", ["parquet", "json", "csv"])
def test_a_file_keeps_the_named_law(tmp_path: Path, suffix: str) -> None:
    orbits = _comet("marsden_water")
    path = tmp_path / f"comet.{suffix}"
    getattr(orbit_files, f"write_orbits_{suffix}")(str(path), orbits)
    back = getattr(orbit_files, f"read_orbits_{suffix}")(str(path))
    np.testing.assert_array_equal(_propagated(back), _propagated(orbits))


def test_a_law_is_kept_on_an_orbit_whose_coefficients_are_zero() -> None:
    """A fit that starts the coefficients at zero solves them under this law."""
    seed = _comet("marsden_water", a=(0.0, 0.0, 0.0))
    back = transform_orbits(seed, CartesianOrbits, frame=Frame.ECLIPTICJ2000).orbits
    assert back.non_grav.alpha[0].as_py() == WATER_ICE_LAW[0]
    assert extract_non_grav(back).k[0] == WATER_ICE_LAW[4]


def test_a_batch_reads_each_row_by_its_own_model() -> None:
    import quivr as qv

    batch = qv.concatenate(
        [_comet("inverse_square"), _comet("marsden_water"), _comet("marsden", _CO_LAW, dt=3.0)]
    )
    wire = extract_non_grav(batch)
    np.testing.assert_array_equal(wire.alpha, [0.0, WATER_ICE_LAW[0], _CO_LAW[0]])
    np.testing.assert_array_equal(wire.k, [0.0, WATER_ICE_LAW[4], _CO_LAW[4]])
    np.testing.assert_array_equal(wire.dt, [np.nan, np.nan, 3.0])


@pytest.mark.parametrize(
    ("orbits", "says"),
    [
        (_comet("marsden"), "no g\\(r\\) constants"),
        (_comet("marsden_sekanina", (0.0,) * 5), "no g\\(r\\) constants"),
        (_comet("marsden", (0.1, 2.8, None, None, None)), "m, n, k missing"),
        (_comet("inverse_square", WATER_ICE_LAW), "another law"),
        (_comet("marsden", (0.1, 0.0, 2.0, 0.0, 0.0)), "r0 \\(au\\) must be > 0"),
        (_comet("marsden", (0.1, float("inf"), 2.0, 0.0, 0.0)), "must be finite"),
    ],
)
def test_a_law_that_is_not_one_law_is_refused(orbits: CartesianOrbits, says: str) -> None:
    at = Epochs.from_mjd(np.array([_LATER]), scale="tdb")
    with pytest.raises(ValueError, match=says):
        propagate(orbits, at)
    with pytest.raises(ValueError, match=says):
        generate_ephemeris(orbits, Observers.from_codes(["500"], at))


def test_the_inverse_square_law_may_be_stated() -> None:
    stated, named = _comet("inverse_square", _INVERSE_SQUARE), _comet("inverse_square")
    np.testing.assert_array_equal(_propagated(stated), _propagated(named))
