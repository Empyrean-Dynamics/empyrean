"""Small refusals: one vocabulary for body names, a missing ADES file says so, and
a target time that is not a number is refused by name.
"""

from __future__ import annotations

import empyrean
import pytest
from empyrean import CartesianOrbits, Epochs, Origin
from empyrean.coordinates.coordinates import CartesianCoordinates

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


def test_one_vocabulary_for_body_names() -> None:
    from empyrean._convert import origin_to_naif

    for name, naif in [
        ("mars", 4),
        ("Mars", 4),
        ("jupiter", 5),
        ("earth", 399),
        ("sun", 10),
        ("moon", 301),
        ("Mars Barycenter", 4),
    ]:
        assert origin_to_naif(name) == naif, name
    with pytest.raises(ValueError, match="unknown origin"):
        origin_to_naif("vulcan")


def test_a_missing_ades_file_says_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="file not found"):
        empyrean.read_ades(str(tmp_path / "no_such_file.psv"))


def test_a_target_time_that_is_not_a_number_is_refused() -> None:
    empyrean.initialize()
    with pytest.raises(Exception, match="finite"):
        empyrean.propagate(_orbits(["a"], ["a"]), Epochs.from_mjd([float("nan")], "tdb"))
