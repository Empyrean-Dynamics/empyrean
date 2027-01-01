"""An observer epoch that is not a number is refused by name, before the engine runs.

``generate_ephemeris`` used to let a NaN observer epoch reach the kernels and
fail there as "No SPK segment covers epoch MJD TDB NaN", which names neither
the observer nor the cause. The one-shot call and the prebuilt-system call
refuse it in the same words, as ``propagate`` refuses a target time that is
not a number.
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    Observers,
    build_system,
    generate_ephemeris,
)


@pytest.fixture(scope="module")
def orbit() -> CartesianOrbits:
    empyrean.initialize()
    return CartesianOrbits.from_kwargs(
        orbit_id=["made_up"],
        object_id=["made_up"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_mjd([60000.0], scale="tdb"),
            x=[1.3],
            y=[0.4],
            z=[0.05],
            vx=[-0.004],
            vy=[0.013],
            vz=[0.001],
            frame="ecliptic_j2000",
            origin=["Sun"],
        ),
    )


def _observers_at(epoch: float) -> Observers:
    """Two real observers, the second one's epoch replaced by ``epoch``."""
    good = Observers.from_code("500", Epochs.from_mjd([60100.0, 60101.0], scale="tdb"))
    c = good.coordinates
    mjd = np.array([60100.0, epoch])
    bad = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_mjd(mjd, scale="tdb"),
        x=c.x,
        y=c.y,
        z=c.z,
        vx=c.vx,
        vy=c.vy,
        vz=c.vz,
        frame=c.frame,
        origin=c.origin,
    )
    return Observers.from_kwargs(
        obs_code=good.obs_code,
        coordinates=bad,
        observing_night=good.observing_night,
        stamp_scale=good.stamp_scale,
        stamp_mjd=good.stamp_mjd,
    )


@pytest.mark.parametrize("epoch", [float("nan"), float("inf"), float("-inf")])
def test_the_one_shot_refuses_an_observer_epoch_that_is_not_a_number(orbit, epoch) -> None:
    with pytest.raises(Exception) as err:
        generate_ephemeris(orbit, _observers_at(epoch))
    text = str(err.value)
    assert "observer 1" in text, text
    assert "finite MJD" in text, text
    assert "SPK segment" not in text, text


def test_the_prebuilt_system_refuses_it_in_the_same_words(orbit) -> None:
    system = build_system(force_model="standard", frame="icrf")
    with pytest.raises(Exception) as err:
        system.generate_ephemeris(orbit, _observers_at(float("nan")))
    text = str(err.value)
    assert "observer 1" in text, text
    assert "finite MJD" in text, text
