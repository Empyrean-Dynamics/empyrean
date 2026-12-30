"""A real mixture with a struck and two resolved components, through Python.

An Earth-centred state 6.7e3 km from the centre on a near-radial orbit,
hardcoded here (no data file). Under a one-level adaptive mixture the engine
splits once, at MJD 60009.99934, into three components of weights
0.2114811, 0.5770379 and 0.2114811; the third has its periapsis 5.81 km below
the surface. The numbers were measured through the distribution (registered
kernel set, Standard tier, tolerance 1e-7) and ride the kernel set and the
integrator, so they are held to a relative 1e-4 and never to bits.
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
from empyrean import Epochs, GaussianMixture, Origin
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.propagation.config import EventConfig, PropagationConfig

SPLIT_MJD = 60009.999_340_6
WEIGHTS = [0.211_481_05, 0.577_037_9, 0.211_481_05]
STRUCK_ALTITUDE_KM = -5.81
GRID = [59999.5, 60009.5, 60010.0, 60011.0, 60020.0]


def _orbit() -> CartesianOrbits:
    c = np.zeros((6, 6))
    c[0, 0] = c[1, 1] = c[2, 2] = 1.7873481998078858e-10
    c[1, 0] = c[0, 1] = 5.362044599423657e-11
    c[2, 0] = c[0, 2] = 1.787348199807886e-11
    c[2, 1] = c[1, 2] = -3.574696399615772e-11
    c[3, 3] = c[4, 4] = c[5, 5] = 1e-20
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[60009.0], scale="tdb"),
        x=[-1.7326449820919812e-2],
        y=[4.084570525495288e-5],
        z=[-1.770878052013975e-5],
        vx=[1.7326449820919812e-2],
        vy=[0.0],
        vz=[0.0],
        frame="ecliptic_j2000",
        origin=[str(Origin.EARTH)],
        covariance=CartesianCovariance.from_matrix(c[None, :, :]),
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=["struck"], object_id=["struck"], coordinates=coords
    )


@pytest.fixture(scope="module")
def result():
    empyrean.initialize()
    cfg = PropagationConfig(
        uncertainty_method=GaussianMixture(threshold=1e-9, max_depth=1, components_per_split=3),
        events=EventConfig(body_filter=[Origin.EARTH]),
    )
    return empyrean.propagate(_orbit(), Epochs.from_mjd(GRID, scale="tdb"), config=cfg)


def test_the_struck_and_resolved_components_arrive_with_their_statuses(result) -> None:
    chains = result.mixture_chains(0)
    assert len(chains) == 1, "one split"
    comps = chains[0]
    assert [c.status.value for c in comps] == [
        "Resolved",
        "Resolved",
        "PeriapsisBelowSurface",
    ]
    for c, w in zip(comps, WEIGHTS, strict=True):
        assert c.weight == pytest.approx(w, rel=1e-4)
    assert comps[0].joint is not None and comps[1].joint is not None
    assert comps[2].joint is None, "a struck component states no moment, never zeros"
    assert result.mixtures.ca_epoch_values(0)[0] == pytest.approx(SPLIT_MJD, abs=1e-4)


def test_rows_past_the_split_have_no_covariance_and_a_named_reason(result) -> None:
    rr = result.row_refusals
    assert rr.row_index.to_pylist() == [2, 3, 4]
    assert set(rr.refusal.to_pylist()) == {"past_struck_component"}
    assert set(rr.component.to_pylist()) == {2}
    assert rr.event_epoch_mjd_tdb[0].as_py() == pytest.approx(SPLIT_MJD, abs=1e-4)
    for alt in rr.periapsis_altitude_km.to_pylist():
        assert alt == pytest.approx(STRUCK_ALTITUDE_KM, abs=0.05)
    null_cov = result.states.coordinates.covariance.cov_x_x.is_null().to_pylist()
    assert null_cov == [False, False, True, True, True], "a refused row is null, never zeros"
