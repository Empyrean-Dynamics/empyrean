"""How a fit was delivered: solved, or solved in the arc and flown to a date
outside its data. The posterior is the fit that was solved, at its own epoch;
``orbit`` follows the delivered row. A date inside the data delivers the
solved fit and the posterior is the orbit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    Delivery,
    Epochs,
    OutputEpoch,
    OutputEpochMode,
    determine,
    read_ades,
)
from empyrean.od.result import AcceptabilityThresholds, ODConfig

FIXTURES = Path(__file__).parent.parent.parent / "empyrean-c" / "tests" / "fixtures"


def _xyz(orbit):
    c = orbit.coordinates
    return np.array([c.x[0], c.y[0], c.z[0], c.vx[0], c.vy[0], c.vz[0]], dtype=float)


def _mjd(orbit):
    return float(orbit.coordinates.epochs.mjd_tdb()[0])


@pytest.fixture(scope="module")
def optical():
    optical, _radar = read_ades(FIXTURES / "weights_arc.psv")
    return optical


def _fit(optical, **kw):
    return determine(optical, config=ODConfig(**kw)).single()


def test_a_date_inside_the_data_is_solved_and_the_posterior_is_the_orbit(optical):
    fit = _fit(optical)
    assert isinstance(fit.delivery, Delivery)
    assert not fit.delivery.transported
    assert fit.delivery.possible_destructions == ()
    assert fit.covariance_mean_offset is None
    assert fit.posterior is not fit.orbit
    # Compared as text: Arrow holds a NaN unequal to itself.
    assert repr(fit.posterior.table.to_pylist()) == repr(fit.orbit.table.to_pylist())
    assert fit.fit_epoch_mjd_tdb == pytest.approx(_mjd(fit.orbit), abs=0.0)


def test_a_date_past_the_data_is_transported_and_the_posterior_stays(optical):
    solved = _fit(optical)
    date = solved.fit_epoch_mjd_tdb + 400.0
    fit = _fit(
        optical,
        output_epoch=OutputEpoch(
            mode=OutputEpochMode.EXPLICIT, epoch=Epochs.from_mjd(np.array([date]), scale="tdb")
        ),
    )
    assert fit.delivery.transported
    assert fit.delivery.kind is not None
    assert _mjd(fit.orbit) == pytest.approx(date, abs=1e-9)
    assert _mjd(fit.posterior) == pytest.approx(fit.fit_epoch_mjd_tdb, abs=0.0)
    assert not np.array_equal(_xyz(fit.posterior), _xyz(fit.orbit))
    # The two are one object under one name.
    assert fit.orbit.object_id[0].as_py()
    for name in ("orbit_id", "object_id"):
        assert fit.posterior.column(name).to_pylist() == fit.orbit.column(name).to_pylist()


def test_the_selection_gates_reach_the_engine(optical):
    cfg = ODConfig(
        acceptability=AcceptabilityThresholds(
            min_selected_fraction=0.99,
            min_selected_arc_fraction=0.99,
            max_trailing_gap_days=0.5,
        )
    )
    wire = cfg._to_wire_dict()["acceptability"]
    assert wire["min_selected_fraction"] == 0.99
    assert wire["min_selected_arc_fraction"] == 0.99
    assert wire["max_trailing_gap_days"] == 0.5
    default = _fit(optical).acceptability
    strict = determine(optical, config=cfg).single().acceptability
    assert strict is not None and default is not None
