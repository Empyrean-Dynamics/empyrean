"""What ``UncertaintyMethod.AUTO`` chose reaches Python.

``Auto`` takes no configuration. The engine decides, for each orbit, whether
the close-approach gate opens, which windows it escalates and which rows it
climbs to a Monte Carlo run, and for each row why it carries its rung. These
tests fly Apophis through its 2029 Earth encounter and read the decision from
the result tables and from a written directory, and refuse a threshold
argument by name.
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
from empyrean import (
    Auto,
    AutoDecisions,
    AutoRowBases,
    AutoWindows,
    Epochs,
    PropagationResult,
    UncertaintyMethod,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.orbits.orbits import CartesianOrbits

_EPOCH_MJD_TDB = 61000.0
_STATE = [
    -0.07852649149069046,
    -0.8197480519020646,
    0.04189395153233909,
    0.01987510249688846,
    0.001322088445361402,
    0.0003994960444223522,
]
_TIMES = [61500.0, 62100.0, 62200.0, 62300.0, 62400.0]


def _apophis(orbit_id: str, pos_var: float, vel_var: float) -> CartesianOrbits:
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([pos_var] * 3 + [vel_var] * 3):
        cov[0, k, k] = d
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=["99942"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([_EPOCH_MJD_TDB]), scale="tdb"),
            x=[_STATE[0]],
            y=[_STATE[1]],
            z=[_STATE[2]],
            vx=[_STATE[3]],
            vy=[_STATE[4]],
            vz=[_STATE[5]],
            frame="ecliptic_j2000",
            origin=["Sun"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def _run(orbit_id: str, pos_var: float, vel_var: float, method=None) -> PropagationResult:
    empyrean.initialize()
    return empyrean.propagate(
        _apophis(orbit_id, pos_var, vel_var),
        Epochs.from_mjd(np.array(_TIMES), scale="tdb"),
        uncertainty_method=Auto() if method is None else method,
    )


@pytest.fixture(scope="module")
def loose() -> PropagationResult:
    return _run("py-loose", 1e-10, 1e-16)


@pytest.fixture(scope="module")
def tight() -> PropagationResult:
    return _run("py-tight", 1e-18, 1e-24)


def test_a_close_earth_flyby_climbs_and_the_decision_says_so(loose) -> None:
    d = loose.auto_decisions
    assert isinstance(d, AutoDecisions) and len(d) == 1
    assert d.orbit_id[0].as_py() == "py-loose"
    assert d.gate_opened[0].as_py() is True
    assert d.pass2[0].as_py() == "windowed"
    assert d.whole_arc_reason[0].as_py() is None
    assert d.gate_max_ip_linear[0].as_py() > 1e-2
    assert d.n_rows_condemned[0].as_py() == 2
    assert d.mc_converged[0].as_py() is True
    assert d.mc_n[0].as_py() >= 1000
    assert d.mc_legs[0].as_py() == "forward"
    w = loose.auto_windows
    assert isinstance(w, AutoWindows)
    earth = [i for i in range(len(w)) if w.body[i].as_py() == "Earth"]
    assert len(earth) == 1
    i = earth[0]
    assert w.start_mjd_tdb[i].as_py() < 62240.0 < w.end_mjd_tdb[i].as_py()
    assert w.kappa_d[i].as_py() is not None
    assert w.kappa_source[i].as_py() == "ip_weighted"
    b = loose.auto_row_bases
    assert isinstance(b, AutoRowBases) and len(b) == 5
    assert b.row_index.to_pylist() == [0, 1, 2, 3, 4]
    assert set(b.base.to_pylist()) == {"outside_every_window"}
    # The rows past the flyby climb because the destruction probability the
    # rung states at the encounter is too large: the trigger names the
    # encounter, the body and the probability, and the other rows carry
    # none of those.
    assert b.climb.to_pylist() == [
        None,
        None,
        None,
        "rows_past_possible_destruction",
        "rows_past_possible_destruction",
    ]
    assert b.climb_body.to_pylist() == [None, None, None, "Earth", "Earth"]
    for k in (3, 4):
        p = b.climb_destruction_probability[k].as_py()
        assert p is not None and 0.0 < p <= 1.0
        # The bound the climb was decided on: at least the best estimate,
        # and equal to it here (the object is not captured and the
        # target-plane covariance is not stretched to rounding error).
        assert b.climb_destruction_probability_upper[k].as_py() == p
        assert abs(b.climb_encounter_epoch_mjd_tdb[k].as_py() - 62240.0) < 2.0
    for k in (0, 1, 2):
        assert b.climb_destruction_probability[k].as_py() is None
        assert b.climb_destruction_probability_upper[k].as_py() is None
        assert b.climb_encounter_epoch_mjd_tdb[k].as_py() is None
    assert b.window_index.to_pylist() == [None] * 5
    assert b.climb_index(3) is None
    assert sum(c is not None for c in b.climb.to_pylist()) == d.n_rows_condemned[0].as_py()


def test_a_closed_gate_is_a_named_base_not_an_absent_one(tight) -> None:
    d = tight.auto_decisions
    assert d.gate_opened[0].as_py() is False
    assert d.pass2[0].as_py() == "not_run"
    assert set(tight.auto_row_bases.base.to_pylist()) == {"gate_closed"}


def test_an_explicit_method_has_empty_decision_tables() -> None:
    r = _run("py-first", 1e-18, 1e-24, method=UncertaintyMethod.FIRST_ORDER)
    assert len(r.auto_decisions) == 0
    assert len(r.auto_windows) == 0
    assert len(r.auto_row_bases) == 0


def test_the_decision_survives_a_directory_round_trip(loose, tmp_path) -> None:
    loose.to_dir(str(tmp_path))
    back = PropagationResult.from_dir(str(tmp_path))
    assert back.auto_decisions.table.to_pylist() == loose.auto_decisions.table.to_pylist()
    assert back.auto_windows.table.to_pylist() == loose.auto_windows.table.to_pylist()
    assert back.auto_row_bases.table.to_pylist() == loose.auto_row_bases.table.to_pylist()


def test_a_reused_directory_never_keeps_an_earlier_decision(loose, tmp_path) -> None:
    loose.to_dir(str(tmp_path))
    _run("py-first", 1e-18, 1e-24, method=UncertaintyMethod.FIRST_ORDER).to_dir(str(tmp_path))
    back = PropagationResult.from_dir(str(tmp_path))
    assert len(back.auto_decisions) == 0 and len(back.auto_row_bases) == 0


@pytest.mark.parametrize("kw", ["threshold_first", "threshold_mixture", "gmm_max_depth"])
def test_auto_takes_no_threshold_arguments_and_refuses_them_by_name(kw) -> None:
    with pytest.raises(TypeError, match=kw):
        Auto(**{kw: 0.05})
