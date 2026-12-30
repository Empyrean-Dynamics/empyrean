"""What a plan says about the destruction probability, the probability that
an encounter has already destroyed the object (the object hit a body, or
entered that body's modelled atmosphere), through the Python channel: the
survival statement, the triggers, the conditioning window, the census, the
branches, the detection bound, the report method, each candidate's
destruction probability and the planning warnings, on five cases.

The priors are hardcoded states (Earth's barycentric state at the epoch is a
constant here). The numbers each case pins are the engine's, as the C ABI test
``plan_parity`` proves equal to core's value for value; the Rust test pins the
same numbers, so the channels agree.
"""

from __future__ import annotations

import math

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianOrbits,
    DetectionInformation,
    EscalationTrigger,
    MonteCarlo,
    ObservatoryConfig,
    PlannedObservation,
    PlanningConfig,
    PlanResult,
    RadarMode,
    SigmaPolicy,
    UncertaintyMethod,
    WeightingConfig,
    WeightingPreset,
    compute_visibility,
    evaluate_plan,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.coordinates.epoch import Epochs
from empyrean.orbits.joint import CovarianceKind

T_CA = 61000.0
KM_PER_AU = 149_597_870.7
S_PER_DAY = 86_400.0
EARTH_AT_CA_MINUS_1 = [
    0.526786923671929,
    0.7600323820408429,
    0.32960976442161605,
    -0.014796662266252113,
    0.008412378377394872,
    0.0036467805908867775,
]
EARTH_AT_CA = [
    0.5119093340356751,
    0.7683264521306622,
    0.3332051931452285,
    -0.014957728442476571,
    0.008175290807707482,
    0.0035438714321431065,
]


def _orbit(epoch, s, sigma_km, sigma_m_s, orbit_id):
    p = (sigma_km / KM_PER_AU) ** 2
    v = (sigma_m_s * 1e-3 * S_PER_DAY / KM_PER_AU) ** 2
    cov = np.zeros((1, 6, 6))
    for i in range(3):
        cov[0, i, i] = p
        cov[0, i + 3, i + 3] = v
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[orbit_id],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([epoch]), scale="tdb"),
            x=[s[0]],
            y=[s[1]],
            z=[s[2]],
            vx=[s[3]],
            vy=[s[4]],
            vz=[s[5]],
            frame="icrf",
            origin=["SSB"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def prior_s():
    """A state a day before the close approach, 30 km/s past the geocentre,
    periapsis ~115 km above the surface, isotropic 100 km, 5 m/s."""
    e = EARTH_AT_CA_MINUS_1
    v = 30.0 * S_PER_DAY / KM_PER_AU
    s = [e[0] - v, e[1] + 7175.0 / KM_PER_AU, e[2], e[3] + v, e[4], e[5]]
    return _orbit(T_CA - 1.0, s, 100.0, 5.0, "grazer")


def prior_e():
    """A bound geocentric ellipse, perigee 120 km above the equatorial radius,
    apogee 100,000 km, its state at apogee at the epoch, isotropic 5 km,
    1 m/s."""
    e = EARTH_AT_CA
    mu = 398_600.441_8
    r_p, r_a = 6378.137 + 120.0, 100_000.0
    a = 0.5 * (r_p + r_a)
    v_a = math.sqrt(mu * (2.0 / r_a - 1.0 / a))
    vel = v_a * S_PER_DAY / KM_PER_AU
    s = [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - vel, e[5]]
    return _orbit(T_CA, s, 5.0, 1.0, "captured")


def optical(t):
    return PlannedObservation.optical(Epochs.from_mjd(t, scale="tdb"), "500", (0.5, 0.5))


def radar(t):
    return PlannedObservation.radar(
        Epochs.from_mjd(t, scale="tdb"),
        radar_mode=RadarMode.BOTH,
        radar_bandwidth_hz=1.0e6,
        radar_freq_resolution_hz=0.1,
        radar_snr=100.0,
    )


def plan(orbit, planned, method) -> PlanResult:
    # The pinned numbers are the stated sigma of each planned row (0.5 arcsec), as a
    # plan was weighted before it had a weighting: the reported sigma, no preset.
    stated = WeightingConfig(preset=WeightingPreset.NONE, sigma_policy=SigmaPolicy.DEFAULT_ONLY)
    return evaluate_plan(
        orbit, planned, PlanningConfig(uncertainty_method=method, weighting=stated)
    )


def facts(r: PlanResult) -> list[float]:
    """The numbers a case states, flat: NaN where a statement was not made
    (the same list the Rust test pins)."""
    nan = float("nan")
    out = [r.log_det_gain]
    s = r.survival
    if s is None:
        out += [nan] * 3
    else:
        out += [
            s.destruction_probability,
            s.destruction_probability_upper,
            float(len(s.encounters)),
        ]
        for e in s.encounters:
            out += [
                e.destruction_probability,
                e.destruction_probability_upper,
                e.epoch_mjd_tdb,
                e.onset_epoch_mjd_tdb,
            ]
        out += [
            nan if s.census is None else float(s.census.drawn),
            nan if s.census is None else float(s.census.destroyed),
        ]
    census = r.posterior_support_census
    out.append(nan if census is None else float(census.survived))
    out += [
        float(len(r.escalation_triggers)),
        float(len(r.planning_warnings)),
        float(len(r.branch_gains)),
    ]
    for g in r.branch_gains:
        out += [g.weight, g.gain_nats, nan if g.through is None else float(g.through)]
    destroyed = r.candidates.destruction_probability.to_pylist()
    upper = r.candidates.destruction_probability_upper.to_pylist()
    for a, b in zip(destroyed, upper, strict=True):
        out += [nan if a is None else a, nan if b is None else b]
    return out


def close(a, b):
    assert len(a) == len(b), f"{a} against {b}"
    for x, y in zip(a, b, strict=True):
        assert (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-9 * max(abs(y), 1.0), (a, b)


nan = float("nan")
PINNED: dict[str, list[float]] = {
    "visibility": [
        nan,
        nan,
        0.09920664146627622,
        0.09920664146627622,
        0.09920664146627622,
        0.09920664146627622,
        0.09920664146627622,
        0.09920664146627622,
        0.14493859997606007,
        0.14493859997606007,
        0.14493859997606007,
        0.14493859997606007,
    ],
    "captured_first_order": [
        -19.591224847342925,
        0.09920664213622221,
        0.1449386020745672,
        1.0,
        0.09920664213622221,
        0.1449386020745672,
        61000.707701802974,
        61000.707701802974,
        nan,
        nan,
        nan,
        0.0,
        1.0,
        2.0,
        0.09920664213622221,
        0.0,
        nan,
        0.9007933578637778,
        -21.748855801738273,
        0.0,
        0.09920664213622221,
        0.1449386020745672,
    ],
    "two_branches": [
        -18.876643910601885,
        0.4665,
        0.4665,
        1.0,
        0.4665,
        0.4665,
        60999.99727774012,
        60999.99727774012,
        2000.0,
        933.0,
        1324.0,
        2.0,
        3.0,
        2.0,
        0.4665,
        -17.35523263033042,
        0.0,
        0.5335,
        -20.206987607409076,
        1.0,
        nan,
        nan,
        0.4665,
        0.4665,
    ],
    "monte_carlo_radar": [
        -24.88994761548223,
        0.4665,
        0.4665,
        1.0,
        0.4665,
        0.4665,
        60999.99727774012,
        60999.99727774012,
        2000.0,
        933.0,
        1173.0,
        0.0,
        3.0,
        2.0,
        0.4665,
        -17.35523263033042,
        0.0,
        0.5335,
        -31.47840973464497,
        1.0,
        nan,
        nan,
        0.4665,
        0.4665,
    ],
    "clean": [
        -15.878337967020741,
        nan,
        nan,
        nan,
        nan,
        0.0,
        0.0,
        1.0,
        1.0,
        -15.878337967020741,
        0.0,
        nan,
        nan,
    ],
    "first_order_past": [
        -17.130924428217018,
        0.4728031012591297,
        0.4728031012591297,
        1.0,
        0.4728031012591297,
        0.4728031012591297,
        60999.999167377086,
        60999.999167377086,
        nan,
        nan,
        nan,
        0.0,
        1.0,
        2.0,
        0.4728031012591297,
        0.0,
        nan,
        0.5271968987408703,
        -32.494357362745546,
        0.0,
        0.4728031012591297,
        0.4728031012591297,
    ],
    "captured_mc": [
        -19.279153764668017,
        0.101,
        0.101,
        1.0,
        0.101,
        0.101,
        61000.70541687097,
        61000.70541687097,
        2000.0,
        202.0,
        2000.0,
        0.0,
        3.0,
        2.0,
        0.101,
        0.0,
        nan,
        0.899,
        -21.445109860587337,
        0.0,
        0.101,
        0.101,
    ],
}

pytestmark = pytest.mark.validation


def test_a_plan_with_two_branches():
    r = plan(prior_s(), [optical(T_CA - 0.5), optical(T_CA + 0.5)], UncertaintyMethod.AUTO)
    assert r.survival is not None
    assert r.survival.destruction_probability_upper >= r.survival.destruction_probability
    assert len(r.branch_gains) >= 2
    assert sum(g.weight for g in r.branch_gains) == pytest.approx(1.0, abs=1e-12)
    assert any(
        isinstance(t, EscalationTrigger)
        and t.kind == "destruction_probability"
        and t.destruction_probability_upper >= t.destruction_probability
        for t in r.escalation_triggers
    )
    assert r.resolved_report_method == CovarianceKind.MONTE_CARLO
    assert isinstance(r.detection_information, DetectionInformation)
    assert r.detection_information.bound_nats > 0.0
    assert r.conditioned_through is not None
    close(facts(r), PINNED["two_branches"])


def test_a_captured_plan_with_two_steps_states_two_branches_on_one_capture():
    nan = float("nan")
    r = plan(prior_e(), [optical(T_CA + 1.0), optical(T_CA + 9.0)], UncertaintyMethod.AUTO)
    assert len(r.branch_gains) == 3
    assert sum(g.weight for g in r.branch_gains) == pytest.approx(1.0, abs=1e-12)
    assert r.survival is not None and len(r.survival.encounters) == 1
    close(
        facts(r),
        [
            -30.441002965616782, 0.1845, 0.1845, 1.0, 0.1845, 0.1845,
            61000.70541687097, 61000.70541687097, 2000.0, 369.0, 2000.0,
            4.0, 4.0, 3.0, 0.101, 0.0, nan, 0.0835, -21.445109860587337,
            0.0, 0.8155, -35.13223334427681, 1.0, 0.101, 0.101, 0.1845, 0.1845,
        ],
    )  # fmt: skip


def test_a_monte_carlo_plan_with_radar_delivers():
    r = plan(prior_s(), [optical(T_CA - 0.5), radar(T_CA + 0.5)], MonteCarlo(n_samples=2000))
    assert r.survival is not None and r.survival.census is not None
    assert r.posterior_support_census is not None
    assert r.candidates.destruction_probability.to_pylist()[1] is not None
    close(facts(r), PINNED["monte_carlo_radar"])


def test_a_clean_plan_states_no_survival():
    r = plan(prior_s(), [optical(T_CA - 0.6)], UncertaintyMethod.FIRST_ORDER)
    assert r.survival is None, "absent, never a zero probability"
    assert r.escalation_triggers == () and r.planning_warnings == ()
    assert r.posterior_support_census is None
    assert len(r.branch_gains) == 1 and r.branch_gains[0].weight == 1.0
    assert r.candidates.destruction_probability.null_count == len(r.candidates)
    assert len(r.warnings) == 0, "no engine warning on a clean plan"
    close(facts(r), PINNED["clean"])


def test_a_plans_propagation_warnings_decode_with_their_numbers():
    """The engine's propagation warnings on a plan are the table propagate
    delivers: typed, with their numbers and the orbit they name."""
    from empyrean.planning.plan import _plan_destruction_fields

    r = plan(prior_s(), [optical(T_CA - 0.6)], UncertaintyMethod.FIRST_ORDER)
    out = {
        "survival": None,
        "escalation_triggers": [],
        "conditioned_through": None,
        "posterior_support_census": None,
        "branch_gains": [{"through": None, "weight": 1.0, "gain_nats": r.log_det_gain}],
        "detection_bound_nats": 0.0,
        "resolved_report_method": 0,
        "planning_warnings": [],
        "warnings": [
            {
                "kind": "monte_carlo_members_from_eigen_factor",
                "message": "drawn through the eigen factor",
                "orbit_id": "flat",
                "estimated_axes": 6,
                "min_correlation_eigenvalue": -2.5e-17,
                "clamped_count": 1,
            }
        ],
    }
    w = _plan_destruction_fields(out)["warnings"]
    assert w.kind.to_pylist() == ["monte_carlo_members_from_eigen_factor"]
    assert w.orbit_id.to_pylist() == ["flat"]
    assert w.min_correlation_eigenvalue.to_pylist() == [-2.5e-17]


def test_an_explicit_first_order_plan_names_the_products_past_the_encounter():
    r = plan(prior_s(), [optical(T_CA + 0.5)], UncertaintyMethod.FIRST_ORDER)
    w = next(w for w in r.planning_warnings if w.kind == "products_past_possible_destruction")
    assert w.rung == CovarianceKind.LINEAR
    assert w.destruction_probability_upper >= w.destruction_probability
    assert w.onset_epoch_mjd_tdb <= w.encounter_epoch_mjd_tdb
    assert any(p.kind == "candidate" and p.candidate_index == 0 for p in w.products)
    close(facts(r), PINNED["first_order_past"])


def test_a_captured_orbit_plan_states_its_survival():
    r = plan(prior_e(), [optical(T_CA + 1.0)], MonteCarlo(n_samples=2000))
    assert r.survival is not None and r.survival.census is not None
    assert r.survival.destruction_probability_upper >= r.survival.destruction_probability
    close(facts(r), PINNED["captured_mc"])


def test_a_captured_orbit_at_first_order_states_the_estimate_below_the_bound():
    r = plan(prior_e(), [optical(T_CA + 2.5)], UncertaintyMethod.FIRST_ORDER)
    assert r.survival is not None
    assert r.survival.destruction_probability < r.survival.destruction_probability_upper
    destroyed = r.candidates.destruction_probability[0].as_py()
    assert (
        destroyed is not None and destroyed < r.candidates.destruction_probability_upper[0].as_py()
    )
    close(facts(r), PINNED["captured_first_order"])


def test_a_captured_plan_scores_differently_at_first_order_and_auto_is_monte_carlo():
    """For an object the Earth captures, the first-order expected gain is an
    approximation: each branch's own gain is first order's. ``Auto`` resolves to
    Monte Carlo there and scores exactly what the Monte Carlo plan does."""
    planned = [optical(T_CA + 1.0)]
    first = plan(prior_e(), planned, UncertaintyMethod.FIRST_ORDER)
    auto = plan(prior_e(), planned, UncertaintyMethod.AUTO)
    mc = plan(prior_e(), planned, MonteCarlo(n_samples=2000))
    assert first.resolved_report_method == CovarianceKind.LINEAR
    assert auto.resolved_report_method == CovarianceKind.MONTE_CARLO
    assert mc.resolved_report_method == CovarianceKind.MONTE_CARLO
    close([first.log_det_gain], [-19.859333985810025])
    close([auto.log_det_gain], [-19.279153764668017])
    close([mc.log_det_gain], [auto.log_det_gain])
    close([g.gain_nats for g in first.branch_gains], [0.0, -22.046492479435273])
    close([g.gain_nats for g in mc.branch_gains], [0.0, -21.445109860587337])
    assert first.log_det_gain < mc.log_det_gain - 0.5, "first order overstates the information"


def test_a_visibility_point_past_a_capture_states_its_kind_and_both_probabilities():
    empyrean.initialize()
    cfg = PlanningConfig(
        observatories=[
            ObservatoryConfig(
                obs_code="500",
                sigma_arcsec=(0.5, 0.5),
                max_apparent_mag=40.0,
                min_elongation_deg=0.0,
                min_elevation_deg=0.0,
            )
        ],
        uncertainty_method=UncertaintyMethod.FIRST_ORDER,
    )
    r = compute_visibility(
        prior_e(),
        Epochs.from_mjd(T_CA + 0.5, scale="tdb"),
        Epochs.from_mjd(T_CA + 3.0, scale="tdb"),
        0.5,
        cfg,
    )
    p = r.points
    kinds = p.covariance_kind.to_pylist()
    got = []
    for i in range(len(p)):
        m = p.destruction_probability[i].as_py()
        u = p.destruction_probability_upper[i].as_py()
        got += [nan if m is None else m, nan if u is None else u]
        assert kinds[i] in (None, "linear"), kinds
        assert (m is None) == (u is None)
    assert any(k == "linear" for k in kinds)
    close(got, PINNED["visibility"])
