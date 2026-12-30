//! What a plan says about the destruction probability, the probability that an
//! encounter has already destroyed the object (the object hit a body, or entered
//! that body's modelled atmosphere), through the Rust wrapper: the survival
//! statement, the triggers, the conditioning window, the census, the branches,
//! the detection bound, the report method, each candidate's destruction
//! probability and the planning warnings, on five cases.
//!
//! The priors are hardcoded states (Earth's barycentric state at the epoch
//! is a constant here). Each case's numbers are the engine's, as the C ABI
//! test `plan_parity` proves equal to core's value for value; the same
//! numbers are pinned in the Python test, so the channels agree.
//!
//! `EMPYREAN_PRINT_PLAN_FACTS=1` prints each case's facts.

use empyrean::{
    Context, CoordinateState, CovarianceKind, DetectionInformation, Epoch, EscalationTrigger,
    Frame, Orbit, Origin, PlanProduct, PlanResult, PlannedObservation, PlanningConfig,
    PlanningWarning, RadarMode, RadarPlanSpec, RadarStation, UncertaintyMethod,
};

const T_CA: f64 = 61000.0;
const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
const EARTH_AT_CA_MINUS_1: [f64; 6] = [
    0.526786923671929,
    0.7600323820408429,
    0.32960976442161605,
    -0.014796662266252113,
    0.008412378377394872,
    0.0036467805908867775,
];
const EARTH_AT_CA: [f64; 6] = [
    0.5119093340356751,
    0.7683264521306622,
    0.3332051931452285,
    -0.014957728442476571,
    0.008175290807707482,
    0.0035438714321431065,
];

fn orbit(epoch: f64, state: [f64; 6], sigma_km: f64, sigma_m_s: f64, id: &str) -> Orbit {
    let p = (sigma_km / KM_PER_AU).powi(2);
    let s = (sigma_m_s * 1e-3 * S_PER_DAY / KM_PER_AU).powi(2);
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = p;
        cov[i + 3][i + 3] = s;
    }
    Orbit::new(
        CoordinateState::cartesian(Epoch::from_mjd_tdb(epoch), state, Frame::ICRF, Origin::SSB)
            .with_covariance(cov),
    )
    .with_orbit_id(id)
}

/// Prior S: a state a day before the close approach, 30 km/s past the
/// geocentre, periapsis ~115 km above the surface, isotropic 100 km, 5 m/s.
fn prior_s() -> Orbit {
    let e = EARTH_AT_CA_MINUS_1;
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    orbit(
        T_CA - 1.0,
        [
            e[0] - v,
            e[1] + 7175.0 / KM_PER_AU,
            e[2],
            e[3] + v,
            e[4],
            e[5],
        ],
        100.0,
        5.0,
        "grazer",
    )
}

/// Prior E: a bound geocentric ellipse, perigee 120 km above the equatorial
/// radius, apogee 100,000 km, its state at apogee at the epoch, isotropic
/// 5 km, 1 m/s.
fn prior_e() -> Orbit {
    let e = EARTH_AT_CA;
    let mu = 398_600.441_8_f64;
    let (r_p, r_a) = (6378.137 + 120.0, 100_000.0_f64);
    let a = 0.5 * (r_p + r_a);
    let v_a = (mu * (2.0 / r_a - 1.0 / a)).sqrt();
    let vel = v_a * S_PER_DAY / KM_PER_AU;
    orbit(
        T_CA,
        [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - vel, e[5]],
        5.0,
        1.0,
        "captured",
    )
}

fn optical(t: f64) -> PlannedObservation {
    PlannedObservation::optical("500", [0.5, 0.5], Epoch::from_mjd_tdb(t))
}

fn radar(t: f64) -> PlannedObservation {
    PlannedObservation::radar(
        RadarPlanSpec::given(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            RadarMode::Both,
            1.0e6,
            0.1,
            100.0,
        ),
        Epoch::from_mjd_tdb(t),
    )
}

fn plan(o: &Orbit, planned: &[PlannedObservation], method: UncertaintyMethod) -> PlanResult {
    let ctx = Context::from_data_dir(None).expect("the registered data directory");
    // The pinned numbers are each planned row's stated sigma (0.5 arcsec), as a plan
    // was weighted before it had a weighting: the reported sigma, no preset.
    let stated = empyrean::WeightingConfig {
        preset: empyrean::WeightingPreset::None,
        sigma_policy: Some(empyrean::SigmaPolicy::DefaultOnly),
        ..empyrean::WeightingConfig::default()
    };
    let cfg = PlanningConfig {
        uncertainty_method: method,
        weighting: stated,
        ..PlanningConfig::default()
    };
    ctx.evaluate_plan(o, None, planned, &cfg)
        .expect("the plan delivers")
}

fn monte_carlo() -> UncertaintyMethod {
    UncertaintyMethod::monte_carlo(2000)
}

/// The numbers a case states, flat: NaN where a statement was not made.
fn facts(r: &PlanResult) -> Vec<f64> {
    let n = |x: Option<f64>| x.unwrap_or(f64::NAN);
    let mut f = vec![r.log_det_gain];
    match &r.survival {
        None => f.extend([f64::NAN; 3]),
        Some(s) => {
            f.extend([
                s.destruction_probability,
                s.destruction_probability_upper,
                s.encounters.len() as f64,
            ]);
            f.extend(s.encounters.iter().flat_map(|e| {
                [
                    e.destruction_probability,
                    e.destruction_probability_upper,
                    e.epoch.mjd_tdb().unwrap(),
                    e.onset_epoch.mjd_tdb().unwrap(),
                ]
            }));
            f.extend([
                n(s.census.map(|c| c.drawn as f64)),
                n(s.census.map(|c| c.destroyed as f64)),
            ]);
        }
    }
    f.push(n(r.posterior_support_census.map(|c| c.survived as f64)));
    f.push(r.escalation_triggers.len() as f64);
    f.push(r.planning_warnings.len() as f64);
    f.push(r.branch_gains.len() as f64);
    f.extend(r.branch_gains.iter().flat_map(|g| {
        [
            g.weight,
            g.gain_nats,
            g.through.map_or(f64::NAN, |t| t as f64),
        ]
    }));
    for c in &r.candidates {
        f.push(n(c
            .destruction_probability
            .map(|m| m.destruction_probability)));
        f.push(n(c
            .destruction_probability
            .map(|m| m.destruction_probability_upper)));
    }
    f
}

fn show(name: &str, r: &PlanResult) {
    if std::env::var("EMPYREAN_PRINT_PLAN_FACTS").is_ok() {
        println!("FACTS {name} {:?}", facts(r));
    }
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} against {b:?}");
    for (x, y) in a.iter().zip(b) {
        let ok = (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-9 * y.abs().max(1.0);
        assert!(ok, "{a:?} against {b:?}");
    }
}

#[test]
fn a_plan_with_two_branches() {
    let r = plan(
        &prior_s(),
        &[optical(T_CA - 0.5), optical(T_CA + 0.5)],
        UncertaintyMethod::auto(),
    );
    show("two_branches", &r);
    let s = r
        .survival
        .as_ref()
        .expect("an encounter may have destroyed the object");
    assert!(s.destruction_probability_upper >= s.destruction_probability);
    assert!(r.branch_gains.len() >= 2);
    let w: f64 = r.branch_gains.iter().map(|g| g.weight).sum();
    assert!((w - 1.0).abs() < 1e-12, "the weights sum to 1: {w}");
    assert!(r.escalation_triggers.iter().any(|t| matches!(
        t,
        EscalationTrigger::DestructionProbability { destruction_probability_upper, destruction_probability, .. } if destruction_probability_upper >= destruction_probability
    )));
    assert_eq!(r.resolved_report_method, CovarianceKind::MonteCarlo);
    assert!(matches!(
        r.detection_information,
        DetectionInformation::NotModelled { bound_nats } if bound_nats > 0.0
    ));
    assert!(r.conditioned_through.is_some());
    close(&facts(&r), &pinned("two_branches"));
}

#[test]
fn a_monte_carlo_plan_with_radar_delivers() {
    let r = plan(
        &prior_s(),
        &[optical(T_CA - 0.5), radar(T_CA + 0.5)],
        monte_carlo(),
    );
    show("monte_carlo_radar", &r);
    let s = r.survival.as_ref().expect("a survival statement");
    assert!(s.census.is_some() && r.posterior_support_census.is_some());
    assert!(
        r.candidates[1].destruction_probability.is_some(),
        "the radar row is past it"
    );
    close(&facts(&r), &pinned("monte_carlo_radar"));
}

#[test]
fn a_clean_plan_states_no_survival() {
    let r = plan(
        &prior_s(),
        &[optical(T_CA - 0.6)],
        UncertaintyMethod::FirstOrder,
    );
    show("clean", &r);
    assert!(r.survival.is_none(), "absent, never a zero probability");
    assert!(r.escalation_triggers.is_empty() && r.planning_warnings.is_empty());
    assert!(r.posterior_support_census.is_none());
    assert_eq!(r.branch_gains.len(), 1);
    assert_eq!(r.branch_gains[0].weight, 1.0);
    assert!(
        r.candidates
            .iter()
            .all(|c| c.destruction_probability.is_none())
    );
    close(&facts(&r), &pinned("clean"));
}

#[test]
fn an_explicit_first_order_plan_names_the_products_past_the_encounter() {
    let r = plan(
        &prior_s(),
        &[optical(T_CA + 0.5)],
        UncertaintyMethod::FirstOrder,
    );
    show("first_order_past", &r);
    let w = r
        .planning_warnings
        .iter()
        .find_map(|w| match w {
            PlanningWarning::ProductsPastPossibleDestruction {
                destruction_probability,
                destruction_probability_upper,
                onset_epoch,
                encounter_epoch,
                rung,
                products,
                ..
            } => Some((
                *destruction_probability,
                *destruction_probability_upper,
                *onset_epoch,
                *encounter_epoch,
                *rung,
                products.clone(),
            )),
            _ => None,
        })
        .expect("the plan names its products");
    assert_eq!(w.4, CovarianceKind::Linear);
    assert!(w.1 >= w.0);
    assert!(w.2.mjd_tdb().unwrap() <= w.3.mjd_tdb().unwrap());
    assert!(w.5.contains(&PlanProduct::Candidate(0)));
    close(&facts(&r), &pinned("first_order_past"));
}

#[test]
fn a_captured_orbit_plan_states_its_survival() {
    let r = plan(&prior_e(), &[optical(T_CA + 1.0)], monte_carlo());
    show("captured_mc", &r);
    let s = r.survival.as_ref().expect("a survival statement");
    assert!(s.census.is_some());
    assert!(s.destruction_probability_upper >= s.destruction_probability);
    close(&facts(&r), &pinned("captured_mc"));
}

#[test]
fn a_captured_plan_with_two_steps_states_two_branches_on_one_capture() {
    let r = plan(
        &prior_e(),
        &[optical(T_CA + 1.0), optical(T_CA + 9.0)],
        UncertaintyMethod::auto(),
    );
    show("captured_two_steps", &r);
    assert_eq!(r.candidates.len(), 2);
    assert_eq!(r.branch_gains.len(), 3, "{:?}", r.branch_gains);
    let w: f64 = r.branch_gains.iter().map(|g| g.weight).sum();
    assert!((w - 1.0).abs() < 1e-12, "the weights sum to 1: {w}");
    let s = r.survival.as_ref().expect("one capture is one statement");
    assert_eq!(s.encounters.len(), 1, "{s:?}");
    close(&facts(&r), &pinned("captured_two_steps"));
}

#[test]
fn a_captured_orbit_at_first_order_states_the_estimate_below_the_bound() {
    let r = plan(
        &prior_e(),
        &[optical(T_CA + 2.5)],
        UncertaintyMethod::FirstOrder,
    );
    show("captured_first_order", &r);
    let s = r.survival.as_ref().expect("a survival statement");
    assert!(
        s.destruction_probability < s.destruction_probability_upper,
        "{s:?}"
    );
    let m = r.candidates[0]
        .destruction_probability
        .as_ref()
        .expect("a candidate past the capture");
    assert!(
        m.destruction_probability < m.destruction_probability_upper,
        "{m:?}"
    );
    close(&facts(&r), &pinned("captured_first_order"));
}

/// For an object the Earth captures, the first-order expected gain is an
/// approximation: each branch's own gain is first order's. `Auto` resolves to
/// Monte Carlo there and scores exactly what the Monte Carlo plan does.
#[test]
fn a_captured_plan_scores_differently_at_first_order_and_auto_is_monte_carlo() {
    let planned = [optical(T_CA + 1.0)];
    let first = plan(&prior_e(), &planned, UncertaintyMethod::FirstOrder);
    let auto = plan(&prior_e(), &planned, UncertaintyMethod::auto());
    let mc = plan(&prior_e(), &planned, monte_carlo());
    assert_eq!(first.resolved_report_method, CovarianceKind::Linear);
    assert_eq!(auto.resolved_report_method, CovarianceKind::MonteCarlo);
    assert_eq!(mc.resolved_report_method, CovarianceKind::MonteCarlo);
    close(&[first.log_det_gain], &[-19.859333985810025]);
    close(&[auto.log_det_gain], &[-19.279153764668017]);
    close(&[mc.log_det_gain], &[auto.log_det_gain]);
    let gains = |r: &PlanResult| {
        r.branch_gains
            .iter()
            .map(|g| g.gain_nats)
            .collect::<Vec<_>>()
    };
    close(&gains(&first), &[0.0, -22.046492479435273]);
    close(&gains(&mc), &[0.0, -21.445109860587337]);
    assert!(
        first.log_det_gain < mc.log_det_gain - 0.5,
        "first order overstates the information: {} against {}",
        first.log_det_gain,
        mc.log_det_gain
    );
}

/// Visibility over a captured orbit's perigees: each point states the
/// covariance kind it was read under and, past a capture, a destruction probability with
/// its bound.
#[test]
fn a_visibility_point_past_a_capture_states_its_kind_and_both_probabilities() {
    let ctx = Context::from_data_dir(None).expect("the registered data directory");
    let geocentre = empyrean::ObservatoryConfig {
        obs_code: "500".to_string(),
        sigma_arcsec: [0.5, 0.5],
        max_apparent_mag: 40.0,
        min_elongation_deg: 0.0,
        min_elevation_deg: 0.0,
        max_sun_altitude_deg: None,
        twilight_thresholds: None,
        explicit_anchor_utc: None,
    };
    let cfg = PlanningConfig {
        observatories: vec![geocentre],
        uncertainty_method: UncertaintyMethod::FirstOrder,
        ..PlanningConfig::default()
    };
    let r = ctx
        .compute_visibility(
            &prior_e(),
            Some("captured"),
            Epoch::from_mjd_tdb(T_CA + 0.5),
            Epoch::from_mjd_tdb(T_CA + 3.0),
            0.5,
            &cfg,
        )
        .expect("the survey runs");
    let mut f = Vec::new();
    for p in &r.observatory_visibility[0].points {
        assert_eq!(p.covariance_kind, Some(CovarianceKind::Linear), "{p:?}");
        f.push(
            p.destruction_probability
                .as_ref()
                .map_or(f64::NAN, |m| m.destruction_probability),
        );
        f.push(
            p.destruction_probability
                .as_ref()
                .map_or(f64::NAN, |m| m.destruction_probability_upper),
        );
    }
    if std::env::var("EMPYREAN_PRINT_PLAN_FACTS").is_ok() {
        println!("FACTS visibility {f:?}");
    }
    assert!(
        f.iter().any(|v| v.is_finite()),
        "points past the capture state a destruction probability"
    );
    close(&f, &pinned("visibility"));
}

/// The facts each case states, as the engine computes them (equal to core's
/// by the C ABI test).
fn pinned(case: &str) -> Vec<f64> {
    match case {
        "captured_two_steps" => vec![
            -30.441002965616782,
            0.1845,
            0.1845,
            1.0,
            0.1845,
            0.1845,
            61000.70541687097,
            61000.70541687097,
            2000.0,
            369.0,
            2000.0,
            4.0,
            4.0,
            3.0,
            0.101,
            0.0,
            f64::NAN,
            0.0835,
            -21.445109860587337,
            0.0,
            0.8155,
            -35.13223334427681,
            1.0,
            0.101,
            0.101,
            0.1845,
            0.1845,
        ],
        "two_branches" => vec![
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
            f64::NAN,
            f64::NAN,
            0.4665,
            0.4665,
        ],
        "monte_carlo_radar" => vec![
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
            f64::NAN,
            f64::NAN,
            0.4665,
            0.4665,
        ],
        "clean" => vec![
            -15.878337967020741,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            0.0,
            1.0,
            1.0,
            -15.878337967020741,
            0.0,
            f64::NAN,
            f64::NAN,
        ],
        "first_order_past" => vec![
            -17.130924428217018,
            0.4728031012591297,
            0.4728031012591297,
            1.0,
            0.4728031012591297,
            0.4728031012591297,
            60999.999167377086,
            60999.999167377086,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            1.0,
            2.0,
            0.4728031012591297,
            0.0,
            f64::NAN,
            0.5271968987408703,
            -32.494357362745546,
            0.0,
            0.4728031012591297,
            0.4728031012591297,
        ],
        "captured_first_order" => vec![
            -19.591224847342925,
            0.09920664213622221,
            0.1449386020745672,
            1.0,
            0.09920664213622221,
            0.1449386020745672,
            61000.707701802974,
            61000.707701802974,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            1.0,
            2.0,
            0.09920664213622221,
            0.0,
            f64::NAN,
            0.9007933578637778,
            -21.748855801738273,
            0.0,
            0.09920664213622221,
            0.1449386020745672,
        ],
        "visibility" => vec![
            f64::NAN,
            f64::NAN,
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
        "captured_mc" => vec![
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
            f64::NAN,
            0.899,
            -21.445109860587337,
            0.0,
            0.101,
            0.101,
        ],
        other => panic!("no pinned facts for {other}"),
    }
}
