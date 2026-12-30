//! The destruction-probability names on a propagation of a captured orbit, through the Rust
//! wrapper: prior E (a bound geocentre ellipse, perigee 120 km above the
//! surface), flown past several perigees at first order, at sigma point and
//! under `Auto`.
//!
//! The rows-past warning carries the best estimate, the bound, the onset, the
//! rows and the perigees; the not-measured warning carries no destruction probability; an `Auto`
//! row's climb carries both numbers. The C ABI test
//! `captured_propagation_parity` proves each equal to core's value for value;
//! `EMPYREAN_PRINT_PLAN_FACTS=1` prints the numbers pinned here.

use empyrean::{
    AutoClimbTrigger, Context, CoordinateState, CovarianceKind, Epoch, Frame, Orbit, Origin,
    PropagationConfig, PropagationWarningKind, UncertaintyMethod,
};

const T_CA: f64 = 61000.0;
const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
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

/// Prior E: a bound geocentric ellipse, perigee 120 km above the equatorial
/// radius, apogee 100,000 km, its state at apogee at the epoch, isotropic
/// 5 km, 1 m/s.
fn prior_e() -> Orbit {
    prior_e_at(1.0)
}

/// Prior E with its sigmas scaled by `k`.
fn prior_e_at(k: f64) -> Orbit {
    let e = EARTH_AT_CA;
    let mu = 398_600.441_8_f64;
    let (r_p, r_a) = (6378.137 + 120.0, 100_000.0_f64);
    let a = 0.5 * (r_p + r_a);
    let v_a = (mu * (2.0 / r_a - 1.0 / a)).sqrt();
    let vel = v_a * S_PER_DAY / KM_PER_AU;
    orbit(
        T_CA,
        [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - vel, e[5]],
        5.0 * k,
        1.0 * k,
        "captured",
    )
}

fn run(method: UncertaintyMethod) -> empyrean::PropagationResult {
    run_at(prior_e(), &[0.5, 1.0, 2.0, 3.0], method)
}

/// Fly `orbit` to `days` after the epoch under `method`.
fn run_at(orbit: Orbit, days: &[f64], method: UncertaintyMethod) -> empyrean::PropagationResult {
    let ctx = Context::from_data_dir(None).expect("the registered data directory");
    let epochs: Vec<Epoch> = days.iter().map(|d| Epoch::from_mjd_tdb(T_CA + d)).collect();
    let cfg = PropagationConfig {
        uncertainty_method: method,
        ..PropagationConfig::default()
    };
    ctx.propagate(&[orbit], &epochs, &cfg).expect("propagate")
}

/// The numbers one run states, flat.
fn facts(r: &empyrean::PropagationResult) -> Vec<f64> {
    let mut f = Vec::new();
    for w in &r.warnings {
        match &w.kind {
            PropagationWarningKind::RowsPastPossibleDestruction {
                encounter_epoch,
                destruction_probability,
                destruction_probability_upper,
                onset_epoch,
                n_rows,
                n_perigees,
                ..
            } => f.extend([
                encounter_epoch.mjd_tdb().unwrap(),
                *destruction_probability,
                *destruction_probability_upper,
                onset_epoch.mjd_tdb().unwrap(),
                *n_rows as f64,
                *n_perigees as f64,
            ]),
            PropagationWarningKind::DestructionProbabilityNotMeasured {
                encounter_epoch,
                n_rows,
                ..
            } => f.extend([encounter_epoch.mjd_tdb().unwrap(), *n_rows as f64]),
            _ => {}
        }
    }
    for s in &r.states {
        if let Some(AutoClimbTrigger::RowsPastPossibleDestruction {
            destruction_probability,
            destruction_probability_upper,
            ..
        }) = s.auto_basis.as_ref().and_then(|b| b.climb.as_ref())
        {
            f.extend([*destruction_probability, *destruction_probability_upper]);
        }
    }
    f
}

fn show(name: &str, r: &empyrean::PropagationResult) {
    if std::env::var("EMPYREAN_PRINT_PLAN_FACTS").is_ok() {
        println!("FACTS {name} {:?}", facts(r));
    }
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} against {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!(
            (x - y).abs() <= 1e-9 * y.abs().max(1.0),
            "{a:?} against {b:?}"
        );
    }
}

fn pinned(case: &str) -> Vec<f64> {
    match case {
        "first_order" => vec![
            61000.707701802974,
            0.09920664231127396,
            0.14493860231072753,
            61000.707701802974,
            3.0,
            2.0,
        ],
        "sigma_point" => vec![],
        "not_measured" => vec![61000.707701802974, 1.0],
        "auto_four_days" => vec![0.09920664200872875, 0.18932312383157834],
        "auto" => vec![
            0.09920664231127396,
            0.09920664231127396,
            0.09920664231127396,
            0.09920664231127396,
            0.09920664231127396,
            0.14493860231072753,
        ],
        other => panic!("no pinned facts for {other}"),
    }
}

fn rows_past(r: &empyrean::PropagationResult) -> usize {
    r.warnings
        .iter()
        .filter(|w| {
            matches!(
                w.kind,
                PropagationWarningKind::RowsPastPossibleDestruction { .. }
            )
        })
        .count()
}

#[test]
fn a_captured_orbit_at_first_order_names_its_rows_past() {
    let r = run(UncertaintyMethod::FirstOrder);
    show("first_order", &r);
    assert!(rows_past(&r) >= 1, "{:?}", r.warnings);
    for w in &r.warnings {
        if let PropagationWarningKind::RowsPastPossibleDestruction {
            destruction_probability,
            destruction_probability_upper,
            encounter_epoch,
            onset_epoch,
            n_perigees,
            ..
        } = &w.kind
        {
            assert!(destruction_probability_upper >= destruction_probability);
            // Inside a capture the onset can come before or after the encounter.
            assert!(onset_epoch.mjd_tdb().is_ok() && encounter_epoch.mjd_tdb().is_ok());
            assert!(*n_perigees >= 1);
        }
    }
    close(&facts(&r), &pinned("first_order"));
}

#[test]
fn a_captured_orbit_at_sigma_point_states_its_incomplete_cloud_not_a_destruction_probability() {
    let r = run(UncertaintyMethod::sigma_point());
    show("sigma_point", &r);
    // The nodes measure the destruction probability themselves: a struck node withholds
    // the row's covariance and says so, and no destruction-probability warning is raised,
    // and none says zero.
    assert_eq!(rows_past(&r), 0, "{:?}", r.warnings);
    assert!(r.warnings.iter().any(|w| matches!(
        w.kind,
        PropagationWarningKind::SigmaPointCloudIncomplete { .. }
    )));
    close(&facts(&r), &pinned("sigma_point"));
}

#[test]
fn a_captured_orbit_under_auto_climbs_its_rows() {
    let r = run(UncertaintyMethod::auto());
    show("auto", &r);
    let climbed = r
        .states
        .iter()
        .filter(|s| {
            matches!(
                s.auto_basis.as_ref().and_then(|b| b.climb.as_ref()),
                Some(AutoClimbTrigger::RowsPastPossibleDestruction { .. })
                    | Some(AutoClimbTrigger::DestructionProbabilityNotMeasured { .. })
            )
        })
        .count();
    assert!(climbed >= 1, "Auto climbs the rows past the capture");
    close(&facts(&r), &pinned("auto"));
}

/// An explicit sigma-point request on prior E at 0.4 of its sigmas, a row one
/// day on: the capture's perigee has no sigma-point disc, so one warning names
/// it and the rung, no destruction probability is stated and no measured
/// warning stands in its place (code 48 on C).
#[test]
fn an_explicit_sigma_point_request_names_the_perigee_it_could_not_measure() {
    let r = run_at(prior_e_at(0.4), &[1.0], UncertaintyMethod::sigma_point());
    show("not_measured", &r);
    let nm: Vec<_> = r
        .warnings
        .iter()
        .filter_map(|w| match &w.kind {
            PropagationWarningKind::DestructionProbabilityNotMeasured {
                orbit_id,
                encounter_epoch,
                method,
                n_rows,
                ..
            } => Some((
                orbit_id.clone(),
                encounter_epoch.mjd_tdb().unwrap(),
                *method,
                *n_rows,
            )),
            _ => None,
        })
        .collect();
    assert_eq!(nm.len(), 1, "one warning for the capture: {:?}", r.warnings);
    assert_eq!(nm[0].0, "captured");
    assert!((nm[0].1 - (T_CA + 0.7077)).abs() < 0.01, "{}", nm[0].1);
    assert_eq!((nm[0].2, nm[0].3), (CovarianceKind::SigmaPoint, 1));
    assert_eq!(
        rows_past(&r),
        0,
        "unmeasured is never read as a destruction probability"
    );
    close(&facts(&r), &pinned("not_measured"));
}

/// `Auto` four days on, past three perigees: the row climbs for the capture's
/// destruction probability, and the climb states the estimate below the bound it decided on.
#[test]
fn auto_four_days_on_climbs_with_the_estimate_below_the_bound() {
    let r = run_at(prior_e(), &[4.0], UncertaintyMethod::auto());
    show("auto_four_days", &r);
    let Some(AutoClimbTrigger::RowsPastPossibleDestruction {
        destruction_probability,
        destruction_probability_upper,
        ..
    }) = r.states[0]
        .auto_basis
        .as_ref()
        .and_then(|b| b.climb.as_ref())
    else {
        panic!("the row climbs: {:?}", r.states[0].auto_basis);
    };
    assert!(
        *destruction_probability > 0.0 && destruction_probability_upper > destruction_probability,
        "{destruction_probability} {destruction_probability_upper}"
    );
    close(&facts(&r), &pinned("auto_four_days"));
}
