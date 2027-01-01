//! An orbit that declares no covariance has no impact probability, and what
//! `Auto` decided reaches a caller of the impact and B-plane calls.
//!
//! `Context::compute_impact_probabilities` refuses a batch holding an orbit
//! that declares no covariance, naming it, instead of returning the other
//! orbits' rows beside an absence that would read as "no impact risk" for it;
//! `Context::compute_b_planes` still answers for it with its nominal plane.
//! Under `Auto` both calls deliver each orbit's decision and the basis of its
//! row, the ones `Context::propagate` delivers for the same run; under an
//! explicit method they deliver none.
//!
//! The grazer is an Earth flyby at 30 km/s with a 6803.5 km impact parameter,
//! seeded one day before closest approach with a 100 km isotropic position
//! sigma and 5 m/s along the velocity: about 31% of its first-order
//! uncertainty lies below the loss surface (the Earth plus its modelled
//! atmosphere).
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    AutoClimbTrigger, BPlaneUncertaintyStatus, Context, CoordinateState, Epoch, EventConfig, Frame,
    Orbit, Origin, PropagationConfig, UncertaintyMethod,
};

const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
/// The grazer's closest approach (MJD TDB).
const T_CA: f64 = 60010.0;
/// The J2000 mean obliquity, 84381.448 arcsec, in radians.
const OBLIQUITY_RAD: f64 = 84381.448 / 3600.0 * std::f64::consts::PI / 180.0;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

/// An equatorial vector in the ecliptic frame.
fn ecl(v: [f64; 3]) -> [f64; 3] {
    let (s, c) = OBLIQUITY_RAD.sin_cos();
    [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]
}

/// The grazer, geocentric ecliptic, with its covariance when `covered`.
fn grazer(id: &str, covered: bool) -> Orbit {
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    let r = ecl([-v, 6803.5 / KM_PER_AU, 0.0]);
    let w = ecl([v, 0.0, 0.0]);
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T_CA - 1.0),
        [r[0], r[1], r[2], w[0], w[1], w[2]],
        Frame::EclipticJ2000,
        Origin::EARTH,
    );
    if covered {
        let mut cov = [[0.0_f64; 6]; 6];
        let s_pos = 100.0 / KM_PER_AU;
        let s_vel = 5.0e-3 * S_PER_DAY / KM_PER_AU;
        let u = [w[0] / v, w[1] / v, w[2] / v];
        for i in 0..3 {
            cov[i][i] = s_pos * s_pos;
            cov[i + 3][i + 3] = 1e-20;
            for j in 0..3 {
                cov[i + 3][j + 3] += s_vel * s_vel * u[i] * u[j];
            }
        }
        state = state.with_covariance(cov);
    }
    Orbit::new(state).with_orbit_id(id)
}

fn end() -> Epoch {
    Epoch::from_mjd_tdb(T_CA + 1.0)
}

#[test]
fn a_bare_orbit_refuses_the_impact_call_by_name_and_the_b_plane_call_answers() {
    let ctx = context();
    let orbits = [grazer("covered", true), grazer("bare", false)];
    let e = ctx
        .compute_impact_probabilities(&orbits, end(), &[UncertaintyMethod::FirstOrder], &[])
        .expect_err("an orbit with no covariance refuses the call");
    assert_eq!(e.code, -1, "{e}");
    assert!(e.message.contains("\"bare\""), "{e}");
    assert!(!e.message.contains("covered"), "{e}");
    assert!(!e.message.contains("orbit_1"), "no positional id: {e}");
    assert_eq!(e.orbit_index(), Some(1));
    assert_eq!(e.orbit_id(), Some("bare"));

    let planes = ctx
        .compute_b_planes(
            &orbits,
            end(),
            &[UncertaintyMethod::FirstOrder],
            &[Origin::EARTH],
        )
        .expect("the B-plane call answers for an orbit with no covariance");
    let bare: Vec<_> = planes.iter().filter(|r| r.orbit_id == "bare").collect();
    assert_eq!(bare.len(), 1, "the bare orbit's nominal close approach");
    assert_eq!(
        bare[0].uncertainty_status,
        BPlaneUncertaintyStatus::NoCovarianceDeclared
    );
}

/// What `propagate` delivers for the run both calls make.
fn propagated(ctx: &Context, method: &UncertaintyMethod) -> empyrean::PropagationResult {
    // The impact and B-plane calls fly the engine's own tolerance (1e-9);
    // `propagate`'s default is 1e-7, so the two runs are matched here.
    let mut config = PropagationConfig {
        uncertainty_method: method.clone(),
        events: EventConfig {
            close_approaches: true,
            impacts: true,
            possible_impacts: true,
            body_filter: vec![Origin::EARTH],
            ..EventConfig::default()
        },
        ..PropagationConfig::default()
    };
    config.advanced.epsilon = Some(1e-9);
    ctx.propagate(&[grazer("grazer", true)], &[end()], &config)
        .expect("propagate")
}

#[test]
fn auto_delivers_the_decision_and_basis_propagate_delivers_and_an_explicit_method_none() {
    let ctx = context();
    let orbits = [grazer("grazer", true)];
    let earth = [Origin::EARTH];
    for method in [UncertaintyMethod::FirstOrder, UncertaintyMethod::Auto] {
        let r = propagated(&ctx, &method);
        let ip = ctx
            .compute_impact_probabilities(&orbits, end(), std::slice::from_ref(&method), &earth)
            .expect("compute_impact_probabilities");
        let bp = ctx
            .compute_b_planes(&orbits, end(), std::slice::from_ref(&method), &earth)
            .expect("compute_b_planes");
        match method {
            UncertaintyMethod::FirstOrder => {
                assert!(r.auto_decisions.iter().all(Option::is_none));
                assert!(ip.auto.is_empty(), "no decision under an explicit method");
                assert!(bp.auto.is_empty(), "no decision under an explicit method");
            }
            _ => {
                let want_basis = r.states[0].auto_basis.as_deref().cloned();
                assert!(r.auto_decisions[0].is_some());
                for auto in [&ip.auto, &bp.auto] {
                    assert_eq!(auto.len(), 1, "one Auto method");
                    assert_eq!(auto[0].method, UncertaintyMethod::Auto);
                    assert_eq!(auto[0].decisions, r.auto_decisions);
                    assert_eq!(auto[0].row_bases, vec![want_basis.clone()]);
                }
                let Some(AutoClimbTrigger::RowsPastPossibleDestruction {
                    body,
                    destruction_probability,
                    ..
                }) = ip.auto[0].row_bases[0]
                    .as_ref()
                    .and_then(|b| b.climb.clone())
                else {
                    panic!("the row past the encounter climbs on its destruction probability");
                };
                assert_eq!(body, Origin::EARTH);
                assert!(
                    (0.28..0.34).contains(&destruction_probability),
                    "destruction probability {destruction_probability}"
                );
            }
        }
    }
}

#[test]
fn a_mixed_call_delivers_only_the_auto_methods_blocks_in_input_order() {
    let ctx = context();
    let orbits = [grazer("a", true), grazer("b", true)];
    let methods = [
        UncertaintyMethod::FirstOrder,
        UncertaintyMethod::Auto,
        UncertaintyMethod::SecondOrder,
    ];
    let one = ctx
        .compute_impact_probabilities(
            &orbits[1..],
            end(),
            &[UncertaintyMethod::Auto],
            &[Origin::EARTH],
        )
        .expect("one orbit, Auto");
    let ip = ctx
        .compute_impact_probabilities(&orbits, end(), &methods, &[Origin::EARTH])
        .expect("compute_impact_probabilities");
    assert_eq!(ip.auto.len(), 1, "only the Auto method states a decision");
    assert_eq!(ip.auto[0].method, UncertaintyMethod::Auto);
    assert_eq!(ip.auto[0].decisions.len(), 2, "one per input orbit");
    assert_eq!(ip.auto[0].row_bases.len(), 2, "one per input orbit");
    // Entry k is input orbit k: the second orbit's entries are what that
    // orbit alone gets.
    assert_eq!(ip.auto[0].decisions[1], one.auto[0].decisions[0]);
    assert_eq!(ip.auto[0].row_bases[1], one.auto[0].row_bases[0]);
}

/// The grazer's flyby with a 3000 km impact parameter, so it strikes the
/// Earth, with a covariance that declares the z position exactly known when
/// `flat` (a state coordinate Monte Carlo cannot draw from).
fn impactor(id: &str, flat: bool) -> Orbit {
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    let r = ecl([-v, 3000.0 / KM_PER_AU, 0.0]);
    let w = ecl([v, 0.0, 0.0]);
    let sigma = 1.0 / KM_PER_AU;
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = if flat && i == 2 { 0.0 } else { sigma * sigma };
        cov[i + 3][i + 3] = 1e-20;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T_CA - 1.0),
        [r[0], r[1], r[2], w[0], w[1], w[2]],
        Frame::EclipticJ2000,
        Origin::EARTH,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id)
}

#[test]
fn a_zero_variance_impactor_is_refused_by_both_calls_under_monte_carlo_and_answers_first_order() {
    let ctx = context();
    let orbits = [impactor("flat impactor", true)];
    let monte_carlo = [UncertaintyMethod::MonteCarlo {
        n_samples: 64,
        seed: Some(7),
    }];

    let e = ctx
        .compute_impact_probabilities(&orbits, end(), &monte_carlo, &[Origin::EARTH])
        .expect_err("no draw can be made from the orbit");
    assert_eq!(e.code, -1, "the caller's input: {e}");
    assert!(e.message.contains("\"flat impactor\""), "{e}");
    assert!(!e.message.contains("orbit_0"), "no positional id: {e}");
    assert_eq!(e.orbit_index(), Some(0));
    assert_eq!(e.orbit_id(), Some("flat impactor"));

    let e = ctx
        .compute_b_planes(&orbits, end(), &monte_carlo, &[Origin::EARTH])
        .expect_err("the impact has no record");
    assert_eq!(e.code, -1, "{e}");
    assert!(e.message.contains("\"flat impactor\""), "{e}");
    assert!(!e.message.contains("orbit_0"), "no positional id: {e}");
    assert_eq!(e.orbit_index(), Some(0));
    assert_eq!(e.orbit_id(), Some("flat impactor"));

    let first = [UncertaintyMethod::FirstOrder];
    let ip = ctx
        .compute_impact_probabilities(&orbits, end(), &first, &[Origin::EARTH])
        .expect("first order answers");
    assert_eq!(ip.len(), 1);
    let bp = ctx
        .compute_b_planes(&orbits, end(), &first, &[Origin::EARTH])
        .expect("first order answers");
    assert_eq!(bp.len(), 1);
}

#[test]
fn a_repeated_orbit_id_is_a_refused_input_through_propagate() {
    let ctx = context();
    let orbits = [impactor("twice", false), impactor("twice", false)];
    let e = ctx
        .propagate(&orbits, &[end()], &PropagationConfig::default())
        .expect_err("a repeated id");
    assert_eq!(e.code, -1, "{e}");
    assert!(e.message.contains("twice"), "{e}");
}
