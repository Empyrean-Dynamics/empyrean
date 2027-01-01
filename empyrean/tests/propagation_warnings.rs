//! Typed propagation and ephemeris warnings, end to end through the C ABI.
//!
//! The engine reports its non-fatal conditions as typed warnings per orbit.
//! The wrapper once read none of them: a Monte Carlo run below its ensemble
//! floor published no covariance and said nothing. These tests fly the run
//! that raises each warning and read the typed kind, the orbit it names, its
//! numbers and the engine's message back across the C ABI.

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, PropagationConfig,
    PropagationWarningKind, UncertaintyMethod,
};
use std::path::PathBuf;

/// The registered data directory the harness names. A missing or unusable
/// one fails the test; a test that cannot read data proves nothing.
fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered data directory must load")
}

/// 99942 Apophis, heliocentric ecliptic Cartesian at MJD 61000 TDB.
const APOPHIS: [f64; 6] = [
    -0.078_526_491_490_690_46,
    -0.819_748_051_902_064_6,
    0.041_893_951_532_339_09,
    0.019_875_102_496_888_46,
    0.001_322_088_445_361_402,
    0.000_399_496_044_422_352_2,
];

const T0_MJD: f64 = 61000.0;

fn apophis(orbit_id: &str) -> Orbit {
    apophis_with_variances(orbit_id, 1.0e-18, 1.0e-24)
}

/// Apophis with the given position (au^2) and velocity ((au/day)^2) variances.
fn apophis_with_variances(orbit_id: &str, pos_var: f64, vel_var: f64) -> Orbit {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = pos_var;
        cov[i + 3][i + 3] = vel_var;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T0_MJD),
        APOPHIS,
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id(orbit_id)
        .with_object_id("99942")
}

fn monte_carlo(n_samples: usize) -> PropagationConfig {
    PropagationConfig {
        uncertainty_method: UncertaintyMethod::MonteCarlo {
            n_samples,
            seed: Some(7),
        },
        ..PropagationConfig::default()
    }
}

/// Below the 7-draw rank floor a Monte Carlo run publishes no covariance and
/// says so: the typed warning names the orbit, the requested count and the
/// floor, and carries the engine's message.
#[test]
fn a_monte_carlo_run_below_the_floor_warns_with_its_numbers() {
    let ctx = context();
    let result = ctx
        .propagate(
            &[apophis("below-floor")],
            &[Epoch::from_mjd_tdb(T0_MJD + 30.0)],
            &monte_carlo(3),
        )
        .expect("propagate");
    let hits: Vec<_> = result
        .warnings
        .iter()
        .filter(|w| w.kind.name() == "monte_carlo_ensemble_below_floor")
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "exactly one below-floor warning; got {:?}",
        result.warnings
    );
    match &hits[0].kind {
        PropagationWarningKind::MonteCarloEnsembleBelowFloor {
            orbit_id,
            n_samples,
            floor,
        } => {
            assert_eq!(orbit_id, "below-floor");
            assert_eq!(*n_samples, 3);
            assert_eq!(*floor, 7);
        }
        other => panic!("wrong kind: {other:?}"),
    }
    assert_eq!(hits[0].orbit_id(), Some("below-floor"));
    assert!(
        hits[0].message.contains("below-floor") && hits[0].message.contains("3"),
        "the message names the orbit and the count: {}",
        hits[0].message
    );
    // The per-orbit read joins on the orbit id.
    let for_orbit = result.warnings_for(0).expect("orbit 0 exists");
    assert!(
        for_orbit
            .iter()
            .any(|w| w.kind.name() == "monte_carlo_ensemble_below_floor")
    );
    assert!(result.warnings_for(1).is_none());
}

/// A run at the floor raises no below-floor warning: the warning is the
/// run's condition, not a constant of the channel.
#[test]
fn a_monte_carlo_run_above_the_floor_does_not_warn_below_floor() {
    let ctx = context();
    let result = ctx
        .propagate(
            &[apophis("above-floor")],
            &[Epoch::from_mjd_tdb(T0_MJD + 30.0)],
            &monte_carlo(64),
        )
        .expect("propagate");
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.kind.name() == "monte_carlo_ensemble_below_floor"),
        "64 draws are above the 7-draw floor; got {:?}",
        result.warnings
    );
}

/// Every flat field a warning carries is readable as typed pairs, so a file
/// or a table keeps the numbers and not only the message.
#[test]
fn a_warning_reads_back_its_typed_fields() {
    let ctx = context();
    let result = ctx
        .propagate(
            &[apophis("fields")],
            &[Epoch::from_mjd_tdb(T0_MJD + 30.0)],
            &monte_carlo(3),
        )
        .expect("propagate");
    let w = result
        .warnings
        .iter()
        .find(|w| w.kind.name() == "monte_carlo_ensemble_below_floor")
        .expect("below-floor warning");
    let fields = w.kind.fields().expect("fields");
    let get = |k: &str| {
        fields
            .iter()
            .find(|(name, _)| *name == k)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(
        get("orbit_id"),
        Some(empyrean::WarningValue::Text("fields".into()))
    );
    assert_eq!(get("n_samples"), Some(empyrean::WarningValue::Count(3)));
    assert_eq!(get("floor"), Some(empyrean::WarningValue::Count(7)));
}

/// The ephemeris channel carries typed warnings, not display strings: a
/// sigma-point ephemeris through the 2029 Apophis encounter spreads its sky
/// members past the flat-sky bound, the row's covariance is withheld, and the
/// warning names the observation, its epoch and both angles.
#[test]
fn an_ephemeris_row_past_the_sky_bound_carries_the_typed_warning() {
    let ctx = context();
    let epochs = [62200.0, 62300.0, 62400.0].map(Epoch::from_mjd_tdb);
    let observers = ctx
        .get_observers(&["500"], &epochs, Frame::ICRF, Origin::SSB)
        .expect("observers");
    let config = empyrean::EphemerisConfig {
        propagation: PropagationConfig {
            uncertainty_method: UncertaintyMethod::SigmaPoint,
            ..PropagationConfig::default()
        },
        ..Default::default()
    };
    let result = ctx
        .generate_ephemeris(
            &[apophis_with_variances("eph-sky", 1.0e-10, 1.0e-16)],
            &observers,
            &config,
        )
        .expect("generate_ephemeris");
    assert_eq!(result.entries.len(), 3, "every row still delivers");
    let hit = result
        .warnings
        .iter()
        .find_map(|w| match &w.kind {
            PropagationWarningKind::SampledSkyRowLinearizationExceeded {
                obs_index: 1,
                epoch,
                max_separation_rad,
                bound_rad,
                ..
            } => Some((w, epoch, *max_separation_rad, *bound_rad)),
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!(
                "no typed sky-linearization warning for observation 1; got {:?}",
                result
                    .warnings
                    .iter()
                    .map(|w| w.kind.name())
                    .collect::<Vec<_>>()
            )
        });
    let (w, epoch, separation, bound) = hit;
    assert_eq!(epoch.mjd_tdb().unwrap(), 62300.0);
    assert!(separation > bound, "{separation} must exceed {bound}");
    assert!((bound - 0.2).abs() < 1e-12, "the engine's flat-sky bound");
    assert!(
        w.message.contains("flat-sky linearization bound"),
        "{}",
        w.message
    );
}

/// An ephemeris batch reaches the engine under positional ids. A warning that
/// names an orbit must name the id the caller gave it, as a propagation's
/// warnings do, never the positional `orbit_0`.
#[test]
fn an_ephemeris_warning_names_the_callers_orbit_id() {
    let ctx = context();
    let epochs = [62200.0, 62300.0, 62400.0].map(Epoch::from_mjd_tdb);
    let observers = ctx
        .get_observers(&["500"], &epochs, Frame::ICRF, Origin::SSB)
        .expect("observers");
    let config = empyrean::EphemerisConfig {
        propagation: PropagationConfig {
            uncertainty_method: UncertaintyMethod::SigmaPoint,
            ..PropagationConfig::default()
        },
        ..Default::default()
    };
    // A zero-variance axis makes the sigma-point cloud withhold the covariance
    // of the row, which warns by orbit.
    let result = ctx
        .generate_ephemeris(
            &[apophis_with_variances("caller-orbit", 1.0e-10, 0.0)],
            &observers,
            &config,
        )
        .expect("generate_ephemeris");
    let named: Vec<&str> = result
        .warnings
        .iter()
        .filter_map(|w| w.orbit_id())
        .collect();
    assert!(
        !named.is_empty(),
        "the run must raise at least one warning that names an orbit; got {:?}",
        result
            .warnings
            .iter()
            .map(|w| w.kind.name())
            .collect::<Vec<_>>()
    );
    assert!(
        named.iter().all(|id| *id == "caller-orbit"),
        "every warning names the caller's id, not the positional one: {named:?}"
    );
}
