//! A failed orbit is never read as "no impact risk".
//!
//! An orbit the engine refuses or cannot fly has no events, so its missing
//! rows would read as no encounter. `Context::compute_impact_probabilities`
//! and `Context::compute_b_planes` read every orbit's outcome before any
//! row and refuse the call, naming every failed orbit by the caller's
//! `orbit_id`, never the positional id the batch reached the engine under.
//!
//! The failed orbit is 7 Iris at MJD 61200 TDB, 61.8 km from SB441's own
//! Iris, declaring a covariance: under the default `SubstituteSPK` policy the
//! engine refuses it per orbit before anything propagates.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{Context, CoordinateState, Epoch, Frame, Orbit, Origin, UncertaintyMethod};

/// 7 Iris, ICRF barycentric, MJD 61200.0 TDB.
const IRIS: [f64; 6] = [
    -2.697910721214458,
    0.05264595002583251,
    -0.2552675151382049,
    -0.001661172111518197,
    -0.0087881941251227,
    -0.00379894945463465,
];

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

/// Iris' state moved `dx` au, with a declared state covariance.
fn orbit(id: &str, dx: f64) -> Orbit {
    let mut elements = IRIS;
    elements[0] += dx;
    let mut c = [[0.0; 6]; 6];
    for k in 0..3 {
        c[k][k] = 1e-12;
        c[k + 3][k + 3] = 1e-16;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61200.0),
        elements,
        Frame::ICRF,
        Origin::SSB,
    )
    .with_covariance(c);
    Orbit::new(state).with_orbit_id(id)
}

/// Both entry points' outcome over `orbits`: the error, or the row count.
fn both(orbits: &[Orbit]) -> [Result<usize, empyrean::Error>; 2] {
    let ctx = context();
    let end = Epoch::from_mjd_tdb(61230.0);
    let methods = [UncertaintyMethod::FirstOrder];
    [
        ctx.compute_impact_probabilities(orbits, end, &methods, &[])
            .map(|r| r.rows.len()),
        ctx.compute_b_planes(orbits, end, &methods, &[])
            .map(|r| r.len()),
    ]
}

#[test]
fn a_failed_orbit_refuses_both_entry_points_by_the_callers_id() {
    for outcome in both(&[orbit("7 Iris", 0.0)]) {
        let e = outcome.expect_err("a failed orbit must refuse, not return no row");
        assert_eq!(e.code, -1, "a refused input: {e}");
        assert!(e.message.contains("\"7 Iris\""), "{e}");
        assert!(
            e.message
                .contains("EphemerisOverlapCovarianceUntransportable"),
            "{e}"
        );
        assert!(!e.message.contains("orbit_0"), "no positional id: {e}");
        assert_eq!(e.orbit_index(), Some(0));
        assert_eq!(e.orbit_id(), Some("7 Iris"));
    }
}

#[test]
fn a_batch_of_a_good_and_a_failed_orbit_names_only_the_failed_one() {
    for outcome in both(&[orbit("near Iris", 0.05), orbit("7 Iris", 0.0)]) {
        let e = outcome.expect_err("the failed orbit refuses the batch");
        assert_eq!(e.code, -1, "{e}");
        assert!(e.message.contains("did not deliver 1 of 2 orbits"), "{e}");
        assert!(e.message.contains("\"7 Iris\""), "{e}");
        assert!(!e.message.contains("near Iris"), "{e}");
        assert!(!e.message.contains("orbit_1"), "no positional id: {e}");
        assert_eq!(e.orbit_index(), Some(1));
        assert_eq!(e.orbit_id(), Some("7 Iris"));
    }
}

#[test]
fn a_good_orbit_with_no_encounter_returns_no_row() {
    for outcome in both(&[orbit("near Iris", 0.05)]) {
        assert_eq!(outcome.expect("a delivered orbit is answered"), 0);
    }
}
