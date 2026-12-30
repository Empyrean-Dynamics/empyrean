//! B-plane rows name their orbit and say whether they carry an uncertainty.
//!
//! Every row of `Context::compute_b_planes` carries the `orbit_id` of the
//! orbit it was computed for, and an explicit
//! [`BPlaneUncertaintyStatus`]: `Delivered` when the row has a B-plane
//! covariance, `Withheld` when the orbit carried a covariance the row could
//! not deliver (or none at all). The status is a field of the row, never
//! inferred from NaN.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    BPlaneUncertaintyStatus, Context, CoordinateState, Epoch, Frame, Orbit, Origin,
    UncertaintyMethod,
};

/// Apophis, heliocentric ecliptic J2000, MJD 61000 TDB: it flies by the
/// Earth in 2029, so a propagation to 2031 produces B-plane rows.
const APOPHIS: [f64; 6] = [
    -7.852_649_149_069_046e-2,
    -8.197_480_519_020_646e-1,
    4.189_395_153_233_909e-2,
    1.987_510_249_688_846e-2,
    1.322_088_445_361_402e-3,
    3.994_960_444_223_522e-4,
];

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn orbit(id: &str, with_covariance: bool) -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        APOPHIS,
        Frame::EclipticJ2000,
        Origin::Sun,
    );
    if with_covariance {
        let mut c = [[0.0; 6]; 6];
        for (i, d) in [1e-16, 1e-16, 1e-16, 1e-20, 1e-20, 1e-20]
            .into_iter()
            .enumerate()
        {
            c[i][i] = d;
        }
        state = state.with_covariance(c);
    }
    Orbit::new(state).with_orbit_id(id)
}

#[test]
fn every_row_names_its_orbit_and_states_its_uncertainty() {
    let ctx = context();
    let rows = ctx
        .compute_b_planes(
            &[orbit("BP_A", true), orbit("BP_B", true)],
            Epoch::from_mjd_tdb(63000.0),
            &[UncertaintyMethod::FirstOrder],
            &[Origin::EARTH],
        )
        .expect("compute_b_planes");
    assert!(!rows.is_empty(), "the 2029 flyby must produce B-plane rows");
    let a = rows.iter().filter(|r| r.orbit_id == "BP_A").count();
    let b = rows.iter().filter(|r| r.orbit_id == "BP_B").count();
    assert!(a > 0 && a == b, "each orbit owns its rows: A {a}, B {b}");
    assert_eq!(a + b, rows.len(), "no row is attributed to anything else");
    for r in &rows {
        assert_eq!(
            r.uncertainty_status,
            BPlaneUncertaintyStatus::Delivered,
            "{r:?}"
        );
        assert!(
            r.cov_b_plane.iter().all(|v| v.is_finite()),
            "a delivered row carries its covariance: {r:?}"
        );
    }
}

#[test]
fn an_orbit_without_a_covariance_delivers_its_nominal_plane_and_says_why() {
    let ctx = context();
    // An orbit with no covariance has a nominal plane and no uncertainty on
    // it. The row carries the nominal geometry, every uncertainty field is
    // absent (NaN here, never zero), and the typed refusal says why. The
    // other orbit of the batch is untouched.
    let rows = ctx
        .compute_b_planes(
            &[orbit("BP_A", true), orbit("BP_BARE", false)],
            Epoch::from_mjd_tdb(63000.0),
            &[UncertaintyMethod::FirstOrder],
            &[Origin::EARTH],
        )
        .expect("a batch with a bare orbit is not a failure");
    let bare: Vec<_> = rows.iter().filter(|r| r.orbit_id == "BP_BARE").collect();
    let declared: Vec<_> = rows.iter().filter(|r| r.orbit_id == "BP_A").collect();
    assert!(!bare.is_empty(), "the bare orbit owns a nominal plane");
    assert_eq!(bare.len(), declared.len(), "same encounters, both orbits");
    for r in &bare {
        assert_eq!(
            r.uncertainty_status,
            BPlaneUncertaintyStatus::NoCovarianceDeclared,
            "{r:?}"
        );
        assert_eq!(
            r.plane_refusal.as_ref().map(|f| f.kind),
            Some(empyrean::PlaneRefusalKind::NoCovarianceDeclared),
            "{r:?}"
        );
        assert!(
            r.b_mag_km.is_finite() && r.b_mag_km > 0.0,
            "nominal plane: {r:?}"
        );
        assert!(
            r.cov_b_plane.iter().all(|v| v.is_nan()),
            "no covariance is delivered, and none is zero: {r:?}"
        );
        assert!(
            r.semi_major_3sig_km.is_nan() && r.ip_linear.is_nan(),
            "{r:?}"
        );
    }
    for r in &declared {
        assert_eq!(r.uncertainty_status, BPlaneUncertaintyStatus::Delivered);
        assert!(r.plane_refusal.is_none());
        assert!(r.cov_b_plane.iter().all(|v| v.is_finite()));
    }
}
