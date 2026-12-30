//! `BPlane::b_mag_km` is the impact parameter of the incoming asymptote, the
//! size of the B vector, and not the closest-approach distance.
//!
//! 0.11.0 published the closest-approach (periapsis) distance there, 38,011 km
//! for Apophis in 2029, with the periapsis speed in `v_inf_km_s`. The B-plane
//! is now the plane perpendicular to the incoming asymptote, so
//! \\(b = r_p \sqrt{1 + 2\mu / (r_p v_\infty^2)}\\) is larger than \\(r_p\\), and
//! the closest-approach distance is the impact row's `miss_distance_km`.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, TimeScale, UncertaintyMethod,
};

/// Apophis, heliocentric ecliptic J2000, MJD 61000 TDB.
const APOPHIS: [f64; 6] = [
    -7.852_649_149_069_046e-2,
    -8.197_480_519_020_646e-1,
    4.189_395_153_233_909e-2,
    1.987_510_249_688_846e-2,
    1.322_088_445_361_402e-3,
    3.994_960_444_223_522e-4,
];

/// The Earth's gravitational parameter of the DE440 constants, km^3/s^2.
const MU_EARTH_KM3_S2: f64 = 398_600.435_507;

fn orbit() -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        APOPHIS,
        Frame::EclipticJ2000,
        Origin::Sun,
    );
    let mut c = [[0.0; 6]; 6];
    for (i, d) in [1e-10, 1e-10, 1e-10, 1e-16, 1e-16, 1e-16]
        .into_iter()
        .enumerate()
    {
        c[i][i] = d;
    }
    state = state.with_covariance(c);
    Orbit::new(state).with_orbit_id("APOPHIS")
}

#[test]
fn b_mag_is_the_impact_parameter_and_the_miss_distance_is_the_periapsis_distance() {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    let ctx = Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the kernel set loads");
    let end = Epoch::new(62300.0, TimeScale::TDB);
    let m = [UncertaintyMethod::FirstOrder];
    let bp = ctx
        .compute_b_planes(&[orbit()], end, &m, &[Origin::EARTH])
        .expect("b-planes")
        .rows;
    let ip = ctx
        .compute_impact_probabilities(&[orbit()], end, &m, &[Origin::EARTH])
        .expect("impact probabilities")
        .rows;
    assert_eq!((bp.len(), ip.len()), (1, 1));
    let (b, i) = (&bp[0], &ip[0]);
    let r_p = i.miss_distance_km;
    let v = b.v_inf_km_s;
    let want = r_p * (1.0 + 2.0 * MU_EARTH_KM3_S2 / (r_p * v * v)).sqrt();
    assert!(
        (b.b_mag_km - want).abs() / want < 1e-5,
        "|B| = {} km, the asymptotic impact parameter from r_p = {r_p} km and v_inf = {v} km/s is {want} km",
        b.b_mag_km
    );
    assert!(
        b.b_mag_km > 1.2 * r_p,
        "|B| = {} km is not the closest-approach distance {r_p} km",
        b.b_mag_km
    );
    assert!(
        (b.b_dot_t_km.hypot(b.b_dot_r_km) - b.b_mag_km).abs() < 1e-6 * b.b_mag_km,
        "|B| is the size of the (B.T, B.R) pair"
    );
    assert!(
        v < 6.5,
        "v_inf {v} km/s is the hyperbolic excess speed, not the 7.4 km/s periapsis speed"
    );
}
