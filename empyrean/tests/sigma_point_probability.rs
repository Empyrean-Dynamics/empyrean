//! A sigma-point impact row states the sigma-point method's own probability.
//!
//! The engine forms an impact probability under the sigma-point moment on the
//! b-plane (the bivariate normal over the focused disc). The row used to carry
//! only the linear probability, with nothing to say that a sigma-point one was
//! formed. Now `ip_sigma_point` carries it on a sigma-point row and is NaN on
//! every row of another method, and `ip_linear` stays the linear probability.
//!
//! The orbit is 2008 TC3 on its last day, with a small diagonal covariance of
//! this test's own; the checks do not depend on its size.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`); fails, loudly,
//! without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, TimeScale, UncertaintyMethod,
};

const END: f64 = 54747.0;

pub fn tc3() -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(54746.0),
        [
            0.9703740077176525,
            0.24140202303297825,
            0.00010161047612020427,
            -0.008415158408739472,
            0.01715090747796052,
            -0.0008295684050048718,
        ],
        Frame::EclipticJ2000,
        Origin::SUN,
    );
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-12 } else { 1e-16 };
    }
    state = state.with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id("TC3")
        .with_object_id("2008 TC3")
}

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

#[test]
fn a_sigma_point_row_states_its_own_probability_and_no_other_row_does() {
    let ctx = context();
    let end = Epoch::new(END, TimeScale::TDB);
    let rows = |m: UncertaintyMethod| {
        ctx.compute_impact_probabilities(&[tc3()], end, &[m], &[Origin::EARTH])
            .expect("the library computes")
            .rows
    };
    let sp = rows(UncertaintyMethod::SigmaPoint);
    let first = rows(UncertaintyMethod::FirstOrder);
    assert_eq!(sp.len(), 1);
    assert_eq!(first.len(), 1);
    let s = &sp[0];
    assert!(
        s.ip_sigma_point.is_finite() && (0.0..=1.0).contains(&s.ip_sigma_point),
        "a sigma-point row states a probability: {}",
        s.ip_sigma_point
    );
    assert_eq!(
        s.ip_linear.to_bits(),
        first[0].ip_linear.to_bits(),
        "ip_linear is the linear probability on a sigma-point row, as on a first-order one"
    );
    assert_ne!(
        s.ip_sigma_point.to_bits(),
        s.ip_linear.to_bits(),
        "the sigma-point probability is its own number, not the linear one"
    );
    assert!(
        first[0].ip_sigma_point.is_nan(),
        "a first-order row forms no sigma-point probability"
    );
}
