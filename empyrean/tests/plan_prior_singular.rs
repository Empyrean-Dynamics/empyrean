//! A plan of a prior singular on its parameter directions alone is delivered
//! on its support; a prior singular on the state is refused by name; a
//! second-order plan at its report date publishes the parameter rows.
//!
//! The craft is the synthetic one of `burn_scenario`. A burn known exactly in
//! direction and uncertain in size is a rank-one block on the burn's three
//! axes. The tests need the registered kernel set and fail, loudly, without
//! it.

mod burn_scenario;

use burn_scenario::*;
use empyrean::{
    AxisLayout, CovarianceKind, Epoch, Frame, JointFunctional, JointProvenance, JointQuality,
    Orbit, PackedJoint, PlanResult, PlannedObservation, PlanningConfig, UncertaintyMethod,
};

/// The packed lower triangle of a dense symmetric matrix.
fn joint(full: &[Vec<f64>], present: u32) -> PackedJoint {
    let n = full.len();
    let mut tri = Vec::with_capacity(n * (n + 1) / 2);
    for (i, row) in full.iter().enumerate() {
        tri.extend_from_slice(&row[..=i]);
    }
    PackedJoint {
        layout: AxisLayout {
            present,
            considered: 0,
            marginalized: 0,
        },
        width: n as u8,
        tri,
        kind: CovarianceKind::Linear,
        quality: JointQuality::PositiveDefinite,
        functional: JointFunctional::State,
        provenance: JointProvenance::Derived,
        asserted_source: None,
        expansion_index: None,
    }
}

/// `blocks`: the state variances, then the dense parameter block.
fn dense(state: [f64; 6], block: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = 6 + block.len();
    let mut full = vec![vec![0.0; n]; n];
    for (i, v) in state.iter().enumerate() {
        full[i][i] = *v;
    }
    for (i, row) in block.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            full[6 + i][6 + j] = *v;
        }
    }
    full
}

fn plan_rows() -> Vec<PlannedObservation> {
    [T0 + 35.0, T0 + 40.0]
        .iter()
        .map(|t| PlannedObservation::optical("F51", [0.3, 0.3], Epoch::from_mjd_tdb(*t)))
        .collect()
}

#[allow(clippy::result_large_err)]
fn plan(orbit: &Orbit, method: UncertaintyMethod) -> Result<PlanResult, empyrean::Error> {
    let cfg = PlanningConfig {
        uncertainty_method: method,
        ..PlanningConfig::default()
    };
    context().evaluate_plan(orbit, None, &plan_rows(), &cfg)
}

fn with_joint(orbit: Orbit, full: &[Vec<f64>], present: u32) -> Orbit {
    orbit.with_covariance(joint(full, present))
}

#[test]
fn a_burn_known_in_direction_is_planned_on_its_support() {
    let v = [1.0e-5, 2.0e-5, 3.0e-5];
    let block: Vec<Vec<f64>> = v
        .iter()
        .map(|a| v.iter().map(|b| a * b).collect())
        .collect();
    let orbit = with_joint(
        seed(Frame::ICRF, false, true),
        &dense(STATE_VARIANCES, &block),
        0b111 << 5,
    );
    for method in [
        UncertaintyMethod::FirstOrder,
        UncertaintyMethod::SecondOrder,
    ] {
        let delivered =
            plan(&orbit, method.clone()).unwrap_or_else(|e| panic!("{method:?}: {}", e.message));
        assert_eq!(delivered.active_width, 9, "{method:?}");
    }
}

#[test]
fn a_state_singular_prior_is_refused_by_name() {
    let mut state = STATE_VARIANCES;
    state[1] = 0.0;
    let block = vec![
        vec![1e-10, 0.0, 0.0],
        vec![0.0, 1e-10, 0.0],
        vec![0.0, 0.0, 1e-10],
    ];
    let orbit = with_joint(
        seed(Frame::ICRF, false, true),
        &dense(state, &block),
        0b111 << 5,
    );
    let e = plan(&orbit, UncertaintyMethod::FirstOrder).expect_err("a singular state prior");
    assert!(
        e.message.contains("singular to working precision"),
        "{}",
        e.message
    );
}

#[test]
fn a_second_order_plan_at_its_report_date_carries_the_parameter_rows() {
    let orbit = with_joint(
        seed(Frame::ICRF, false, false).with_nongrav(0.0, 1e-13, 0.0),
        &dense(STATE_VARIANCES, &[vec![1e-20]]),
        0b010,
    );
    let first = plan(&orbit, UncertaintyMethod::FirstOrder).expect("first order");
    let second = plan(&orbit, UncertaintyMethod::SecondOrder).expect("second order");
    assert!(second.report_epoch.mjd_tdb().unwrap() > second.prior_epoch.mjd_tdb().unwrap());
    let (a, b) = (
        first.posterior_sigma_a2.expect("the A2 sigma"),
        second.posterior_sigma_a2.expect("the A2 sigma"),
    );
    assert!(b > 0.0, "the parameter block is not zeros");
    assert!((a - b).abs() <= 1e-9 * a, "{a} vs {b}");
}
