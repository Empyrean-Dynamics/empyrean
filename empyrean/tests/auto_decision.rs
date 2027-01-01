//! What `UncertaintyMethod::Auto` chose, read back through the C ABI.
//!
//! Real runs of Apophis through its 2029 Earth encounter: a tight
//! covariance (the gate stays closed) and a loose one (the gate opens, the
//! encounter is a window, and the rows the certification condemns climb to
//! a Monte Carlo run). Each layer must say which rung each row carries and why.

use empyrean::{
    AutoBase, AutoClimbTrigger, AutoPass2, Context, CoordinateState, Epoch, Frame, Orbit, Origin,
    PropagationConfig, UncertaintyMethod,
};
use std::path::PathBuf;

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered data directory must load")
}

const APOPHIS: [f64; 6] = [
    -0.078_526_491_490_690_46,
    -0.819_748_051_902_064_6,
    0.041_893_951_532_339_09,
    0.019_875_102_496_888_46,
    0.001_322_088_445_361_402,
    0.000_399_496_044_422_352_2,
];

fn apophis(orbit_id: &str, pos_var: f64, vel_var: f64) -> Orbit {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = pos_var;
        cov[i + 3][i + 3] = vel_var;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        APOPHIS,
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id(orbit_id)
        .with_object_id("99942")
}

fn auto() -> PropagationConfig {
    PropagationConfig {
        uncertainty_method: UncertaintyMethod::Auto,
        ..PropagationConfig::default()
    }
}

fn epochs() -> Vec<Epoch> {
    [61500.0, 62100.0, 62200.0, 62300.0, 62400.0]
        .iter()
        .map(|m| Epoch::from_mjd_tdb(*m))
        .collect()
}

/// A close Earth flyby under `Auto` climbs: the rows after the encounter are
/// condemned by the certification and carry the Monte Carlo run's rung, and
/// the decision names the gate, the windows and the run.
#[test]
fn a_close_earth_flyby_climbs_and_the_decision_says_so() {
    let ctx = context();
    let r = ctx
        .propagate(&[apophis("loose", 1.0e-10, 1.0e-16)], &epochs(), &auto())
        .expect("propagate");
    let d = r.auto_decisions[0]
        .as_ref()
        .expect("an Auto orbit carries its decision");
    let gate = d.gate.as_ref().expect("the close-approach gate ran");
    assert!(
        gate.opened,
        "a 6e-2 linear impact probability opens the gate"
    );
    assert_eq!(gate.pass2, AutoPass2::Windowed);
    assert!(gate.max_ip_linear.expect("a formed linear IP") > 1.0e-2);
    let earth = d
        .windows
        .iter()
        .find(|w| w.body == Origin::Earth)
        .expect("the 2029 encounter is a window");
    assert!(earth.start.mjd_tdb().unwrap() < 62240.0 && earth.end.mjd_tdb().unwrap() > 62240.0);
    assert!(
        earth.kappa_d.is_some(),
        "a window the ladder escalated has its kappa"
    );
    assert_eq!(d.n_rows_condemned, 2);
    let mc = d
        .monte_carlo
        .as_ref()
        .expect("the condemned rows climbed to Monte Carlo");
    assert!(mc.converged && mc.n >= 1000, "{mc:?}");
    let bases: Vec<_> = r
        .states
        .iter()
        .map(|s| {
            s.auto_basis
                .as_ref()
                .expect("every row of an Auto orbit has a basis")
        })
        .collect();
    assert_eq!(bases.len(), 5);
    for b in &bases[..3] {
        assert_eq!(b.base, AutoBase::OutsideEveryWindow);
        assert!(
            b.climb.is_none(),
            "a row before the encounter does not climb"
        );
    }
    for b in &bases[3..] {
        // The rows past the flyby climb because the destruction probability
        // at the encounter is too large: the trigger names the encounter
        // and body.
        match &b.climb {
            Some(AutoClimbTrigger::RowsPastPossibleDestruction {
                encounter_epoch,
                body,
                destruction_probability,
                destruction_probability_upper,
            }) => {
                assert_eq!(*body, Origin::EARTH, "{b:?}");
                assert!(
                    *destruction_probability > 0.0 && *destruction_probability <= 1.0,
                    "{b:?}"
                );
                // The bound the climb was decided on is never below the
                // best estimate, and equals it unless the object is
                // captured or the target-plane covariance is stretched
                // so far that its determinant is rounding error.
                assert!(
                    *destruction_probability_upper >= *destruction_probability,
                    "{b:?}"
                );
                assert!(
                    (encounter_epoch.mjd_tdb().unwrap() - 62240.0).abs() < 2.0,
                    "{b:?}"
                );
            }
            other => panic!("expected RowsPastPossibleDestruction, got {other:?}"),
        }
    }
    assert_eq!(
        bases.iter().filter(|b| b.climb.is_some()).count() as u64,
        d.n_rows_condemned,
        "the decision's count is the rows that climbed"
    );
    // The flat pairs every other layer reads are the same facts.
    let f = d.fields();
    assert!(
        f.iter()
            .any(|(k, v)| *k == "gate_opened" && *v == empyrean::WarningValue::Flag(true))
    );
}

/// A tight covariance leaves the gate closed, and the rows say that was why.
#[test]
fn a_closed_gate_is_a_named_base_not_an_absent_one() {
    let ctx = context();
    let r = ctx
        .propagate(&[apophis("tight", 1.0e-18, 1.0e-24)], &epochs(), &auto())
        .expect("propagate");
    let d = r.auto_decisions[0].as_ref().expect("decision");
    let gate = d.gate.as_ref().expect("gate");
    assert!(!gate.opened);
    assert_eq!(gate.pass2, AutoPass2::NotRun);
    for s in &r.states {
        assert_eq!(s.auto_basis.as_ref().unwrap().base, AutoBase::GateClosed);
    }
}

/// An orbit that did not run `Auto` has no decision and no basis: absent, not
/// an empty decision.
#[test]
fn an_explicit_method_carries_no_decision() {
    let ctx = context();
    let cfg = PropagationConfig {
        uncertainty_method: UncertaintyMethod::FirstOrder,
        ..PropagationConfig::default()
    };
    let r = ctx
        .propagate(&[apophis("explicit", 1.0e-18, 1.0e-24)], &epochs(), &cfg)
        .expect("propagate");
    assert_eq!(r.auto_decisions, vec![None]);
    assert!(r.states.iter().all(|s| s.auto_basis.is_none()));
}
