//! A real mixture with a struck component and resolved ones, through the
//! wrapper: an Earth-centred state 6.7e3 km from the centre falling on a
//! near-radial orbit, hardcoded (no data file).
use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, Epoch, EventConfig, Frame, Orbit, Origin, PropagationConfig,
    UncertaintyMethod,
};

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

pub fn orbit() -> Orbit {
    let mut c = [[0.0; 6]; 6];
    c[0][0] = 1.7873481998078858e-10;
    c[1][1] = 1.7873481998078858e-10;
    c[2][2] = 1.7873481998078858e-10;
    c[1][0] = 5.362044599423657e-11;
    c[0][1] = 5.362044599423657e-11;
    c[2][0] = 1.787348199807886e-11;
    c[0][2] = 1.787348199807886e-11;
    c[2][1] = -3.574696399615772e-11;
    c[1][2] = -3.574696399615772e-11;
    c[3][3] = 1e-20;
    c[4][4] = 1e-20;
    c[5][5] = 1e-20;
    let s = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60009.0),
        [
            -1.7326449820919812e-2,
            4.084570525495288e-5,
            -1.770878052013975e-5,
            1.7326449820919812e-2,
            0.0,
            0.0,
        ],
        Frame::EclipticJ2000,
        Origin::EARTH,
    )
    .with_covariance(c);
    Orbit::new(s).with_orbit_id("struck")
}

/// The engine's split of this orbit at the request below, measured through
/// the distribution (registered kernel set, Standard tier, tolerance 1e-7):
/// one split at MJD 60009.99934, three components of weights
/// 0.2114811, 0.5770378, 0.2114811, the third (index 2) with its periapsis
/// 5.81 km below the surface. Held to a relative 1e-4 (the values ride the
/// kernel set and the integrator tolerance), never to bits.
pub const SPLIT_MJD: f64 = 60_009.999_340_6;
pub const WEIGHTS: [f64; 3] = [0.211_481_05, 0.577_037_9, 0.211_481_05];
pub const STRUCK_ALTITUDE_KM: f64 = -5.81;

pub fn config() -> PropagationConfig {
    PropagationConfig {
        uncertainty_method: UncertaintyMethod::Mixture {
            threshold: 1e-9,
            max_depth: 1,
            components_per_split: 3,
        },
        events: EventConfig {
            body_filter: vec![Origin::EARTH],
            ..EventConfig::default()
        },
        ..PropagationConfig::default()
    }
}

pub const GRID: [f64; 5] = [59999.5, 60009.5, 60010.0, 60011.0, 60020.0];

#[test]
fn a_struck_and_two_resolved_components_cross_with_their_statuses_and_the_rows_past_the_split_refuse()
 {
    use empyrean::RowRefusal;
    use empyrean::propagate::ComponentStatus;
    let ctx = context();
    let times: Vec<Epoch> = GRID.iter().map(|&t| Epoch::from_mjd_tdb(t)).collect();
    let r = ctx
        .propagate(&[orbit()], &times, &config())
        .expect("a refused row is not a failed call");
    let chain = &r.mixtures[0];
    assert_eq!(chain.ca_epochs.len(), 1, "one split");
    let split = chain.ca_epochs[0].mjd_tdb().unwrap();
    assert!((split - SPLIT_MJD).abs() < 1e-4, "split epoch {split}");
    let comps = &chain.components[0];
    assert_eq!(comps.len(), 3);
    for (c, w) in comps.iter().zip(WEIGHTS) {
        assert!(
            (c.weight - w).abs() <= 1e-4 * w,
            "weight {} vs {w}",
            c.weight
        );
    }
    assert!(matches!(comps[0].status, ComponentStatus::Resolved));
    assert!(matches!(comps[1].status, ComponentStatus::Resolved));
    assert!(matches!(
        comps[2].status,
        ComponentStatus::PeriapsisBelowSurface
    ));
    assert!(comps[0].joint.is_some() && comps[1].joint.is_some());
    assert!(
        comps[2].joint.is_none(),
        "a struck component states no moment, never a zero matrix"
    );
    for (i, s) in r.states.iter().enumerate() {
        if GRID[i] < SPLIT_MJD {
            assert!(
                s.covariance.is_some() && s.covariance_refusal.is_none(),
                "row {i}"
            );
        } else {
            assert!(s.covariance.is_none() && s.joint.is_none(), "row {i}");
            match &s.covariance_refusal {
                Some(RowRefusal::PastStruckComponent {
                    split_epoch,
                    body,
                    component,
                    periapsis_altitude_km,
                }) => {
                    assert_eq!(*body, Origin::EARTH);
                    assert_eq!(*component, 2);
                    assert!((split_epoch.mjd_tdb().unwrap() - SPLIT_MJD).abs() < 1e-4);
                    assert!(
                        (periapsis_altitude_km - STRUCK_ALTITUDE_KM).abs() < 0.05,
                        "periapsis altitude {periapsis_altitude_km}"
                    );
                }
                other => panic!("row {i}: expected PastStruckComponent, got {other:?}"),
            }
        }
    }
}
