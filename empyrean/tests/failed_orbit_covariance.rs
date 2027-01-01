//! Reading the covariance of an orbit the propagation failed names that orbit.
//!
//! A batch propagation delivers the orbits it can and carries each failure in
//! `outcomes`. The per-orbit covariance reads of the result used to ignore
//! `outcomes`: a failed orbit answered with the answer of the orbit beside it
//! (an empty series) or with an index error that named another cause. They now
//! refuse naming the orbit's id, its index and the engine's reason, with the
//! failure's category as the code.
//!
//! The failed orbit sits at an epoch outside every kernel (year 2956), so the
//! refusal is deterministic and offline. Needs the registered kernel set;
//! fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, PropagationConfig, UncertaintyMethod,
};

fn orbit(id: &str, epoch_mjd: f64, x: f64) -> Orbit {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = 1.0e-12;
        cov[i + 3][i + 3] = 1.0e-18;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(epoch_mjd),
        [x, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id)
}

#[test]
fn a_failed_orbit_is_refused_by_name_by_every_per_orbit_covariance_read() {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    let ctx = Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the kernel set loads");
    let result = ctx
        .propagate(
            &[
                orbit("GOOD-0", 59000.0, 1.0),
                orbit("FAIL-1", 400_000.0, 1.0),
                orbit("GOOD-2", 59000.0, 1.2),
            ],
            &[Epoch::from_mjd_tdb(59005.0), Epoch::from_mjd_tdb(59012.0)],
            &PropagationConfig {
                uncertainty_method: UncertaintyMethod::FirstOrder,
                ..PropagationConfig::default()
            },
        )
        .expect("a per-orbit failure is not a call failure");
    let delivered = result
        .outcomes
        .iter()
        .filter(|o| matches!(o, empyrean::OrbitOutcome::Delivered { .. }))
        .count();
    assert_eq!(delivered, 2, "orbits 0 and 2 deliver");

    for (what, e) in [
        (
            "covariance_series_cartesian",
            result.covariance_series_cartesian(1).err(),
        ),
        ("joint_at", result.joint_at(1, 0).err()),
        (
            "covariance_at_cartesian",
            result.covariance_at_cartesian(1, 0).err(),
        ),
    ] {
        let e = e.unwrap_or_else(|| panic!("{what}: the failed orbit answered"));
        assert!(
            (-4..=-1).contains(&e.code),
            "{what}: the code is the failure's category, got {}",
            e.code
        );
        assert_eq!(e.orbit_id(), Some("FAIL-1"), "{what}");
        assert_eq!(e.orbit_index(), Some(1), "{what}");
        assert!(
            e.message.contains("FAIL-1")
                && e.message.contains("index 1")
                && e.message.contains("not propagated"),
            "{what}: the message names the orbit and says why: {}",
            e.message
        );
    }
    // The orbits beside it read as before.
    for k in [0, 2] {
        let series = result
            .covariance_series_cartesian(k)
            .unwrap_or_else(|e| panic!("orbit {k} delivered: {e}"));
        assert_eq!(series.len(), 2, "orbit {k}");
    }
}
