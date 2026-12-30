//! The dense points of an encounter through the wrapper.
//!
//! `EventConfig::dense_output` makes the engine keep the states it integrated
//! through every close approach; `PropagationResult::encounters` returns them,
//! one row per point. Empty unless dense output is asked for. Needs the
//! registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, DenseOrigin, Epoch, EventConfig, Frame, Orbit, Origin,
    PropagationConfig,
};

const APOPHIS: [f64; 6] = [
    -7.852_649_149_069_046e-2,
    -8.197_480_519_020_646e-1,
    4.189_395_153_233_909e-2,
    1.987_510_249_688_846e-2,
    1.322_088_445_361_402e-3,
    3.994_960_444_223_522e-4,
];
const KM_PER_AU: f64 = 149_597_870.7;

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered data directory must load")
}

fn apophis(with_covariance: bool) -> Orbit {
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        APOPHIS,
        Frame::EclipticJ2000,
        Origin::Sun,
    );
    let state = if with_covariance {
        let mut cov = [[0.0_f64; 6]; 6];
        for i in 0..3 {
            cov[i][i] = 1.0e-10;
            cov[i + 3][i + 3] = 1.0e-16;
        }
        state.with_covariance(cov)
    } else {
        state
    };
    Orbit::new(state)
        .with_orbit_id("apophis")
        .with_object_id("99942")
}

fn config(dense: bool, origin: DenseOrigin) -> PropagationConfig {
    PropagationConfig {
        events: EventConfig {
            dense_output: dense,
            dense_output_cadence_days: 1.0 / 24.0,
            dense_origin: origin,
            ..EventConfig::default()
        },
        ..PropagationConfig::default()
    }
}

#[test]
fn dense_output_returns_one_row_per_point_and_no_dense_output_returns_none() {
    let ctx = context();
    let end = [Epoch::from_mjd_tdb(62300.0)];
    let off = ctx
        .propagate(
            &[apophis(true)],
            &end,
            &config(false, DenseOrigin::Bodycentric),
        )
        .unwrap();
    assert!(
        off.encounters.is_empty(),
        "no dense output, no encounter points"
    );

    let on = ctx
        .propagate(
            &[apophis(true)],
            &end,
            &config(true, DenseOrigin::Bodycentric),
        )
        .unwrap();
    assert!(!on.encounters.is_empty());
    let mut bodies: Vec<Origin> = on.encounters.iter().map(|p| p.body).collect();
    bodies.dedup();
    assert!(bodies.contains(&Origin::Earth), "the 2029 Earth encounter");
    for p in &on.encounters {
        assert_eq!(p.orbit_id, "apophis");
        assert_eq!(p.object_id.as_deref(), Some("99942"));
        assert_eq!(p.origin, p.body, "a bodycentric point is about its body");
        assert!(p.covariance.is_some(), "the orbit declared a covariance");
        let r = (p.position.iter().map(|v| v * v).sum::<f64>()).sqrt() * KM_PER_AU;
        let d = p.distance_km.expect("a bodycentric point has its distance");
        assert!(
            (d - r).abs() <= 1e-6 * r,
            "distance {d} km is the state's own {r} km"
        );
    }
    // The closest Earth point is the 2029 approach, about 38,000 km from the
    // centre of the Earth.
    let closest = on
        .encounters
        .iter()
        .filter(|p| p.body == Origin::Earth)
        .map(|p| p.distance_km.unwrap())
        .fold(f64::INFINITY, f64::min);
    assert!(
        closest > 3.7e4 && closest < 3.9e4,
        "closest approach {closest} km"
    );
    // Points of one encounter are in time order (the engine repeats an epoch
    // where a sub-event falls on a dense point) and share an index.
    for w in on.encounters.windows(2) {
        if w[0].encounter == w[1].encounter {
            assert!(w[0].epoch.mjd_tdb().unwrap() <= w[1].epoch.mjd_tdb().unwrap());
        }
    }
}

#[test]
fn an_orbit_with_no_covariance_has_none_on_its_points_and_a_barycentric_point_has_its_distance() {
    let ctx = context();
    let end = [Epoch::from_mjd_tdb(62300.0)];
    let bary = ctx
        .propagate(
            &[apophis(false)],
            &end,
            &config(true, DenseOrigin::Barycentric),
        )
        .unwrap();
    let body = ctx
        .propagate(
            &[apophis(false)],
            &end,
            &config(true, DenseOrigin::Bodycentric),
        )
        .unwrap();
    assert_eq!(bary.encounters.len(), body.encounters.len());
    for (a, b) in bary.encounters.iter().zip(&body.encounters) {
        assert!(a.covariance.is_none() && b.covariance.is_none());
        assert_eq!(a.origin, Origin::SolarSystemBarycenter);
        let (da, db) = (a.distance_km.unwrap(), b.distance_km.unwrap());
        assert!(
            (da - db).abs() <= 1e-3 * db.max(1.0),
            "{da} km against {db} km"
        );
    }
}
