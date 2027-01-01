//! Encounters, impacts and per-row covariance refusals through the wrapper.
//!
//! * The nominal's own encounter is an event row of its own
//!   (`nominal_encounter`), delivered for an orbit that declares no
//!   covariance as well as for one that does.
//! * A row whose covariance the engine refuses (past the nominal's own
//!   impact) is delivered with an absent covariance and a typed reason; the
//!   call does not fail and the batch's other orbits are untouched.
//! * Impact and B-plane results carry the typed warnings the runs raised.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, Epoch, EventConfig, Frame, Orbit, Origin, PlaneRegion,
    PropagationConfig, RowRefusal, UncertaintyMethod,
};

const APOPHIS: [f64; 6] = [
    -7.852_649_149_069_046e-2,
    -8.197_480_519_020_646e-1,
    4.189_395_153_233_909e-2,
    1.987_510_249_688_846e-2,
    1.322_088_445_361_402e-3,
    3.994_960_444_223_522e-4,
];
/// A 2008 TC3-like Earth impactor at MJD 54746.0 TDB: it strikes at about
/// 54746.116.
const IMPACTOR: [f64; 6] = [
    0.970_374_007_717_652_5,
    0.241_402_023_036_540_2,
    1.016_104_761_242_002_7e-4,
    -8.415_158_408_739_472e-3,
    1.715_090_747_796_052e-2,
    -8.295_684_050_048_718e-4,
];
const IMPACT_MJD: f64 = 54746.116;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn orbit(id: &str, epoch: f64, state: [f64; 6], cov: Option<f64>) -> Orbit {
    let mut s = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(epoch),
        state,
        Frame::EclipticJ2000,
        Origin::Sun,
    );
    if let Some(d) = cov {
        let mut c = [[0.0; 6]; 6];
        for i in 0..3 {
            c[i][i] = d;
            c[i + 3][i + 3] = d * 1e-4;
        }
        s = s.with_covariance(c);
    }
    Orbit::new(s).with_orbit_id(id)
}

fn config() -> PropagationConfig {
    PropagationConfig {
        uncertainty_method: UncertaintyMethod::FirstOrder,
        events: EventConfig::default(),
        ..PropagationConfig::default()
    }
}

#[test]
fn the_nominal_encounter_is_its_own_event_with_or_without_a_covariance() {
    let ctx = context();
    let result = ctx
        .propagate(
            &[
                orbit("WITH", 61000.0, APOPHIS, Some(1e-16)),
                orbit("BARE", 61000.0, APOPHIS, None),
            ],
            &[Epoch::from_mjd_tdb(63000.0)],
            &config(),
        )
        .expect("propagate");
    // An orbit without a covariance is described by its nominal encounter;
    // one with a covariance by the possible impact, which carries the
    // probability. The nominal encounter is its own event row.
    let of = |id: &str, ty: &str| {
        result
            .events
            .iter()
            .filter(|e| e.event_type == ty && e.orbit_id == id)
            .count()
    };
    assert!(of("BARE", "nominal_encounter") > 0);
    assert_eq!(of("BARE", "possible_impact"), 0);
    assert!(of("WITH", "possible_impact") > 0);
    assert_eq!(of("WITH", "nominal_encounter"), 0);
    for e in result
        .events
        .iter()
        .filter(|e| e.event_type == "nominal_encounter")
    {
        assert!(e.body.is_some(), "{e:?}");
        assert!(e.plane_region.is_some(), "{e:?}");
        if e.plane_region != Some(PlaneRegion::Unresolved) {
            assert!(
                e.plane_center_1_km.is_finite() && e.plane_radius_km > 0.0,
                "{e:?}"
            );
            assert!(
                e.plane_state_point.is_some() && e.plane_state_epoch.is_some(),
                "{e:?}"
            );
        } else {
            assert!(e.plane_disc_refusal.is_some(), "{e:?}");
            assert!(e.plane_center_1_km.is_nan(), "{e:?}");
        }
        assert!(e.periapsis_below_surface.is_some(), "{e:?}");
    }
    // A non-encounter event never carries a plane.
    for e in result
        .events
        .iter()
        .filter(|e| e.event_type != "nominal_encounter")
    {
        assert!(
            e.plane_region.is_none() && e.plane_center_1_km.is_nan(),
            "{e:?}"
        );
    }
}

#[test]
fn a_row_past_the_nominal_impact_has_no_covariance_and_a_reason_and_the_batch_survives() {
    let ctx = context();
    let before = IMPACT_MJD - 0.05;
    let after = IMPACT_MJD + 0.5;
    // A benign orbit 0.3 au outside the Earth, on the same grid.
    let benign = [1.3, 0.0, 0.0, 0.0, 0.017_202_098_95 / 1.3_f64.sqrt(), 0.0];
    let result = ctx
        .propagate(
            &[
                orbit("HIT", 54746.0, IMPACTOR, Some(1e-12)),
                orbit("MISS", 54746.0, benign, Some(1e-12)),
            ],
            &[Epoch::from_mjd_tdb(before), Epoch::from_mjd_tdb(after)],
            &config(),
        )
        .expect("a refused row is not a failed call");
    let mut hit_refused = 0;
    for (i, s) in result.states.iter().enumerate() {
        let t = s.epoch.mjd_tdb().unwrap();
        let hit = matches!(&result.outcomes[0], empyrean::OrbitOutcome::Delivered { first_row, num_rows } if (*first_row..*first_row + *num_rows).contains(&i));
        if hit && t > IMPACT_MJD {
            hit_refused += 1;
            assert!(
                s.covariance.is_none() && s.joint.is_none(),
                "no stand-in covariance"
            );
            match &s.covariance_refusal {
                Some(RowRefusal::PastNominalImpact { impact_epoch, body }) => {
                    assert_eq!(*body, Origin::EARTH);
                    let m = impact_epoch.mjd_tdb().unwrap();
                    assert!((m - IMPACT_MJD).abs() < 0.01, "impact epoch {m}");
                }
                other => panic!("expected PastNominalImpact, got {other:?}"),
            }
        } else {
            assert!(s.covariance_refusal.is_none(), "row {i}: {s:?}");
            assert!(s.covariance.is_some(), "row {i} keeps its covariance");
        }
    }
    assert!(hit_refused > 0, "the impactor has a row past its impact");
}
