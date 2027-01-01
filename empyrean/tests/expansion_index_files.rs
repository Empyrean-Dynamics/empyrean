//! A propagated state's expansion index through every orbit file format.
//!
//! The index says how far the linear covariance can be trusted at the row. A
//! file that drops it and reads back "formed, value zero" would assert a
//! perfectly linear row; every file carries the index, so the row reads back
//! with the index it was written with. These tests propagate with a method
//! that forms an index, write the propagated state to parquet, csv and json,
//! read it back and compare.

use empyrean::{
    Context, CoordinateState, Epoch, ExpansionIndex, Frame, Orbit, OrbitBatch, Origin,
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

fn apophis() -> Orbit {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = 1.0e-10;
        cov[i + 3][i + 3] = 1.0e-16;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        [
            -0.078_526_491_490_690_46,
            -0.819_748_051_902_064_6,
            0.041_893_951_532_339_09,
            0.019_875_102_496_888_46,
            0.001_322_088_445_361_402,
            0.000_399_496_044_422_352_2,
        ],
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id("idx").with_object_id("idx")
}

/// The propagated state of `method` as a one-orbit batch carrying its joint.
fn propagated_batch(method: UncertaintyMethod) -> (OrbitBatch, Option<ExpansionIndex>) {
    let cfg = PropagationConfig {
        uncertainty_method: method,
        ..PropagationConfig::default()
    };
    let r = context()
        .propagate(&[apophis()], &[Epoch::from_mjd_tdb(62100.0)], &cfg)
        .expect("propagate");
    let st = &r.states[0];
    let joint = st.joint.clone().expect("a propagated joint");
    let index = joint.expansion_index;
    let cs = CoordinateState::cartesian(
        st.epoch,
        [
            st.position[0],
            st.position[1],
            st.position[2],
            st.velocity[0],
            st.velocity[1],
            st.velocity[2],
        ],
        st.frame,
        st.origin,
    )
    .with_covariance(st.covariance.expect("flat covariance"));
    let orbit = Orbit::new(cs)
        .with_orbit_id("idx")
        .with_object_id("idx")
        .with_covariance(joint);
    let batch =
        OrbitBatch::new(vec![orbit], vec!["idx".into()], vec![Some("idx".into())]).expect("batch");
    (batch, index)
}

type Roundtrip = fn(&std::path::Path, &OrbitBatch) -> Result<OrbitBatch, empyrean::Error>;

fn formats() -> Vec<(&'static str, &'static str, Roundtrip)> {
    vec![
        ("parquet", "o.parquet", |p, b| {
            empyrean::write_orbits_parquet(p, b)?;
            empyrean::read_orbits_parquet(p)
        }),
        ("json", "o.json", |p, b| {
            empyrean::write_orbits_json(p, b)?;
            empyrean::read_orbits_json(p)
        }),
        ("csv", "o.csv", |p, b| {
            empyrean::write_orbits_csv(p, b)?;
            empyrean::read_orbits_csv(p)
        }),
    ]
}

/// A state propagated at first order carries the index `NoCurvaturePropagated`
/// (a named reason, no value). Every format reads it back as that reason;
/// "formed, value zero" would claim a perfectly linear row the propagation
/// never assessed, and "not applicable" would drop what the row said.
#[test]
fn a_file_never_reads_a_propagated_index_back_as_formed_with_zero() {
    let (batch, index) = propagated_batch(UncertaintyMethod::FirstOrder);
    assert_eq!(index, Some(ExpansionIndex::NoCurvaturePropagated));
    let dir = std::env::temp_dir().join(format!("idx_files_first_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, file, round) in formats() {
        let back = round(&dir.join(file), &batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        let j = back.orbits[0]
            .covariance
            .as_ref()
            .expect("the joint is kept");
        assert_eq!(
            j.expansion_index,
            Some(ExpansionIndex::NoCurvaturePropagated),
            "{name}: the index the row was written with"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A second-order state carries a formed, nonzero index. Every format holds
/// the second-order joint, so every format reads it back, and the index comes
/// back as itself, never as not applicable or as formed with zero.
#[test]
fn a_nonzero_index_reads_back_as_itself_in_every_format() {
    let (batch, index) = propagated_batch(UncertaintyMethod::SecondOrder);
    let Some(ExpansionIndex::Formed(n)) = index else {
        panic!("second order forms an index, got {index:?}");
    };
    let (a, b) = n.values();
    assert!(a > 0.0 && b.unwrap_or(1.0) > 0.0, "a nonzero index: {n:?}");
    let dir = std::env::temp_dir().join(format!("idx_files_second_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, file, round) in formats() {
        let back = round(&dir.join(file), &batch)
            .unwrap_or_else(|e| panic!("{name}: a second-order joint must be written: {e}"));
        let read = back.orbits[0]
            .covariance
            .as_ref()
            .expect("the joint is kept")
            .expansion_index;
        assert_eq!(
            read, index,
            "{name}: read back {read:?}, propagated {index:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
