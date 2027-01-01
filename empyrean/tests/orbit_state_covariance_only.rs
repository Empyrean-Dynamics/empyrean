//! A covariance stated on an orbit's coordinates alone is the same as a
//! packed joint of width six: nothing that takes an orbit may lose it.
//!
//! The orbit is built by hand with `CoordinateState::with_covariance` and
//! no joint. Each orbit file writer must carry it, and a transform must
//! deliver it in the target representation; both used to be a place a
//! covariance could vanish without a word.

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin, Representation,
    read_orbits_csv, read_orbits_json, read_orbits_parquet, write_orbits_csv, write_orbits_json,
    write_orbits_parquet,
};
use std::path::PathBuf;

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered data directory must load")
}

/// A symmetric positive-definite 6x6 with cross terms.
fn covariance() -> [[f64; 6]; 6] {
    let sigma = [1e-5, 2e-5, 3e-5, 1e-7, 2e-7, 3e-7];
    let mut m = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        m[i][i] = sigma[i] * sigma[i];
    }
    for &(i, j, rho) in &[(0, 4, 0.3), (1, 3, -0.2), (2, 5, 0.1)] {
        m[i][j] = rho * sigma[i] * sigma[j];
        m[j][i] = m[i][j];
    }
    m
}

fn declared_on_coordinates() -> OrbitBatch {
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60000.0),
        [1.4, 0.14, 0.07, 0.002, 0.012, 0.005],
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(covariance());
    let orbit = Orbit::new(state)
        .with_orbit_id("hand")
        .with_object_id("hand");
    assert!(orbit.covariance.is_none(), "the orbit carries no joint");
    OrbitBatch::new(vec![orbit], vec!["hand".into()], vec![Some("hand".into())]).unwrap()
}

/// The state block the orbit carries, from its joint when it has one.
fn state_block(orbit: &Orbit) -> [[f64; 6]; 6] {
    match orbit.covariance.as_ref() {
        Some(joint) => joint.state_block(),
        None => orbit
            .state
            .covariance
            .expect("the orbit carries a covariance"),
    }
}

fn assert_same_bits(got: &[[f64; 6]; 6], want: &[[f64; 6]; 6], what: &str) {
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(
                got[i][j].to_bits(),
                want[i][j].to_bits(),
                "{what}: cell ({i},{j}) is {} but {} went in",
                got[i][j],
                want[i][j]
            );
        }
    }
}

#[test]
fn every_orbit_file_carries_a_covariance_stated_on_the_coordinates() {
    let dir = std::env::temp_dir().join(format!("empyrean-state-cov-only-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let batch = declared_on_coordinates();
    let want = covariance();
    let p = dir.join("o.parquet");
    write_orbits_parquet(&p, &batch).unwrap();
    assert_same_bits(
        &state_block(&read_orbits_parquet(&p).unwrap().orbits[0]),
        &want,
        "parquet",
    );
    let j = dir.join("o.json");
    write_orbits_json(&j, &batch).unwrap();
    assert_same_bits(
        &state_block(&read_orbits_json(&j).unwrap().orbits[0]),
        &want,
        "json",
    );
    let c = dir.join("o.csv");
    write_orbits_csv(&c, &batch).unwrap();
    assert_same_bits(
        &state_block(&read_orbits_csv(&c).unwrap().orbits[0]),
        &want,
        "csv",
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_transform_delivers_the_covariance_stated_on_the_coordinates() {
    let batch = declared_on_coordinates();
    let out = context()
        .transform_orbits(
            &batch.orbits,
            Representation::Keplerian,
            Frame::EclipticJ2000,
            Origin::Sun,
        )
        .unwrap();
    let block = state_block(&out.orbits.orbits[0]);
    assert!(
        block.iter().flatten().all(|v| v.is_finite()),
        "the transformed covariance must be a number in every cell: {block:?}"
    );
    assert!(block[0][0] > 0.0, "a variance on the semi-major axis");
}
