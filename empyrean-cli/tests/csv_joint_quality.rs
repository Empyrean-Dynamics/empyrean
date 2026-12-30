//! A CSV orbit file written by a command states the definiteness of the joint
//! it holds.
//!
//! A wide joint (the Marsden A1, A2 and A3 beside the state) whose A3
//! variance is zero is positive semidefinite of rank 8 with the A3 axis null.
//! `empyrean propagate` carries that joint through and writes it; the CSV
//! must state rank 8 and the null axis, as the parquet file of the same run
//! does, not the definiteness of its 6x6 columns.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{
    AssertedSource, AxisLayout, CoordinateState, CovarianceKind, Epoch, Frame, JointFunctional,
    JointProvenance, JointQuality, Orbit, OrbitBatch, Origin, PackedJoint,
};

fn wide_orbit() -> OrbitBatch {
    let width = 9usize;
    let mut dense = vec![vec![0.0f64; width]; width];
    for (k, row) in dense.iter_mut().enumerate() {
        row[k] = match k {
            0..=2 => 1e-10,
            3..=5 => 1e-16,
            6 => 1e-18,
            7 => 4e-19,
            _ => 0.0,
        };
    }
    dense[0][6] = 3e-15;
    dense[6][0] = 3e-15;
    let tri = (0..width)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .map(|(i, j)| dense[i][j])
        .collect();
    let joint = PackedJoint {
        layout: AxisLayout {
            present: 0b111,
            considered: 0,
            marginalized: 0,
        },
        width: 9,
        tri,
        kind: CovarianceKind::Linear,
        quality: JointQuality::PositiveDefinite,
        functional: JointFunctional::State,
        provenance: JointProvenance::Asserted,
        asserted_source: Some(AssertedSource::ExternalFile),
        expansion_index: None,
    };
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60000.0),
        [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::ICRF,
        Origin::SUN,
    );
    let orbit = Orbit::new(state)
        .with_orbit_id("WIDE")
        .with_object_id("WIDE")
        .with_nongrav(1e-10, 2e-11, 0.0)
        .with_covariance(joint);
    OrbitBatch::new(vec![orbit], vec!["WIDE".into()], vec![Some("WIDE".into())]).expect("batch")
}

#[test]
fn the_csv_a_command_writes_states_the_rank_of_the_joint() {
    let dir = tmp_dir("csv_joint_quality");
    let input = dir.join("wide.json");
    empyrean::write_orbits_json(&input, &wide_orbit()).expect("write the input");
    let mut cells = Vec::new();
    for fmt in ["parquet", "csv"] {
        let out = dir.join(format!("out_{fmt}"));
        let o = run_cli(&[
            "propagate",
            "--input",
            &s(&input),
            "--epoch",
            "60100.0",
            "--scale",
            "tdb",
            "--out-dir",
            &s(&out),
            "--format",
            fmt,
        ]);
        ok(&o);
        let t = read_table(&out.join(format!("states.{fmt}")));
        let num = |name: &str| t.f64s(name)[0];
        cells.push((num("cov_quality"), num("cov_rank"), num("cov_null_axes")));
    }
    assert_eq!(
        cells[0],
        (1.0, 8.0, 4.0),
        "parquet states the joint's rank and null axis"
    );
    assert_eq!(cells[0], cells[1], "csv states what parquet states");
    let _ = std::fs::remove_dir_all(&dir);
}
