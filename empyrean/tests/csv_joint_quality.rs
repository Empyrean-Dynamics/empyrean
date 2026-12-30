//! An orbit file states the definiteness of the joint it holds.
//!
//! A joint wider than the state (the Marsden A1, A2 and A3 solved beside it)
//! whose A3 variance is exactly zero is positive semidefinite of rank 8 with
//! the A3 axis null. The CSV file used to state the definiteness of its 6x6
//! columns instead, positive definite with no rank, beside a triangle that
//! has another. Every format now writes and reads back what the joint says,
//! and a CSV whose tags contradict its triangle is refused by name.
//!
//! Needs the registered kernel set only through the library's own startup
//! (`EMPYREAN_DATA_DIR`); fails, loudly, without it.

use std::path::{Path, PathBuf};

use empyrean::{
    AssertedSource, AxisLayout, CoordinateState, CovarianceKind, Epoch, Frame, JointFunctional,
    JointProvenance, JointQuality, Orbit, OrbitBatch, Origin, PackedJoint,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_csvq_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

/// A width-9 joint: the state, A1, A2 and A3, A3 held exactly (zero variance).
fn joint_with_a3_held() -> PackedJoint {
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
    PackedJoint {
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
    }
}

fn batch() -> OrbitBatch {
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-10 } else { 1e-16 };
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60000.0),
        [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::ICRF,
        Origin::SUN,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(state)
        .with_orbit_id("WIDE")
        .with_object_id("WIDE")
        .with_nongrav(1e-10, 2e-11, 0.0)
        .with_covariance(joint_with_a3_held());
    OrbitBatch::new(vec![orbit], vec!["WIDE".into()], vec![Some("WIDE".into())]).expect("batch")
}

fn write(fmt: &str, path: &Path, batch: &OrbitBatch) {
    match fmt {
        "parquet" => empyrean::write_orbits_parquet(path, batch),
        "json" => empyrean::write_orbits_json(path, batch),
        _ => empyrean::write_orbits_csv(path, batch),
    }
    .unwrap_or_else(|e| panic!("write {fmt}: {e}"));
}

// The error is the crate's own; its size is not this file's to change.
#[allow(clippy::result_large_err)]
fn read(fmt: &str, path: &Path) -> empyrean::Result<OrbitBatch> {
    match fmt {
        "parquet" => empyrean::read_orbits_parquet(path),
        "json" => empyrean::read_orbits_json(path),
        _ => empyrean::read_orbits_csv(path),
    }
}

#[test]
fn every_format_writes_and_reads_back_the_definiteness_of_the_whole_joint() {
    let dir = tmp_dir("whole");
    let want = JointQuality::PositiveSemidefinite {
        rank: 8,
        null_axes: 0b100,
    };
    for fmt in ["parquet", "json", "csv"] {
        let path = dir.join(format!("wide.{fmt}"));
        write(fmt, &path, &batch());
        let back = read(fmt, &path).unwrap_or_else(|e| panic!("{fmt}: {e}"));
        let joint = back.orbits[0].covariance.as_ref().expect("the joint");
        assert_eq!(joint.width, 9, "{fmt}");
        assert_eq!(joint.quality, want, "{fmt} states what the joint says");
    }
}

#[test]
fn the_csv_columns_state_the_joints_rank_and_null_axes() {
    let dir = tmp_dir("columns");
    let path = dir.join("wide.csv");
    write("csv", &path, &batch());
    let mut rdr = csv::Reader::from_path(&path).unwrap();
    let header = rdr.headers().unwrap().clone();
    let row = rdr.records().next().unwrap().unwrap();
    let cell = |name: &str| {
        row.get(header.iter().position(|h| h == name).unwrap())
            .unwrap()
    };
    assert_eq!(cell("cov_quality"), "1");
    assert_eq!(cell("cov_rank"), "8");
    assert_eq!(cell("cov_null_axes"), "4");
}

#[test]
fn a_csv_tag_that_contradicts_the_whole_triangle_is_refused_by_name() {
    let dir = tmp_dir("refused");
    let path = dir.join("wide.csv");
    write("csv", &path, &batch());
    let mut rdr = csv::Reader::from_path(&path).unwrap();
    let header = rdr.headers().unwrap().clone();
    let rows: Vec<csv::StringRecord> = rdr.records().map(|r| r.unwrap()).collect();
    let mut wtr = csv::Writer::from_path(&path).unwrap();
    wtr.write_record(&header).unwrap();
    for row in rows {
        let cells: Vec<String> = row
            .iter()
            .zip(header.iter())
            .map(|(v, h)| match h {
                "cov_quality" => "0".to_string(),
                "cov_rank" | "cov_null_axes" => String::new(),
                _ => v.to_string(),
            })
            .collect();
        wtr.write_record(&cells).unwrap();
    }
    wtr.flush().unwrap();
    let err = read("csv", &path)
        .expect_err("the old, false tags are refused")
        .to_string();
    assert!(
        err.contains("QualityMismatch") && err.contains("WIDE"),
        "the refusal names the cause and the orbit: {err}"
    );
}
