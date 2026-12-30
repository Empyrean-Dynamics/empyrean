//! Every `--uncertainty-method` writes the same orbit columns (end-to-end).
//!
//! Runs the real `empyrean` binary on a made-up three-orbit file with a
//! diagonal covariance and compares the columns of `states.parquet` across
//! methods: the documented orbit schema is 80 columns, the same whichever
//! method produced the rows. Needs kernels (`EMPYREAN_DATA_DIR` or
//! `~/.empyrean/data`) and a `libempyrean` matching this tree; without either
//! the test fails loudly, it never skips.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

fn data_dir() -> PathBuf {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|d| d.join("de440.bsp").exists())
        .expect("no data directory with de440.bsp: the test cannot run")
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    let dir = data_dir();
    Command::new(bin)
        .args(["--data-dir", &dir.display().to_string(), "--no-refresh"])
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_cli_{}_{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

/// Made-up Earth-crossing-ish orbits with a diagonal covariance each.
fn write_orbits(dir: &Path, ids: &[&str]) -> PathBuf {
    let mut orbits = Vec::new();
    let mut obj_ids = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        let mut cov = [[0.0; 6]; 6];
        for (k, row) in cov.iter_mut().enumerate() {
            row[k] = if k < 3 { 1e-10 } else { 1e-16 };
        }
        let state = CoordinateState::cartesian(
            Epoch::from_mjd_tdb(60000.0),
            [1.0 + 0.01 * i as f64, 0.1, 0.05, -0.005, 0.015, 0.001],
            Frame::ICRF,
            Origin::SUN,
        )
        .with_covariance(cov);
        let orbit = Orbit::new(state)
            .with_orbit_id(*id)
            .with_object_id(format!("obj_{id}"));
        orbits.push(orbit);
        obj_ids.push(Some(format!("obj_{id}")));
    }
    let batch = OrbitBatch::new(orbits, ids.iter().map(|s| s.to_string()).collect(), obj_ids)
        .expect("batch");
    let path = dir.join("orbits.parquet");
    empyrean::write_orbits_parquet(&path, &batch).expect("write orbits");
    path
}

fn column_names(path: &Path) -> std::collections::BTreeSet<String> {
    let file = std::fs::File::open(path).expect("open parquet");
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet footer");
    reader
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect()
}

#[test]
fn every_uncertainty_method_writes_the_same_orbit_columns() {
    let dir = tmp_dir("methods");
    let input = write_orbits(&dir, &["A", "B", "C"]);
    let mut sets = Vec::new();
    for method in ["first-order", "second-order", "sigma-point", "auto"] {
        let out = dir.join(method);
        let r = run_cli(&[
            "propagate",
            "--input",
            &input.display().to_string(),
            "--epoch",
            "60400.0",
            "--scale",
            "tdb",
            "--uncertainty-method",
            method,
            "--out-dir",
            &out.display().to_string(),
        ]);
        assert!(
            r.status.success(),
            "{method}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        sets.push((method, column_names(&out.join("states.parquet"))));
    }
    let (first, want) = &sets[0];
    assert_eq!(
        want.len(),
        80,
        "{first}: the documented orbit schema is 80 columns"
    );
    for (method, got) in &sets[1..] {
        assert_eq!(got, want, "{method} writes other columns than first-order");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
