//! The small refusals of the command line (end-to-end): a NaN epoch, no
//! observers, `--max-iterations 0`, two orbits that share an id, and the options
//! the engine always refused, which are gone.
//!
//! Needs kernels and a matching `libempyrean`; without either the test fails
//! loudly, it never skips.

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

#[test]
fn ephemeris_refuses_two_orbits_that_share_an_id() {
    let dir = tmp_dir("dup");
    let input = write_orbits(&dir, &["same", "same"]);
    let r = run_cli(&[
        "ephemeris",
        "--input",
        &input.display().to_string(),
        "--observers",
        "500",
        "--epoch",
        "60010.0",
        "--scale",
        "tdb",
        "--out-dir",
        &dir.join("out").display().to_string(),
    ]);
    assert!(!r.status.success());
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("share orbit_id"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_small_refusals_name_what_they_refuse() {
    let dir = tmp_dir("small");
    let input = write_orbits(&dir, &["A"]);
    let out = dir.join("out").display().to_string();
    let input = input.display().to_string();
    let nan = run_cli(&[
        "propagate",
        "--input",
        &input,
        "--epoch",
        "nan",
        "--scale",
        "tdb",
        "--out-dir",
        &out,
    ]);
    assert_eq!(nan.status.code(), Some(2), "a NaN epoch is a usage error");
    assert!(String::from_utf8_lossy(&nan.stderr).contains("finite"));

    let no_observers = run_cli(&[
        "ephemeris",
        "--input",
        &input,
        "--epoch",
        "60010.0",
        "--scale",
        "tdb",
        "--out-dir",
        &out,
    ]);
    assert_eq!(
        no_observers.status.code(),
        Some(2),
        "no observers is a usage error"
    );
    assert!(String::from_utf8_lossy(&no_observers.stderr).contains("--observers"));

    let zero = run_cli(&["determine", "no_such.psv", "--max-iterations", "0"]);
    assert_eq!(zero.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&zero.stderr).contains("at least 1"));

    for gone in [
        vec!["determine", "no_such.psv", "--span-grouping"],
        vec![
            "determine",
            "no_such.psv",
            "--output-representation",
            "spherical",
        ],
    ] {
        let r = run_cli(&gone);
        assert_eq!(r.status.code(), Some(2), "{gone:?} is no longer an option");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
