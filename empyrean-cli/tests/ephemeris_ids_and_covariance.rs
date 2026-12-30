//! `empyrean ephemeris` files carry the orbit's own ids and the sky covariance
//! (end-to-end).
//!
//! Runs the real binary on a made-up two-orbit file with a diagonal
//! covariance: the rows carry the orbit's id (not `orbit_0`), the object id and
//! the sky covariance. Needs kernels and a matching `libempyrean`; without
//! either the test fails loudly, it never skips.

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
fn ephemeris_files_carry_the_ids_and_the_sky_covariance() {
    let dir = tmp_dir("eph");
    let input = write_orbits(&dir, &["A", "B"]);
    let out = dir.join("out");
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
        "--format",
        "json",
        "--out-dir",
        &out.display().to_string(),
    ]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(out.join("ephemeris.json")).unwrap())
            .unwrap();
    let ids: Vec<&str> = rows
        .iter()
        .map(|r| r["orbit_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["A", "B"], "the orbit's own id, not orbit_0");
    let objects: Vec<&str> = rows
        .iter()
        .map(|r| r["object_id"].as_str().unwrap())
        .collect();
    assert_eq!(objects, ["obj_A", "obj_B"]);
    for row in &rows {
        let var_ra = row["sky_cov_11"]
            .as_f64()
            .expect("the sky covariance is written");
        assert!(var_ra > 0.0, "a variance, not a zero: {var_ra}");
        assert!(row["expansion_verdict"].is_string(), "{row}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
