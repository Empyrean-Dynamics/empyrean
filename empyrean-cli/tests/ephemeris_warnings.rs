//! `empyrean ephemeris` reports the engine's typed warnings under the id the
//! caller gave the orbit, never a positional `orbit_0` (end-to-end).
//!
//! The orbit is 99942 Apophis at MJD 61000 TDB with a covariance loose enough
//! that the sky position at MJD 62300 (past the 2029 Earth encounter) cannot
//! be a single Gaussian; the default uncertainty method says so with warnings
//! that name the orbit. Each is checked in `warnings.json` and on stderr.
//!
//! Needs the registered data (`EMPYREAN_DATA_DIR`) and a `libempyrean` matching
//! this source tree. A missing one fails the test.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

const ORBIT_ID: &str = "caller-orbit";

fn data_dir() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    assert!(
        dir.join("de440.bsp").exists(),
        "no de440.bsp in {}",
        dir.display()
    );
    dir
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "empyrean_cli_ephemeris_warnings_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn write_orbit(dir: &Path, pos_var: f64, vel_var: f64) -> PathBuf {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = pos_var;
        cov[i + 3][i + 3] = vel_var;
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
        Origin::SUN,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(state)
        .with_orbit_id(ORBIT_ID)
        .with_object_id("99942");
    let batch = OrbitBatch::new(
        vec![orbit],
        vec![ORBIT_ID.to_string()],
        vec![Some("99942".to_string())],
    )
    .expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

#[test]
fn an_ephemeris_warning_names_the_callers_orbit_id() {
    let dir = tmp_dir("named");
    let input = write_orbit(&dir, 1.0e-10, 1.0e-16);
    let out = dir.join("out");
    let result = run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "ephemeris",
        "--input",
        &input.display().to_string(),
        "--observers",
        "500",
        "--epoch",
        "62300.0",
        "--scale",
        "tdb",
        "--out-dir",
        &out.display().to_string(),
        "--format",
        "json",
    ]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success(),
        "ephemeris failed\nstderr:\n{stderr}"
    );
    let body = std::fs::read_to_string(out.join("warnings.json")).expect("read warnings.json");
    let doc: serde_json::Value = serde_json::from_str(&body).expect("warnings.json is JSON");
    let list = doc.as_array().expect("warnings.json is a list");
    let named: Vec<&str> = list
        .iter()
        .filter_map(|w| w.get("orbit_id").and_then(|v| v.as_str()))
        .collect();
    assert!(
        !named.is_empty(),
        "the run must raise a warning that names its orbit\n{body}\n{stderr}"
    );
    assert!(
        named.iter().all(|id| *id == ORBIT_ID),
        "every warning names the caller's id, not the positional one: {named:?}\n{body}"
    );
    assert!(
        !stderr.contains("orbit_0"),
        "stderr names a positional id\n{stderr}"
    );
    assert!(stderr.contains(&format!("{ORBIT_ID}:")), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}
