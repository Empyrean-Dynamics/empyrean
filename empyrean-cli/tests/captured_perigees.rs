//! `empyrean propagate` on a captured orbit (end-to-end): prior E, a bound
//! geocentre ellipse with its perigee 120 km above the surface, flown past
//! several perigees.
//!
//! * At first order the rows-past warning carries the best estimate, the
//!   bound, the onset, the rows and the perigees, in `warnings.json` and on
//!   stderr.
//! * An explicit sigma-point request at 0.4 of the prior's sigmas raises the
//!   not-measured warning for the perigee it has no disc at: no destruction
//!   probability is stated, and none reads as zero.
//! * `auto` four days on climbs the row, and `auto.json` carries both
//!   numbers of the climb, which differ.
//!
//! The state is hardcoded. Needs the registered data (`EMPYREAN_DATA_DIR`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

const T0: f64 = 61000.0;
const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
const EARTH_AT_T0: [f64; 6] = [
    0.5119093340356751,
    0.7683264521306622,
    0.3332051931452285,
    -0.014957728442476571,
    0.008175290807707482,
    0.0035438714321431065,
];

fn data_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    )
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
        "empyrean_cli_captured_perigees_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

/// Prior E at `k` times its sigmas (5 km, 1 m/s).
fn write_prior_e(dir: &Path, k: f64) -> PathBuf {
    let e = EARTH_AT_T0;
    let mu = 398_600.441_8_f64;
    let (r_p, r_a) = (6378.137 + 120.0, 100_000.0_f64);
    let a = 0.5 * (r_p + r_a);
    let v_a = (mu * (2.0 / r_a - 1.0 / a)).sqrt() * S_PER_DAY / KM_PER_AU;
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = (k * 5.0 / KM_PER_AU).powi(2);
        cov[i + 3][i + 3] = (k * 1.0e-3 * S_PER_DAY / KM_PER_AU).powi(2);
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T0),
        [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - v_a, e[5]],
        Frame::ICRF,
        Origin::SSB,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(state)
        .with_orbit_id("captured")
        .with_object_id("captured");
    let batch = OrbitBatch::new(
        vec![orbit],
        vec!["captured".to_string()],
        vec![Some("captured".to_string())],
    )
    .expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

fn propagate(input: &Path, out: &Path, days: f64, method: &str) -> Output {
    run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "propagate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        &format!("{}", T0 + days),
        "--scale",
        "tdb",
        "--uncertainty-method",
        method,
        "--out-dir",
        &out.display().to_string(),
        "--format",
        "json",
    ])
}

fn warnings(out: &Path) -> Vec<serde_json::Value> {
    let body = std::fs::read_to_string(out.join("warnings.json")).expect("warnings.json");
    serde_json::from_str(&body).expect("a JSON list")
}

fn number(v: &serde_json::Value, key: &str) -> f64 {
    v[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} is a number in {v}"))
}

/// First order four days on, past three perigees: one warning for the
/// capture, naming both numbers, the onset, the rows and the perigees.
#[test]
fn first_order_states_the_estimate_the_bound_and_the_onset() {
    let dir = tmp_dir("first");
    let input = write_prior_e(&dir, 1.0);
    let out = dir.join("out");
    let r = propagate(&input, &out, 4.0, "first-order");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{stderr}");
    let w: Vec<_> = warnings(&out)
        .into_iter()
        .filter(|w| w["kind"] == "rows_past_possible_destruction")
        .collect();
    assert_eq!(w.len(), 1, "one capture is one warning\n{stderr}");
    let w = &w[0];
    assert_eq!(w["orbit_id"], "captured");
    let (est, bound) = (
        number(w, "destruction_probability"),
        number(w, "destruction_probability_upper"),
    );
    assert!(est > 0.0 && bound > est, "{est} {bound}");
    assert_eq!(w["n_perigees"].as_u64(), Some(3));
    assert_eq!(w["n_rows"].as_u64(), Some(1));
    assert!(number(w, "onset_epoch_mjd_tdb") > T0, "{w}");
    assert!(
        stderr.contains("[rows_past_possible_destruction] captured:"),
        "printed\n{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A sigma-point request at 0.4 of the prior's sigmas, a row one day on: the
/// capture's perigee has no sigma-point disc, so the warning names it and
/// carries no destruction probability.
#[test]
fn sigma_point_names_the_perigee_it_could_not_measure() {
    let dir = tmp_dir("sigma");
    let input = write_prior_e(&dir, 0.4);
    let out = dir.join("out");
    let r = propagate(&input, &out, 1.0, "sigma-point");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{stderr}");
    let all = warnings(&out);
    let nm: Vec<_> = all
        .iter()
        .filter(|w| w["kind"] == "destruction_probability_not_measured")
        .collect();
    assert_eq!(nm.len(), 1, "{all:?}");
    let w = nm[0];
    assert_eq!(w["orbit_id"], "captured");
    assert_eq!(w["n_rows"].as_u64(), Some(1));
    assert!(
        w.get("destruction_probability").is_none_or(|v| v.is_null()),
        "not measured is never a number: {w}"
    );
    assert!(
        all.iter()
            .all(|w| w["kind"] != "rows_past_possible_destruction")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `auto` four days on climbs the row for the capture's destruction probability; the two
/// numbers of the climb differ.
#[test]
fn auto_climbs_the_row_with_the_estimate_below_the_bound() {
    let dir = tmp_dir("auto");
    let input = write_prior_e(&dir, 1.0);
    let out = dir.join("out");
    let r = propagate(&input, &out, 4.0, "auto");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{stderr}");
    let body = std::fs::read_to_string(out.join("auto.json")).expect("auto.json");
    let v: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    let rows = v["row_bases"].as_array().expect("row_bases");
    assert_eq!(rows.len(), 1, "{body}");
    let row = &rows[0];
    assert_eq!(row["climb"], "rows_past_possible_destruction", "{body}");
    let (est, bound) = (
        number(row, "climb_destruction_probability"),
        number(row, "climb_destruction_probability_upper"),
    );
    assert!(est > 0.0 && bound > est, "{est} {bound}");
    let _ = std::fs::remove_dir_all(&dir);
}
