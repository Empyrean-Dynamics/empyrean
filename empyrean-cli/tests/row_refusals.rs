//! Row refusals through the CLI and its files (end-to-end).
//!
//! * An orbit that strikes the Earth, asked for a row past its impact, is
//!   delivered with the state and no covariance, and `row_refusals.json`
//!   names the refusal with its epoch and body. The file is written on every
//!   run, `[]` included, so a stale file never stands beside new output.
//! * The same orbit state hardcoded below for the struck-mixture fixture
//!   under `auto` (the CLI has no mixture request of its own) delivers every
//!   row, and the file is the empty array.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`); fails loudly
//! without it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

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

fn data_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered kernel set"),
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
        "empyrean_cli_row_refusals_{}_{}",
        std::process::id(),
        tag
    ));
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn write_orbit(
    dir: &Path,
    epoch: f64,
    state: [f64; 6],
    origin: Origin,
    cov: [[f64; 6]; 6],
) -> PathBuf {
    let s = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(epoch),
        state,
        Frame::EclipticJ2000,
        origin,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(s).with_orbit_id("o").with_object_id("o");
    let batch =
        OrbitBatch::new(vec![orbit], vec!["o".into()], vec![Some("o".into())]).expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

fn propagate(input: &Path, out: &Path, epoch: &str, method: &str) -> Output {
    run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "propagate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        epoch,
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

#[test]
fn a_row_past_the_nominal_impact_is_named_in_the_refusals_file_and_on_stderr() {
    let dir = tmp_dir("impact");
    let mut cov = [[0.0; 6]; 6];
    for i in 0..3 {
        cov[i][i] = 1e-12;
        cov[i + 3][i + 3] = 1e-16;
    }
    let input = write_orbit(&dir, 54746.0, IMPACTOR, Origin::SUN, cov);
    let out = dir.join("out");
    let r = propagate(&input, &out, "54746.5", "first-order");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        r.status.success(),
        "a refused row is not a failed run\n{stderr}"
    );
    let file = std::fs::read_to_string(out.join("row_refusals.json")).expect("row_refusals.json");
    assert!(
        file.contains("\"refusal\": \"past_nominal_impact\""),
        "{file}"
    );
    assert!(file.contains("\"orbit_id\": \"o\""), "{file}");
    assert!(file.contains("\"body\""), "{file}");
    assert!(
        stderr.contains("past_nominal_impact") || stderr.contains("impact"),
        "the refusal is printed to stderr\n{stderr}"
    );
}

#[test]
fn a_run_that_refused_no_row_writes_the_empty_array() {
    let dir = tmp_dir("none");
    let mut cov = [[0.0; 6]; 6];
    cov[0][0] = 1.787_348_199_807_885_8e-10;
    cov[1][1] = 1.787_348_199_807_885_8e-10;
    cov[2][2] = 1.787_348_199_807_885_8e-10;
    cov[3][3] = 1e-20;
    cov[4][4] = 1e-20;
    cov[5][5] = 1e-20;
    let input = write_orbit(
        &dir,
        60009.0,
        [
            -1.732_644_982_091_981_2e-2,
            4.084_570_525_495_288e-5,
            -1.770_878_052_013_975e-5,
            1.732_644_982_091_981_2e-2,
            0.0,
            0.0,
        ],
        Origin::EARTH,
        cov,
    );
    let out = dir.join("out");
    // A stale file from an earlier run must not survive this one.
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("row_refusals.json"), "[{\"stale\": true}]").unwrap();
    let r = propagate(&input, &out, "60010.0", "auto");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{stderr}");
    let file = std::fs::read_to_string(out.join("row_refusals.json")).expect("row_refusals.json");
    assert_eq!(file.trim().replace(char::is_whitespace, ""), "[]", "{file}");
}
