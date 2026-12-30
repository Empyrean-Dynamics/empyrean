//! `empyrean propagate --tagged-covariance` names the reason an orbit has no
//! tagged covariance when the propagation failed that orbit, instead of
//! printing the answer of the orbit beside it or an index error.
//!
//! The failed orbit sits at an epoch outside every kernel (year 2956), so the
//! refusal is deterministic and offline. Needs the registered kernel set
//! (`EMPYREAN_DATA_DIR`) and a `libempyrean` next to the binary; it fails,
//! loudly, without them.

mod common;

use common::*;
use empyrean::{CoordinateState, Epoch, Frame, Orbit, Origin};

fn orbit(id: &str, epoch_mjd: f64, x: f64) -> Orbit {
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-12 } else { 1e-18 };
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(epoch_mjd),
        [x, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::EclipticJ2000,
        Origin::SUN,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id)
}

#[test]
fn the_tagged_covariance_table_names_the_orbit_the_propagation_failed() {
    let dir = tmp_dir("failed_orbit_cov");
    let input = write_orbits(
        &dir,
        vec![
            orbit("GOOD-0", 59000.0, 1.0),
            orbit("FAIL-1", 400_000.0, 1.0),
            orbit("GOOD-2", 59000.0, 1.2),
        ],
    );
    let out = dir.join("out");
    let o = run_cli(&[
        "propagate",
        "--input",
        &s(&input),
        "--epoch",
        "59005.0",
        "--scale",
        "tdb",
        "--uncertainty-method",
        "first-order",
        "--tagged-covariance",
        "--out-dir",
        &s(&out),
        "--format",
        "json",
    ]);
    let e = stderr(&o);
    let line = e
        .lines()
        .find(|l| l.contains("no tagged covariance available"))
        .unwrap_or_else(|| panic!("the failed orbit's section is missing:\n{e}"));
    assert!(
        line.contains("FAIL-1") && line.contains("index 1") && line.contains("not propagated"),
        "the failed orbit's line names it and says why: {line}"
    );
    assert_eq!(
        e.matches("no tagged covariance available").count(),
        1,
        "only the failed orbit lacks one:\n{e}"
    );
    assert!(
        e.contains("GOOD-0") && e.contains("GOOD-2"),
        "the others are listed:\n{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
