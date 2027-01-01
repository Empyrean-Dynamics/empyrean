//! `empyrean ephemeris --scale ut` builds the observer from the UT stamp.
//!
//! The ephemeris at a UT stamp is the ephemeris at the TDB instant the stamp's
//! conversion defines, computed here through the wrapper, so the two runs agree
//! row for row. A stamp that does not fit its scale is refused by name.
//!
//! Needs the registered data (`EMPYREAN_DATA_DIR`) and a `libempyrean` matching
//! this source tree. A missing one fails the test.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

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
        "empyrean_cli_ephemeris_scale_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn write_orbit(dir: &Path, epoch: f64) -> PathBuf {
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(epoch),
        [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::ICRF,
        Origin::SUN,
    );
    let orbit = Orbit::new(state).with_orbit_id("o").with_object_id("o");
    let batch = OrbitBatch::new(vec![orbit], vec!["o".into()], vec![Some("o".into())]).unwrap();
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

fn ephemeris(input: &Path, out: &Path, epoch: &str, scale: &str) -> Output {
    run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "ephemeris",
        "--input",
        &input.display().to_string(),
        "--observers",
        "W84",
        "--epoch",
        epoch,
        "--scale",
        scale,
        "--out-dir",
        &out.display().to_string(),
        "--format",
        "json",
    ])
}

#[test]
fn a_ut_stamp_is_the_observer_the_stamp_defines() {
    let dir = tmp_dir("ut");
    let input = write_orbit(&dir, 35000.0);
    // The TDB instant core's conversion of the UT stamp defines.
    let ctx = empyrean::Context::from_data_dir(Some(&data_dir())).expect("context");
    let rows = ctx
        .get_observers_at(
            &["W84"],
            &[empyrean::ObserverEpoch::Ut(35000.25)],
            Frame::ICRF,
            Origin::SSB,
        )
        .expect("observer at the stamp");
    let tdb = rows[0].epoch.mjd_tdb().expect("a TDB epoch");

    let by_ut = dir.join("by_ut");
    let r = ephemeris(&input, &by_ut, "35000.25", "ut");
    assert!(
        r.status.success(),
        "--scale ut failed\n{}",
        String::from_utf8_lossy(&r.stderr)
    );
    let by_tdb = dir.join("by_tdb");
    let r = ephemeris(&input, &by_tdb, &format!("{tdb:?}"), "tdb");
    assert!(
        r.status.success(),
        "--scale tdb failed\n{}",
        String::from_utf8_lossy(&r.stderr)
    );
    let a = std::fs::read_to_string(by_ut.join("ephemeris.json")).expect("ut file");
    let b = std::fs::read_to_string(by_tdb.join("ephemeris.json")).expect("tdb file");
    assert_eq!(a, b, "the UT stamp's ephemeris is the TDB instant's");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_stamp_that_does_not_fit_its_scale_is_refused_by_name() {
    let dir = tmp_dir("refuse");
    let input = write_orbit(&dir, 60000.0);
    for (epoch, scale, needle) in [
        ("60000.5", "ut", "UT stamp"),
        ("35000.5", "utc", "before 1960-01-01"),
    ] {
        let out = dir.join(format!("out_{scale}"));
        let r = ephemeris(&input, &out, epoch, scale);
        let stderr = String::from_utf8_lossy(&r.stderr);
        assert!(
            !r.status.success(),
            "{scale} {epoch} must be refused\n{stderr}"
        );
        assert!(
            stderr.contains(needle),
            "the refusal names the stamp\n{stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
