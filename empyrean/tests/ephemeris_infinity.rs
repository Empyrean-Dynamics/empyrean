//! An infinity in an ephemeris row is written as an infinity in parquet and
//! CSV and refused by name in JSON, which cannot hold one.
//!
//! The row comes from a real ephemeris of an orbit with a stated magnitude
//! model; one of its columns is then set to an infinity, as a caller with an
//! unbounded quantity would.

use empyrean::{
    Context, CoordinateState, EphemerisConfig, Epoch, Frame, Observer, Orbit, Origin,
    PhaseFunction, write_ephemeris_csv, write_ephemeris_json, write_ephemeris_parquet,
};
use std::path::PathBuf;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR").map(PathBuf::from).ok();
    Context::from_data_dir(dir.as_deref()).expect("a context needs the registered data directory")
}

fn observers(ctx: &Context) -> Vec<Observer> {
    ctx.get_observers(
        &["500"],
        &[Epoch::from_mjd_tdb(61030.5)],
        Frame::ICRF,
        Origin::SSB,
    )
    .expect("geocenter observer state")
}

#[test]
fn an_infinity_is_written_as_one_or_refused_by_name() {
    let ctx = context();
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
        Origin::Sun,
    );
    let orbit =
        Orbit::new(state)
            .with_orbit_id("INF1")
            .with_photometry(PhaseFunction::HG, 19.7, 0.15, 0.0);
    let mut entries = ctx
        .generate_ephemeris(&[orbit], &observers(&ctx), &EphemerisConfig::default())
        .expect("an ephemeris")
        .entries;
    entries[0].mag = f64::INFINITY;
    entries[0].elongation_deg = f64::NEG_INFINITY;

    let dir = std::env::temp_dir().join(format!("empyrean-eph-inf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_ephemeris_parquet(dir.join("e.parquet"), &entries).expect("parquet holds an infinity");
    write_ephemeris_csv(dir.join("e.csv"), &entries).expect("csv holds an infinity");
    let csv = std::fs::read_to_string(dir.join("e.csv")).unwrap();
    let header: Vec<&str> = csv.lines().next().unwrap().split(',').collect();
    let row: Vec<&str> = csv.lines().nth(1).unwrap().split(',').collect();
    let at = |n: &str| header.iter().position(|h| *h == n).unwrap();
    assert_eq!(row[at("mag")], "inf");
    assert_eq!(row[at("elongation_deg")], "-inf");

    let e = write_ephemeris_json(dir.join("e.json"), &entries)
        .expect_err("JSON cannot hold an infinity")
        .to_string();
    assert!(
        e.contains("INF1") && e.contains("column elongation_deg") && e.contains("infinity"),
        "{e}"
    );
    assert!(!dir.join("e.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
