//! `empyrean impacts` and `empyrean b-planes` refuse a failed orbit.
//!
//! An orbit the engine refuses or cannot fly has no events, so its missing
//! rows would read as no encounter. Both commands exit nonzero, write no
//! table, and name every failed orbit by the input file's `orbit_id`, never
//! the positional id the batch reached the engine under.
//!
//! The failed orbit is 7 Iris at MJD 61200 TDB, 61.8 km from SB441's own
//! Iris, declaring a covariance: under the default `SubstituteSPK` policy the
//! engine refuses it per orbit before anything propagates.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{CoordinateState, Epoch, Frame, Orbit, Origin};

/// 7 Iris, ICRF barycentric, MJD 61200.0 TDB.
const IRIS: [f64; 6] = [
    -2.697910721214458,
    0.05264595002583251,
    -0.2552675151382049,
    -0.001661172111518197,
    -0.0087881941251227,
    -0.00379894945463465,
];

/// Iris' state moved `dx` au, with a declared state covariance.
fn iris(id: &str, dx: f64) -> Orbit {
    let mut elements = IRIS;
    elements[0] += dx;
    let mut c = [[0.0; 6]; 6];
    for k in 0..3 {
        c[k][k] = 1e-12;
        c[k + 3][k + 3] = 1e-16;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61200.0),
        elements,
        Frame::ICRF,
        Origin::SSB,
    )
    .with_covariance(c);
    Orbit::new(state).with_orbit_id(id).with_object_id(id)
}

const COMMANDS: [(&str, &str); 2] = [
    ("impacts", "impact_probabilities"),
    ("b-planes", "b_planes"),
];

/// Run `command` over `orbits`, writing parquet into a fresh directory.
fn run(tag: &str, command: &str, orbits: Vec<Orbit>) -> (std::process::Output, std::path::PathBuf) {
    let dir = tmp_dir(&format!("irf_{tag}_{command}"));
    let input = write_orbits(&dir, orbits);
    let out = dir.join("out");
    let o = run_cli(&[
        command,
        "--input",
        &s(&input),
        "--end-epoch",
        "61230",
        "--scale",
        "tdb",
        "--out-dir",
        &s(&out),
        "--format",
        "parquet",
        "--uncertainty-method",
        "first-order",
    ]);
    (o, out)
}

#[test]
fn a_failed_orbit_exits_nonzero_naming_the_input_files_id() {
    for (command, table) in COMMANDS {
        let (o, out) = run("one", command, vec![iris("7 Iris", 0.0)]);
        let text = stderr(&o);
        assert!(!o.status.success(), "{command} must refuse:\n{text}");
        assert!(text.contains("\"7 Iris\""), "{text}");
        assert!(
            text.contains("EphemerisOverlapCovarianceUntransportable"),
            "{text}"
        );
        assert!(!text.contains("orbit_0"), "no positional id:\n{text}");
        assert!(
            !out.join(format!("{table}.parquet")).exists(),
            "no table is written"
        );
    }
}

#[test]
fn a_batch_of_a_good_and_a_failed_orbit_names_only_the_failed_one() {
    for (command, table) in COMMANDS {
        let (o, out) = run(
            "two",
            command,
            vec![iris("near Iris", 0.05), iris("7 Iris", 0.0)],
        );
        let text = stderr(&o);
        assert!(!o.status.success(), "{command} must refuse:\n{text}");
        assert!(text.contains("did not deliver 1 of 2 orbits"), "{text}");
        assert!(text.contains("\"7 Iris\""), "{text}");
        assert!(!text.contains("near Iris"), "{text}");
        assert!(!text.contains("orbit_1"), "no positional id:\n{text}");
        assert!(
            !out.join(format!("{table}.parquet")).exists(),
            "no table is written"
        );
    }
}

#[test]
fn a_good_orbit_with_no_encounter_exits_zero_with_an_empty_table() {
    for (command, table) in COMMANDS {
        let (o, out) = run("good", command, vec![iris("near Iris", 0.05)]);
        ok(&o);
        assert_eq!(read_table(&out.join(format!("{table}.parquet"))).rows, 0);
    }
}
