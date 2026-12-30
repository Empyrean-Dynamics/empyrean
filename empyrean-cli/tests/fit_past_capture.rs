//! A fit transported past a real possible destruction (an encounter that may
//! have destroyed the object), through the command line: a captured object (a
//! geocentre ellipse, perigee 100 km above the surface, apogee 100,000 km)
//! observed six times over 2.4 hours about its apogee from three stations in
//! turn, fitted state only at first order and asked for 2.5 days on, past two
//! perigees (one capture, one encounter).
//!
//! The command line starts from its own initial orbit determination, so its
//! numbers differ from the wrapper's in the sixth digit; the file says both
//! the best estimate and the bound and the screen says both, and "not
//! measured" would be `null`, never zero.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const ARC: &str = concat!(
    "# version=2022\n",
    "permID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec\n",
    "captured|CCD|F51|2025-11-20T22:46:50.817134078Z|175.041846597|-1.322432365|0.3|0.3\n",
    "captured|CCD|G96|2025-11-20T23:15:38.817133801Z|176.335297183|-1.897498394|0.3|0.3\n",
    "captured|CCD|I41|2025-11-20T23:44:26.817133524Z|177.067446486|-1.942468774|0.3|0.3\n",
    "captured|CCD|F51|2025-11-21T00:13:14.817133248Z|176.923426341|-1.288625664|0.3|0.3\n",
    "captured|CCD|G96|2025-11-21T00:42:02.817132343Z|179.074672904|-1.870111263|0.3|0.3\n",
    "captured|CCD|I41|2025-11-21T01:10:50.817132695Z|179.801044610|-1.920810640|0.3|0.3\n",
);

fn resolve_data_dir() -> PathBuf {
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
        .expect("cannot run: no data dir with de440.bsp")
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

#[test]
fn a_fit_past_a_captured_objects_perigees_states_both_probabilities() {
    let dir =
        std::env::temp_dir().join(format!("empyrean-fit-past-capture-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let arc = dir.join("arc.psv");
    std::fs::write(&arc, ARC).unwrap();
    let out = run_cli(&[
        "--data-dir",
        &resolve_data_dir().display().to_string(),
        "determine",
        &arc.display().to_string(),
        "--solve-for",
        "state-only",
        "--output-epoch-mjd",
        "61002.5",
        "--output-epoch-scale",
        "tdb",
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(
        stderr.contains("the Earth encounter at MJD TDB")
            && stderr.contains("destroyed the object with probability 0.1186 (at most 0.1219)"),
        "the screen says the best estimate and the bound\n{stderr}"
    );
    let mut rdr = csv::Reader::from_path(dir.join("fit_summary.csv")).unwrap();
    let header: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
    let row = rdr.records().next().unwrap().unwrap();
    let col = |name: &str| {
        let i = header.iter().position(|h| h == name).expect(name);
        row[i].to_string()
    };
    assert_eq!(col("delivery"), "transported");
    assert_eq!(col("destruction_bodies"), "[\"Earth\"]");
    let one = |name: &str| -> f64 {
        col(name)
            .trim_matches(|c| c == '[' || c == ']')
            .parse()
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    for (got, want) in [
        (one("destruction_epochs_mjd_tdb"), 61000.70750232361),
        (one("destruction_probabilities"), 0.11862395767114697),
        (one("destruction_probabilities_upper"), 0.12192686447049794),
    ] {
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{got} against {want}"
        );
    }
    assert!(one("destruction_probabilities") < one("destruction_probabilities_upper"));
    let _ = std::fs::remove_dir_all(&dir);
}
