//! `empyrean determine` weights a default fit's rows as core does: the same
//! arc, the same table as the C ABI test `weights_parity` (which proves each
//! value equal to core's own), read back from the written `residuals.csv`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `(sigma_ra_used bits, sigma_dec_used bits, source (0 = stated, 1 = preset), scale
/// bits, type reading (1 = unknown read as photographic, 0 = none))` per row.
const WEIGHTS: [(u64, u64, u8, u64, u8); 38] = [
    (
        0x400400000000157b,
        0x40040000000006cb,
        1,
        0x3ff0000000000000,
        1,
    ),
    (
        0x4004000000001584,
        0x40040000000006cb,
        1,
        0x3ff0000000000000,
        1,
    ),
    (
        0x3ff3988e14097926,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e14097949,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e1409796a,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e1409798e,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e140979af,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e140979d1,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ffbb67ae85890f6,
        0x3ffbb67ae8585fac,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589100,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589109,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589114,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858911d,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589126,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589130,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858913b,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589144,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858914e,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589157,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589162,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589726,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589733,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589741,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858974d,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589759,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589765,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589772,
        0x3ffbb67ae8585f3d,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858977d,
        0x3ffbb67ae8585f3d,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589789,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589796,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae85897a3,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae85897af,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x4004000000001bf5,
        0x400400000000061a,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3f847ae162ce53f2,
        0x3f847ae14db6f014,
        0,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008bf4,
        0x3ff0000000001e80,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff8000000005c9b,
        0x3ff800000000149b,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008c26,
        0x3ff0000000001e7e,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008c53,
        0x3ff0000000001e7d,
        1,
        0x3ff0000000000000,
        0,
    ),
];

fn resolve_data_dir() -> Option<PathBuf> {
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
fn a_default_fit_weights_each_row_as_core_does() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let arc =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let dir = std::env::temp_dir().join(format!("empyrean-default-weights-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = run_cli(&[
        "--data-dir",
        &data_dir.display().to_string(),
        "determine",
        &arc.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
    ]);
    assert!(
        out.status.success(),
        "determine failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let csv = std::fs::read_to_string(dir.join("residuals.csv")).expect("residuals.csv");
    let mut lines = csv.lines();
    let header: Vec<&str> = lines.next().expect("a header").split(',').collect();
    let col = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("residuals.csv has no {name} column"))
    };
    let (c_ra, c_dec, c_src, c_scale, c_read) = (
        col("sigma_ra_used_arcsec"),
        col("sigma_dec_used_arcsec"),
        col("sigma_source"),
        col("sigma_scale_applied"),
        col("type_reading"),
    );
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), WEIGHTS.len());
    for (i, (r, w)) in rows.iter().zip(WEIGHTS.iter()).enumerate() {
        let source = match r[c_src] {
            "reported" => 0u8,
            "preset" => 1,
            other => panic!("row {i}: source {other}"),
        };
        let reading = match r[c_read] {
            "" => 0u8,
            "unk_as_photographic" => 1,
            other => panic!("row {i}: reading {other}"),
        };
        let got = (
            r[c_ra].parse::<f64>().unwrap().to_bits(),
            r[c_dec].parse::<f64>().unwrap().to_bits(),
            source,
            r[c_scale].parse::<f64>().unwrap().to_bits(),
            reading,
        );
        assert_eq!(got, *w, "row {i} weight differs");
    }
}

/// A row of a type the paper lacks is refused by name on the CLI: the printout
/// names the row, its observation id, its station and its mode.
#[test]
fn a_row_of_unknown_type_is_refused_with_its_fields() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let arc =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let text = std::fs::read_to_string(arc).expect("read the arc");
    let rewritten: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(i, line)| {
            if i < 2 {
                return line.to_string();
            }
            let mut cols: Vec<&str> = line.split('|').collect();
            cols[5] = "BOGUS";
            cols.join("|")
        })
        .collect();
    let dir = std::env::temp_dir().join(format!("empyrean-bogus-mode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let psv = dir.join("arc.psv");
    std::fs::write(&psv, rewritten.join("\n") + "\n").unwrap();
    let out = run_cli(&[
        "--data-dir",
        &data_dir.display().to_string(),
        "determine",
        &psv.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "no object is delivered");
    for needle in [
        "type_not_in_paper",
        "row=0",
        "obs_id=SYNWEIGHTS000000000000001",
        "obs_code=006",
        "mode=BOGUS",
    ] {
        assert!(stderr.contains(needle), "stderr lacks {needle}:\n{stderr}");
    }
}
