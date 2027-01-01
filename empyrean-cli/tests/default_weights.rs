//! `empyrean determine` weights a default fit's rows as core does: the same
//! arc, the same table as the C ABI test `weights_parity` (which proves each
//! value equal to core's own), read back from the written `residuals.csv`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `(sigma_ra_used, sigma_dec_used, source (0 = stated, 1 = preset), scale,
/// type reading (1 = unknown read as photographic, 0 = none))` per row.
const WEIGHTS: [(f64, f64, u8, f64, u8); 38] = [
    (2.500000000002442, 2.5000000000007723, 1, 1.0, 1),
    (2.500000000002446, 2.5000000000007723, 1, 1.0, 1),
    (
        1.2247448713965894,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.2247448713965972,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.2247448713966045,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.2247448713966125,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.2247448713966198,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.2247448713966274,
        1.2247448713931648,
        1,
        1.224744871391589,
        0,
    ),
    (
        1.7320508075727594,
        1.7320508075699577,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727616,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727636,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807572766,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807572768,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.73205080757277,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727723,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727747,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727767,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807572779,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807572781,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075727834,
        1.7320508075699574,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731111,
        1.7320508075699335,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807573114,
        1.7320508075699335,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731171,
        1.7320508075699335,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731198,
        1.7320508075699332,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731225,
        1.7320508075699332,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731251,
        1.7320508075699332,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807573128,
        1.732050807569933,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731305,
        1.732050807569933,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731331,
        1.7320508075699328,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807573136,
        1.7320508075699328,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.732050807573139,
        1.7320508075699328,
        1,
        1.7320508075688772,
        0,
    ),
    (
        1.7320508075731416,
        1.7320508075699328,
        1,
        1.7320508075688772,
        0,
    ),
    (2.5000000000031783, 2.5000000000006937, 1, 1.0, 0),
    (0.010000000789469585, 0.010000000175629999, 0, 1.0, 0),
    (1.0000000000079554, 1.0000000000017337, 1, 1.0, 0),
    (1.500000000005264, 1.5000000000011713, 1, 1.0, 0),
    (1.0000000000079665, 1.0000000000017333, 1, 1.0, 0),
    (1.0000000000079765, 1.000000000001733, 1, 1.0, 0),
];

/// How far a weight may sit from the recorded one, relative: another processor
/// or math library rounds the last digits differently.
const BAND: f64 = 1e-9;

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() <= BAND * want.abs()
}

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
            r[c_ra].parse::<f64>().unwrap(),
            r[c_dec].parse::<f64>().unwrap(),
            source,
            r[c_scale].parse::<f64>().unwrap(),
            reading,
        );
        assert!(
            near(got.0, w.0)
                && near(got.1, w.1)
                && got.2 == w.2
                && near(got.3, w.3)
                && got.4 == w.4,
            "row {i} weight differs: {got:?}, recorded {w:?}"
        );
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
