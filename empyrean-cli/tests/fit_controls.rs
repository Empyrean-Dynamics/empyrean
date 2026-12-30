//! Every weighting and rejection control of `empyrean determine`.
//!
//! The arc is the weights arc with three rows moved off the orbit (data rows
//! 12, 18 and 25 by 36, 7.2 and 2.9 arcsec of RA). Each case states one
//! control as options; its fit is read back from the written `residuals.csv`
//! and `fit_summary.csv`, digested as the C ABI test `controls_parity` digests
//! it (which proves each equal core's, computed live there), and compared with
//! the digest pinned there. The Rust wrapper and Python pin the same digests.
//!
//! The station rules (a sigma, a scope and a scale for one station) are a
//! table, not a flag: each case that states one writes it as a row of a
//! `--station-rules` file (`@name` in an option stands for that file), and
//! the fit it gives is the digest of the same rule given through the Rust
//! wrapper.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `(case, options)`: one control per case, named as the C ABI test names it.
const CASES: [(&str, &[&str]); 19] = [
    ("default", &[]),
    ("nightly_off", &["--no-nightly"]),
    ("nightly_full_batch", &["--nightly-scheme", "full-batch"]),
    (
        "nightly_gap",
        &[
            "--nightly-gap-days",
            "0.0005",
            "--nightly-scope",
            "every-row",
        ],
    ),
    ("sigma_scope_every_row", &["--station-rules", "@every_row"]),
    (
        "sigma_scope_stated_only",
        &["--station-rules", "@stated_only"],
    ),
    ("rule_without_sigma", &["--station-rules", "@no_sigma"]),
    (
        "sigma_policy_replace",
        &["--weighting", "vfcc2017", "--sigma-policy", "replace"],
    ),
    (
        "sigma_policy_default_only",
        &["--weighting", "vfcc2017", "--sigma-policy", "default-only"],
    ),
    (
        "student_t_blunder_expected",
        &[
            "--error-law",
            "student-t",
            "--error-law-nu",
            "4",
            "--covariance-information",
            "expected",
            "--rejection",
            "blunder",
        ],
    ),
    (
        "rejection_cmc2003",
        &[
            "--rejection",
            "cmc2003",
            "--chi2-rej",
            "200",
            "--chi2-rec",
            "100",
        ],
    ),
    ("rejection_blunder", &["--rejection", "blunder"]),
    (
        "rejection_adaptive_worst_first",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "worst-first",
        ],
    ),
    (
        "rejection_adaptive_simultaneous",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "simultaneous",
        ],
    ),
    (
        "rejection_swamped_engine",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
        ],
    ),
    (
        "rejection_swamped_worst_first",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "worst-first",
        ],
    ),
    (
        "rejection_cap_one_row",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--max-rejected-rows",
            "1",
        ],
    ),
    ("rejection_off", &["--rejection", "off"]),
    ("convergence_statistical", &["--convergence-tol", "1e-5"]),
];

/// The rule files the cases name with `@`: the same rules the Rust wrapper's
/// test states as `WeightingLayer::ObservatoryRule` values.
const RULE_FILES: [(&str, &str); 6] = [
    (
        "every_row",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,every_row\n",
    ),
    (
        "stated_only",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,stated_only\n",
    ),
    ("no_sigma", "obs_code,scale\n274,2.0\n"),
    ("bad_column", "obs_code,sigma\n274,0.5\n"),
    ("half_sigma", "obs_code,sigma_ra_arcsec\n274,0.5\n"),
    (
        "bad_scope",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,all\n",
    ),
];

/// The digest of each control's fit, in the order of [`CASES`]. The C ABI test
/// proves each equal to core's.
const PINNED: [u64; 19] = [
    0x8e4706effa85514d, // default
    0x6bd5f6052aaa0fa7, // nightly_off
    0x12a9e4058648cb14, // nightly_full_batch
    0x6bd5f6052aaa0fa7, // nightly_gap
    0x5d11426b34f00816, // sigma_scope_every_row
    0xfdfc92492bcd6897, // sigma_scope_stated_only
    0x1091329221e266a8, // rule_without_sigma
    0x9e9d6df26300db7b, // sigma_policy_replace
    0xf3743e6d7adbf735, // sigma_policy_default_only
    0x1a0c22b9b74813aa, // student_t_blunder_expected
    0xa6c78a8838ae7082, // rejection_cmc2003
    0xd0ccba65269ae1e1, // rejection_blunder
    0xd656f7fd7363347f, // rejection_adaptive_worst_first
    0x680d776357b86aec, // rejection_adaptive_simultaneous
    0x787b236cf1c97dc6, // rejection_swamped_engine
    0x95ea52922c4cd977, // rejection_swamped_worst_first
    0xff2145d3967f6c82, // rejection_cap_one_row
    0x9cfde816de402fa2, // rejection_off
    0xac3e0b9aa5bd2df4, // convergence_statistical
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

fn run_cli(args: &[String]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn outlier_arc(swamped: bool) -> String {
    let mut moves: Vec<(usize, f64)> = vec![(12, 0.01), (18, 0.002), (25, 0.0008)];
    if swamped {
        // Ten consecutive rows of one night by 10.8 arcsec of RA, a block the
        // worst-first removal cannot clear one row at a time.
        moves.extend((14..=24).filter(|r| *r != 18).map(|r| (r, 0.003)));
    }
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let text = std::fs::read_to_string(path).expect("read the weights arc");
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            let Some(row) = i.checked_sub(2) else {
                return line.to_string();
            };
            let mut cols: Vec<String> = line.split('|').map(str::to_string).collect();
            if let Some((_, d)) = moves.iter().find(|(r, _)| *r == row) {
                let ra: f64 = cols[9].parse().expect("an RA in degrees");
                cols[9] = format!("{:.5}", ra + d);
            }
            // Four rows state a sigma of 3 arcsec (rmsRA, rmsDec), above what
            // the preset gives them, so that the sigma policy has a stated
            // value to keep, floor or replace.
            if (3..=6).contains(&row) {
                cols[11] = "3.0".to_string();
                cols[12] = "3.0".to_string();
            }
            cols.join("|")
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn fnv(values: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The rows of a CSV as `column name -> value` maps.
fn read_csv(path: &Path) -> Vec<std::collections::HashMap<String, String>> {
    let csv = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = csv.lines();
    let header: Vec<String> = lines
        .next()
        .expect("a header")
        .split(',')
        .map(str::to_string)
        .collect();
    lines
        .map(|l| {
            // The warnings column may hold quoted commas; the columns read
            // here come before it or are numeric, so split on a quote-aware
            // scan.
            let mut cells: Vec<String> = Vec::new();
            let mut cur = String::new();
            let mut quoted = false;
            for ch in l.chars() {
                match ch {
                    '"' => quoted = !quoted,
                    ',' if !quoted => cells.push(std::mem::take(&mut cur)),
                    c => cur.push(c),
                }
            }
            cells.push(cur);
            header.iter().cloned().zip(cells).collect()
        })
        .collect()
}

fn digest_of(dir: &Path) -> (u64, usize, usize) {
    let rows = read_csv(&dir.join("residuals.csv"));
    let summary = read_csv(&dir.join("fit_summary.csv"));
    assert_eq!(summary.len(), 1, "one object");
    let s = &summary[0];
    let f = |r: &std::collections::HashMap<String, String>, k: &str| -> u64 {
        r[k].parse::<f64>()
            .unwrap_or_else(|_| panic!("{k}: {:?}", r[k]))
            .to_bits()
    };
    let mut v: Vec<u64> = Vec::new();
    for r in &rows {
        v.push(f(r, "sigma_ra_used_arcsec"));
        v.push(f(r, "sigma_dec_used_arcsec"));
        v.push(f(r, "sigma_scale_applied"));
        v.push(u64::from(r["selected"] == "true"));
    }
    v.push(f(s, "rms_ra_arcsec"));
    v.push(f(s, "rms_dec_arcsec"));
    v.push(f(s, "reduced_chi2"));
    let kept: usize = s["n_selected"].parse().unwrap();
    v.push(kept as u64);
    // The delivered orbit and the diagonal of its covariance.
    let orbits = read_csv(&dir.join("fitted_orbits.csv"));
    assert_eq!(orbits.len(), 1, "one orbit");
    for k in ["x", "y", "z", "vx", "vy", "vz"] {
        v.push(f(&orbits[0], k));
    }
    for k in [
        "covt_00", "covt_11", "covt_22", "covt_33", "covt_44", "covt_55",
    ] {
        v.push(f(&orbits[0], k));
    }
    let (kind, enabled) = match s["rejection"].as_str() {
        "adaptive" => (0u64, 1u64),
        "cmc2003" => (1, 1),
        "blunder" => (2, 1),
        "off" => (0, 0),
        other => panic!("rejection {other:?}"),
    };
    v.push(kind);
    v.push(enabled);
    let cap = s["warnings"]
        .matches("stopped at the cap on rows removed")
        .count();
    v.push(cap as u64);
    (fnv(&v), kept, cap)
}

#[test]
fn every_control_reaches_the_fit_as_core_has_it() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let root = std::env::temp_dir().join(format!("empyrean-fit-controls-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let psv = root.join("arc.psv");
    std::fs::write(&psv, outlier_arc(false)).unwrap();
    let swamped_psv = root.join("swamped_arc.psv");
    std::fs::write(&swamped_psv, outlier_arc(true)).unwrap();
    let print = std::env::var("EMPYREAN_PRINT_DIGESTS").is_ok();
    for ((name, options), pinned) in CASES.into_iter().zip(PINNED) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut args: Vec<String> = vec![
            "--data-dir".into(),
            data_dir.display().to_string(),
            "determine".into(),
            if name.starts_with("rejection_swamped") {
                swamped_psv.display().to_string()
            } else {
                psv.display().to_string()
            },
            "--out-dir".into(),
            dir.display().to_string(),
            "--format".into(),
            "csv".into(),
        ];
        for opt in options {
            match opt.strip_prefix('@') {
                Some(file) => {
                    let text = RULE_FILES.iter().find(|(n, _)| *n == file).unwrap().1;
                    let path = root.join(format!("{file}.csv"));
                    std::fs::write(&path, text).unwrap();
                    args.push(path.display().to_string());
                }
                None => args.push(opt.to_string()),
            }
        }
        let out = run_cli(&args);
        assert!(
            out.status.success(),
            "{name}: determine failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        // The printout states what the fit was weighted and rejected with.
        let stderr = String::from_utf8_lossy(&out.stderr);
        let rejection = match name {
            "rejection_off" => "rejection off",
            "rejection_blunder" | "student_t_blunder_expected" => "rejection blunder",
            "rejection_cmc2003" => "rejection cmc2003",
            _ => "rejection adaptive",
        };
        assert!(
            stderr.contains(rejection),
            "{name}: {rejection:?} not printed:\n{stderr}"
        );
        if name == "default" {
            assert!(
                stderr
                    .contains("weights empyrean (sigma policy floor), nightly layer vfcc2017 law"),
                "the weighting used is not printed:\n{stderr}"
            );
        }
        if name == "nightly_off" {
            assert!(stderr.contains("nightly layer none"), "{stderr}");
        }
        let (got, kept, cap) = digest_of(&dir);
        if print {
            eprintln!("DIGEST {name} {got:#018x} kept={kept} cap_warnings={cap}");
        }
        assert_eq!(got, pinned, "{name}: the fit differs from core's");
    }
}

/// An option that does not apply to the chosen method is refused by name,
/// before any fit is made.
#[test]
fn an_option_that_does_not_apply_is_refused_by_name() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let root = std::env::temp_dir().join(format!("empyrean-fit-refusals-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let psv = root.join("arc.psv");
    std::fs::write(&psv, outlier_arc(false)).unwrap();
    let cases: [(&[&str], &str); 13] = [
        (
            &["--station-rules", "@bad_column"],
            "unknown column \"sigma\"",
        ),
        (&["--station-rules", "@half_sigma"], "sigma_dec_arcsec"),
        (&["--station-rules", "@bad_scope"], "column sigma_scope"),
        (
            &["--solve-for", "state-only", "--escalation-min-obs", "10"],
            "--escalation-min-obs",
        ),
        (&["--station-bias-min-obs", "3"], "--station-bias-min-obs"),
        (&["--photometry-huber-k", "1"], "--photometry-huber-k"),
        (&["--convergence-tol", "0"], "--convergence-tol"),
        (&["--rejection-lambda", "inf"], "rejection.lambda"),
        (
            &["--rejection", "cmc2003", "--chi2-base", "9"],
            "--chi2-base",
        ),
        (
            &["--rejection", "off", "--max-rejected-rows", "2"],
            "--max-rejected-rows",
        ),
        (&["--error-law-nu", "4"], "--error-law-nu"),
        (&["--no-nightly", "--nightly-gap-days", "1"], "--no-nightly"),
        (&["--default-sigma-arcsec", "2"], "--default-sigma-arcsec"),
    ];
    for (options, needle) in cases {
        let mut args: Vec<String> = vec![
            "--data-dir".into(),
            data_dir.display().to_string(),
            "determine".into(),
            psv.display().to_string(),
            "--out-dir".into(),
            root.display().to_string(),
            "--format".into(),
            "csv".into(),
        ];
        for opt in options {
            match opt.strip_prefix('@') {
                Some(file) => {
                    let text = RULE_FILES.iter().find(|(n, _)| *n == file).unwrap().1;
                    let path = root.join(format!("{file}.csv"));
                    std::fs::write(&path, text).unwrap();
                    args.push(path.display().to_string());
                }
                None => args.push(opt.to_string()),
            }
        }
        let out = run_cli(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{needle}: refused");
        assert!(stderr.contains(needle), "{needle} not named in:\n{stderr}");
    }
}
