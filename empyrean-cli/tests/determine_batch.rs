//! `empyrean determine` is batch-first (end-to-end).
//!
//! Runs the real `empyrean` binary against a **synthetic** two-object
//! ADES PSV and asserts the batch contract that the single-fit surface
//! used to violate: every input object gets a `fit_summary` row whether
//! or not it produced an orbit, the summary is written in BOTH parquet
//! and CSV, the exit code distinguishes "all delivered" from anything
//! else, and the output is a deterministic function of the observation
//! set rather than of the order its rows arrived in.
//!
//! The fixture is fabricated, not a catalog object: two short tracklets
//! that the pipeline cannot fit. That is deliberate: the property under
//! test is that a failed object is *reported*, and a failure needs no
//! real astrometry to produce. A converging multi-object fit belongs to
//! the validation catalog, not to a unit fixture.
//!
//! Needs kernels (`EMPYREAN_DATA_DIR` or `~/.empyrean/data`) and a
//! `libempyrean` matching this source tree. Either missing => skip.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Resolve a data dir that actually exists: `EMPYREAN_DATA_DIR` (CI) else
/// `~/.empyrean/data` (local). `None` => skip.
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

/// The engine dylib must both load and match this build. `version`
/// exercises the load path without needing kernels, so a stale or absent
/// libempyrean shows up here as a skip rather than as a spurious
/// assertion failure downstream.
fn engine_loads() -> bool {
    run_cli(&["version"]).status.success()
}

/// Two synthetic objects, two rows each. `interleaved` decides whether
/// the rows arrive grouped by object or alternating between them; the
/// outputs must not be able to tell the difference.
///
/// Two rows is below the three IOD needs, so each object fails cleanly
/// and identically. That is the point: the assertions are about a failed
/// object being *reported*, and a deliberate short arc produces that
/// without fabricating sky positions whose geometry the engine would
/// have to take seriously.
fn two_object_psv(interleaved: bool) -> String {
    let header =
        "# version=2022\npermID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n";
    let row = |obj: &str, hour: u32, ra: f64, dec: f64| {
        format!("|{obj}||CCD|703|2024-01-10T{hour:02}:00:00.000Z|{ra:.6}|{dec:.6}|0.5|0.5|Gaia2\n")
    };
    let a = [
        row("SYNTH01", 8, 120.0, 15.0),
        row("SYNTH01", 9, 120.01, 15.004),
    ];
    let b = [
        row("SYNTH02", 8, 200.0, -8.0),
        row("SYNTH02", 9, 200.02, -8.006),
    ];

    let mut out = String::from(header);
    if interleaved {
        for (ra, rb) in a.iter().zip(b.iter()) {
            out.push_str(ra);
            out.push_str(rb);
        }
    } else {
        for r in a.iter().chain(b.iter()) {
            out.push_str(r);
        }
    }
    out
}

fn determine_into(dir: &Path, psv: &str, data_dir: &Path) -> Output {
    let psv_path = dir.join("obs.psv");
    std::fs::write(&psv_path, psv).expect("write synthetic PSV");
    run_cli(&[
        "--data-dir",
        &data_dir.display().to_string(),
        "determine",
        &psv_path.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
    ])
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "empyrean-determine-batch-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&d).expect("create temp dir");
    d
}

/// Every input object is accounted for: both appear in `fit_summary`,
/// which is written in both formats, and neither is silently dropped.
#[test]
fn every_input_object_gets_a_fit_summary_row_in_both_formats() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    if !engine_loads() {
        panic!("cannot run: libempyrean does not load for this build");
    }

    let dir = temp_dir("both-formats");
    let out = determine_into(&dir, &two_object_psv(false), &data_dir);
    let stderr = String::from_utf8_lossy(&out.stderr);

    // BOTH formats, always; the CSV is what makes the run readable at a
    // terminal without a parquet tool.
    let csv_path = dir.join("fit_summary.csv");
    let parquet_path = dir.join("fit_summary.parquet");
    assert!(
        csv_path.exists(),
        "fit_summary.csv must always be written\nstderr:\n{stderr}"
    );
    assert!(
        parquet_path.exists(),
        "fit_summary.parquet must always be written\nstderr:\n{stderr}"
    );

    let csv = std::fs::read_to_string(&csv_path).expect("read fit_summary.csv");
    let data_rows: Vec<&str> = csv
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(
        data_rows.len(),
        2,
        "one row per INPUT object, delivered or not\n{csv}"
    );
    assert!(csv.contains("SYNTH01"), "first object must appear\n{csv}");
    assert!(csv.contains("SYNTH02"), "second object must appear\n{csv}");

    // The per-object table reaches the operator, and every object is on it.
    assert!(stderr.contains("SYNTH01"), "stderr table:\n{stderr}");
    assert!(stderr.contains("SYNTH02"), "stderr table:\n{stderr}");

    // fitted_orbits carries the delivered objects; residuals carry the
    // object_id column. Both files exist even when nothing delivered.
    assert!(dir.join("fitted_orbits.csv").exists(), "stderr:\n{stderr}");
    let residuals = std::fs::read_to_string(dir.join("residuals.csv")).expect("read residuals.csv");
    if let Some(header) = residuals.lines().next() {
        assert!(
            header.contains("object_id"),
            "residuals must carry an object_id column\n{residuals}"
        );
    }
    // (No object delivered here, so the file is empty. The column itself
    // is asserted against written rows in the wrapper's
    // `residual_object_id` integration test.)

    // The two-row arcs are below the IOD minimum, so both objects fail,
    // and each says so in its own row rather than vanishing.
    let statuses: Vec<&str> = data_rows
        .iter()
        .map(|r| r.split(',').nth(1).unwrap_or_default())
        .collect();
    assert_eq!(
        statuses,
        vec!["failed", "failed"],
        "both objects must be marked failed\n{csv}"
    );
    for row in &data_rows {
        assert!(
            row.contains("NaN"),
            "a failed object's measurements are NaN, never 0.0\n{row}"
        );
    }
    assert!(
        stderr.contains("produced no orbit"),
        "failures must be listed loudly at the end\nstderr:\n{stderr}"
    );

    // Exit code is the batch's verdict, never a bare success when
    // objects are missing from the orbit file.
    assert_eq!(
        out.status.code(),
        Some(4),
        "no object delivered => exit 4\nstderr:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The outputs describe the observation SET, not the order its rows
/// happened to arrive in: grouping the two objects' rows or interleaving
/// them must produce a byte-identical summary.
#[test]
fn output_is_independent_of_input_row_order() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    if !engine_loads() {
        panic!("cannot run: libempyrean does not load for this build");
    }

    let grouped_dir = temp_dir("grouped");
    let interleaved_dir = temp_dir("interleaved");
    determine_into(&grouped_dir, &two_object_psv(false), &data_dir);
    determine_into(&interleaved_dir, &two_object_psv(true), &data_dir);

    let grouped = std::fs::read_to_string(grouped_dir.join("fit_summary.csv"))
        .expect("read grouped fit_summary.csv");
    let interleaved = std::fs::read_to_string(interleaved_dir.join("fit_summary.csv"))
        .expect("read interleaved fit_summary.csv");
    assert_eq!(
        grouped, interleaved,
        "fit_summary must be a function of the observation set, not of row order"
    );

    std::fs::remove_dir_all(&grouped_dir).ok();
    std::fs::remove_dir_all(&interleaved_dir).ok();
}

/// Two attributable rows for one object, then one row carrying NO object
/// identifier (`permID` / `provID` / `trkSub` all empty) at index 2.
fn one_id_less_psv() -> String {
    let mut out = String::from(
        "# version=2022\npermID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n",
    );
    out.push_str("|SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n");
    out.push_str("|SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n");
    out.push_str("|||CCD|703|2024-01-10T10:00:00.000Z|130.000000|10.000000|0.5|0.5|Gaia2\n");
    out
}

/// scott #126 at the CLI: a batch carrying a row with no object identifier
/// aborts by name rather than silently skipping the row. The process exit
/// code is a plain input-error non-zero, never `0`, and never one of the
/// delivery-outcome codes (`3` some delivered / `4` none delivered), so a
/// batch abort cannot be mistaken for a delivery verdict. stderr names the
/// cause and the offending optical row index, and nothing is written
/// because the abort precedes every per-object result.
#[test]
fn an_id_less_row_aborts_the_batch_by_name() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    if !engine_loads() {
        panic!("cannot run: libempyrean does not load for this build");
    }

    let dir = temp_dir("id-less");
    let out = determine_into(&dir, &one_id_less_psv(), &data_dir);
    let stderr = String::from_utf8_lossy(&out.stderr);

    let code = out.status.code();
    assert_ne!(
        code,
        Some(0),
        "an id-less batch must not succeed\nstderr:\n{stderr}"
    );
    assert_ne!(
        code,
        Some(EXIT_SOME_DELIVERED),
        "a batch abort must not read as a delivery outcome\nstderr:\n{stderr}"
    );
    assert_ne!(
        code,
        Some(EXIT_NONE_DELIVERED),
        "a batch abort must not read as a delivery outcome\nstderr:\n{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "a batch abort is a plain input error (exit 1)\nstderr:\n{stderr}"
    );

    assert!(
        stderr.contains("no object identifier"),
        "the refusal must name the cause\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("optical rows: [2]"),
        "the refusal must name the offending optical row index\nstderr:\n{stderr}"
    );

    // The abort precedes every per-object result, so no summary is written.
    assert!(
        !dir.join("fit_summary.csv").exists(),
        "a batch abort writes no fit_summary\nstderr:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The determine command's delivery-outcome exit codes, mirrored from
/// `commands::determine` so the id-less abort can assert it collides with
/// neither. `3` = some objects delivered, `4` = none delivered.
const EXIT_SOME_DELIVERED: i32 = 3;
const EXIT_NONE_DELIVERED: i32 = 4;

/// `determine --uncertainty-method second-order` is refused by name. The OD
/// fit is first-order by construction; the gate fires before IOD, so the
/// short-arc fixture's failure is the method refusal (naming the method and
/// the entry point), not an IOD failure, and no object is delivered.
#[test]
fn second_order_uncertainty_method_is_refused_by_name() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    if !engine_loads() {
        panic!("cannot run: libempyrean does not load for this build");
    }

    let dir = temp_dir("uncertainty-second-order");
    let psv_path = dir.join("obs.psv");
    std::fs::write(&psv_path, two_object_psv(false)).expect("write synthetic PSV");
    let out = run_cli(&[
        "--data-dir",
        &data_dir.display().to_string(),
        "determine",
        &psv_path.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
        "--uncertainty-method",
        "second-order",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);

    assert_eq!(
        out.status.code(),
        Some(EXIT_NONE_DELIVERED),
        "a refused method delivers no orbit\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("SecondOrder"),
        "the refusal must name the method on stderr\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("determine"),
        "the refusal must name the entry point on stderr\nstderr:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// `determine --uncertainty-method auto` is honoured, never refused by name:
/// `Auto` resolves to the first-order fit on the OD seam. The synthetic short
/// arc still fails IOD, but that is the ordinary outcome: the uncertainty
/// gate does not fire, so the method-refusal message never appears.
#[test]
fn auto_uncertainty_method_is_accepted_not_refused() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    if !engine_loads() {
        panic!("cannot run: libempyrean does not load for this build");
    }

    let dir = temp_dir("uncertainty-auto");
    let psv_path = dir.join("obs.psv");
    std::fs::write(&psv_path, two_object_psv(false)).expect("write synthetic PSV");
    let out = run_cli(&[
        "--data-dir",
        &data_dir.display().to_string(),
        "determine",
        &psv_path.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        "csv",
        "--uncertainty-method",
        "auto",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);

    assert!(
        !stderr.contains("no honest implementation"),
        "auto must be honoured (resolved to first order), never refused by name\nstderr:\n{stderr}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The first run of `window` characters occurring at two positions of `text`.
fn repeated_run(text: &str, window: usize) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 * window {
        return None;
    }
    for i in 0..=chars.len() - window {
        let probe: String = chars[i..i + window].iter().collect();
        // A run inside a CSV row's repeated NaN/false cells is not prose.
        if probe.contains(',') || probe.chars().filter(|c| c.is_alphabetic()).count() < 12 {
            continue;
        }
        let rest: String = chars[i + 1..].iter().collect();
        if rest.contains(&probe) {
            return Some(probe);
        }
    }
    None
}

/// A failed object's message appears once in each place the CLI writes it:
/// the summary file, stderr and stdout. (A message that came back as
/// `failed:code_9(<msg>) <msg>` would fail here.)
#[test]
fn a_failed_object_message_is_stated_once_in_the_cli_output() {
    let data_dir =
        resolve_data_dir().expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    assert!(engine_loads(), "libempyrean must load for this build");
    let dir = temp_dir("message-once");
    let out = determine_into(&dir, &two_object_psv(false), &data_dir);
    let summary = std::fs::read_to_string(dir.join("fit_summary.csv")).expect("fit_summary.csv");
    assert!(
        summary.lines().count() > 2,
        "both failed objects are listed: {summary}"
    );
    // The header names columns that share a long prefix (`destruction_probabilities`
    // and `destruction_probabilities_upper`); only the rows hold a message.
    for line in summary.lines().skip(1) {
        assert_eq!(
            repeated_run(line, 24),
            None,
            "summary row repeats itself: {line}"
        );
    }
    for (name, text) in [
        ("stderr", String::from_utf8_lossy(&out.stderr).into_owned()),
        ("stdout", String::from_utf8_lossy(&out.stdout).into_owned()),
    ] {
        for line in text.lines() {
            assert_eq!(
                repeated_run(line, 24),
                None,
                "{name} line repeats itself: {line}"
            );
        }
    }
    // Positive control: the detector flags the repeated shape.
    assert!(
        repeated_run(
            "failed:code_9(the arc is too short to fit an orbit) the arc is too short to fit an orbit",
            24
        )
        .is_some()
    );
}
