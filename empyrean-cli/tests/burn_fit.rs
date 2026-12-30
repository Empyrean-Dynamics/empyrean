//! `empyrean determine` and `empyrean refine` fit a burn from `--thrust-arcs`,
//! write the solved record with `--thrust-output`, and give the library's own
//! numbers to the last bit; an orbit that solved a burn is refused, by name,
//! wherever it would be flown without its record.
//!
//! The craft is synthetic (`empyrean/tests/burn_scenario`): one zero-thrust arc
//! between two tracking arcs. The same craft is fitted from Rust, Python and C
//! (`empyrean/tests/burn_fit.rs`, `empyrean-py/tests/test_burn_fit.py`).
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

#[path = "../../empyrean/tests/burn_scenario/mod.rs"]
mod burn_scenario;
mod common;

use burn_scenario::*;
use common::*;
use empyrean::{Frame, OrbitBatch, ParamDisposition};
use serde_json::Value;

const FIT_FLAGS: [&str; 3] = ["--rejection", "off", "--no-debiasing"];

fn write_seed(dir: &std::path::Path, frame: Frame) -> std::path::PathBuf {
    let orbit = seed(frame, false, false);
    let batch = OrbitBatch::new(vec![orbit], vec!["BURN".into()], vec![Some("BURN".into())])
        .expect("batch");
    let path = dir.join("seed.json");
    empyrean::write_orbits_json(&path, &batch).expect("write the seed");
    path
}

fn frame_text(frame: Frame) -> &'static str {
    match frame {
        Frame::ICRF => "icrf",
        _ => "ecliptic_j2000",
    }
}

fn record_json(dir: &std::path::Path, frame: Frame) -> std::path::PathBuf {
    let path = dir.join("burns.json");
    std::fs::write(&path, burns_json(frame_text(frame))).expect("write the record");
    path
}

fn refine_cli(dir: &std::path::Path, frame: Frame) -> std::process::Output {
    let obs = fixture_path();
    run_cli(
        &[
            &[
                "refine",
                &s(&write_seed(dir, frame)),
                &s(&obs),
                "--thrust-arcs",
                &s(&record_json(dir, frame)),
                "--thrust-segments",
                "1",
                "--thrust-variance",
                "1e-10",
                "--thrust-output",
                &s(&dir.join("solved.json")),
                "--out-dir",
                &s(&dir.join("out")),
                "--format",
                "json",
            ][..],
            &FIT_FLAGS[..],
        ]
        .concat(),
    )
}

fn solved_corrections(path: &std::path::Path) -> Vec<f64> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("the record"))
        .expect("a JSON record");
    v["dv_corrections"][0]
        .as_array()
        .expect("one correction")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The command and the library solve one burn to the last bit, in either frame:
/// the corrections (the file `--thrust-output` writes), their frame, the joint
/// the fit returns (state, burn and their covariance) and the fitted state.
#[test]
fn refine_writes_the_burn_the_library_solves_bit_for_bit() {
    let ctx = context();
    let obs = observations(&ctx);
    for frame in [Frame::ICRF, Frame::EclipticJ2000] {
        let dir = tmp_dir(&format!("burn_{}", frame_text(frame)));
        let r = refine_cli(&dir, frame);
        ok(&r);
        let lib = ctx
            .refine(
                &seed(frame, true, true),
                &obs,
                &config(ParamDisposition::Solved),
            )
            .expect("the library fits");
        let record = lib.orbit.thrust.as_ref().expect("the library's record");
        let cli = solved_corrections(&dir.join("solved.json"));
        assert_eq!(
            bits(&cli),
            bits(&record.dv_corrections[0]),
            "{frame:?}: the corrections"
        );
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("solved.json")).unwrap())
                .unwrap();
        assert_eq!(written["dv_frame"], frame_text(frame), "the frame");
        // The orbit file carries the joint with the burn's posterior on it.
        let back = empyrean::read_orbits_json(dir.join("out/fitted_orbits.json"))
            .expect("the fitted orbit reads back");
        let joint = back.orbits[0]
            .covariance
            .as_ref()
            .expect("the fitted joint");
        let want = lib.orbit.covariance.as_ref().expect("the library's joint");
        assert_eq!(
            joint.layout.present, want.layout.present,
            "the joint's axes"
        );
        assert_eq!(bits(&joint.tri), bits(&want.tri), "{frame:?}: the joint");
        assert_eq!(
            bits(&back.orbits[0].state.elements),
            bits(&lib.orbit.state.elements),
            "{frame:?}: the fitted state"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `determine` states the arcs the same way: its seeded fit recovers the truth
/// within 3 sigma and writes the record.
#[test]
fn determine_fits_the_burn_from_its_arcs() {
    let dir = tmp_dir("burn_determine");
    let obs = fixture_path();
    let burns = record_json(&dir, Frame::ICRF);
    let out = dir.join("solved.json");
    let r = run_cli(
        &[
            &[
                "determine",
                &s(&obs),
                "--thrust-arcs",
                &s(&burns),
                "--thrust-segments",
                "1",
                "--thrust-variance",
                "1e-10",
                "--thrust-output",
                &s(&out),
                "--out-dir",
                &s(&dir.join("out")),
                "--format",
                "json",
            ][..],
            &FIT_FLAGS[..],
        ]
        .concat(),
    );
    ok(&r);
    let v = solved_corrections(&out);
    for k in 0..3 {
        // The posterior sigma is about 1e-8 au/day on this craft (see the
        // library test); three sigma is 3e-8.
        assert!(
            (v[k] - TRUTH_BURN_ICRF[k]).abs() < 5.0e-8,
            "axis {k}: {} against {}",
            v[k],
            TRUTH_BURN_ICRF[k]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A fit that solved a burn and was given no `--thrust-output` says so, once.
#[test]
fn a_solved_burn_with_no_output_file_prints_one_line_saying_so() {
    let dir = tmp_dir("burn_noout");
    let seed_file = write_seed(&dir, Frame::ICRF);
    let burns = record_json(&dir, Frame::ICRF);
    let r = run_cli(
        &[
            &[
                "refine",
                &s(&seed_file),
                &s(&fixture_path()),
                "--thrust-arcs",
                &s(&burns),
                "--thrust-segments",
                "1",
                "--thrust-variance",
                "1e-10",
                "--out-dir",
                &s(&dir.join("out")),
            ][..],
            &FIT_FLAGS[..],
        ]
        .concat(),
    );
    ok(&r);
    let lines: Vec<String> = stderr(&r)
        .lines()
        .filter(|l| l.contains("--thrust-output"))
        .map(str::to_owned)
        .collect();
    assert_eq!(lines.len(), 1, "one line names --thrust-output: {lines:?}");
    assert!(lines[0].contains("solved 1 burn"), "{}", lines[0]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The flags that cannot work are refused with the text of what is missing.
#[test]
fn the_flags_that_cannot_work_are_refused_by_name() {
    let dir = tmp_dir("burn_refusals");
    let obs = s(&fixture_path());
    let out = s(&dir.join("out"));
    let burns = s(&record_json(&dir, Frame::ICRF));
    let refused = |args: &[&str], needle: &str| {
        let mut all = vec!["determine", obs.as_str()];
        all.extend_from_slice(args);
        all.extend_from_slice(&["--out-dir", out.as_str()]);
        let r = run_cli(&all);
        assert!(!r.status.success(), "{args:?} must be refused");
        let e = stderr(&r);
        assert!(e.contains(needle), "{args:?}: {needle:?} not in:\n{e}");
    };
    refused(&["--thrust-segments", "1"], "--thrust-arcs FILE");
    refused(
        &["--thrust-segments", "1", "--thrust-arcs", &burns],
        "--thrust-variance",
    );
    refused(
        &["--thrust-variance", "1e-10"],
        "only used with --thrust-segments",
    );
    refused(&["--thrust-output", "x.json"], "--thrust-arcs FILE");
    // An explicit starting-point seed prior would drop the burn's declared
    // variance: refused, naming the flag and the prior it needs.
    refused(
        &[
            "--thrust-arcs",
            &burns,
            "--thrust-segments",
            "1",
            "--thrust-variance",
            "1e-10",
            "--seed-prior",
            "starting-point",
        ],
        "--thrust-segments: their second pass reads the declared variances",
    );
    refused(
        &[
            "--thrust-arcs",
            &burns,
            "--thrust-segments",
            "2",
            "--thrust-variance",
            "1e-10",
        ],
        "holds 1 arc",
    );

    // Observations of two objects: the record belongs to one.
    let text = std::fs::read_to_string(fixture_path()).expect("the fixture");
    let mut two = text.clone();
    for line in text.lines().filter(|l| l.starts_with("BURN|")) {
        two.push_str(&line.replacen("BURN|", "OTHER|", 1));
        two.push('\n');
    }
    let two_file = dir.join("two.psv");
    std::fs::write(&two_file, two).expect("write the two-object file");
    let r = run_cli(&[
        "determine",
        &s(&two_file),
        "--thrust-arcs",
        &burns,
        "--out-dir",
        &out,
    ]);
    assert!(!r.status.success(), "two objects with one record");
    let e = stderr(&r);
    assert!(
        e.contains("belongs to one object") && e.contains("BURN") && e.contains("OTHER"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A fitted orbit that solved a burn is flown with its record or refused by
/// name: the orbit file the fit wrote carries the burn's joint and not its
/// arcs, so every call that flies it without `--thrust-arcs` says so.
#[test]
fn a_fitted_burn_orbit_is_refused_by_name_wherever_it_is_flown_without_its_record() {
    let dir = tmp_dir("burn_item4");
    ok(&refine_cli(&dir, Frame::ICRF));
    let orbits = s(&dir.join("out/fitted_orbits.json"));
    let record = s(&dir.join("solved.json"));
    let named = |e: &str| e.contains("no thrust arcs") && e.contains("thrust[0].x");

    // propagate: a failed row naming the axes, and the exit code of a failure.
    let p0 = dir.join("p0");
    let r = run_cli(&[
        "propagate",
        "--input",
        &orbits,
        "--epoch",
        "60250",
        "--scale",
        "tdb",
        "--out-dir",
        &s(&p0),
    ]);
    assert!(!r.status.success(), "propagate without the record fails");
    let status = std::fs::read_to_string(p0.join("status.json")).expect("status rows");
    assert!(
        status.contains("thrust[0].x") && status.contains("carries no ThrustParams"),
        "the status row names the axes: {status}"
    );
    // with the record it flies.
    let p1 = dir.join("p1");
    ok(&run_cli(&[
        "propagate",
        "--input",
        &orbits,
        "--epoch",
        "60250",
        "--scale",
        "tdb",
        "--thrust-arcs",
        &record,
        "--out-dir",
        &s(&p1),
    ]));
    let flown = std::fs::read_to_string(p1.join("status.json")).expect("status rows");
    assert!(
        flown.contains("\"outcome\": \"delivered\""),
        "it flies with its record: {flown}"
    );

    // The calls that take no burn record refuse by name.
    let plan = dir.join("plan.csv");
    std::fs::write(
        &plan,
        "kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec\noptical,60290.0,tdb,F51,0.5,0.5\n",
    )
    .unwrap();
    let sites_file = dir.join("sites.json");
    std::fs::write(
        &sites_file,
        r#"[{"obs_code":"F51","sigma_arcsec":[1.0,1.0],"max_apparent_mag":24.0,"min_elongation_deg":30.0}]"#,
    )
    .unwrap();
    let sites = s(&sites_file);
    for (name, args) in [
        (
            "ephemeris",
            vec![
                "ephemeris",
                "--input",
                &orbits,
                "--observers",
                "F51",
                "--epoch",
                "60250",
                "--scale",
                "tdb",
            ],
        ),
        (
            "impacts",
            vec![
                "impacts",
                "--input",
                &orbits,
                "--end-epoch",
                "60300",
                "--scale",
                "tdb",
            ],
        ),
        (
            "b-planes",
            vec![
                "b-planes",
                "--input",
                &orbits,
                "--end-epoch",
                "60300",
                "--scale",
                "tdb",
            ],
        ),
        (
            "visibility",
            vec![
                "visibility",
                "--input",
                &orbits,
                "--sites",
                sites.as_str(),
                "--start",
                "60250",
                "--end",
                "60252",
                "--scale",
                "tdb",
                "--step-minutes",
                "60",
            ],
        ),
    ] {
        let o = s(&dir.join(format!("o_{name}")));
        let mut all = args;
        all.extend_from_slice(&["--out-dir", o.as_str()]);
        let r = run_cli(&all);
        assert!(!r.status.success(), "{name} without the record fails");
        assert!(
            named(&stderr(&r)),
            "{name}: the refusal names the axes:\n{}",
            stderr(&r)
        );
    }
    let plan_out = s(&dir.join("o_plan"));
    let r = run_cli(&[
        "plan",
        "--input",
        &orbits,
        "--observations",
        &s(&plan),
        "--out-dir",
        &plan_out,
    ]);
    assert!(!r.status.success(), "plan without the record fails");
    assert!(named(&stderr(&r)), "plan: {}", stderr(&r));

    // refine: the failed row carries the refusal; with the record it refits.
    let r0 = dir.join("r0");
    let r = run_cli(
        &[
            &[
                "refine",
                orbits.as_str(),
                &s(&fixture_path()),
                "--out-dir",
                &s(&r0),
                "--format",
                "csv",
            ][..],
            &FIT_FLAGS[..],
        ]
        .concat(),
    );
    assert!(!r.status.success(), "refine without the record fails");
    let summary = std::fs::read_to_string(r0.join("fit_summary.csv")).expect("summary");
    assert!(named(&summary), "the failed row names the axes: {summary}");
    let r1 = dir.join("r1");
    ok(&run_cli(
        &[
            &[
                "refine",
                orbits.as_str(),
                &s(&fixture_path()),
                "--thrust-arcs",
                record.as_str(),
                "--thrust-segments",
                "1",
                "--out-dir",
                &s(&r1),
            ][..],
            &FIT_FLAGS[..],
        ]
        .concat(),
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
