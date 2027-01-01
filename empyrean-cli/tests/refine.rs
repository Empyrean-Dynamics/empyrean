//! `empyrean refine`: an orbit with a covariance, refined with observations,
//! writes the files `determine` writes and the orbit the library's
//! `Context::refine` returns for the same request.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{Context, ODConfig};

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

/// A fit of the fixture arc, as the orbit the other files start from.
fn seed(ctx: &Context, obs: &empyrean::Observations) -> empyrean::Orbit {
    let fit = ctx
        .determine(obs, None, &ODConfig::default())
        .expect("the library fits");
    let entry = fit.iter().next().expect("one object");
    let result = entry.outcome.clone().expect("it delivered");
    assert!(result.orbit.state.covariance.is_some());
    result
        .orbit
        .with_orbit_id("apophis")
        .with_object_id("99942")
}

/// The orbit file with the ids the orbit carries: an orbit id of its own and
/// the object id the observations name.
fn write_with_ids(dir: &std::path::Path, orbit: empyrean::Orbit) -> std::path::PathBuf {
    let ids = vec![orbit.orbit_id.clone().expect("an orbit id")];
    let objs = vec![orbit.object_id.clone()];
    let batch = empyrean::OrbitBatch::new(vec![orbit], ids, objs).expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits");
    path
}

#[test]
fn refine_writes_the_orbit_the_library_refines_in_every_format() {
    let dir = tmp_dir("rf_parity");
    let ades = fixture("99942_apophis_multiapp.psv");
    let ctx = context();
    let obs = ctx.read_ades(&s(&ades)).expect("the fixture reads");
    let orbit = seed(&ctx, &obs);
    let input = write_with_ids(&dir, orbit.clone());
    let lib = ctx
        .refine(&orbit, &obs, &ODConfig::default())
        .expect("the library refines");
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let r = run_cli(&[
            "refine",
            &s(&input),
            &s(&ades),
            "--out-dir",
            &s(&out),
            "--format",
            fmt,
        ]);
        ok(&r);
        for file in ["fitted_orbits", "residuals"] {
            assert!(
                out.join(format!("{file}.{fmt}")).exists(),
                "{fmt}: refine writes {file}"
            );
        }
        let t = read_table(&out.join(format!("fitted_orbits.{fmt}")));
        assert_eq!(t.rows, 1);
        let got: Vec<f64> = if t.columns.contains_key("elements") {
            t.list_f64s("elements").remove(0)
        } else {
            ["x", "y", "z", "vx", "vy", "vz"]
                .iter()
                .map(|n| t.f64s(n)[0])
                .collect()
        };
        let diff = largest_difference(&got, &lib.orbit.state.elements);
        parity_line("refine", fmt, t.rows, diff);
        assert!(
            diff == 0.0,
            "{fmt}: the CLI orbit differs from the library by {diff:e}"
        );
        let res = read_table(&out.join(format!("residuals.{fmt}")));
        assert_eq!(res.rows, lib.residuals.len(), "{fmt}: residual rows");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_orbit_the_observations_do_not_name_is_a_failed_row_not_a_guess() {
    let dir = tmp_dir("rf_noobs");
    let ades = fixture("99942_apophis_multiapp.psv");
    let ctx = context();
    let obs = ctx.read_ades(&s(&ades)).expect("the fixture reads");
    let orbit = seed(&ctx, &obs)
        .with_orbit_id("other")
        .with_object_id("2004 XX");
    let input = write_with_ids(&dir, orbit);
    let out = dir.join("out");
    let r = run_cli(&["refine", &s(&input), &s(&ades), "--out-dir", &s(&out)]);
    assert!(
        !r.status.success(),
        "no orbit was refined, so the run fails"
    );
    let e = stderr(&r);
    assert!(
        e.contains("2004 XX") && e.contains("carries the object id"),
        "the failed row names the object: {e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_orbit_without_a_covariance_is_refused_by_name() {
    let dir = tmp_dir("rf_nocov");
    let ades = fixture("99942_apophis_multiapp.psv");
    let mut orbit = orbit("99942", 0.0);
    orbit.state.covariance = None;
    let input = write_orbits(&dir, vec![orbit]);
    let out = dir.join("out");
    let r = run_cli(&["refine", &s(&input), &s(&ades), "--out-dir", &s(&out)]);
    assert!(!r.status.success());
    let e = stderr(&r);
    assert!(
        e.contains("99942") && e.to_lowercase().contains("covariance"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_file_is_named() {
    let dir = tmp_dir("rf_missing");
    let ades = fixture("99942_apophis_multiapp.psv");
    let r = run_cli(&[
        "refine",
        &s(&dir.join("none.json")),
        &s(&ades),
        "--out-dir",
        &s(&dir.join("out")),
    ]);
    assert!(!r.status.success());
    assert!(stderr(&r).contains("none.json"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The fixture's optical rows of Dec 2012 to Feb 2013 plus four Arecibo
/// delays (seconds, one microsecond each), as one ADES file.
fn apophis_with_radar(dir: &std::path::Path, name: &str, delays: [f64; 4]) -> std::path::PathBuf {
    let text = std::fs::read_to_string(fixture("99942_apophis_multiapp.psv")).expect("fixture");
    let mut out: Vec<String> = text
        .lines()
        .enumerate()
        .filter(|(i, l)| {
            *i < 2
                || ["|2012-12", "|2013-01", "|2013-02"]
                    .iter()
                    .any(|m| l.contains(m))
        })
        .map(|(_, l)| l.to_string())
        .collect();
    out.push("# radar".into());
    out.push("permID |trx |rcv |obsTime                |delay       |rmsDelay|com|frq".into());
    let times = [
        "2013-01-03T16:00:00Z",
        "2013-01-05T16:10:00Z",
        "2013-01-07T16:20:00Z",
        "2013-01-09T16:30:00Z",
    ];
    for (t, d) in times.iter().zip(delays) {
        out.push(format!(
            "99942|251 |251 |{t:<22}|{d:>12.9}|1.000   |  1|2380."
        ));
    }
    let path = dir.join(name);
    std::fs::write(&path, out.join("\n") + "\n").expect("write the ades file");
    path
}

#[test]
fn refine_fits_the_radar_rows_of_its_file_and_a_ten_sigma_row_is_seen() {
    let dir = tmp_dir("rf_radar");
    let delays = [97.414680, 96.916238, 96.602469, 96.508365];
    let ades = apophis_with_radar(&dir, "radar.psv", delays);
    let ctx = context();
    let obs = ctx.read_ades(&s(&ades)).expect("the file reads");
    assert_eq!(obs.radar_len(), 4);
    let orbit = seed(&ctx, &obs);
    let input = write_with_ids(&dir, orbit.clone());
    let lib = ctx
        .refine(&orbit, &obs, &ODConfig::default())
        .expect("the library refines");
    let out = dir.join("out");
    let r = run_cli(&[
        "refine",
        &s(&input),
        &s(&ades),
        "--out-dir",
        &s(&out),
        "--format",
        "json",
    ]);
    ok(&r);
    let t = read_table(&out.join("fitted_orbits.json"));
    let got = t.list_f64s("elements").remove(0);
    let diff = largest_difference(&got, &lib.orbit.state.elements);
    parity_line("refine_radar", "json", t.rows, diff);
    assert!(
        diff == 0.0,
        "the CLI orbit differs from the library by {diff:e}"
    );
    let res = read_table(&out.join("residuals.json"));
    assert_eq!(res.rows, lib.residuals.len(), "the radar rows are written");
    let chi2 = res.f64s("radar_chi2");
    assert_eq!(chi2.iter().filter(|c| !c.is_nan()).count(), 4);

    // A delay moved by ten sigma (10 microseconds) is seen: its chi-square rises.
    let mut moved = delays;
    moved[0] += 1.0e-5;
    let ades10 = apophis_with_radar(&dir, "radar10.psv", moved);
    let out10 = dir.join("out10");
    let r = run_cli(&[
        "refine",
        &s(&input),
        &s(&ades10),
        "--out-dir",
        &s(&out10),
        "--format",
        "json",
    ]);
    ok(&r);
    let res10 = read_table(&out10.join("residuals.json"));
    let chi2_10 = res10.f64s("radar_chi2");
    let first = |v: &[f64]| v.iter().copied().find(|c| !c.is_nan()).unwrap();
    assert!(
        first(&chi2_10) > first(&chi2) + 5.0,
        "chi2 {} to {}",
        first(&chi2),
        first(&chi2_10)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
