//! `empyrean visibility`, run through the real binary and compared, row by
//! row, with the library call that makes the same survey, and the refusals
//! each rule has.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use std::path::Path;

use common::*;
use empyrean::{
    Context, Epoch, ObservatoryConfig, PlanningConfig, TimeScale, TwilightThresholds,
    VisibilityResult,
};

const START: f64 = 61090.0;
const END: f64 = 61098.0;
const STEP_MINUTES: f64 = 30.0;

/// The sites the tests survey: a ground site with every optional field, and
/// the geocentre with none.
const SITES: &str = r#"[
  {"obs_code": "F51", "sigma_arcsec": [0.2, 0.3], "max_apparent_mag": 26.0,
   "min_elongation_deg": 20.0, "min_elevation_deg": 15.0, "max_sun_altitude_deg": -12.0,
   "sunset_sun_altitude_deg": -0.833, "civil_twilight_sun_altitude_deg": -6.0,
   "nautical_twilight_sun_altitude_deg": -12.0,
   "astronomical_twilight_sun_altitude_deg": -18.0, "explicit_anchor_utc": 61095.25},
  {"obs_code": "500", "sigma_arcsec": [0.5, 0.5], "max_apparent_mag": 26.0,
   "min_elongation_deg": 20.0}
]"#;

fn sites_config() -> Vec<ObservatoryConfig> {
    vec![
        ObservatoryConfig {
            obs_code: "F51".into(),
            sigma_arcsec: [0.2, 0.3],
            max_apparent_mag: 26.0,
            min_elongation_deg: 20.0,
            min_elevation_deg: 15.0,
            max_sun_altitude_deg: Some(-12.0),
            twilight_thresholds: Some(TwilightThresholds {
                sunset_sun_altitude_deg: -0.833,
                civil_twilight_sun_altitude_deg: -6.0,
                nautical_twilight_sun_altitude_deg: -12.0,
                astronomical_twilight_sun_altitude_deg: -18.0,
            }),
            explicit_anchor_utc: Some(Epoch::new(61095.25, TimeScale::UTC)),
        },
        ObservatoryConfig {
            obs_code: "500".into(),
            sigma_arcsec: [0.5, 0.5],
            max_apparent_mag: 26.0,
            min_elongation_deg: 20.0,
            min_elevation_deg: 0.0,
            max_sun_altitude_deg: None,
            twilight_thresholds: None,
            explicit_anchor_utc: None,
        },
    ]
}

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

fn survey(scale: TimeScale) -> VisibilityResult {
    let config = PlanningConfig {
        observatories: sites_config(),
        ..PlanningConfig::default()
    };
    let (start, end) = (Epoch::new(START, scale), Epoch::new(END, scale));
    context()
        .compute_visibility(
            &apophis(),
            Some("apophis"),
            start,
            end,
            STEP_MINUTES / 1440.0,
            &config,
        )
        .expect("the library surveys")
}

fn write_sites(dir: &Path, text: &str) -> std::path::PathBuf {
    let path = dir.join("sites.json");
    std::fs::write(&path, text).unwrap();
    path
}

fn run(
    input: &Path,
    sites: &Path,
    out: &Path,
    fmt: &str,
    scale: &str,
    extra: &[&str],
) -> std::process::Output {
    let mut args = vec![
        "visibility".to_string(),
        "--input".into(),
        s(input),
        "--sites".into(),
        s(sites),
        "--start".into(),
        START.to_string(),
        "--end".into(),
        END.to_string(),
        "--scale".into(),
        scale.into(),
        "--step-minutes".into(),
        STEP_MINUTES.to_string(),
        "--out-dir".into(),
        s(out),
        "--format".into(),
        fmt.into(),
    ];
    args.extend(extra.iter().map(|a| a.to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&refs)
}

/// The library's epochs in the scale of the request, as MJDs.
fn mjds(epochs: impl Iterator<Item = Option<Epoch>>, scale: TimeScale) -> Vec<f64> {
    epochs
        .map(|e| e.map_or(f64::NAN, |e| e.to_scale(scale).unwrap().mjd()))
        .collect()
}

fn check_survey(dir: &Path, fmt: &str, scale: TimeScale, lib: &VisibilityResult) {
    let ext = fmt;
    let read = |stem: &str| read_table(&dir.join(format!("{stem}.{ext}")));
    let mut diff = 0.0f64;

    // Points.
    let points = read("visibility_points");
    let all: Vec<(&str, &empyrean::VisibilityPoint)> = lib
        .observatory_visibility
        .iter()
        .flat_map(|o| o.points.iter().map(|p| (o.obs_code.as_str(), p)))
        .collect();
    assert_eq!(points.rows, all.len(), "{fmt}: point rows");
    assert!(!all.is_empty());
    // A CSV cell of digits reads back as a number: "500" arrives as 500.0.
    let codes: Vec<String> = points
        .strs("obs_code")
        .into_iter()
        .flatten()
        .map(|c| c.strip_suffix(".0").map_or(c.clone(), str::to_string))
        .collect();
    assert_eq!(
        codes,
        all.iter().map(|(c, _)| c.to_string()).collect::<Vec<_>>()
    );
    let ids: Vec<String> = points.strs("orbit_id").into_iter().flatten().collect();
    assert!(ids.iter().all(|i| i == "apophis"));
    same(
        &points,
        "epochs.mjd",
        mjds(all.iter().map(|(_, p)| Some(p.epoch)), scale),
        &mut diff,
    );
    let scales: Vec<String> = points.strs("epochs.scale").into_iter().flatten().collect();
    assert!(scales.iter().all(|s| *s
        == if scale == TimeScale::UTC {
            "utc"
        } else {
            "tdb"
        }));
    same(
        &points,
        "solar_elongation_deg",
        all.iter().map(|(_, p)| p.solar_elongation_deg).collect(),
        &mut diff,
    );
    same(
        &points,
        "elevation_deg",
        nan(all.iter().map(|(_, p)| p.elevation_deg)),
        &mut diff,
    );
    same(
        &points,
        "sun_altitude_deg",
        nan(all.iter().map(|(_, p)| p.sun_altitude_deg)),
        &mut diff,
    );
    same(
        &points,
        "mag",
        nan(all.iter().map(|(_, p)| p.mag)),
        &mut diff,
    );
    same(
        &points,
        "moon_altitude_deg",
        nan(all.iter().map(|(_, p)| p.moon_altitude_deg)),
        &mut diff,
    );
    same(
        &points,
        "lunar_elongation_deg",
        all.iter().map(|(_, p)| p.lunar_elongation_deg).collect(),
        &mut diff,
    );
    assert_eq!(
        flags(&points, "observable"),
        all.iter().map(|(_, p)| p.observable).collect::<Vec<_>>(),
        "{fmt}: observable"
    );
    assert_eq!(
        flags(&points, "darkness_ok"),
        all.iter().map(|(_, p)| p.darkness_ok).collect::<Vec<_>>()
    );
    assert!(
        flags(&points, "observable").iter().any(|f| *f)
            && !flags(&points, "observable").iter().all(|f| *f),
        "the survey must exercise both verdicts"
    );

    // Windows: whole-survey windows first, then each night's.
    let windows = read("visibility_windows");
    let mut want: Vec<(i64, &empyrean::VisibilityWindow)> = Vec::new();
    for o in &lib.observatory_visibility {
        want.extend(o.windows.iter().map(|w| (-1, w)));
        for (n, night) in o.nights.iter().enumerate() {
            want.extend(night.intervals.iter().map(|w| (n as i64, w)));
        }
    }
    assert_eq!(windows.rows, want.len(), "{fmt}: window rows");
    assert!(!want.is_empty(), "the window survey has observable windows");
    same(
        &windows,
        "night_index",
        want.iter().map(|(n, _)| *n as f64).collect(),
        &mut diff,
    );
    same(
        &windows,
        "start_epochs.mjd",
        mjds(want.iter().map(|(_, w)| Some(w.start_epoch)), scale),
        &mut diff,
    );
    same(
        &windows,
        "max_altitude_epochs.mjd",
        mjds(want.iter().map(|(_, w)| w.max_altitude_epoch), scale),
        &mut diff,
    );
    same(
        &windows,
        "hours_observable",
        want.iter().map(|(_, w)| w.hours_observable).collect(),
        &mut diff,
    );
    let gates: Vec<Option<String>> = windows.strs("closing_gate");
    assert_eq!(
        gates.iter().filter(|g| g.is_some()).count(),
        want.iter()
            .filter(|(_, w)| w.closing_gate.is_some())
            .count()
    );

    // Nights.
    let nights = read("nights");
    let n_all: Vec<&empyrean::Night> = lib
        .observatory_visibility
        .iter()
        .flat_map(|o| o.nights.iter())
        .collect();
    assert_eq!(nights.rows, n_all.len(), "{fmt}: night rows");
    same(
        &nights,
        "sunset_epochs.mjd",
        mjds(n_all.iter().map(|n| n.sunset), scale),
        &mut diff,
    );
    same(
        &nights,
        "local_solar_midnight_epochs.mjd",
        mjds(n_all.iter().map(|n| n.local_solar_midnight), scale),
        &mut diff,
    );
    same(
        &nights,
        "astronomical_dawn_epochs.mjd",
        mjds(n_all.iter().map(|n| n.astronomical_dawn), scale),
        &mut diff,
    );
    same(
        &nights,
        "noon_start_epochs.mjd",
        mjds(n_all.iter().map(|n| Some(n.noon_start)), scale),
        &mut diff,
    );
    same(
        &nights,
        "local_date_day",
        n_all.iter().map(|n| f64::from(n.local_date.2)).collect(),
        &mut diff,
    );

    // Anchors, with the sky covariance each carries.
    let anchors = read("visibility_anchors");
    let a_all: Vec<&empyrean::Anchor> = lib
        .observatory_visibility
        .iter()
        .flat_map(|o| o.nights.iter().flat_map(|n| n.anchors.iter()))
        .collect();
    assert_eq!(anchors.rows, a_all.len(), "{fmt}: anchor rows");
    let policies: Vec<String> = anchors.strs("policy").into_iter().flatten().collect();
    assert!(
        policies.contains(&"explicit_utc".to_string()),
        "{policies:?}"
    );
    same(
        &anchors,
        "epochs.mjd",
        mjds(a_all.iter().map(|a| a.epoch), scale),
        &mut diff,
    );
    same(
        &anchors,
        "altitude_deg",
        nan(a_all
            .iter()
            .map(|a| a.circumstances.as_ref().map(|c| c.altitude_deg))),
        &mut diff,
    );
    same(
        &anchors,
        "mag",
        nan(a_all
            .iter()
            .map(|a| a.circumstances.as_ref().and_then(|c| c.mag))),
        &mut diff,
    );
    let tri = anchors.col("joint.tri");
    let mut joints = 0;
    for (a, cell) in a_all.iter().zip(tri) {
        let joint = a
            .circumstances
            .as_ref()
            .and_then(|c| c.sky_covariance.as_ref());
        match joint {
            None => assert!(cell.is_null(), "no joint, no covariance cell"),
            Some(j) => {
                joints += 1;
                let cell: Vec<f64> = match cell {
                    serde_json::Value::String(t) => serde_json::from_str(t).unwrap(),
                    v => serde_json::from_value(v.clone()).unwrap(),
                };
                assert_eq!(
                    largest_difference(&cell, &j.tri),
                    0.0,
                    "{fmt}: the sky covariance of an anchor"
                );
            }
        }
    }
    assert!(joints > 0, "some anchor carries a sky covariance");

    // Summary.
    let summary = read("observatory_summary");
    assert_eq!(summary.rows, lib.observatory_visibility.len());
    let methods: Vec<String> = summary
        .strs("resolved_method")
        .into_iter()
        .flatten()
        .collect();
    assert!(methods.iter().all(|m| *m == lib.resolved_method.name()));
    same(
        &summary,
        "earth_orientation_bpc_epochs",
        vec![lib.earth_orientation.map_or(0.0, |e| e.bpc_epochs as f64); summary.rows],
        &mut diff,
    );

    let rows = points.rows + windows.rows + nights.rows + anchors.rows + summary.rows;
    parity_line("visibility", fmt, rows, diff);
}

#[test]
fn visibility_matches_the_library_in_every_format() {
    let dir = tmp_dir("vis_parity");
    let input = write_orbits(&dir, vec![apophis()]);
    let sites = write_sites(&dir, SITES);
    let lib = survey(TimeScale::TDB);
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        ok(&run(&input, &sites, &out, fmt, "tdb", &[]));
        check_survey(&out, fmt, TimeScale::TDB, &lib);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_utc_window_comes_back_in_utc() {
    let dir = tmp_dir("vis_utc");
    let input = write_orbits(&dir, vec![apophis()]);
    let sites = write_sites(&dir, SITES);
    let lib = survey(TimeScale::UTC);
    let out = dir.join("out");
    ok(&run(&input, &sites, &out, "json", "utc", &[]));
    check_survey(&out, "json", TimeScale::UTC, &lib);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_orbit_of_a_file_is_surveyed_and_labelled() {
    let dir = tmp_dir("vis_many");
    let other = orbit("second", 0.2);
    let input = write_orbits(&dir, vec![apophis(), other]);
    let sites = write_sites(&dir, SITES);
    let out = dir.join("out");
    ok(&run(&input, &sites, &out, "json", "tdb", &[]));
    let summary = read_table(&out.join("observatory_summary.json"));
    let ids: Vec<String> = summary.strs("orbit_id").into_iter().flatten().collect();
    assert_eq!(ids, ["apophis", "apophis", "second", "second"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_refusal_names_what_is_wrong_and_writes_nothing() {
    let dir = tmp_dir("vis_refuse");
    let input = write_orbits(&dir, vec![apophis()]);
    let site = |extra: &str| {
        format!(
            r#"[{{"obs_code": "F51", "sigma_arcsec": [0.2, 0.2], "max_apparent_mag": 24.0,
               "min_elongation_deg": 60.0{extra}}}]"#
        )
    };
    let cases: Vec<(String, Vec<&str>, &str)> = vec![
        (
            site(r#", "limit": 3"#),
            vec![],
            "site \"F51\" (entry 0): unknown field \"limit\"",
        ),
        (
            r#"[{"obs_code": "F51", "sigma_arcsec": [0.2, 0.2], "max_apparent_mag": 24.0}]"#
                .to_string(),
            vec![],
            "site \"F51\" (entry 0): field \"min_elongation_deg\" is missing",
        ),
        (
            site(r#", "min_elevation_deg": 120.0"#),
            vec![],
            "field \"min_elevation_deg\" is 120, out of range",
        ),
        (
            site(r#", "sunset_sun_altitude_deg": -1.0"#),
            vec![],
            "all-or-nothing",
        ),
        ("[]".to_string(), vec![], "lists no site"),
        ("{}".to_string(), vec![], "JSON list of sites"),
        ("not json".to_string(), vec![], "not valid JSON"),
        (site(""), vec!["--step-minutes", "0"], "--step-minutes"),
        (
            site(""),
            vec!["--samples", "50"],
            "--samples needs --uncertainty-method monte-carlo",
        ),
        (
            site(""),
            vec!["--epsilon", "0"],
            "--epsilon must be a positive number",
        ),
        (site(""), vec!["--spk", "/nonexistent/none.bsp"], "--spk"),
        (
            site(""),
            vec!["--uncertainty-method", "gaussian-mixture"],
            "visibility failed for orbit_id \"apophis\"",
        ),
        (
            site("").replace("F51", "ZZZ9"),
            vec![],
            "visibility failed for orbit_id \"apophis\"",
        ),
    ];
    for (sites_text, extra, needle) in cases {
        let sites = write_sites(&dir, &sites_text);
        let out = dir.join("refused");
        let _ = std::fs::remove_dir_all(&out);
        // `--step-minutes` is given by the helper; the later one wins.
        let r = run(&input, &sites, &out, "json", "tdb", &extra);
        assert!(
            !r.status.success(),
            "{extra:?} {sites_text} must be refused"
        );
        let e = stderr(&r);
        assert!(e.contains(needle), "{needle:?} not in:\n{e}");
        assert!(
            !out.join("visibility_points.json").exists(),
            "a refused run writes no file"
        );
    }
    // A window that ends before it starts is the library's refusal.
    let sites = write_sites(&dir, &site(""));
    let out = dir.join("backwards");
    let r = run_cli(&[
        "visibility",
        "--input",
        &s(&input),
        "--sites",
        &s(&sites),
        "--start",
        "61098",
        "--end",
        "61090",
        "--scale",
        "tdb",
        "--step-minutes",
        "30",
        "--out-dir",
        &s(&out),
    ]);
    assert!(!r.status.success());
    assert!(!out.join("visibility_points.parquet").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_help_says_where_it_runs_and_what_it_writes() {
    let help = run_cli(&["visibility", "--help"]);
    ok(&help);
    let text = String::from_utf8_lossy(&help.stdout).to_string();
    for needle in [
        "this process",
        "visibility_points",
        "observatory_summary",
        "--sites",
    ] {
        assert!(text.contains(needle), "{needle:?} not in the help:\n{text}");
    }
}
