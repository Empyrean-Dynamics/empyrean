//! `empyrean plan`, run through the real binary and compared, row by row,
//! with the library call that makes the same plan, and the refusals each
//! rule has.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use std::path::{Path, PathBuf};

use common::*;
use empyrean::{
    Context, Epoch, Orbit, PlanResult, PlannedObservation, PlanningConfig, RadarMode,
    RadarPlanSpec, RadarStation,
};

const HEADER: &str = "kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec,\
                      receive_station,mode,bandwidth_hz,freq_resolution_hz,snr\n";

/// Two optical candidates (one in UTC, one in TDB) and one radar candidate.
const ROWS: &str = "optical,61100.25,utc,F51,0.2,0.3,,,,,\n\
                    optical,61102.5,tdb,500,0.5,0.5,,,,,\n\
                    radar,61105,tdb,goldstone_dss14,,,goldstone_dss14,both,1e6,0.1,50\n";

fn planned() -> Vec<PlannedObservation> {
    vec![
        PlannedObservation::optical(
            "F51",
            [0.2, 0.3],
            Epoch::new(61100.25, empyrean::TimeScale::UTC),
        ),
        PlannedObservation::optical("500", [0.5, 0.5], Epoch::from_mjd_tdb(61102.5)),
        PlannedObservation::radar(
            RadarPlanSpec::given(
                RadarStation::GoldstoneDSS14,
                RadarStation::GoldstoneDSS14,
                RadarMode::Both,
                1.0e6,
                0.1,
                50.0,
            ),
            Epoch::from_mjd_tdb(61105.0),
        ),
    ]
}

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

fn plan_of(orbit: &Orbit) -> PlanResult {
    context()
        .evaluate_plan(
            orbit,
            orbit.orbit_id.as_deref(),
            &planned(),
            &PlanningConfig::default(),
        )
        .expect("the library plans")
}

fn write_plan(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("plan.csv");
    std::fs::write(&path, format!("{HEADER}{text}")).unwrap();
    path
}

fn run(input: &Path, plan: &Path, out: &Path, fmt: &str, extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "plan".to_string(),
        "--input".into(),
        s(input),
        "--observations".into(),
        s(plan),
        "--out-dir".into(),
        s(out),
        "--format".into(),
        fmt.into(),
    ];
    args.extend(extra.iter().map(|a| a.to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&refs)
}

fn strings(t: &Read, name: &str) -> Vec<String> {
    // A JSON file of no rows has no keys to read a column from.
    if t.rows == 0 {
        return Vec::new();
    }
    t.strs(name)
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect()
}

fn check_plans(dir: &Path, fmt: &str, libs: &[PlanResult]) {
    let read = |stem: &str| read_table(&dir.join(format!("{stem}.{fmt}")));
    let mut diff = 0.0f64;

    // Metrics: prior then posterior of each orbit.
    let metrics = read("plan_metrics");
    assert_eq!(metrics.rows, 2 * libs.len(), "{fmt}: metric rows");
    let stages: Vec<(&str, &empyrean::CovarianceMetrics)> = libs
        .iter()
        .flat_map(|p| [("prior", &p.prior), ("posterior", &p.posterior)])
        .collect();
    assert_eq!(
        strings(&metrics, "stage"),
        stages
            .iter()
            .map(|(s, _)| s.to_string())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        strings(&metrics, "orbit_id"),
        libs.iter()
            .flat_map(|p| [p.orbit_id.clone(), p.orbit_id.clone()])
            .collect::<Vec<_>>()
    );
    same(
        &metrics,
        "position_sigma_km",
        stages.iter().map(|(_, m)| m.position_sigma_km).collect(),
        &mut diff,
    );
    same(
        &metrics,
        "velocity_sigma_m_s",
        stages.iter().map(|(_, m)| m.velocity_sigma_m_s).collect(),
        &mut diff,
    );
    same(
        &metrics,
        "semi_major_km",
        stages.iter().map(|(_, m)| m.semi_major_km).collect(),
        &mut diff,
    );
    same(
        &metrics,
        "log_det",
        nan(stages.iter().map(|(_, m)| m.log_det)),
        &mut diff,
    );
    let withheld: Vec<String> = stages
        .iter()
        .map(|(_, m)| match m.log_det_withheld {
            None => "none",
            Some(empyrean::LogDetWithheld::SecondOrderMoment) => "second_order_moment",
            Some(empyrean::LogDetWithheld::SampledMoment { .. }) => "sampled_moment",
            Some(empyrean::LogDetWithheld::MixtureMoment) => "mixture_moment",
        })
        .map(str::to_string)
        .collect();
    assert_eq!(strings(&metrics, "log_det_withheld"), withheld);

    // Candidates.
    let cands = read("plan_candidates");
    let all: Vec<(&PlanResult, &empyrean::PlanCandidate)> = libs
        .iter()
        .flat_map(|p| p.candidates.iter().map(move |c| (p, c)))
        .collect();
    assert_eq!(cands.rows, all.len(), "{fmt}: candidate rows");
    assert_eq!(
        strings(&cands, "orbit_id"),
        all.iter()
            .map(|(p, _)| p.orbit_id.clone())
            .collect::<Vec<_>>()
    );
    same(
        &cands,
        "index",
        all.iter().map(|(_, c)| c.index as f64).collect(),
        &mut diff,
    );
    same(
        &cands,
        "marginal_volume_reduction",
        all.iter()
            .map(|(_, c)| c.marginal_volume_reduction)
            .collect(),
        &mut diff,
    );
    same(
        &cands,
        "marginal_position_improvement",
        all.iter()
            .map(|(_, c)| c.marginal_position_improvement)
            .collect(),
        &mut diff,
    );
    same(
        &cands,
        "cumulative_position_sigma_km",
        all.iter()
            .map(|(_, c)| c.cumulative.position_sigma_km)
            .collect(),
        &mut diff,
    );
    same(
        &cands,
        "cumulative_log_det",
        all.iter()
            .map(|(_, c)| c.cumulative.log_det.unwrap_or(f64::NAN))
            .collect(),
        &mut diff,
    );
    same(
        &cands,
        "active_width",
        all.iter().map(|(_, c)| c.active_width as f64).collect(),
        &mut diff,
    );
    same(
        &cands,
        "ra_sigma_arcsec",
        nan(all.iter().map(|(_, c)| c.ra_sigma_arcsec)),
        &mut diff,
    );
    same(
        &cands,
        "dec_sigma_arcsec",
        nan(all.iter().map(|(_, c)| c.dec_sigma_arcsec)),
        &mut diff,
    );
    same(
        &cands,
        "along_track_sigma_arcsec",
        nan(all.iter().map(|(_, c)| c.along_track_sigma_arcsec)),
        &mut diff,
    );
    same(
        &cands,
        "position_angle_deg",
        nan(all.iter().map(|(_, c)| c.position_angle_deg)),
        &mut diff,
    );
    same(
        &cands,
        "post_cross_track_sigma_arcsec",
        nan(all.iter().map(|(_, c)| c.post_cross_track_sigma_arcsec)),
        &mut diff,
    );
    assert_eq!(
        flags(&cands, "observable"),
        all.iter().map(|(_, c)| c.observable).collect::<Vec<_>>()
    );
    let kinds = strings(&cands, "kind");
    assert!(kinds.contains(&"optical".to_string()) && kinds.contains(&"radar".to_string()));
    let radar = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        all.iter()
            .map(|(_, c)| match &c.kind {
                empyrean::CandidateKind::Radar { snr, range_km, .. } => f(*snr, *range_km),
                _ => f64::NAN,
            })
            .collect()
    };
    same(&cands, "radar_snr", radar(&|snr, _| snr), &mut diff);
    same(&cands, "radar_range_km", radar(&|_, r| r), &mut diff);
    assert_eq!(
        cands
            .strs("radar_mode")
            .iter()
            .filter(|m| m.as_deref() == Some("both"))
            .count(),
        libs.len()
    );
    // The two-number sky statements are a list or a null, as the library has them.
    for (cell, (_, c)) in cands.col("sky_mean_shift_arcsec").iter().zip(&all) {
        assert_eq!(
            cell.is_null(),
            c.sky_mean_shift_arcsec.is_none()
                || matches!(cell, serde_json::Value::String(t) if t.is_empty())
        );
    }

    // Ephemeris: one row per optical candidate.
    let eph = read("plan_ephemeris");
    let points: Vec<&empyrean::PlanEphemerisPoint> =
        libs.iter().flat_map(|p| p.ephemeris.iter()).collect();
    assert_eq!(eph.rows, points.len(), "{fmt}: ephemeris rows");
    assert!(!points.is_empty());
    same(
        &eph,
        "epochs.mjd",
        points.iter().map(|e| e.epoch.mjd_tdb().unwrap()).collect(),
        &mut diff,
    );
    same(
        &eph,
        "ra_deg",
        points.iter().map(|e| e.ra_deg).collect(),
        &mut diff,
    );
    same(
        &eph,
        "dec_deg",
        points.iter().map(|e| e.dec_deg).collect(),
        &mut diff,
    );
    assert!(strings(&eph, "epochs.scale").iter().all(|s| s == "tdb"));

    // Branch gains: at least one branch each.
    let gains = read("plan_branch_gains");
    let g: Vec<&empyrean::PlanBranchGain> =
        libs.iter().flat_map(|p| p.branch_gains.iter()).collect();
    assert_eq!(gains.rows, g.len());
    same(
        &gains,
        "weight",
        g.iter().map(|b| b.weight).collect(),
        &mut diff,
    );
    same(
        &gains,
        "gain_nats",
        g.iter().map(|b| b.gain_nats).collect(),
        &mut diff,
    );

    // The tables a quiet plan leaves empty are still written: a file means
    // the part was computed, and no rows means none were found.
    for stem in [
        "plan_survival",
        "plan_escalation_triggers",
        "plan_planning_warnings",
        "plan_products",
    ] {
        assert!(
            dir.join(format!("{stem}.{fmt}")).exists(),
            "{stem} was not written"
        );
    }

    // The record of each plan.
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let record = record.as_array().unwrap();
    assert_eq!(record.len(), libs.len());
    for (r, p) in record.iter().zip(libs) {
        assert_eq!(r["orbit_id"], p.orbit_id.as_str());
        assert_eq!(r["log_det_gain"].as_f64().unwrap(), p.log_det_gain);
        assert_eq!(r["active_width"].as_u64().unwrap() as usize, p.active_width);
        assert_eq!(r["resolved_method"], p.resolved_method.name());
        assert_eq!(
            r["report_epoch"]["mjd"].as_f64().unwrap(),
            p.report_epoch.mjd_tdb().unwrap()
        );
    }
    assert!(dir.join("warnings.json").exists());

    assert_eq!(diff, 0.0, "{fmt}: largest difference");
    let rows = metrics.rows + cands.rows + eph.rows + gains.rows;
    parity_line("plan", fmt, rows, diff);
}

#[test]
fn plan_matches_the_library_in_every_format() {
    let dir = tmp_dir("plan_parity");
    let input = write_orbits(&dir, vec![apophis()]);
    let plan = write_plan(&dir, ROWS);
    let lib = plan_of(&apophis());
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        ok(&run(&input, &plan, &out, fmt, &[]));
        check_plans(&out, fmt, std::slice::from_ref(&lib));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_of_several_orbits_gives_one_plan_each() {
    let dir = tmp_dir("plan_many");
    let second = apophis().with_orbit_id("second");
    let input = write_orbits(&dir, vec![apophis(), second.clone()]);
    let plan = write_plan(&dir, ROWS);
    let out = dir.join("out");
    ok(&run(&input, &plan, &out, "json", &[]));
    check_plans(&out, "json", &[plan_of(&apophis()), plan_of(&second)]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_planning_options_reach_the_library() {
    let dir = tmp_dir("plan_options");
    let input = write_orbits(&dir, vec![apophis()]);
    let plan = write_plan(&dir, ROWS);
    let out = dir.join("out");
    ok(&run(
        &input,
        &plan,
        &out,
        "json",
        &["--uncertainty-method", "second-order"],
    ));
    let lib = context()
        .evaluate_plan(
            &apophis(),
            Some("apophis"),
            &planned(),
            &PlanningConfig {
                uncertainty_method: empyrean::UncertaintyMethod::SecondOrder,
                ..PlanningConfig::default()
            },
        )
        .expect("the library plans");
    check_plans(&out, "json", &[lib]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_orbit_without_a_covariance_is_named_and_nothing_is_written() {
    let dir = tmp_dir("plan_nocov");
    let mut bare = apophis();
    bare.state.covariance = None;
    let input = write_orbits(&dir, vec![apophis(), bare.with_orbit_id("bare")]);
    let plan = write_plan(&dir, ROWS);
    let out = dir.join("out");
    let o = run(&input, &plan, &out, "csv", &[]);
    assert!(!o.status.success());
    let err = stderr(&o);
    assert!(
        err.contains("\"bare\"") && err.contains("no covariance"),
        "{err}"
    );
    assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_refusal_names_the_row_and_the_column_and_writes_nothing() {
    let dir = tmp_dir("plan_refusals");
    let input = write_orbits(&dir, vec![apophis()]);
    let out = dir.join("out");
    let radar_ok = "radar,61105,tdb,goldstone_dss14,,,goldstone_dss14,both,1e6,0.1,50\n";
    let cases: Vec<(String, &str)> = vec![
        (
            format!("optical,61100,utc,F51,0.2,,,,,,\n{radar_ok}"),
            "line 2, row 1, column \"sigma_dec_arcsec\": a value is required",
        ),
        (
            "optical,61100,utc,F51,0.2,0.3,,,,,50\n".into(),
            "column \"snr\": \"50\" given on a optical row",
        ),
        (
            "radar,61100,utc,goldstone_dss14,0.2,,goldstone_dss14,both,1e6,0.1,50\n".into(),
            "column \"sigma_ra_arcsec\": \"0.2\" given on a radar row",
        ),
        (
            "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,both,1e6,0.1,\n".into(),
            "column \"snr\": a value is required",
        ),
        (
            "optical,61100,utc,F51,-1,0.3,,,,,\n".into(),
            "column \"sigma_ra_arcsec\": \"-1\" must be a finite number greater than zero",
        ),
        (
            "optical,61100,gps,F51,0.2,0.3,,,,,\n".into(),
            "column \"scale\": \"gps\" is not a time scale",
        ),
        (
            "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,delay,1e6,0.1,5\n".into(),
            "column \"freq_resolution_hz\": \"0.1\" given on a delay-only radar row",
        ),
        (
            "radar,61100,utc,dsn,,,goldstone_dss14,both,1e6,0.1,5\n".into(),
            "column \"station\": \"dsn\" is not a radar station",
        ),
    ];
    for (body, needle) in &cases {
        let plan = write_plan(&dir, body);
        let o = run(&input, &plan, &out, "csv", &[]);
        assert!(!o.status.success(), "{body}");
        let err = stderr(&o);
        assert!(err.contains(needle), "{needle:?} not in {err}");
        assert!(!out.exists(), "a refused plan wrote {out:?}");
    }
    // The header: a missing required column and an unknown column (the catalog
    // and program columns are real columns now, and read in the rows test).
    let headers = [
        (
            "kind,epoch_mjd,station\noptical,61100,F51\n",
            "the required column \"scale\" is missing",
        ),
        (
            "kind,epoch_mjd,scale,station,magic\noptical,61100,utc,F51,1\n",
            "column \"magic\": unknown column",
        ),
    ];
    for (text, needle) in headers {
        let path = dir.join("plan.csv");
        std::fs::write(&path, text).unwrap();
        let o = run(&input, &path, &out, "csv", &[]);
        assert!(!o.status.success());
        let err = stderr(&o);
        assert!(err.contains(needle), "{needle:?} not in {err}");
        assert!(!out.exists());
    }
    // The options.
    let plan = write_plan(&dir, ROWS);
    for (extra, needle) in [
        (
            vec!["--samples", "10"],
            "--samples needs --uncertainty-method monte-carlo",
        ),
        (vec!["--epsilon", "0"], "epsilon"),
        (
            vec!["--weighting", "x"],
            "invalid value 'x' for '--weighting",
        ),
        (vec!["--num-threads", "2"], "unexpected argument"),
    ] {
        let o = run(&input, &plan, &out, "csv", &extra);
        assert!(!o.status.success(), "{extra:?}");
        let err = stderr(&o);
        assert!(err.contains(needle), "{needle:?} not in {err}");
        assert!(!out.exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_help_names_the_tables_and_the_columns() {
    let o = run_cli(&["plan", "--help"]);
    ok(&o);
    let text = String::from_utf8_lossy(&o.stdout).to_string();
    for needle in [
        "--observations",
        "--uncertainty-method",
        "--force-model",
        "freq_resolution_hz",
        "plan_metrics",
    ] {
        assert!(text.contains(needle), "{needle} not in the help:\n{text}");
    }
    let o = run_cli(&["--help"]);
    assert!(String::from_utf8_lossy(&o.stdout).contains("How much each candidate"));
}

// ── A plan that meets an encounter ──────────────────────────────────

const T_CA: f64 = 61000.0;
const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;

/// A state a day before a close approach, 30 km/s past the geocentre, with a
/// periapsis about 115 km above the surface, isotropic 100 km and 5 m/s. The
/// numbers are the grazing prior the library's own survival tests plan.
fn grazer() -> Orbit {
    let e = [
        0.526786923671929,
        0.7600323820408429,
        0.32960976442161605,
        -0.014796662266252113,
        0.008412378377394872,
        0.0036467805908867775,
    ];
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    let (p, vs) = (
        (100.0 / KM_PER_AU).powi(2),
        (5.0e-3 * S_PER_DAY / KM_PER_AU).powi(2),
    );
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = p;
        cov[i + 3][i + 3] = vs;
    }
    let state = empyrean::CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T_CA - 1.0),
        [
            e[0] - v,
            e[1] + 7175.0 / KM_PER_AU,
            e[2],
            e[3] + v,
            e[4],
            e[5],
        ],
        empyrean::Frame::ICRF,
        empyrean::Origin::SSB,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id("grazer")
}

fn grazer_plan(method: empyrean::UncertaintyMethod) -> PlanResult {
    let planned = vec![
        PlannedObservation::optical("500", [0.5, 0.5], Epoch::from_mjd_tdb(T_CA + 0.5)),
        PlannedObservation::optical("500", [0.5, 0.5], Epoch::from_mjd_tdb(T_CA - 0.5)),
    ];
    context()
        .evaluate_plan(
            &grazer(),
            Some("grazer"),
            &planned,
            &PlanningConfig {
                uncertainty_method: method,
                ..PlanningConfig::default()
            },
        )
        .expect("the library plans")
}

const GRAZER_ROWS: &str = "optical,61000.5,tdb,500,0.5,0.5,,,,,\n\
                           optical,60999.5,tdb,500,0.5,0.5,,,,,\n";

fn check_encounter(dir: &Path, fmt: &str, lib: &PlanResult) {
    let read = |stem: &str| read_table(&dir.join(format!("{stem}.{fmt}")));
    let mut diff = 0.0f64;

    let survival = read("plan_survival");
    let enc: Vec<&empyrean::PlanPossibleDestruction> = lib
        .survival
        .iter()
        .flat_map(|s| s.encounters.iter())
        .collect();
    assert_eq!(survival.rows, enc.len(), "{fmt}: survival rows");
    let mut checked = survival.rows;
    if !enc.is_empty() {
        same(
            &survival,
            "epoch_mjd_tdb",
            enc.iter().map(|e| e.epoch.mjd_tdb().unwrap()).collect(),
            &mut diff,
        );
        same(
            &survival,
            "onset_epoch_mjd_tdb",
            enc.iter()
                .map(|e| e.onset_epoch.mjd_tdb().unwrap())
                .collect(),
            &mut diff,
        );
        same(
            &survival,
            "destruction_probability",
            enc.iter().map(|e| e.destruction_probability).collect(),
            &mut diff,
        );
        same(
            &survival,
            "destruction_probability_upper",
            enc.iter()
                .map(|e| e.destruction_probability_upper)
                .collect(),
            &mut diff,
        );
        assert_eq!(
            strings(&survival, "leg"),
            enc.iter()
                .map(|e| e.leg.name().to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            strings(&survival, "rung"),
            enc.iter()
                .map(|e| e.rung.name().to_string())
                .collect::<Vec<_>>()
        );
    }

    let triggers = read("plan_escalation_triggers");
    assert_eq!(triggers.rows, lib.escalation_triggers.len());
    assert_eq!(
        strings(&triggers, "kind"),
        lib.escalation_triggers
            .iter()
            .map(|t| t.name().to_string())
            .collect::<Vec<_>>()
    );
    checked += triggers.rows;

    let gains = read("plan_branch_gains");
    assert_eq!(gains.rows, lib.branch_gains.len());
    same(
        &gains,
        "weight",
        lib.branch_gains.iter().map(|g| g.weight).collect(),
        &mut diff,
    );
    same(
        &gains,
        "gain_nats",
        lib.branch_gains.iter().map(|g| g.gain_nats).collect(),
        &mut diff,
    );
    checked += gains.rows;

    let warnings = read("plan_planning_warnings");
    assert_eq!(warnings.rows, lib.planning_warnings.len());
    assert_eq!(
        strings(&warnings, "kind"),
        lib.planning_warnings
            .iter()
            .map(|w| w.name().to_string())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        strings(&warnings, "message"),
        lib.planning_warnings
            .iter()
            .map(|w| w.message().to_string())
            .collect::<Vec<_>>()
    );
    let products: Vec<(usize, &empyrean::PlanProduct)> = lib
        .planning_warnings
        .iter()
        .enumerate()
        .flat_map(|(i, w)| {
            match w {
                empyrean::PlanningWarning::ProductsPastPossibleDestruction { products, .. }
                | empyrean::PlanningWarning::ProductsDestructionProbabilityNotMeasured {
                    products,
                    ..
                } => products.as_slice(),
                _ => &[],
            }
            .iter()
            .map(move |p| (i, p))
        })
        .collect();
    let table = read("plan_products");
    assert_eq!(table.rows, products.len(), "{fmt}: product rows");
    same(
        &table,
        "warning",
        products.iter().map(|(i, _)| *i as f64).collect(),
        &mut diff,
    );
    checked += warnings.rows + table.rows;

    // The destruction columns of the candidates are the library's, null where
    // it states none.
    let cands = read("plan_candidates");
    same(
        &cands,
        "destruction_probability",
        nan(lib
            .candidates
            .iter()
            .map(|c| c.destruction_probability.map(|d| d.destruction_probability))),
        &mut diff,
    );
    same(
        &cands,
        "destruction_probability_upper",
        nan(lib.candidates.iter().map(|c| {
            c.destruction_probability
                .map(|d| d.destruction_probability_upper)
        })),
        &mut diff,
    );

    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    let r = &record[0];
    match &lib.survival {
        None => assert!(r["survival"].is_null()),
        Some(s) => {
            assert_eq!(
                r["survival"]["destruction_probability"].as_f64().unwrap(),
                s.destruction_probability
            );
            assert_eq!(
                r["survival"]["destruction_probability_upper"]
                    .as_f64()
                    .unwrap(),
                s.destruction_probability_upper
            );
        }
    }
    assert_eq!(
        r["conditioned_through"].is_null(),
        lib.conditioned_through.is_none()
    );
    assert_eq!(
        r["resolved_report_method"],
        lib.resolved_report_method.name()
    );
    assert_eq!(diff, 0.0);
    parity_line("plan_encounter", fmt, checked, diff);
}

#[test]
fn a_plan_that_meets_an_encounter_writes_its_survival_and_its_triggers() {
    let dir = tmp_dir("plan_encounter");
    let input = write_orbits(&dir, vec![grazer()]);
    let plan = write_plan(&dir, GRAZER_ROWS);
    let lib = grazer_plan(empyrean::UncertaintyMethod::auto());
    assert!(
        lib.survival.is_some(),
        "the grazing prior meets an encounter"
    );
    assert!(!lib.escalation_triggers.is_empty() && lib.branch_gains.len() >= 2);
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        ok(&run(
            &input,
            &plan,
            &out,
            fmt,
            &["--uncertainty-method", "auto"],
        ));
        check_encounter(&out, fmt, &lib);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_first_order_plan_names_the_products_past_the_encounter() {
    let dir = tmp_dir("plan_products");
    let input = write_orbits(&dir, vec![grazer()]);
    let plan = write_plan(&dir, "optical,61000.5,tdb,500,0.5,0.5,,,,,\n");
    let planned = vec![PlannedObservation::optical(
        "500",
        [0.5, 0.5],
        Epoch::from_mjd_tdb(T_CA + 0.5),
    )];
    let lib = context()
        .evaluate_plan(
            &grazer(),
            Some("grazer"),
            &planned,
            &PlanningConfig {
                uncertainty_method: empyrean::UncertaintyMethod::FirstOrder,
                ..PlanningConfig::default()
            },
        )
        .expect("the library plans");
    assert!(
        lib.planning_warnings.iter().any(|w| matches!(
            w,
            empyrean::PlanningWarning::ProductsPastPossibleDestruction { .. }
        )),
        "the plan names its products"
    );
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        ok(&run(
            &input,
            &plan,
            &out,
            fmt,
            &["--uncertainty-method", "first-order"],
        ));
        check_encounter(&out, fmt, &lib);
        let products = read_table(&out.join(format!("plan_products.{fmt}")));
        assert!(products.rows > 0);
        assert!(strings(&products, "kind").contains(&"candidate".to_string()));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
