//! `empyrean impacts` and `empyrean b-planes`, run through the real binary and
//! compared, row by row, with the library calls that make the same request,
//! and the refusals each rule has.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, TimeScale, UncertaintyMethod,
};

const END: f64 = 62300.0;

fn apophis() -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        [
            -0.07852649149069046,
            -0.8197480519020646,
            0.04189395153233909,
            0.01987510249688846,
            0.001322088445361402,
            0.0003994960444223522,
        ],
        Frame::EclipticJ2000,
        Origin::SUN,
    );
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-10 } else { 1e-16 };
    }
    state = state.with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id("apophis")
        .with_object_id("99942")
}

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

fn run(
    command: &str,
    input: &std::path::Path,
    out: &std::path::Path,
    fmt: &str,
    extra: &[&str],
) -> std::process::Output {
    let mut args = vec![
        command.to_string(),
        "--input".into(),
        s(input),
        "--end-epoch".into(),
        END.to_string(),
        "--scale".into(),
        "tdb".into(),
        "--out-dir".into(),
        s(out),
        "--format".into(),
        fmt.into(),
    ];
    args.extend(extra.iter().map(|a| a.to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&refs)
}

fn label(m: &UncertaintyMethod) -> &'static str {
    match m {
        UncertaintyMethod::FirstOrder => "first_order",
        UncertaintyMethod::SecondOrder => "second_order",
        UncertaintyMethod::SigmaPoint => "sigma_point",
        UncertaintyMethod::MonteCarlo { .. } => "monte_carlo",
        UncertaintyMethod::Auto => "auto",
        UncertaintyMethod::Mixture { .. } => "gaussian_mixture",
    }
}

fn same(a: Vec<f64>, b: Vec<f64>) -> f64 {
    largest_difference(&a, &b)
}

#[test]
fn impacts_match_the_library_for_several_methods_in_every_format() {
    let dir = tmp_dir("ib_impacts");
    let input = write_orbits(&dir, vec![apophis()]);
    let ctx = context();
    let methods = [
        UncertaintyMethod::FirstOrder,
        UncertaintyMethod::SecondOrder,
        UncertaintyMethod::monte_carlo(60),
    ];
    let lib = ctx
        .compute_impact_probabilities(&[apophis()], Epoch::new(END, TimeScale::TDB), &methods, &[])
        .expect("the library computes");
    assert!(
        !lib.rows.is_empty(),
        "the Apophis arc has an Earth encounter"
    );
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let r = run(
            "impacts",
            &input,
            &out,
            fmt,
            &[
                "--uncertainty-method",
                "first-order,second-order,monte-carlo",
                "--samples",
                "60",
            ],
        );
        ok(&r);
        let t = read_table(&out.join(format!("impact_probabilities.{fmt}")));
        assert_eq!(t.rows, lib.rows.len(), "{fmt}: row count");
        let get = |g: &dyn Fn(&empyrean::ImpactProbability) -> f64| -> Vec<f64> {
            lib.rows.iter().map(g).collect()
        };
        let methods_read: Vec<String> = t.strs("method").into_iter().flatten().collect();
        let methods_lib: Vec<String> = lib.rows.iter().map(|r| label(&r.method).into()).collect();
        assert_eq!(methods_read, methods_lib, "{fmt}: method labels");
        let ids: Vec<String> = t.strs("orbit_id").into_iter().flatten().collect();
        assert!(
            ids.iter().all(|i| i == "apophis"),
            "{fmt}: the caller's own orbit id comes back, not the engine's position label: {ids:?}"
        );
        let mut diff = 0.0f64;
        for (name, want) in [
            ("miss_distance_au", get(&|r| r.miss_distance_au)),
            ("miss_distance_km", get(&|r| r.miss_distance_km)),
            ("effective_radius_km", get(&|r| r.effective_radius_km)),
            ("sigma_distance_km", get(&|r| r.sigma_distance_km)),
            ("ip_linear", get(&|r| r.ip_linear)),
            ("ip_second_order", get(&|r| r.ip_second_order)),
            ("ip_mc", get(&|r| r.ip_mc)),
            (
                "relative_velocity_au_day",
                get(&|r| r.relative_velocity_au_day),
            ),
            ("epochs.mjd", get(&|r| r.epoch.mjd())),
        ] {
            let d = same(t.f64s(name), want);
            assert!(d == 0.0, "{fmt}: {name} differs by {d:e}");
            diff = diff.max(d);
        }
        let samples: Vec<f64> = t.f64s("mc_n_samples");
        for (g, l) in samples.iter().zip(&lib.rows) {
            if l.mc_n_samples == 0 {
                assert!(
                    g.is_nan(),
                    "{fmt}: a method without samples has a null count"
                );
            } else {
                assert_eq!(*g, l.mc_n_samples as f64, "{fmt}: sample count");
            }
        }
        parity_line("impacts", fmt, t.rows, diff);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b_planes_match_the_library_for_several_methods_in_every_format() {
    let dir = tmp_dir("ib_bplanes");
    let input = write_orbits(&dir, vec![apophis()]);
    let ctx = context();
    let methods = [
        UncertaintyMethod::FirstOrder,
        UncertaintyMethod::SecondOrder,
    ];
    let lib = ctx
        .compute_b_planes(&[apophis()], Epoch::new(END, TimeScale::TDB), &methods, &[])
        .expect("the library computes");
    assert!(!lib.rows.is_empty(), "the arc has a B-plane");
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let r = run(
            "b-planes",
            &input,
            &out,
            fmt,
            &["--uncertainty-method", "first-order,second-order"],
        );
        ok(&r);
        let t = read_table(&out.join(format!("b_planes.{fmt}")));
        assert_eq!(t.rows, lib.rows.len(), "{fmt}: row count");
        let get =
            |g: &dyn Fn(&empyrean::BPlane) -> f64| -> Vec<f64> { lib.rows.iter().map(g).collect() };
        let mut diff = 0.0f64;
        for (name, want) in [
            ("b_dot_t_km", get(&|r| r.b_dot_t_km)),
            ("b_dot_r_km", get(&|r| r.b_dot_r_km)),
            ("b_mag_km", get(&|r| r.b_mag_km)),
            ("v_inf_km_s", get(&|r| r.v_inf_km_s)),
            ("body_radius_km", get(&|r| r.body_radius_km)),
            ("cov_tt_km2", get(&|r| r.cov_b_plane[0])),
            ("cov_rr_km2", get(&|r| r.cov_b_plane[2])),
            ("semi_major_3sig_km", get(&|r| r.semi_major_3sig_km)),
        ] {
            let d = same(t.f64s(name), want);
            assert!(d == 0.0, "{fmt}: {name} differs by {d:e}");
            diff = diff.max(d);
        }
        parity_line("b-planes", fmt, t.rows, diff);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_body_filter_keeps_only_that_body() {
    let dir = tmp_dir("ib_body");
    let input = write_orbits(&dir, vec![apophis()]);
    let out = dir.join("out");
    ok(&run("impacts", &input, &out, "json", &["--body", "Moon"]));
    let t = read_table(&out.join("impact_probabilities.json"));
    assert!(
        t.strs("body").into_iter().flatten().all(|b| b == "Moon"),
        "only the Moon is reported"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_rule_is_refused_by_name() {
    let dir = tmp_dir("ib_refuse");
    let input = write_orbits(&dir, vec![apophis()]);
    for command in ["impacts", "b-planes"] {
        for (extra, needle) in [
            (
                vec!["--samples", "50"],
                "--samples needs --uncertainty-method monte-carlo",
            ),
            (
                vec!["--seed", "3"],
                "--seed needs --uncertainty-method monte-carlo",
            ),
            (
                vec![
                    "--uncertainty-method",
                    "first-order,second-order",
                    "--seed",
                    "3",
                ],
                "--seed needs --uncertainty-method monte-carlo",
            ),
            (vec!["--body", "Narnia"], "--body"),
            (vec!["--spk", "/nonexistent/none.bsp"], "--spk"),
        ] {
            let out = dir.join("refused");
            let r = run(command, &input, &out, "json", &extra);
            assert!(!r.status.success(), "{command} {extra:?} must be refused");
            let e = stderr(&r);
            assert!(e.contains(needle), "{command} {extra:?}: {e}");
            assert!(
                !out.join("impact_probabilities.json").exists()
                    && !out.join("b_planes.json").exists()
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_run_writes_its_warnings_file_and_the_help_says_where_it_runs() {
    let dir = tmp_dir("ib_warn");
    let input = write_orbits(&dir, vec![apophis()]);
    let out = dir.join("out");
    ok(&run("impacts", &input, &out, "csv", &[]));
    let w = std::fs::read_to_string(out.join("warnings.json")).expect("warnings.json is written");
    assert!(
        w.trim_start().starts_with('['),
        "a list, empty when nothing was raised: {w}"
    );
    for command in ["impacts", "b-planes", "refine"] {
        let help = run_cli(&[command, "--help"]);
        ok(&help);
        let text = String::from_utf8_lossy(&help.stdout).to_string();
        assert!(
            text.contains("this process"),
            "{command} --help says it runs in this process:\n{text}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `b_mag_km` is the asymptotic impact parameter and the impact row's
/// `miss_distance_km` is the closest-approach distance: \(b = r_p
/// \sqrt{1 + 2\mu/(r_p v_\infty^2)}\). 0.11.0 wrote the closest-approach
/// distance in `b_mag_km`.
#[test]
fn b_mag_is_the_impact_parameter_and_the_miss_distance_the_periapsis_distance() {
    const MU_EARTH_KM3_S2: f64 = 398_600.435_507;
    let dir = tmp_dir("ib_bmag");
    let input = write_orbits(&dir, vec![apophis()]);
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let extra = ["--uncertainty-method", "first-order", "--body", "earth"];
        ok(&run("impacts", &input, &out, fmt, &extra));
        ok(&run("b-planes", &input, &out, fmt, &extra));
        let b = read_table(&out.join(format!("b_planes.{fmt}")));
        let i = read_table(&out.join(format!("impact_probabilities.{fmt}")));
        assert_eq!((b.rows, i.rows), (1, 1), "{fmt}");
        let (r_p, v, b_mag) = (
            i.f64s("miss_distance_km")[0],
            b.f64s("v_inf_km_s")[0],
            b.f64s("b_mag_km")[0],
        );
        let want = r_p * (1.0 + 2.0 * MU_EARTH_KM3_S2 / (r_p * v * v)).sqrt();
        assert!(
            (b_mag - want).abs() / want < 1e-5,
            "{fmt}: |B| = {b_mag} km, expected {want} km from r_p = {r_p} km and v_inf = {v} km/s"
        );
        assert!(
            b_mag > 1.2 * r_p,
            "{fmt}: b_mag_km is not the closest-approach distance"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
