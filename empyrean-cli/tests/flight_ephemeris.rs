//! `empyrean ephemeris` with the uncertainty method, the integrator options
//! and `--spk`, against the library call that makes the same request.

mod common;

use common::*;
use empyrean::{
    AdvancedIntegratorConfig, Context, EphemerisConfig, Frame, ObserverEpoch, Origin,
    PropagationConfig, UncertaintyMethod,
};

const MJD: f64 = 60010.0;

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

fn cli(
    input: &std::path::Path,
    out: &std::path::Path,
    observer: &str,
    extra: &[&str],
    fmt: &str,
) -> std::process::Output {
    let mut args: Vec<String> = [
        "ephemeris",
        "--input",
        &s(input),
        "--observers",
        observer,
        "--epoch",
        &MJD.to_string(),
        "--scale",
        "tdb",
        "--out-dir",
        &s(out),
        "--format",
        fmt,
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    args.extend(extra.iter().map(|a| a.to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_cli(&refs)
}

fn library(
    ctx: &Context,
    observer: &str,
    config: &EphemerisConfig,
) -> Vec<empyrean::EphemerisEntry> {
    let obs = ctx
        .get_observers_at(
            &[observer],
            &[ObserverEpoch::Tdb(MJD)],
            Frame::ICRF,
            Origin::SSB,
        )
        .expect("observers");
    ctx.generate_ephemeris(&[orbit("A", 0.0), orbit("B", 0.02)], &obs, config)
        .expect("the library generates the ephemeris")
        .entries
}

fn difference(t: &Read, lib: &[empyrean::EphemerisEntry]) -> f64 {
    assert_eq!(t.rows, lib.len(), "row count");
    let mut diff = 0.0f64;
    let mut cmp = |name: &str, want: Vec<f64>| {
        let d = largest_difference(&t.f64s(name), &want);
        if d > 0.0 {
            eprintln!(
                "column {name}: differs by {d:e}: file {:?} library {:?}",
                t.f64s(name),
                want
            );
        }
        diff = diff.max(d)
    };
    cmp("ra_deg", lib.iter().map(|e| e.ra_deg).collect());
    cmp("dec_deg", lib.iter().map(|e| e.dec_deg).collect());
    cmp("rho_au", lib.iter().map(|e| e.rho_au).collect());
    // The file names an entry by its two indices, counted from zero.
    cmp(
        "sky_cov_00",
        lib.iter()
            .map(|e| e.covariance.map_or(f64::NAN, |c| c[0][0]))
            .collect(),
    );
    cmp(
        "sky_cov_11",
        lib.iter()
            .map(|e| e.covariance.map_or(f64::NAN, |c| c[1][1]))
            .collect(),
    );
    diff
}

#[test]
fn ephemeris_methods_and_options_match_the_library() {
    let dir = tmp_dir("fe_eph");
    let input = write_orbits(&dir, vec![orbit("A", 0.0), orbit("B", 0.02)]);
    let ctx = context();
    let eps = AdvancedIntegratorConfig {
        epsilon: Some(1e-9),
        ..AdvancedIntegratorConfig::default()
    };
    let cases: Vec<(&str, Vec<&str>, PropagationConfig)> = vec![
        (
            "ephemeris first-order",
            vec![],
            PropagationConfig::default(),
        ),
        (
            "ephemeris second-order",
            vec!["--uncertainty-method", "second-order"],
            PropagationConfig {
                uncertainty_method: UncertaintyMethod::SecondOrder,
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris sigma-point",
            vec!["--uncertainty-method", "sigma-point"],
            PropagationConfig {
                uncertainty_method: UncertaintyMethod::sigma_point(),
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris monte-carlo",
            vec![
                "--uncertainty-method",
                "monte-carlo",
                "--samples",
                "30",
                "--seed",
                "5",
            ],
            PropagationConfig {
                uncertainty_method: UncertaintyMethod::MonteCarlo {
                    n_samples: 30,
                    seed: Some(5),
                },
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris gaussian-mixture",
            vec!["--uncertainty-method", "gaussian-mixture"],
            PropagationConfig {
                uncertainty_method: UncertaintyMethod::gaussian_mixture(),
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris auto",
            vec!["--uncertainty-method", "auto"],
            PropagationConfig {
                uncertainty_method: UncertaintyMethod::Auto,
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris epsilon",
            vec!["--epsilon", "1e-9"],
            PropagationConfig {
                advanced: eps,
                ..PropagationConfig::default()
            },
        ),
        (
            "ephemeris exclude-perturber",
            vec!["--exclude-perturber", "jupiter"],
            PropagationConfig {
                excluded_perturbers: vec!["jupiter".parse().unwrap()],
                ..PropagationConfig::default()
            },
        ),
    ];
    let mut first_rows: Option<Read> = None;
    for (label, extra, propagation) in &cases {
        let lib = library(
            &ctx,
            "500",
            &EphemerisConfig {
                propagation: propagation.clone(),
                ..EphemerisConfig::default()
            },
        );
        for fmt in FORMATS {
            let out = dir.join(format!("{}_{fmt}", label.replace(' ', "_")));
            ok(&cli(&input, &out, "500", extra, fmt));
            let t = read_table(&out.join(format!("ephemeris.{fmt}")));
            let diff = difference(&t, &lib);
            parity_line(label, fmt, t.rows, diff);
            assert!(
                diff == 0.0,
                "{label} ({fmt}): the CLI differs from the library by {diff:e}"
            );
            if fmt == "json" && *label == "ephemeris first-order" {
                first_rows = Some(t);
            } else if fmt == "json" && *label != "ephemeris auto" {
                // (Auto picks first-order for an orbit with no encounter, so
                // its numbers are the first-order ones.) The option moves a number the comparison reads.
                let base = first_rows.as_ref().expect("first-order runs first");
                let moved = ["ra_deg", "dec_deg", "sky_cov_00", "sky_cov_11"]
                    .iter()
                    .any(|c| largest_difference(&t.f64s(c), &base.f64s(c)) > 0.0);
                assert!(moved, "{label}: no column differs from the first-order run");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn spk_attaches_a_spacecraft_kernel_for_an_ephemeris() {
    let dir = tmp_dir("fe_spk");
    let input = write_orbits(&dir, vec![orbit("A", 0.0)]);
    let jwst = data_dir().join("jwst_rec.bsp");
    assert!(jwst.exists(), "the registered data must hold jwst_rec.bsp");

    // Without the file the JWST observatory code has no position.
    let none = cli(&input, &dir.join("none"), "274", &[], "json");
    assert!(!none.status.success(), "274 needs the JWST kernel");

    let mut ctx = context();
    ctx.with_spk(&jwst)
        .expect("the library attaches the kernel");
    let obs = ctx
        .get_observers_at(
            &["274"],
            &[ObserverEpoch::Tdb(MJD)],
            Frame::ICRF,
            Origin::SSB,
        )
        .expect("observers");
    let lib = ctx
        .generate_ephemeris(&[orbit("A", 0.0)], &obs, &EphemerisConfig::default())
        .unwrap()
        .entries;
    for fmt in FORMATS {
        let out = dir.join(format!("with_{fmt}"));
        ok(&cli(&input, &out, "274", &["--spk", &s(&jwst)], fmt));
        let t = read_table(&out.join(format!("ephemeris.{fmt}")));
        let mut diff = 0.0f64;
        diff = diff.max(largest_difference(
            &t.f64s("ra_deg"),
            &lib.iter().map(|e| e.ra_deg).collect::<Vec<_>>(),
        ));
        diff = diff.max(largest_difference(
            &t.f64s("dec_deg"),
            &lib.iter().map(|e| e.dec_deg).collect::<Vec<_>>(),
        ));
        diff = diff.max(largest_difference(
            &t.f64s("rho_au"),
            &lib.iter().map(|e| e.rho_au).collect::<Vec<_>>(),
        ));
        parity_line("ephemeris spk", fmt, t.rows, diff);
        assert!(diff == 0.0, "spk ({fmt}): differs by {diff:e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bad_spk_is_refused_before_the_engine_is_loaded() {
    let dir = tmp_dir("fe_badspk");
    let input = write_orbits(&dir, vec![orbit("A", 0.0)]);
    let text = dir.join("not_a_kernel.bsp");
    std::fs::write(&text, vec![b'x'; 4096]).unwrap();
    let missing = dir.join("missing.bsp");
    let truncated = dir.join("short.bsp");
    std::fs::write(&truncated, b"DAF/SPK ").unwrap();
    // A kernel of the registered set that holds no body empyrean places is
    // the Python `ValueError`; the planetary SPK itself is fine.
    for (path, words) in [
        (&missing, "does not exist"),
        (&text, "not an SPK file"),
        (&truncated, "not an SPK file"),
    ] {
        for command in ["ephemeris", "propagate", "determine"] {
            let mut args: Vec<String> = vec![command.into()];
            match command {
                "ephemeris" => args.extend(
                    [
                        "--input",
                        &s(&input),
                        "--observers",
                        "500",
                        "--epoch",
                        "60010",
                        "--scale",
                        "tdb",
                    ]
                    .map(String::from),
                ),
                "propagate" => args.extend(
                    ["--input", &s(&input), "--epoch", "60010", "--scale", "tdb"].map(String::from),
                ),
                _ => args.push(s(&fixture("2014_AA.psv"))),
            }
            args.extend([
                "--out-dir".into(),
                s(&dir.join("o")),
                "--spk".into(),
                s(path),
            ]);
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let r = run_cli(&refs);
            assert!(!r.status.success(), "{command} --spk {path:?}");
            let e = stderr(&r);
            assert!(
                e.contains(words) && e.contains(&path.display().to_string()),
                "{command}: {e}"
            );
            assert!(
                !e.contains("Loaded context"),
                "{command}: refused only after the context loaded:\n{e}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
