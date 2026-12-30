//! The options of `propagate` and `ephemeris` that choose the uncertainty
//! method, the integrator tolerance, the perturbers and the dense output, and
//! `--spk`. Each is run through the real binary and compared, row by row, with
//! the library call that makes the same request.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{
    AdvancedIntegratorConfig, Context, CoordinateState, DenseOrigin, Epoch, EventConfig, Frame,
    Orbit, Origin, PropagationConfig, TimeScale, UncertaintyMethod,
};

fn apophis(with_covariance: bool) -> Orbit {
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
    if with_covariance {
        let mut cov = [[0.0; 6]; 6];
        for (k, row) in cov.iter_mut().enumerate() {
            row[k] = if k < 3 { 1e-10 } else { 1e-16 };
        }
        state = state.with_covariance(cov);
    }
    Orbit::new(state)
        .with_orbit_id("apophis")
        .with_object_id("99942")
}

const APOPHIS_TARGET: f64 = 62300.0;

fn context() -> Context {
    Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads")
}

fn propagate_cli(
    input: &std::path::Path,
    out: &std::path::Path,
    extra: &[&str],
    fmt: &str,
) -> std::process::Output {
    let mut args = vec![
        "propagate".to_string(),
        "--input".into(),
        s(input),
        "--epoch".into(),
        APOPHIS_TARGET.to_string(),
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

/// The elements and covariance diagonal of the CLI's states, against the
/// library's, as the largest difference.
fn states_difference(
    out: &std::path::Path,
    config: &PropagationConfig,
    orbit: &Orbit,
) -> (usize, f64) {
    let ctx = context();
    let lib = ctx
        .propagate(
            std::slice::from_ref(orbit),
            &[Epoch::new(APOPHIS_TARGET, TimeScale::TDB)],
            config,
        )
        .expect("the library propagates");
    let cli = empyrean::read_orbits_json(out.join("states.json")).expect("read the CLI states");
    assert_eq!(cli.orbits.len(), lib.states.len());
    let mut a = Vec::new();
    let mut b = Vec::new();
    for (c, l) in cli.orbits.iter().zip(&lib.states) {
        a.extend_from_slice(&c.state.elements);
        b.extend_from_slice(&[
            l.position[0],
            l.position[1],
            l.position[2],
            l.velocity[0],
            l.velocity[1],
            l.velocity[2],
        ]);
        let cc = c.state.covariance.expect("the CLI wrote a covariance");
        let lc = l.covariance.expect("the library carries a covariance");
        for i in 0..6 {
            for j in 0..6 {
                a.push(cc[i][j]);
                b.push(lc[i][j]);
            }
        }
    }
    (lib.states.len(), largest_difference(&a, &b))
}

fn assert_exact(label: &str, fmt: &str, rows: usize, diff: f64) {
    parity_line(label, fmt, rows, diff);
    // Text formats print a number with enough digits to read back whole; the
    // two sides ran the same engine on the same input.
    assert!(
        diff == 0.0,
        "{label} ({fmt}): the CLI differs from the library by {diff:e}"
    );
}

#[test]
fn propagate_uncertainty_options_match_the_library_in_every_format() {
    let dir = tmp_dir("fo_prop");
    let input = write_orbits(&dir, vec![apophis(true)]);
    let cases: Vec<(&str, Vec<&str>, UncertaintyMethod)> = vec![
        (
            "propagate gaussian-mixture",
            vec!["--uncertainty-method", "gaussian-mixture"],
            UncertaintyMethod::gaussian_mixture(),
        ),
        (
            "propagate monte-carlo samples seed",
            vec![
                "--uncertainty-method",
                "monte-carlo",
                "--samples",
                "40",
                "--seed",
                "7",
            ],
            UncertaintyMethod::MonteCarlo {
                n_samples: 40,
                seed: Some(7),
            },
        ),
    ];
    for (label, extra, method) in &cases {
        for fmt in ["json", "parquet", "csv"] {
            let out = dir.join(format!("out_{}_{fmt}", label.replace(' ', "_")));
            let r = propagate_cli(&input, &out, extra, fmt);
            ok(&r);
            let config = PropagationConfig {
                uncertainty_method: method.clone(),
                ..PropagationConfig::default()
            };
            if fmt == "json" {
                let (rows, diff) = states_difference(&out, &config, &apophis(true));
                assert_exact(label, fmt, rows, diff);
            } else {
                // The other formats carry the same row: compare the states
                // table with the JSON run's, column by column.
                let json_out = dir.join(format!("out_{}_json", label.replace(' ', "_")));
                let a = read_table(&out.join(format!("states.{fmt}")));
                let b = read_table(&json_out.join("states.json"));
                assert_eq!(a.rows, b.rows);
                let mut diff = 0.0f64;
                for name in b.names() {
                    if let (Ok(x), Ok(y)) = (
                        std::panic::catch_unwind(|| a.f64s(&name)),
                        std::panic::catch_unwind(|| b.f64s(&name)),
                    ) {
                        diff = diff.max(largest_difference(&x, &y));
                    }
                }
                parity_line(label, fmt, a.rows, diff);
                assert!(diff == 0.0, "{label}: {fmt} differs from json by {diff:e}");
            }
        }
    }
    // The seed reaches the draw: another seed is another cloud.
    let other = dir.join("out_seed8");
    ok(&propagate_cli(
        &input,
        &other,
        &[
            "--uncertainty-method",
            "monte-carlo",
            "--samples",
            "40",
            "--seed",
            "8",
        ],
        "json",
    ));
    let config = PropagationConfig {
        uncertainty_method: UncertaintyMethod::MonteCarlo {
            n_samples: 40,
            seed: Some(7),
        },
        ..PropagationConfig::default()
    };
    let (_, diff) = states_difference(&other, &config, &apophis(true));
    assert!(
        diff > 0.0,
        "seed 8 gave the seed 7 cloud: the seed is not read"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn propagate_epsilon_and_excluded_perturbers_match_the_library() {
    let dir = tmp_dir("fo_eps");
    let input = write_orbits(&dir, vec![apophis(true)]);
    let default = {
        let out = dir.join("default");
        ok(&propagate_cli(&input, &out, &[], "json"));
        out
    };
    let cases: Vec<(&str, Vec<&str>, PropagationConfig)> = vec![
        (
            "propagate epsilon",
            vec!["--epsilon", "1e-9"],
            PropagationConfig {
                advanced: AdvancedIntegratorConfig {
                    epsilon: Some(1e-9),
                    ..AdvancedIntegratorConfig::default()
                },
                ..PropagationConfig::default()
            },
        ),
        (
            "propagate exclude-perturber",
            vec![
                "--exclude-perturber",
                "jupiter",
                "--exclude-perturber",
                "asteroid_433",
            ],
            PropagationConfig {
                excluded_perturbers: vec![
                    "jupiter".parse().unwrap(),
                    "asteroid_433".parse().unwrap(),
                ],
                ..PropagationConfig::default()
            },
        ),
    ];
    for (label, extra, config) in &cases {
        let out = dir.join(label.replace(' ', "_"));
        ok(&propagate_cli(&input, &out, extra, "json"));
        let (rows, diff) = states_difference(&out, config, &apophis(true));
        assert_exact(label, "json", rows, diff);
        // The option moves the answer, so the comparison above could fail.
        let cli_default = empyrean::read_orbits_json(default.join("states.json")).unwrap();
        let cli_option = empyrean::read_orbits_json(out.join("states.json")).unwrap();
        assert_ne!(
            cli_default.orbits[0].state.elements, cli_option.orbits[0].state.elements,
            "{label}: the option did not move the state"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dense_output_writes_the_encounter_points_the_library_returns() {
    let dir = tmp_dir("fo_dense");
    let input = write_orbits(&dir, vec![apophis(true)]);
    for (origin_arg, origin) in [
        ("bodycentric", DenseOrigin::Bodycentric),
        ("barycentric", DenseOrigin::Barycentric),
    ] {
        let config = PropagationConfig {
            events: EventConfig {
                dense_output: true,
                dense_output_cadence_days: 1.0 / 24.0,
                dense_origin: origin,
                ..EventConfig::default()
            },
            ..PropagationConfig::default()
        };
        let lib = context()
            .propagate(
                &[apophis(true)],
                &[Epoch::new(APOPHIS_TARGET, TimeScale::TDB)],
                &config,
            )
            .expect("the library propagates")
            .encounters;
        assert!(
            lib.len() > 10,
            "the orbit has a dense encounter: {} points",
            lib.len()
        );
        for fmt in FORMATS {
            let out = dir.join(format!("out_{origin_arg}_{fmt}"));
            let r = propagate_cli(
                &input,
                &out,
                &[
                    "--dense-output",
                    "--dense-output-cadence-days",
                    &(1.0f64 / 24.0).to_string(),
                    "--dense-origin",
                    origin_arg,
                ],
                fmt,
            );
            ok(&r);
            let t = read_table(&out.join(format!("encounters.{fmt}")));
            assert_eq!(t.rows, lib.len(), "{origin_arg} {fmt}: row count");
            let mut diff = 0.0f64;
            let cmp = |name: &str, want: Vec<f64>, diff: &mut f64| {
                *diff = diff.max(largest_difference(&t.f64s(name), &want));
            };
            cmp(
                "coordinates.epochs.mjd",
                lib.iter().map(|p| p.epoch.mjd()).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.x",
                lib.iter().map(|p| p.position[0]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.y",
                lib.iter().map(|p| p.position[1]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.z",
                lib.iter().map(|p| p.position[2]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.vx",
                lib.iter().map(|p| p.velocity[0]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.vy",
                lib.iter().map(|p| p.velocity[1]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.vz",
                lib.iter().map(|p| p.velocity[2]).collect(),
                &mut diff,
            );
            cmp(
                "coordinates.covariance.cov_x_x",
                lib.iter()
                    .map(|p| p.covariance.map_or(f64::NAN, |c| c[0][0]))
                    .collect(),
                &mut diff,
            );
            cmp(
                "coordinates.covariance.cov_vz_vz",
                lib.iter()
                    .map(|p| p.covariance.map_or(f64::NAN, |c| c[5][5]))
                    .collect(),
                &mut diff,
            );
            cmp(
                "coordinates.covariance.cov_x_vy",
                lib.iter()
                    .map(|p| p.covariance.map_or(f64::NAN, |c| c[4][0]))
                    .collect(),
                &mut diff,
            );
            cmp(
                "distance_km",
                lib.iter()
                    .map(|p| p.distance_km.unwrap_or(f64::NAN))
                    .collect(),
                &mut diff,
            );
            assert_eq!(
                t.strs("body"),
                lib.iter()
                    .map(|p| Some(p.body.to_string()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                t.strs("coordinates.origin"),
                lib.iter()
                    .map(|p| Some(p.origin.to_string()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                t.f64s("encounter"),
                lib.iter().map(|p| p.encounter as f64).collect::<Vec<_>>()
            );
            assert_exact(
                &format!("propagate dense-output {origin_arg}"),
                fmt,
                t.rows,
                diff,
            );
        }
    }
    // Without --dense-output the file is there and empty, so a reused
    // directory never keeps an earlier run's points.
    let out = dir.join("none");
    ok(&propagate_cli(&input, &out, &[], "csv"));
    assert_eq!(read_table(&out.join("encounters.csv")).rows, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_option_the_chosen_method_does_not_use_is_refused_by_name() {
    let dir = tmp_dir("fo_refuse");
    let input = write_orbits(&dir, vec![orbit("a", 0.0)]);
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["--samples", "10"], "--samples"),
        (vec!["--seed", "3"], "--seed"),
        (
            vec!["--uncertainty-method", "sigma-point", "--samples", "10"],
            "--samples",
        ),
        (
            vec!["--uncertainty-method", "gaussian-mixture", "--seed", "3"],
            "--seed",
        ),
        (vec!["--epsilon", "0"], "--epsilon"),
        (vec!["--epsilon=-1e-7"], "--epsilon"),
        (
            vec!["--exclude-perturber", "nowhere"],
            "--exclude-perturber",
        ),
        (
            vec!["--dense-output-cadence-days", "0.1"],
            "--dense-output-cadence-days",
        ),
        (vec!["--dense-origin", "barycentric"], "--dense-origin"),
        (vec!["--spk", "/nonexistent/none.bsp"], "--spk"),
    ];
    for (extra, named) in cases {
        let out = dir.join("out");
        let r = {
            let mut args = vec!["propagate", "--input"];
            let i = s(&input);
            let o = s(&out);
            args.push(&i);
            args.extend(["--epoch", "60100", "--scale", "tdb", "--out-dir", &o]);
            args.extend(extra.iter().copied());
            run_cli(&args)
        };
        assert!(!r.status.success(), "{extra:?} should be refused");
        let e = stderr(&r);
        assert!(
            e.contains(named),
            "{extra:?}: the refusal must name {named}:\n{e}"
        );
        assert!(
            !out.join("states.parquet").exists(),
            "{extra:?}: nothing is written"
        );
    }
    // The same rule on ephemeris.
    let r = run_cli(&[
        "ephemeris",
        "--input",
        &s(&input),
        "--observers",
        "500",
        "--epoch",
        "60100",
        "--scale",
        "tdb",
        "--out-dir",
        &s(&dir.join("e")),
        "--seed",
        "3",
    ]);
    assert!(
        !r.status.success() && stderr(&r).contains("--seed"),
        "{}",
        stderr(&r)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
