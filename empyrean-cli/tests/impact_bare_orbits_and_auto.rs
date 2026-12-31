//! `empyrean impacts` refuses an orbit that declares no covariance, and
//! `impacts` and `b-planes` write what `Auto` decided.
//!
//! An impact probability is the share of an orbit's uncertainty that meets the
//! body, so `impacts` exits nonzero for a batch holding an orbit that declares
//! none, writes no table and names that orbit (and only that one) by the input
//! file's `orbit_id`; `b-planes` still answers for it with its nominal plane.
//! Under `--uncertainty-method auto` both commands write `auto.json` by the
//! writer `propagate` uses, with the method on each record; under an explicit
//! method it holds empty lists.
//!
//! The grazer is an Earth flyby at 30 km/s with a 6803.5 km impact parameter,
//! seeded one day before closest approach with a 100 km isotropic position
//! sigma and 5 m/s along the velocity.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{CoordinateState, Epoch, Frame, Orbit, Origin};
use serde_json::Value;

const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
const T_CA: f64 = 60010.0;
const OBLIQUITY_RAD: f64 = 84381.448 / 3600.0 * std::f64::consts::PI / 180.0;

fn ecl(v: [f64; 3]) -> [f64; 3] {
    let (s, c) = OBLIQUITY_RAD.sin_cos();
    [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]
}

fn grazer(id: &str, covered: bool) -> Orbit {
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    let r = ecl([-v, 6803.5 / KM_PER_AU, 0.0]);
    let w = ecl([v, 0.0, 0.0]);
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T_CA - 1.0),
        [r[0], r[1], r[2], w[0], w[1], w[2]],
        Frame::EclipticJ2000,
        Origin::EARTH,
    );
    if covered {
        let mut cov = [[0.0_f64; 6]; 6];
        let s_pos = 100.0 / KM_PER_AU;
        let s_vel = 5.0e-3 * S_PER_DAY / KM_PER_AU;
        let u = [w[0] / v, w[1] / v, w[2] / v];
        for i in 0..3 {
            cov[i][i] = s_pos * s_pos;
            cov[i + 3][i + 3] = 1e-20;
            for j in 0..3 {
                cov[i + 3][j + 3] += s_vel * s_vel * u[i] * u[j];
            }
        }
        state = state.with_covariance(cov);
    }
    Orbit::new(state).with_orbit_id(id).with_object_id(id)
}

/// `command` over `orbits` under `method`, written as json into a fresh
/// directory.
fn run(
    tag: &str,
    command: &str,
    orbits: Vec<Orbit>,
    method: &str,
    extra: &[&str],
) -> (std::process::Output, std::path::PathBuf) {
    let dir = tmp_dir(&format!("ibo_{tag}_{command}"));
    let input = write_orbits(&dir, orbits);
    let out = dir.join("out");
    let end = (T_CA + 1.0).to_string();
    let o = run_cli(
        &[
            command,
            "--input",
            &s(&input),
            "--end-epoch",
            &end,
            "--scale",
            "tdb",
            "--out-dir",
            &s(&out),
            "--format",
            "json",
            "--uncertainty-method",
            method,
        ]
        .iter()
        .chain(extra)
        .copied()
        .collect::<Vec<_>>(),
    );
    (o, out)
}

fn auto_doc(out: &std::path::Path) -> Value {
    let text = std::fs::read_to_string(out.join("auto.json")).expect("auto.json is written");
    serde_json::from_str(&text).expect("auto.json is JSON")
}

/// `doc`'s records of `list` with the named keys removed.
fn records(doc: &Value, list: &str, drop: &[&str]) -> Vec<Value> {
    doc[list]
        .as_array()
        .unwrap_or_else(|| panic!("{list} is a list"))
        .iter()
        .map(|r| {
            let mut r = r.clone();
            for k in drop {
                r.as_object_mut().unwrap().remove(*k);
            }
            r
        })
        .collect()
}

#[test]
fn a_bare_orbit_refuses_impacts_by_name_and_b_planes_answers() {
    let orbits = || vec![grazer("covered one", true), grazer("bare one", false)];
    let (o, out) = run(
        "bare",
        "impacts",
        orbits(),
        "first-order",
        &["--body", "Earth"],
    );
    let text = stderr(&o);
    assert!(!o.status.success(), "impacts must refuse:\n{text}");
    assert_eq!(o.status.code(), Some(1), "{text}");
    assert!(text.contains("\"bare one\""), "{text}");
    assert!(text.contains("the batch failed on orbit 1"), "{text}");
    assert!(!text.contains("covered one"), "{text}");
    assert!(!text.contains("orbit_1"), "no positional id:\n{text}");
    assert!(
        !out.join("impact_probabilities.json").exists(),
        "no table is written"
    );

    let (o, out) = run(
        "bare",
        "b-planes",
        orbits(),
        "first-order",
        &["--body", "Earth"],
    );
    ok(&o);
    let t = read_table(&out.join("b_planes.json"));
    let ids: Vec<Option<String>> = t.strs("orbit_id");
    let bare = ids
        .iter()
        .filter(|i| i.as_deref() == Some("bare one"))
        .count();
    assert_eq!(bare, 1, "the bare orbit's nominal plane: {ids:?}");
}

#[test]
fn auto_writes_what_propagate_writes_with_the_method_and_an_explicit_method_nothing() {
    for command in ["impacts", "b-planes"] {
        // The decision `propagate` writes for the same run.
        let dir = tmp_dir(&format!("ibo_prop_{command}"));
        let input = write_orbits(&dir, vec![grazer("grazer", true)]);
        let pout = dir.join("out");
        let epoch = (T_CA + 1.0).to_string();
        let o = run_cli(&[
            "propagate",
            "--input",
            &s(&input),
            "--epoch",
            &epoch,
            "--scale",
            "tdb",
            "--uncertainty-method",
            "auto",
            // The impact and B-plane calls fly the engine's own tolerance
            // (1e-9); propagate's default is 1e-7.
            "--epsilon",
            "1e-9",
            "--out-dir",
            &s(&pout),
            "--format",
            "json",
        ]);
        ok(&o);
        let want = auto_doc(&pout);

        let (o, out) = run("auto", command, vec![grazer("grazer", true)], "auto", &[]);
        ok(&o);
        assert!(
            stderr(&o).contains("Auto [auto], grazer: gate"),
            "the decision is printed with its method:\n{}",
            stderr(&o)
        );
        let got = auto_doc(&out);
        for list in ["decisions", "windows"] {
            assert_eq!(
                records(&got, list, &["method"]),
                records(&want, list, &[]),
                "{command} {list}"
            );
            assert!(
                records(&got, list, &[])
                    .iter()
                    .all(|r| r["method"] == "auto"),
                "{command} {list}: the method on each record"
            );
        }
        assert_eq!(got["decisions"].as_array().unwrap().len(), 1);
        // The one row of the orbit: no states table to index.
        assert_eq!(
            records(&got, "row_bases", &["method"]),
            records(&want, "row_bases", &["row_index"]),
            "{command} row_bases"
        );
        let basis = &got["row_bases"][0];
        assert_eq!(basis["method"], "auto");
        assert_eq!(basis["climb"], "rows_past_possible_destruction");
        assert_eq!(basis["climb_body"], "Earth");
        let p = basis["climb_destruction_probability"].as_f64().unwrap();
        assert!((0.28..0.34).contains(&p), "destruction probability {p}");

        // An explicit method over a stale file writes empty lists.
        let dir = tmp_dir(&format!("ibo_first_{command}"));
        let input = write_orbits(&dir, vec![grazer("grazer", true)]);
        let fout = dir.join("out");
        std::fs::create_dir_all(&fout).unwrap();
        std::fs::write(fout.join("auto.json"), "{\"decisions\": [{\"stale\": 1}]}").unwrap();
        let end = (T_CA + 1.0).to_string();
        let o = run_cli(&[
            command,
            "--input",
            &s(&input),
            "--end-epoch",
            &end,
            "--scale",
            "tdb",
            "--out-dir",
            &s(&fout),
            "--format",
            "json",
            "--uncertainty-method",
            "first-order",
        ]);
        ok(&o);
        let none = auto_doc(&fout);
        for list in ["decisions", "windows", "row_bases"] {
            assert_eq!(none[list], Value::Array(vec![]), "{command} {list}");
        }
    }
}

/// The grazer's flyby with a 3000 km impact parameter, so it strikes the
/// Earth, with a covariance that declares the z position exactly known when
/// `flat` (a state coordinate Monte Carlo cannot draw from).
fn impactor(id: &str, flat: bool) -> Orbit {
    let v = 30.0 * S_PER_DAY / KM_PER_AU;
    let r = ecl([-v, 3000.0 / KM_PER_AU, 0.0]);
    let w = ecl([v, 0.0, 0.0]);
    let sigma = 1.0 / KM_PER_AU;
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = if flat && i == 2 { 0.0 } else { sigma * sigma };
        cov[i + 3][i + 3] = 1e-20;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T_CA - 1.0),
        [r[0], r[1], r[2], w[0], w[1], w[2]],
        Frame::EclipticJ2000,
        Origin::EARTH,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id).with_object_id(id)
}

#[test]
fn a_zero_variance_impactor_is_refused_by_both_commands_under_monte_carlo_and_answers_first_order()
{
    for (command, table) in [
        ("impacts", "impact_probabilities.json"),
        ("b-planes", "b_planes.json"),
    ] {
        let (o, out) = run(
            "flat",
            command,
            vec![impactor("flat impactor", true)],
            "monte-carlo",
            &["--body", "Earth", "--samples", "64", "--seed", "7"],
        );
        let text = stderr(&o);
        assert_eq!(o.status.code(), Some(1), "{command} must refuse:\n{text}");
        assert!(text.contains("\"flat impactor\""), "{command}: {text}");
        assert!(
            !text.contains("orbit_0"),
            "{command}: no positional id:\n{text}"
        );
        assert!(!out.join(table).exists(), "{command}: no table is written");

        let (o, out) = run(
            "flat_first",
            command,
            vec![impactor("flat impactor", true)],
            "first-order",
            &["--body", "Earth"],
        );
        assert!(o.status.success(), "{command} answers:\n{}", stderr(&o));
        assert!(out.join(table).exists(), "{command}: its table is written");
    }
}
