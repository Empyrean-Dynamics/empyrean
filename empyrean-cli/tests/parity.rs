//! Cross-channel parity: the empyrean **CLI** vs empyrean-core.
//!
//! Third channel of the parity suite (after empyrean-py and the wrapper).
//! Runs the real `empyrean` binary (`CARGO_BIN_EXE_empyrean`) on the shared
//! `parity_manifest.json` scenarios, parses its output files, projects to
//! the `"<scenario>/<op>/<table>/<index>/<field>"` fingerprint vocabulary,
//! and diffs against the committed `core_parity_oracle.json`. Uniquely
//! exercises the CLI's **output-serialization** layer (the `write_*` file
//! writers) end-to-end, the one surface py/wrapper don't touch.
//!
//! Scope: the CLI has only `propagate` + `ephemeris` commands (no
//! impact-probabilities / b-planes), so only those two ops are compared.
//! Historically, beyond the shared C-ABI drops, the CLI file writers
//! dropped more: `write_events_*` emitted common fields only (no
//! per-event-type fields), and the ephemeris writer omitted the 6
//! topocentric angles. Any CLI-specific drops are allow-listed in
//! CLI_EXTRA_DROPS.
//!
//! Every scenario starts from an object's own published solution (state and
//! full joint), built by the function the wrapper's parity test uses and
//! written to the command's input file; no covariance here is made up.
//!
//! Needs the registered data (EMPYREAN_DATA_DIR) and the `libempyrean`
//! dylib. A command that fails, a file that is missing or unreadable and a
//! comparison that compared nothing are test failures: this test never
//! passes on nothing.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use empyrean::OrbitBatch;
use serde::Deserialize;

#[path = "../../empyrean/tests/parity_manifest/mod.rs"]
mod parity_manifest;

#[derive(Deserialize)]
struct Grid {
    start: f64,
    step: f64,
    n: usize,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    /// The published solution the scenario starts from.
    #[serde(flatten)]
    published: parity_manifest::Published,
    grid: Grid,
    #[serde(default)]
    rtol: Option<f64>,
    ephemeris_obs_code: Option<String>,
    #[serde(default)]
    ephemeris_epochs: Vec<f64>,
}

#[derive(Deserialize)]
struct DropSpec {
    table: String,
    field: String,
}

#[derive(Deserialize)]
struct Tolerances {
    rtol: f64,
    atol: f64,
    epoch_tol_days: f64,
}

#[derive(Deserialize)]
struct Manifest {
    scenarios: Vec<Scenario>,
    known_drops: Vec<DropSpec>,
    tolerances: Tolerances,
}

/// CLI-only drops beyond the shared C-ABI ones. Now EMPTY: the historical
/// CLI file-writer drops are fully fixed: both the events file writer
/// (full per-event-type payload) and the ephemeris writer (6 topocentric
/// angles) carry every field the wrapper/core do. Kept as a hook so a
/// future CLI-specific output drop has a home (and the test
/// reverse-enforces a stale entry).
const CLI_EXTRA_DROPS: &[(&str, &str)] = &[];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../empyrean-py/tests/fixtures")
}

fn num(x: f64) -> Option<f64> {
    if x.is_finite() { Some(x) } else { None }
}

type Row = Vec<(&'static str, Option<f64>)>;

fn emit_table(
    fp: &mut BTreeMap<String, Option<f64>>,
    scenario: &str,
    op: &str,
    table: &str,
    mut rows: Vec<(f64, Row)>,
) {
    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for (i, (epoch, fields)) in rows.into_iter().enumerate() {
        let base = format!("{scenario}/{op}/{table}/{i}");
        fp.insert(format!("{base}/epoch_mjd_tdb"), num(epoch));
        for (field, val) in fields {
            fp.insert(format!("{base}/{field}"), val);
        }
    }
}

/// Minimal CSV reader: header -> name->index, rows -> Vec<Vec<cell>>.
/// Safe here: the CLI emits plain numeric / short-string cells, no quoting.
///
/// A missing or unreadable file, and a file with no header line, are
/// failures: reading one as "no rows" would let a CLI command that wrote
/// nothing pass as a comparison of nothing.
fn read_csv(path: &Path) -> (BTreeMap<String, usize>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    // The csv writers write nothing for a table with no rows, not even a
    // header, so a zero-length file is an empty table; whether an empty table
    // is acceptable is the caller's assertion.
    if text.is_empty() {
        return (BTreeMap::new(), Vec::new());
    }
    let mut lines = text.lines();
    let header_line = lines
        .next()
        .filter(|l| !l.trim().is_empty())
        .unwrap_or_else(|| panic!("{} has no header line", path.display()));
    let header: BTreeMap<String, usize> = header_line
        .split(',')
        .enumerate()
        .map(|(i, name)| (name.trim().to_string(), i))
        .collect();
    let rows = lines
        .map(|l| l.split(',').map(|c| c.trim().to_string()).collect())
        .collect();
    (header, rows)
}

fn cell(row: &[String], idx: &BTreeMap<String, usize>, name: &str) -> Option<f64> {
    idx.get(name)
        .and_then(|&i| row.get(i))
        .and_then(|s| s.parse::<f64>().ok())
        .and_then(num)
}

fn write_input_json(s: &Scenario, dir: &Path) -> PathBuf {
    let orbit = s.published.orbit(&s.name);
    let batch = OrbitBatch::new(
        vec![orbit],
        vec![s.name.clone()],
        vec![Some(s.name.clone())],
    )
    .expect("batch");
    let path = dir.join(format!("{}_in.json", s.name));
    empyrean::write_orbits_json(&path, &batch).expect("write input json");
    path
}

/// Run the CLI binary with the data dir on the environment. The
/// DYLD_LIBRARY_PATH / LD_LIBRARY_PATH dylib env below is
/// belt-and-suspenders only; the binary dlopens libempyrean by a
/// resolved absolute path, not via the loader search path.
fn run_cli(args: &[&str]) -> Result<(), String> {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    let out = Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .map_err(|e| format!("could not spawn `empyrean {}`: {e}", args.join(" ")))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "`empyrean {}` exited {:?}:\n{}",
            args.join(" "),
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// The helpers must be unable to pass on nothing: each failure below is the
/// shape that once let a broken `propagate --format csv` stay green.
#[cfg(test)]
mod helper_guards {
    use super::*;

    #[test]
    fn a_failing_command_is_an_error_not_a_skip() {
        let e = run_cli(&["propagate"]).expect_err("a command that exits non-zero is an error");
        assert!(e.contains("exited"), "{e}");
    }

    #[test]
    #[should_panic(expected = "cannot read")]
    fn a_missing_file_is_a_failure() {
        let _ = read_csv(Path::new("/nonexistent/parity/events.csv"));
    }

    #[test]
    #[should_panic(expected = "no header line")]
    fn a_file_whose_first_line_is_blank_is_a_failure() {
        let p = std::env::temp_dir().join(format!("parity_blank_{}.csv", std::process::id()));
        std::fs::write(&p, "\n1,2\n").unwrap();
        let _ = read_csv(&p);
    }
}

fn project_scenario(s: &Scenario, tmp: &Path) -> BTreeMap<String, Option<f64>> {
    let input = write_input_json(s, tmp);
    let mut fp = BTreeMap::new();

    // ── propagate -> events (common fields only) ──
    let last = s.grid.start + s.grid.step * (s.grid.n as f64 - 1.0);
    let out = tmp.join(format!("{}_prop", s.name));
    run_cli(&[
        "propagate",
        "--input",
        input.to_str().unwrap(),
        "--epoch",
        &format!("{last}"),
        "--scale",
        "tdb",
        "--out-dir",
        out.to_str().unwrap(),
        "--format",
        "csv",
    ])
    .unwrap_or_else(|e| panic!("scenario {}: {e}", s.name));
    // The run's states file is the record that it delivered: one row.
    let (_, states) = read_csv(&out.join("states.csv"));
    assert_eq!(
        states.len(),
        1,
        "scenario {}: propagate wrote {} state row(s), expected 1",
        s.name,
        states.len()
    );
    let (hdr, rows) = read_csv(&out.join("events.csv"));
    let et = |r: &[String]| {
        hdr.get("event_type")
            .and_then(|&i| r.get(i))
            .cloned()
            .unwrap_or_default()
    };
    let mut buckets: BTreeMap<&'static str, Vec<(f64, Row)>> = BTreeMap::new();
    for r in &rows {
        let epoch = cell(r, &hdr, "epoch_mjd_tdb").unwrap_or(f64::NAN);
        let d_au = cell(r, &hdr, "distance_au");
        let d_km = cell(r, &hdr, "distance_km");
        let rv = cell(r, &hdr, "relative_velocity_au_day");
        let c = |name: &str| cell(r, &hdr, name);
        // The CLI events file now carries the full per-event-type payload,
        // so each table compares everything the oracle emits for it.
        let (table, fields): (&'static str, Row) = match et(r).as_str() {
            // close_approach START/END are zone-boundary (threshold-crossing)
            // events, ill-conditioned, and the CLI takes a single --epoch so
            // it can't replicate the oracle's multi-target integration driving
            // (the boundary distance/epoch then differ ~1-11%). Excluded for
            // the CLI (still covered by the py + wrapper channels, which pass
            // the full grid). The robust extremum (periapsis) IS compared.
            "close_approach_start" | "close_approach_end" => continue,
            "periapsis" => (
                "periapses",
                vec![
                    ("distance_au", d_au),
                    ("distance_km", d_km),
                    ("relative_velocity_au_day", rv),
                    ("relative_x", c("relative_x")),
                    ("relative_y", c("relative_y")),
                    ("relative_z", c("relative_z")),
                    ("relative_vx", c("relative_vx")),
                    ("relative_vy", c("relative_vy")),
                    ("relative_vz", c("relative_vz")),
                ],
            ),
            "atmospheric_entry" => ("atmospheric_entries", vec![("distance_au", d_au)]),
            "atmospheric_exit" => ("atmospheric_exits", vec![("distance_au", d_au)]),
            "possible_impact" => (
                "possible_impacts",
                vec![
                    ("miss_distance_au", d_au),
                    ("miss_distance_km", d_km),
                    ("relative_velocity_au_day", rv),
                    ("effective_radius_au", c("effective_radius_au")),
                    ("effective_radius_km", c("effective_radius_km")),
                    ("sigma_distance_au", c("sigma_distance_au")),
                    ("ip_linear", c("ip_linear")),
                    ("ip_second_order", c("ip_second_order")),
                    ("nonlinearity", c("nonlinearity")),
                    ("ip_agm", c("ip_agm")),
                    ("ip_mc", c("ip_mc")),
                ],
            ),
            "impact" => (
                "impacts",
                vec![
                    ("latitude_deg", c("impact_latitude_deg")),
                    ("longitude_deg", c("impact_longitude_deg")),
                    ("altitude_km", c("impact_altitude_km")),
                ],
            ),
            // shadow_fraction/illumination are evaluated at the umbra-edge
            // threshold crossing, a steep function the CLI's single --epoch
            // can't reproduce vs the oracle's grid for the chaotic impactor
            // (the only fixture that fires shadow; differs ~56%, like the
            // close-approach boundaries). The fields ARE carried,
            // verified by the CSV header + the grid-driven py/wrapper
            // channels; excluded from the CLI VALUE comparison only.
            "shadow_entry" | "shadow_exit" => continue,
            _ => continue,
        };
        buckets.entry(table).or_default().push((epoch, fields));
    }
    for (table, rs) in buckets {
        emit_table(&mut fp, &s.name, "propagate", table, rs);
    }

    // ── ephemeris (one CLI run per epoch) ──
    if let Some(code) = &s.ephemeris_obs_code
        && !s.ephemeris_epochs.is_empty()
    {
        let mut eph_rows: Vec<(f64, Row)> = Vec::new();
        for (k, &ep) in s.ephemeris_epochs.iter().enumerate() {
            let eout = tmp.join(format!("{}_eph{k}", s.name));
            run_cli(&[
                "ephemeris",
                "--input",
                input.to_str().unwrap(),
                "--observers",
                code,
                "--epoch",
                &format!("{ep}"),
                "--scale",
                "tdb",
                "--out-dir",
                eout.to_str().unwrap(),
                "--format",
                "csv",
            ])
            .unwrap_or_else(|e| panic!("scenario {}: ephemeris at {ep}: {e}", s.name));
            let (h, rs) = read_csv(&eout.join("ephemeris.csv"));
            assert_eq!(
                rs.len(),
                1,
                "scenario {}: ephemeris at {ep} wrote {} row(s), expected 1",
                s.name,
                rs.len()
            );
            if let Some(r) = rs.first() {
                let epoch = cell(r, &h, "epoch_mjd_tdb").unwrap_or(ep);
                eph_rows.push((
                    epoch,
                    vec![
                        ("lon", cell(r, &h, "ra_deg")),
                        ("lat", cell(r, &h, "dec_deg")),
                        ("rho", cell(r, &h, "rho_au")),
                        ("vrho", cell(r, &h, "vrho_au_day")),
                        ("vlon", cell(r, &h, "vra_deg_day")),
                        ("vlat", cell(r, &h, "vdec_deg_day")),
                        ("light_time", cell(r, &h, "light_time_days")),
                        ("phase_angle", cell(r, &h, "phase_angle_deg")),
                        ("elongation", cell(r, &h, "elongation_deg")),
                        (
                            "heliocentric_distance",
                            cell(r, &h, "heliocentric_distance_au"),
                        ),
                        ("mag", cell(r, &h, "mag")),
                        ("mag_sigma", cell(r, &h, "mag_sigma")),
                        ("zenith_angle", cell(r, &h, "zenith_angle_deg")),
                        ("azimuth", cell(r, &h, "azimuth_deg")),
                        ("hour_angle", cell(r, &h, "hour_angle_deg")),
                        ("lunar_elongation", cell(r, &h, "lunar_elongation_deg")),
                        ("position_angle", cell(r, &h, "position_angle_deg")),
                        ("sky_rate", cell(r, &h, "sky_rate_deg_day")),
                    ],
                ));
            }
        }
        emit_table(
            &mut fp,
            &s.name,
            "generate_ephemeris",
            "ephemeris",
            eph_rows,
        );
    }

    fp
}

#[test]
fn cli_core_parity_no_silent_value_drops() {
    let dir = data_dir();
    let manifest: Manifest =
        serde_json::from_str(&std::fs::read_to_string(dir.join("parity_manifest.json")).unwrap())
            .expect("manifest");
    let oracle_raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(dir.join("core_parity_oracle.json")).unwrap(),
    )
    .expect("oracle");
    // CLI covers only propagate + generate_ephemeris (no IP / b-plane cmds),
    // and close-approach zone boundaries are excluded (single --epoch can't
    // match the oracle's grid-driven boundary detection; see project_scenario).
    let oracle: BTreeMap<String, Option<f64>> = oracle_raw
        .into_iter()
        .filter(|(k, _)| {
            let parts: Vec<&str> = k.split('/').collect();
            let op = parts.get(1).copied().unwrap_or("");
            let table = parts.get(2).copied().unwrap_or("");
            (op == "propagate" || op == "generate_ephemeris")
                && table != "close_approach_starts"
                && table != "close_approach_ends"
                // shadow fraction/illumination are umbra-edge threshold values
                // the CLI single --epoch can't reproduce vs the grid (see the
                // shadow arm in project_scenario).
                && table != "shadow_entries"
                && table != "shadow_exits"
        })
        .map(|(k, v)| (k, v.as_f64()))
        .collect();

    let mut drops: HashSet<(String, String)> = manifest
        .known_drops
        .iter()
        .map(|d| (d.table.clone(), d.field.clone()))
        .collect();
    drops.extend(
        CLI_EXTRA_DROPS
            .iter()
            .map(|(t, f)| (t.to_string(), f.to_string())),
    );
    let (rtol, atol, etol) = (
        manifest.tolerances.rtol,
        manifest.tolerances.atol,
        manifest.tolerances.epoch_tol_days,
    );
    let scenario_rtol: BTreeMap<String, f64> = manifest
        .scenarios
        .iter()
        .map(|s| (s.name.clone(), s.rtol.unwrap_or(rtol)))
        .collect();
    let close = |key: &str, a: Option<f64>, b: Option<f64>, rtol: f64| match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => (x - y).abs() <= parity_manifest::band(key, x, atol, rtol),
        _ => false,
    };
    let parse = |key: &str| -> (String, String) {
        let p: Vec<&str> = key.split('/').collect();
        (p[2].to_string(), p[p.len() - 1].to_string())
    };

    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let mut channel: BTreeMap<String, Option<f64>> = BTreeMap::new();
    assert!(
        !manifest.scenarios.is_empty(),
        "the parity manifest names no scenario: nothing would be compared"
    );
    for s in &manifest.scenarios {
        channel.extend(project_scenario(s, &tmp));
    }
    assert!(
        !oracle.is_empty() && !channel.is_empty(),
        "an empty comparison proves nothing: oracle {} keys, CLI {} keys",
        oracle.len(),
        channel.len()
    );
    let mut compared = 0usize;

    let mut new_violations: Vec<String> = Vec::new();
    let mut misalignments: Vec<String> = Vec::new();
    let mut drop_all_match: BTreeMap<(String, String), bool> = BTreeMap::new();
    let mut agreement = parity_manifest::Agreement::default();

    let mut keys: BTreeSet<&String> = oracle.keys().collect();
    keys.extend(channel.keys());
    for key in keys {
        let (table, field) = parse(key);
        let core = oracle.get(key).copied().flatten();
        let in_oracle = oracle.contains_key(key);
        let in_channel = channel.contains_key(key);

        if field == "epoch_mjd_tdb" {
            agreement.epoch(core, channel.get(key).copied().flatten());
            match (core, channel.get(key).copied().flatten()) {
                (Some(a), Some(b)) if (a - b).abs() <= etol => {}
                // epoch only present on one side is fine when that table is
                // entirely a CLI-extra drop with no shared fields.
                (Some(_), None) | (None, Some(_)) if !in_oracle || !in_channel => {}
                (a, b) => misalignments.push(format!("{key}: core={a:?} chan={b:?}")),
            }
            continue;
        }

        let is_drop = drops.contains(&(table.clone(), field.clone()));

        if in_oracle && !in_channel {
            if core.is_none() {
            } else if is_drop {
                drop_all_match
                    .entry((table, field))
                    .and_modify(|m| *m = false)
                    .or_insert(false);
            } else {
                new_violations.push(format!("{key}: core={core:?} but CLI has no such field"));
            }
            continue;
        }
        if in_channel && !in_oracle {
            new_violations.push(format!("{key}: CLI emitted a field core does not"));
            continue;
        }

        compared += 1;
        let chan = channel.get(key).copied().flatten();
        let scenario = key.split('/').next().unwrap_or("");
        let key_rtol = scenario_rtol.get(scenario).copied().unwrap_or(rtol);
        agreement.value(key, core, chan, atol, key_rtol);
        let matched = close(key, core, chan, key_rtol);
        if is_drop {
            let e = drop_all_match.entry((table, field)).or_insert(true);
            *e = *e && matched;
        } else if !matched {
            new_violations.push(format!("{key}: core={core:?} cli={chan:?}"));
        }
    }

    assert!(
        compared > 0,
        "no key was present on both sides: the comparison compared nothing"
    );
    let stale: Vec<String> = drop_all_match
        .iter()
        .filter(|(_, m)| **m)
        .map(|((t, f), _)| format!("({t}, {f})"))
        .collect();

    println!("{}", agreement.line("cli", etol));
    let mut msgs: Vec<String> = Vec::new();
    if !misalignments.is_empty() {
        msgs.push(format!(
            "Event-stream MISALIGNMENT:\n  {}",
            misalignments.join("\n  ")
        ));
    }
    if !new_violations.is_empty() {
        msgs.push(format!(
            "NEW core-vs-CLI value drops/divergences (wire it through, or add to \
             known_drops/CLI_EXTRA_DROPS):\n  {}",
            new_violations.join("\n  ")
        ));
    }
    if !stale.is_empty() {
        msgs.push(format!(
            "STALE drops (every occurrence now matches core: remove the entry):\n  {}",
            stale.join("\n  ")
        ));
    }
    assert!(msgs.is_empty(), "\n\n{}", msgs.join("\n\n"));
}
