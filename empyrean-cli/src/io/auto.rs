//! What `--uncertainty-method auto` chose, for `propagate`, `impacts` and
//! `b-planes`.
//!
//! `Auto` takes no configuration; the engine decides per orbit whether the
//! close-approach gate opens, which windows it escalates and which rows it
//! climbs to a Monte Carlo run, and per row why each carries its rung. The
//! decision is printed to stderr and written as `auto.json` beside the
//! states: `decisions` (one per orbit that ran `Auto`), `windows` (one per
//! close-approach window) and `row_bases` (one per delivered row), every
//! field typed and a field the engine did not form absent, never zero. The
//! file is written, empty lists included, whenever the method is `Auto`.
//! `impacts` and `b-planes` write the same document, one record per orbit of
//! each `Auto` method, each with its `method`, and no `row_index` (their
//! result has no states table).

use std::path::Path;

use anyhow::{Context, Result};
use empyrean::{PropagationResult, WarningValue};

use crate::io::warnings::json_value;

fn object(prefix: &[(&str, String)], fields: &[(&'static str, WarningValue)]) -> Result<String> {
    let mut parts: Vec<String> = prefix
        .iter()
        .map(|(k, v)| format!("\"{k}\": {v}"))
        .collect();
    for (k, v) in fields {
        parts.push(format!("\"{k}\": {}", json_value(v)?));
    }
    Ok(format!("    {{{}}}", parts.join(", ")))
}

fn quote(s: &str) -> String {
    format!("\"{}\"", crate::io::status::json_escape(s))
}

/// The rows of `result` that belong to input orbit `k`: `(row_index, state)`.
fn orbit_rows(
    result: &PropagationResult,
    k: usize,
) -> impl Iterator<Item = (usize, &empyrean::PropagatedState)> {
    let (first, n) = match result.outcomes.get(k) {
        Some(empyrean::OrbitOutcome::Delivered {
            first_row,
            num_rows,
        }) => (*first_row, *num_rows),
        _ => (0, 0),
    };
    result.states[first..first + n]
        .iter()
        .enumerate()
        .map(move |(i, s)| (first + i, s))
}

/// The label the Python tables give a method.
fn method_label(m: &empyrean::UncertaintyMethod) -> &'static str {
    use empyrean::UncertaintyMethod as M;
    match m {
        M::FirstOrder => "first_order",
        M::SecondOrder => "second_order",
        M::SigmaPoint => "sigma_point",
        M::MonteCarlo { .. } => "monte_carlo",
        M::Auto => "auto",
        M::Mixture { .. } => "gaussian_mixture",
    }
}

/// One run's statement: the method that made it (`None` for `propagate`,
/// whose one method is the command's), each input orbit's decision and the
/// bases of its rows with their `row_index` (`None` where there is no
/// `states` table to index, as in an impact or B-plane result).
struct Run<'a> {
    method: Option<&'static str>,
    decisions: &'a [Option<empyrean::AutoDecision>],
    rows: Vec<Vec<(Option<usize>, &'a empyrean::AutoRowBasis)>>,
}

/// The decisions, windows and row bases of `runs` as the JSON document
/// `auto.json`. Where a run names its method, every record carries it as
/// `method`.
fn document(runs: &[Run<'_>], orbit_ids: &[String]) -> Result<String> {
    let mut decisions = Vec::new();
    let mut windows = Vec::new();
    let mut row_bases = Vec::new();
    for run in runs {
        for (k, decision) in run.decisions.iter().enumerate() {
            let id = orbit_ids
                .get(k)
                .cloned()
                .unwrap_or_else(|| format!("orbit_{k}"));
            let mut who = vec![("orbit_id", quote(&id)), ("orbit_index", k.to_string())];
            if let Some(m) = run.method {
                who.push(("method", quote(m)));
            }
            let Some(d) = decision else { continue };
            decisions.push(object(&who, &d.fields())?);
            for (w_index, w) in d.windows.iter().enumerate() {
                let mut prefix = who.clone();
                prefix.push(("window_index", w_index.to_string()));
                windows.push(object(
                    &prefix,
                    &w.fields().context("could not read a window's fields")?,
                )?);
            }
            for (row_index, b) in run.rows.get(k).into_iter().flatten() {
                let mut prefix = who.clone();
                if let Some(i) = row_index {
                    prefix.push(("row_index", i.to_string()));
                }
                row_bases.push(object(&prefix, &b.fields())?);
            }
        }
    }
    let list = |v: &[String]| {
        if v.is_empty() {
            "[]".to_string()
        } else {
            format!("[\n{}\n  ]", v.join(",\n"))
        }
    };
    Ok(format!(
        "{{\n  \"decisions\": {},\n  \"windows\": {},\n  \"row_bases\": {}\n}}\n",
        list(&decisions),
        list(&windows),
        list(&row_bases)
    ))
}

/// The decisions, windows and row bases of a propagation as the JSON document
/// `auto.json`.
pub fn auto_json(result: &PropagationResult, orbit_ids: &[String]) -> Result<String> {
    let rows = (0..result.auto_decisions.len())
        .map(|k| {
            orbit_rows(result, k)
                .filter_map(|(i, s)| s.auto_basis.as_deref().map(|b| (Some(i), b)))
                .collect()
        })
        .collect();
    document(
        &[Run {
            method: None,
            decisions: &result.auto_decisions,
            rows,
        }],
        orbit_ids,
    )
}

/// What `Auto` decided in an impact or B-plane call, as the document
/// `auto.json`, by the same writer as a propagation's: one record per input
/// orbit of each `Auto` method, each carrying `method`, and no `row_index`.
pub fn auto_json_of_methods(auto: &[empyrean::MethodAuto], orbit_ids: &[String]) -> Result<String> {
    let runs: Vec<Run<'_>> = auto
        .iter()
        .map(|m| Run {
            method: Some(method_label(&m.method)),
            decisions: &m.decisions,
            rows: m
                .row_bases
                .iter()
                .map(|b| b.iter().map(|b| (None, b)).collect())
                .collect(),
        })
        .collect();
    document(&runs, orbit_ids)
}

/// Print what `Auto` chose, one line per orbit.
pub fn report_auto(result: &PropagationResult, orbit_ids: &[String]) {
    report_decisions(&result.auto_decisions, orbit_ids, None);
}

fn report_decisions(
    decisions: &[Option<empyrean::AutoDecision>],
    orbit_ids: &[String],
    method: Option<&str>,
) {
    for (k, decision) in decisions.iter().enumerate() {
        let Some(d) = decision else { continue };
        let id = orbit_ids.get(k).map_or("?", String::as_str);
        let gate = match &d.gate {
            Some(g) => format!(
                "gate {} (max linear IP {}), second pass {}",
                if g.opened { "opened" } else { "closed" },
                g.max_ip_linear
                    .map_or("none".to_string(), |v| format!("{v:.3e}")),
                match g.pass2 {
                    empyrean::AutoPass2::WholeArc(r) => format!("whole arc ({})", r.name()),
                    other => other.name().to_string(),
                }
            ),
            None => "no close-approach ladder on this seam".to_string(),
        };
        let mc = match &d.monte_carlo {
            Some(m) => format!(
                "; {} rows climbed to Monte Carlo (n = {}, {})",
                d.n_rows_condemned,
                m.n,
                if m.converged {
                    "converged"
                } else {
                    "not converged"
                }
            ),
            None if d.n_rows_condemned > 0 => format!(
                "; {} rows condemned and withheld (no Monte Carlo run could be flown)",
                d.n_rows_condemned
            ),
            None => String::new(),
        };
        let by = method.map_or(String::new(), |m| format!(" [{m}]"));
        eprintln!(
            "\n  Auto{by}, {id}: {gate}; {} window(s){mc}",
            d.windows.len()
        );
    }
}

/// Write `<dir>/<stem>.json` (always, empty lists included).
pub fn write_auto(
    dir: &Path,
    stem: &str,
    result: &PropagationResult,
    orbit_ids: &[String],
) -> Result<()> {
    write_document(dir, stem, &auto_json(result, orbit_ids)?)
}

/// Write what `Auto` decided in an impact or B-plane call as
/// `<dir>/<stem>.json` (always, empty lists included, so a reused directory
/// never keeps an earlier run's decision).
pub fn write_method_auto(
    dir: &Path,
    stem: &str,
    auto: &[empyrean::MethodAuto],
    orbit_ids: &[String],
) -> Result<()> {
    write_document(dir, stem, &auto_json_of_methods(auto, orbit_ids)?)
}

fn write_document(dir: &Path, stem: &str, text: &str) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    std::fs::write(&path, text).with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {}", path.display());
    Ok(())
}

/// Print what `Auto` decided in an impact or B-plane call, one line per orbit
/// of each `Auto` method.
pub fn report_method_auto(auto: &[empyrean::MethodAuto], orbit_ids: &[String]) {
    for m in auto {
        report_decisions(&m.decisions, orbit_ids, Some(method_label(&m.method)));
    }
}
