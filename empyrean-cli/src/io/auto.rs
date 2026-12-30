//! What `--uncertainty-method auto` chose, for `propagate`.
//!
//! `Auto` takes no configuration; the engine decides per orbit whether the
//! close-approach gate opens, which windows it escalates and which rows it
//! climbs to a Monte Carlo run, and per row why each carries its rung. The
//! decision is printed to stderr and written as `auto.json` beside the
//! states: `decisions` (one per orbit that ran `Auto`), `windows` (one per
//! close-approach window) and `row_bases` (one per delivered row), every
//! field typed and a field the engine did not form absent, never zero. The
//! file is written, empty lists included, whenever the method is `Auto`.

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

/// The decisions, windows and row bases as the JSON document `auto.json`.
pub fn auto_json(result: &PropagationResult, orbit_ids: &[String]) -> Result<String> {
    let mut decisions = Vec::new();
    let mut windows = Vec::new();
    let mut row_bases = Vec::new();
    for (k, decision) in result.auto_decisions.iter().enumerate() {
        let id = orbit_ids
            .get(k)
            .cloned()
            .unwrap_or_else(|| format!("orbit_{k}"));
        let who = [("orbit_id", quote(&id)), ("orbit_index", k.to_string())];
        let Some(d) = decision else { continue };
        decisions.push(object(&who, &d.fields())?);
        for (w_index, w) in d.windows.iter().enumerate() {
            let mut prefix = who.to_vec();
            prefix.push(("window_index", w_index.to_string()));
            windows.push(object(
                &prefix,
                &w.fields().context("could not read a window's fields")?,
            )?);
        }
        for (row_index, s) in orbit_rows(result, k) {
            if let Some(b) = &s.auto_basis {
                let mut prefix = who.to_vec();
                prefix.push(("row_index", row_index.to_string()));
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

/// Print what `Auto` chose, one line per orbit.
pub fn report_auto(result: &PropagationResult, orbit_ids: &[String]) {
    for (k, decision) in result.auto_decisions.iter().enumerate() {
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
        eprintln!("\n  Auto, {id}: {gate}; {} window(s){mc}", d.windows.len());
    }
}

/// Write `<dir>/<stem>.json` (always, empty lists included).
pub fn write_auto(
    dir: &Path,
    stem: &str,
    result: &PropagationResult,
    orbit_ids: &[String],
) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    std::fs::write(&path, auto_json(result, orbit_ids)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {}", path.display());
    Ok(())
}
