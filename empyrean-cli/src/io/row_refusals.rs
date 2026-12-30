//! Rows whose covariance the engine refused, for `propagate`.
//!
//! A state row can be delivered while its covariance is not: the row lies
//! past the nominal's own surface impact, before its backward-leg egress,
//! past a Gaussian-mixture split one of whose captured components struck the
//! body, or `Auto` withheld it because it could fly no Monte Carlo run to
//! replace a covariance it found untrustworthy. The engine says so per row; the other rows and orbits of the batch
//! are untouched. The refusals are printed to stderr and written as
//! `row_refusals.json` beside the states, one object per refused row, every
//! field typed and a field the refusal does not carry absent. The file is
//! written, `[]` included, on every run so a stale file never stands beside
//! new output. A refused row's covariance is absent from the states file.

use std::path::Path;

use anyhow::{Context, Result};
use empyrean::{PropagatedState, PropagationResult, RowRefusal};

use crate::io::status::json_escape;

fn orbit_rows(
    result: &PropagationResult,
    k: usize,
) -> impl Iterator<Item = (usize, &PropagatedState)> {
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

/// Every refused row as `(orbit index, row index, refusal)`, in row order.
fn refused(result: &PropagationResult) -> Vec<(usize, usize, &RowRefusal)> {
    let mut out = Vec::new();
    for k in 0..result.outcomes.len() {
        for (row, s) in orbit_rows(result, k) {
            if let Some(r) = &s.covariance_refusal {
                out.push((k, row, r));
            }
        }
    }
    out
}

fn real(r: f64) -> String {
    if r.is_finite() {
        format!("{r:?}")
    } else {
        format!("\"{r}\"")
    }
}

fn mjd(e: &empyrean::Epoch) -> Result<String> {
    Ok(real(
        e.mjd_tdb().context("a refusal epoch has no TDB value")?,
    ))
}

/// The refusals as a JSON array.
pub fn row_refusals_json(result: &PropagationResult, orbit_ids: &[String]) -> Result<String> {
    let rows = refused(result);
    let mut body = String::from("[\n");
    for (i, (k, row, r)) in rows.iter().enumerate() {
        let id = orbit_ids
            .get(*k)
            .cloned()
            .unwrap_or_else(|| format!("orbit_{k}"));
        let mut parts = vec![
            format!("\"orbit_id\": \"{}\"", json_escape(&id)),
            format!("\"orbit_index\": {k}"),
            format!("\"row_index\": {row}"),
            format!("\"refusal\": \"{}\"", r.name()),
        ];
        match r {
            RowRefusal::PastNominalImpact { impact_epoch, body } => {
                parts.push(format!("\"event_epoch_mjd_tdb\": {}", mjd(impact_epoch)?));
                parts.push(format!("\"body\": \"{body}\""));
            }
            RowRefusal::BeforeNominalEgress { egress_epoch, body } => {
                parts.push(format!("\"event_epoch_mjd_tdb\": {}", mjd(egress_epoch)?));
                parts.push(format!("\"body\": \"{body}\""));
            }
            RowRefusal::PastStruckComponent {
                split_epoch,
                body,
                component,
                periapsis_altitude_km,
            } => {
                parts.push(format!("\"event_epoch_mjd_tdb\": {}", mjd(split_epoch)?));
                parts.push(format!("\"body\": \"{body}\""));
                parts.push(format!("\"component\": {component}"));
                parts.push(format!(
                    "\"periapsis_altitude_km\": {}",
                    real(*periapsis_altitude_km)
                ));
            }
            RowRefusal::AutoMonteCarloUnavailable { epoch } => {
                parts.push(format!("\"event_epoch_mjd_tdb\": {}", mjd(epoch)?));
            }
            other => anyhow::bail!("a row refusal this CLI cannot write: {other:?}"),
        }
        body.push_str(&format!("  {{{}}}", parts.join(", ")));
        body.push_str(if i + 1 < rows.len() { ",\n" } else { "\n" });
    }
    body.push_str("]\n");
    Ok(body)
}

/// Print the refused rows, one line each.
pub fn report_row_refusals(result: &PropagationResult, orbit_ids: &[String]) {
    let rows = refused(result);
    if rows.is_empty() {
        return;
    }
    eprintln!("\n  {} row(s) with no covariance:", rows.len());
    for (k, row, r) in rows {
        let id = orbit_ids.get(k).map_or("?", String::as_str);
        eprintln!("    [{}] {id} row {row}", r.name());
    }
}

/// Write `<dir>/<stem>.json` (always, empty included).
pub fn write_row_refusals(
    dir: &Path,
    stem: &str,
    result: &PropagationResult,
    orbit_ids: &[String],
) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    std::fs::write(&path, row_refusals_json(result, orbit_ids)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!(
        "  {} ({} refused row(s))",
        path.display(),
        refused(result).len()
    );
    Ok(())
}
