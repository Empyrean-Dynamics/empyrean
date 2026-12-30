//! Typed warnings for the batch commands (`propagate`, `ephemeris`).
//!
//! The engine reports its non-fatal conditions as typed warnings: a kind,
//! the orbit it names, the numbers it carries and a message. They reach the
//! operator on stderr, one line each, and are written beside the states or
//! ephemeris as `warnings.json`, every field typed, in all three output
//! formats: a warning is part of the result, so it is kept even when the
//! tabular output is CSV. The file is written when the run raised none too
//! (`[]`), so a stale file from an earlier run never stands beside new
//! output.

use std::path::Path;

use anyhow::{Context, Result};
use empyrean::{PropagationWarning, WarningValue};

use crate::io::status::json_escape;

/// Print each warning to stderr, one line: its kind, the orbit it names and
/// the engine's message.
pub fn report_warnings(warnings: &[PropagationWarning]) {
    eprint!("{}", warnings_report(warnings));
}

/// The warnings as the text [`report_warnings`] prints, empty when there are
/// none.
pub fn warnings_report(warnings: &[PropagationWarning]) -> String {
    if warnings.is_empty() {
        return String::new();
    }
    let mut out = format!("\n  {} warning(s):\n", warnings.len());
    for w in warnings {
        match w.orbit_id() {
            Some(id) => out.push_str(&format!("    [{}] {}: {}\n", w.kind.name(), id, w.message)),
            None => out.push_str(&format!("    [{}] {}\n", w.kind.name(), w.message)),
        }
    }
    out
}

fn json_real(r: f64) -> String {
    if r.is_finite() {
        format!("{r:?}")
    } else {
        // JSON has no non-finite number; the value is kept as its name
        // rather than turned into a null or a zero.
        format!("\"{r}\"")
    }
}

pub(crate) fn json_value(v: &WarningValue) -> Result<String> {
    Ok(match v {
        WarningValue::Text(s) => format!("\"{}\"", json_escape(s)),
        WarningValue::Real(r) => json_real(*r),
        WarningValue::Count(c) => c.to_string(),
        WarningValue::Int(i) => i.to_string(),
        WarningValue::Flag(b) => b.to_string(),
        WarningValue::Counts(c) => format!(
            "[{}]",
            c.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        WarningValue::Reals(r) => format!(
            "[{}]",
            r.iter()
                .map(|x| json_real(*x))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        WarningValue::Texts(t) => format!(
            "[{}]",
            t.iter()
                .map(|x| format!("\"{}\"", json_escape(x)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        // A value type this build has no spelling for is an error, never a
        // dropped field.
        other => anyhow::bail!("a warning field of a type this CLI cannot write: {other:?}"),
    })
}

/// The warnings as a JSON array: one object per warning with `kind`,
/// `message` and the kind's own fields (a field that does not apply is
/// absent, never zero).
pub fn warnings_json(warnings: &[PropagationWarning]) -> Result<String> {
    let tagged: Vec<(Option<String>, &PropagationWarning)> =
        warnings.iter().map(|w| (None, w)).collect();
    tagged_warnings_json("", &tagged)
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

/// Print each warning of a multi-method call, with the method that raised it.
pub fn report_method_warnings(warnings: &[empyrean::MethodWarning]) {
    if warnings.is_empty() {
        return;
    }
    eprintln!("\n  {} warning(s):", warnings.len());
    for w in warnings {
        match w.warning.orbit_id() {
            Some(id) => eprintln!(
                "    [{}] ({}) {}: {}",
                w.warning.kind.name(),
                method_label(&w.method),
                id,
                w.warning.message
            ),
            None => eprintln!(
                "    [{}] ({}) {}",
                w.warning.kind.name(),
                method_label(&w.method),
                w.warning.message
            ),
        }
    }
}

/// Write the warnings of a multi-method call as `<dir>/<stem>.json` (always,
/// empty included), each with `raised_by_method`.
pub fn write_method_warnings(
    dir: &Path,
    stem: &str,
    warnings: &[empyrean::MethodWarning],
) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    let tagged: Vec<(Option<String>, &PropagationWarning)> = warnings
        .iter()
        .map(|w| (Some(method_label(&w.method).to_string()), &w.warning))
        .collect();
    std::fs::write(&path, tagged_warnings_json("raised_by_method", &tagged)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} warning(s))", path.display(), warnings.len());
    Ok(())
}

fn tagged_warnings_json(
    tag_key: &str,
    warnings: &[(Option<String>, &PropagationWarning)],
) -> Result<String> {
    let mut body = String::from("[\n");
    for (i, (method, w)) in warnings.iter().enumerate() {
        let mut parts = vec![
            format!("\"kind\": \"{}\"", w.kind.name()),
            format!("\"message\": \"{}\"", json_escape(&w.message)),
        ];
        if let Some(m) = method {
            parts.push(format!("\"{tag_key}\": \"{}\"", json_escape(m)));
        }
        for (k, v) in w
            .kind
            .fields()
            .context("could not read a warning's fields")?
        {
            parts.push(format!("\"{k}\": {}", json_value(&v)?));
        }
        body.push_str(&format!("  {{{}}}", parts.join(", ")));
        body.push_str(if i + 1 < warnings.len() { ",\n" } else { "\n" });
    }
    body.push_str("]\n");
    Ok(body)
}

/// Print each warning of a call over several orbits, with the orbit it
/// belongs to.
pub fn report_orbit_warnings(warnings: &[(String, &PropagationWarning)]) {
    if warnings.is_empty() {
        return;
    }
    eprintln!("\n  {} warning(s):", warnings.len());
    for (orbit_id, w) in warnings {
        eprintln!("    [{}] {}: {}", w.kind.name(), orbit_id, w.message);
    }
}

/// Write the warnings of a call over several orbits as `<dir>/<stem>.json`
/// (always, empty included), each tagged under `tag_key` with its orbit id.
pub fn write_orbit_warnings(
    dir: &Path,
    stem: &str,
    tag_key: &str,
    warnings: &[(String, &PropagationWarning)],
) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    let tagged: Vec<(Option<String>, &PropagationWarning)> = warnings
        .iter()
        .map(|(id, w)| (Some(id.clone()), *w))
        .collect();
    std::fs::write(&path, tagged_warnings_json(tag_key, &tagged)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} warning(s))", path.display(), warnings.len());
    Ok(())
}

/// Write the warnings as `<dir>/<stem>.json` (always, empty included).
pub fn write_warnings(dir: &Path, stem: &str, warnings: &[PropagationWarning]) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join(format!("{stem}.json"));
    std::fs::write(&path, warnings_json(warnings)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} warning(s))", path.display(), warnings.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empyrean::{CovarianceRefusal, Epoch, PropagationWarningKind};

    fn warning(kind: PropagationWarningKind, message: &str) -> PropagationWarning {
        PropagationWarning {
            kind,
            message: message.to_string(),
        }
    }

    /// Every typed field reaches the file under its own key, with the
    /// engine's message beside it.
    #[test]
    fn the_file_carries_the_kind_the_orbit_the_numbers_and_the_message() {
        let w = warning(
            PropagationWarningKind::MonteCarloEnsembleBelowFloor {
                orbit_id: "a\"b".to_string(),
                n_samples: 3,
                floor: 7,
            },
            "orbit a\"b: 3 samples is below the floor",
        );
        let body = warnings_json(&[w]).unwrap();
        assert!(
            body.contains("\"kind\": \"monte_carlo_ensemble_below_floor\""),
            "{body}"
        );
        assert!(body.contains("\"orbit_id\": \"a\\\"b\""), "{body}");
        assert!(body.contains("\"n_samples\": 3"), "{body}");
        assert!(body.contains("\"floor\": 7"), "{body}");
        assert!(
            body.contains("\"message\": \"orbit a\\\"b: 3 samples is below the floor\""),
            "{body}"
        );
    }

    /// A nested refusal rides as flat `refusal_*` keys; an epoch as MJD TDB.
    #[test]
    fn a_refusal_and_an_epoch_are_flattened() {
        let w = warning(
            PropagationWarningKind::CovarianceWithheld {
                orbit_id: "o".to_string(),
                refusal: CovarianceRefusal::RowCovarianceUnpublishable {
                    epoch: Epoch::from_mjd_tdb(60000.5),
                    reason: "because".to_string(),
                },
            },
            "withheld",
        );
        let body = warnings_json(&[w]).unwrap();
        assert!(
            body.contains("\"refusal\": \"row_covariance_unpublishable\""),
            "{body}"
        );
        assert!(
            body.contains("\"refusal_epoch_mjd_tdb\": 60000.5"),
            "{body}"
        );
        assert!(body.contains("\"refusal_detail\": \"because\""), "{body}");
    }

    /// A non-finite real is kept as its name, never a null or a zero.
    #[test]
    fn a_non_finite_real_is_kept_by_name() {
        assert_eq!(json_real(f64::NAN), "\"NaN\"");
        assert_eq!(json_real(f64::INFINITY), "\"inf\"");
        assert_eq!(json_real(0.25), "0.25");
    }

    /// No warnings is an empty list, a file that proves the run was read.
    #[test]
    fn no_warnings_is_an_empty_list() {
        assert_eq!(warnings_json(&[]).unwrap(), "[\n]\n");
    }

    /// An unrecognized kind keeps its message and carries no fields.
    #[test]
    fn an_unrecognized_kind_keeps_its_message() {
        let body =
            warnings_json(&[warning(PropagationWarningKind::Unrecognized, "newer")]).unwrap();
        assert!(
            body.contains("\"kind\": \"unrecognized\"") && body.contains("\"message\": \"newer\""),
            "{body}"
        );
    }
}
