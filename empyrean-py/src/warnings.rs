//! Typed propagation and ephemeris warnings as Python dicts, one per
//! warning: `kind` (snake_case), `message`, and the kind's own fields. A
//! field that does not apply to the kind is omitted; the Python layer reads
//! an omitted field as null.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_pyerr;

/// Every warning as a dict, in the engine's order. The engine names an orbit
/// it was handed through the C ABI `orbit_{i}` (the ABI carries no caller id);
/// `orbit_ids` maps that back to the caller's id, as the events already do.
/// An id that is not a fabricated index is left as the engine wrote it.
pub(crate) fn warnings_to_pylist<'py>(
    py: Python<'py>,
    warnings: &[empyrean::PropagationWarning],
    orbit_ids: &[String],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for w in warnings {
        let d = propagation_warning_to_pydict(py, w)?;
        let caller = w
            .kind
            .orbit_id()
            .and_then(crate::parse_fabricated_orbit_index)
            .and_then(|j| orbit_ids.get(j));
        if let Some(caller) = caller {
            d.set_item("orbit_id", caller)?;
            // The engine's sentence names the orbit by the same fabricated
            // id; name it by the caller's, so the text and the column agree.
            if let Some(fabricated) = w.kind.orbit_id() {
                d.set_item("message", rename_token(&w.message, fabricated, caller))?;
            }
        }
        out.append(d)?;
    }
    Ok(out)
}

/// `text` with every whole-token `from` replaced by `to`. A token is bounded
/// by anything that is not a letter, a digit or an underscore, so `orbit_1`
/// inside `orbit_10` or `my_orbit_1` is left alone.
fn rename_token(text: &str, from: &str, to: &str) -> String {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut prev: Option<char> = None;
    while let Some(at) = rest.find(from) {
        let before = rest[..at].chars().next_back().or(prev);
        let after = rest[at + from.len()..].chars().next();
        out.push_str(&rest[..at]);
        if before.is_some_and(word) || after.is_some_and(word) {
            out.push_str(from);
        } else {
            out.push_str(to);
        }
        prev = from.chars().next_back();
        rest = &rest[at + from.len()..];
    }
    out.push_str(rest);
    out
}

/// A typed propagation or ephemeris warning as a dict: `kind` (snake_case),
/// `message`, and the kind's own fields from [`empyrean::PropagationWarningKind::fields`];
/// a field that does not apply to the kind is omitted (a null in the table).
pub(crate) fn propagation_warning_to_pydict<'py>(
    py: Python<'py>,
    w: &empyrean::PropagationWarning,
) -> PyResult<Bound<'py, PyDict>> {
    use empyrean::WarningValue as V;
    let d = PyDict::new(py);
    d.set_item("message", &w.message)?;
    d.set_item("kind", w.kind.name())?;
    for (key, value) in w.kind.fields().map_err(to_pyerr)? {
        match value {
            V::Text(s) => d.set_item(key, s)?,
            V::Real(r) => d.set_item(key, r)?,
            V::Count(c) => d.set_item(key, c)?,
            V::Int(i) => d.set_item(key, i)?,
            V::Flag(b) => d.set_item(key, b)?,
            V::Counts(c) => d.set_item(key, c)?,
            V::Reals(r) => d.set_item(key, r)?,
            V::Texts(t) => d.set_item(key, t)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "warning field {key:?} has a value type these bindings do not name"
                )));
            }
        }
    }
    Ok(d)
}
