//! The path a fit took as Python dicts: the law's source and comparison, the
//! Gauss-Newton rescues, the ladder merges, the arc-truncation record and the
//! other law's fit. A value the engine did not give is omitted from the dict,
//! which the Python layer reads as null, never zero.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::determine_result_to_pydict;

fn comparison_to_pydict<'py>(
    py: Python<'py>,
    c: &empyrean::NonGravModelComparison,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("verdict", c.verdict.as_str())?;
    d.set_item("reason", c.verdict.reason())?;
    d.set_item("summed_scaled_difference", c.summed_scaled_difference)?;
    d.set_item("threshold", c.threshold)?;
    d.set_item("not_delivered", c.not_delivered.clone())?;
    let families = PyList::empty(py);
    for f in &c.families {
        let fd = PyDict::new(py);
        fd.set_item("family", f.family.as_str())?;
        fd.set_item("inverse_square_chi2", f.inverse_square_chi2)?;
        fd.set_item("water_ice_chi2", f.water_ice_chi2)?;
        fd.set_item("row_count", f.row_count)?;
        fd.set_item("inverse_square_accepted", f.inverse_square_accepted)?;
        fd.set_item("water_ice_accepted", f.water_ice_accepted)?;
        fd.set_item("c_hat", f.c_hat)?;
        fd.set_item("scaled_difference", f.scaled_difference)?;
        families.append(fd)?;
    }
    d.set_item("families", families)?;
    Ok(d)
}

fn merge_to_pydict<'py>(
    py: Python<'py>,
    m: &empyrean::LadderMerge,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("merged_group", m.merged_group)?;
    d.set_item("kind", m.kind.as_str())?;
    d.set_item("undetermined_rows", m.undetermined_rows)?;
    d.set_item("width", m.width)?;
    d.set_item("rank", m.rank)?;
    d.set_item("smallest_eigenvalue", m.smallest_eigenvalue)?;
    d.set_item("cut", m.cut)?;
    d.set_item("null_direction", m.null_direction.clone())?;
    d.set_item("after_rejection_pass", m.after_rejection_pass)?;
    Ok(d)
}

fn truncation_to_pydict<'py>(
    py: Python<'py>,
    t: &empyrean::ArcTruncationEscalation,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("structural_rows", t.structural_rows)?;
    d.set_item("n_obs", t.n_obs)?;
    d.set_item("structural_fraction", t.structural_fraction)?;
    d.set_item(
        "structural_fraction_threshold",
        t.structural_fraction_threshold,
    )?;
    d.set_item("min_structural_rows", t.min_structural_rows)?;
    d.set_item("fit_acceptable_before", t.fit_acceptable_before)?;
    d.set_item("triggered", t.triggered)?;
    d.set_item("outcome", t.outcome.as_str())?;
    d.set_item(
        "structural_fraction_after",
        t.outcome.structural_fraction_after(),
    )?;
    let message = match &t.outcome {
        empyrean::ArcTruncationOutcome::Refused { reason, .. } => Some(reason.as_str()),
        empyrean::ArcTruncationOutcome::Failed { error } => Some(error.as_str()),
        _ => None,
    };
    d.set_item("message", message)?;
    Ok(d)
}

/// Put every path field of `result` on `dict`: a field the engine did not give
/// is left out.
pub(crate) fn add_fit_path<'py>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    result: &empyrean::DetermineResult,
) -> PyResult<()> {
    if let Some(source) = result.non_grav_model_source {
        dict.set_item("non_grav_model_source", source.as_str())?;
    }
    if let Some(c) = &result.non_grav_model_comparison {
        dict.set_item("non_grav_model_comparison", comparison_to_pydict(py, c)?)?;
    }
    dict.set_item("gn_rescues", result.gn_rescues)?;
    let merges = PyList::empty(py);
    for m in &result.ladder_merges {
        merges.append(merge_to_pydict(py, m)?)?;
    }
    dict.set_item("ladder_merges", merges)?;
    if let Some(t) = &result.truncation_escalation {
        dict.set_item("truncation_escalation", truncation_to_pydict(py, t)?)?;
    }
    if let Some(alt) = &result.alternate_law_fit {
        dict.set_item("alternate_law_fit", determine_result_to_pydict(py, alt)?)?;
    }
    Ok(())
}
