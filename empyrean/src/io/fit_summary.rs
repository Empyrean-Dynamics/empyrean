//! Per-object fit-summary I/O: write across parquet, JSON, and CSV.
//!
//! A batch [`Context::determine`](crate::Context::determine) attempts one
//! fit per ADES object. The fit summary is the table of what happened to
//! each of them: one row per **input** object, whether or not it produced
//! an orbit. It is the artifact that makes a partially successful batch
//! readable; the orbit file only holds the objects that delivered.

use std::path::Path;

use crate::error::{Error, Result};
use crate::od::{DetermineEntry, DetermineResults};

use super::path_to_cstring;

/// One row of the fit summary: what orbit determination did with one
/// object.
///
/// Numeric fields are NaN when the quantity does not exist: a failed
/// object has no RMS, and a gate that could not be computed has no
/// value. They are never 0.0, which would read as a measurement at the
/// floor.
#[derive(Debug, Clone, PartialEq)]
pub struct FitSummaryRow {
    /// ADES object identifier.
    pub object_id: String,
    /// `"delivered"` or `"failed"`.
    pub status: String,
    /// Did the differential correction reach its stopping criterion?
    pub converged: bool,
    /// DC iterations used.
    pub iterations: u32,
    /// Observations this object contributed.
    pub n_obs: usize,
    /// Observations the fit retained.
    pub n_selected: usize,
    /// RA·cos(Dec) residual RMS (arcsec).
    pub rms_ra_arcsec: f64,
    /// Dec residual RMS (arcsec).
    pub rms_dec_arcsec: f64,
    /// Reduced χ² of the fit.
    pub reduced_chi2: f64,
    /// Aggregate fit-quality verdict.
    pub fit_acceptable: bool,
    /// Aggregate verdict on forward extrapolation: `fit_acceptable` AND
    /// the four selection / coverage axes below.
    pub extrapolation_acceptable: bool,
    /// Did the fit retain enough of its input?
    pub selection_fraction_ok: bool,
    /// Fraction of observations retained.
    pub selection_fraction: f64,
    /// Minimum retained fraction the gate required.
    pub selection_fraction_threshold: f64,
    /// Do the selected observations still span enough of the arc?
    pub selected_arc_coverage_ok: bool,
    /// Arc span over the selected observations only (days).
    pub selected_arc_days: f64,
    /// Selected-span / full-span ratio.
    pub selected_arc_fraction: f64,
    /// Minimum span ratio the gate required.
    pub selected_arc_fraction_threshold: f64,
    /// Were the most-recent observations kept?
    pub trailing_gap_ok: bool,
    /// Days between the last selected and the last full-arc observation.
    pub trailing_gap_days: f64,
    /// Largest trailing gap the gate allowed (days).
    pub trailing_gap_threshold_days: f64,
    /// Did σₐ / |a| pass its threshold?
    pub fractional_sigma_a_ok: bool,
    /// Measured σₐ / |a|.
    pub fractional_sigma_a: f64,
    /// Threshold for σₐ / |a|.
    pub fractional_sigma_a_threshold: f64,
    /// Width of the solved-parameter set (6 for a state-only fit).
    pub solve_for_width: u32,
    /// Failure message; `None` on a delivered object.
    pub error: Option<String>,
    /// Warnings the fit raised: `Some(count)` on a delivered object
    /// (`Some(0)` means none), `None` on a failed one.
    pub n_warnings: Option<usize>,
    /// The fit's warning messages joined with `"; "`; `None` on a failed
    /// object or one with no warnings.
    pub warnings: Option<String>,
    /// Other solutions the initial orbit's window held: `Some(count)` on a
    /// delivered object whose path looked for them (`Some(0)` means none
    /// found), `None` otherwise.
    pub n_alternate_solutions: Option<usize>,
    /// The test that decided whether the fit was delivered with its
    /// non-gravitational coefficients solved (`"capped_likelihood_ratio"` or
    /// `"wald"`); `None` when no wider fit was judged and on a failed object.
    pub non_grav_significance_test: Option<String>,
    /// That test's statistic; `None` when none was judged or it could not be
    /// formed.
    pub non_grav_significance_statistic: Option<f64>,
    /// The statistic's critical value; `None` when none was judged.
    pub non_grav_significance_critical: Option<f64>,
    /// What the delivered fit did with the supplied prior (`"unused"`,
    /// `"applied"` or `"dropped_as_inconsistent"`); `None` on a failed
    /// object.
    pub prior_outcome: Option<String>,
    /// The removal schedule the rejection ran (`"not_run"`, `"worst_first"`
    /// or `"simultaneous"`); `None` on a failed object.
    pub rejection_schedule: Option<String>,
    /// The published table the fit's station rules came from (`"custom"`,
    /// `"vfcc2017"` or `"empyrean"`); `None` on a failed object.
    pub weighting_table: Option<String>,
    /// How a rule's σ combined with a stated one (`"default_only"`,
    /// `"floor"` or `"replace"`); `None` on a failed object.
    pub sigma_policy: Option<String>,
    /// The law the nights were deweighted by (`"vfcc2017"` or
    /// `"full_batch"`); `None` when the chain had no nightly layer and on a
    /// failed object.
    pub nightly_scheme: Option<String>,
    /// The rows the nightly law covered (`"every_row"` or `"ccd_rows"`);
    /// `None` as above.
    pub nightly_scope: Option<String>,
    /// The gap (days) that separated two nights; `None` as above.
    pub nightly_gap_days: Option<f64>,
    /// The outlier rejection that ran (`"adaptive"`, `"cmc2003"`,
    /// `"blunder"`, or `"off"` when none ran); `None` on a failed object.
    pub rejection: Option<String>,
    /// Trials on which the geodesic-acceleration correction was declined:
    /// `Some(count)` on a delivered object (`Some(0)` means never), `None`
    /// on a failed one.
    pub n_geodesic_declines: Option<usize>,
    /// Nuisance parameters of the fit: `Some(count)` on a delivered object
    /// (`Some(0)` means none), `None` on a failed one.
    pub n_nuisance_columns: Option<usize>,
    /// TT minus UT1 correlation windows the arc touches: `Some(count)` on a
    /// delivered object (`Some(0)` means no row read the model), `None` on a
    /// failed one.
    pub n_tt_minus_ut1_offsets: Option<usize>,
    /// The residual gates alone passed; `fit_acceptable` is this AND
    /// `kept_coverage_ok`.
    pub residuals_acceptable: bool,
    /// The rows the fit kept cover enough of the submitted arc.
    pub kept_coverage_ok: bool,
    /// The coverage the fit kept (0 to 1); NaN on a failed object.
    pub kept_coverage: f64,
    /// The least coverage the gate required; NaN on a failed object.
    pub kept_coverage_threshold: f64,
    /// The capture check of the captured-object model (`"bound"`,
    /// `"not_bound"` or `"failed"`); `None` when the fit ran no selection
    /// and on a failed object.
    pub non_grav_capture: Option<String>,
    /// The model the selection delivered (`"gravity_only"` or `"radial"`);
    /// `None` as above.
    pub non_grav_delivered_model: Option<String>,
    /// The radiation-pressure coefficient times area over mass the delivered
    /// A1 implies (m^2/kg); `None` when the fit has none.
    pub cr_area_to_mass: Option<f64>,
    /// Its one-sigma uncertainty; `None` when the fit has none.
    pub cr_area_to_mass_sigma: Option<f64>,
    /// `"solved"` when the orbit was solved at the date asked or
    /// `"transported"` when it is the engine's flight of the posterior to it;
    /// `None` on a failed object.
    pub delivery: Option<String>,
    /// The epoch the fit was solved at (MJD TDB); `None` on a failed object.
    pub fit_epoch_mjd_tdb: Option<f64>,
    /// The covariance kind a transported row carries; `None` when solved and
    /// on a failed object.
    pub transport_kind: Option<String>,
    /// Why an `Auto` transported row carries its rung (the base rung's name);
    /// `None` under an explicit method and in the cases above.
    pub transport_auto_basis: Option<String>,
    /// What climbed an `Auto` transported row to Monte Carlo; `None` when it
    /// was certified and in the cases above.
    pub transport_climb: Option<String>,
    /// The bodies of the encounters at which a transported posterior may have destroyed
    /// the object, a JSON array of names (`[]` when the engine published none); `None`
    /// when solved and on a failed object.
    pub destruction_bodies: Option<String>,
    /// Their epochs (MJD TDB), a JSON array of numbers; `None` as above.
    pub destruction_epochs_mjd_tdb: Option<String>,
    /// Their destruction probabilities (the best estimates), a JSON array of numbers in
    /// \\([0, 1]\\), `null` for a destruction probability that was not measured; `None`
    /// as above.
    pub destruction_probabilities: Option<String>,
    /// Their upper bounds, the numbers a decision reads, a JSON array as
    /// `destruction_probabilities`; equal to it unless the object is captured, or an
    /// encounter's target-plane covariance is stretched so far that its determinant is
    /// rounding error and the bound also covers the minor axis the rounding hides.
    /// `None` as above.
    pub destruction_probabilities_upper: Option<String>,
    /// Where the delivered non-gravitational law came from (`"explicit"`,
    /// `"starting_orbit"`, `"fit_comparison"` or `"default"`); `None` when the
    /// delivered fit carries no A1, A2, A3 and on a failed object.
    pub non_grav_model_source: Option<String>,
    /// The verdict of the two-law comparison an Auto fit ran
    /// (`"water_ice_decisive"`, `"inverse_square_decisive"`, `"not_decisive"`,
    /// `"refused"` or `"failed"`); `None` when none ran and on a failed
    /// object.
    pub non_grav_model_comparison: Option<String>,
    /// The comparison's record as a JSON object: `verdict`,
    /// `summed_scaled_difference` (`null` when refused or failed),
    /// `threshold`, `reason` and `not_delivered` (`null` when none), and the
    /// per-family `families` scores; `None` as above.
    pub non_grav_model_comparison_detail: Option<String>,
    /// Undamped Gauss-Newton restarts the delivered fit took (`Some(0)` means
    /// it never needed one); `None` on a failed object.
    pub gn_rescues: Option<usize>,
    /// Merges the outward ladder made before its first fit: `Some(count)` on
    /// a delivered object (`Some(0)` means the first set stood alone), `None`
    /// on a failed one.
    pub n_ladder_merges: Option<usize>,
    /// The merges as a JSON array of objects (`[]` when none); `None` on a
    /// failed object.
    pub ladder_merges: Option<String>,
    /// What came of the arc-truncation escalation (`"not_triggered"`,
    /// `"delivered"`, `"refused"` or `"failed"`); `None` when the policy never
    /// looked (which is not "the fit abandoned nothing") and on a failed
    /// object.
    pub truncation_escalation: Option<String>,
    /// The escalation's record as a JSON object: `structural_rows`, `n_obs`,
    /// `structural_fraction`, `structural_fraction_threshold`,
    /// `min_structural_rows`, `fit_acceptable_before`, `triggered`, `outcome`,
    /// `structural_fraction_after` and `message` (`null` where none); `None`
    /// as above.
    pub truncation_escalation_detail: Option<String>,
    /// The other law's converged fit as a JSON object (`converged`,
    /// `iterations`, `n_obs`, `n_selected`, `reduced_chi2`, `rms_ra_arcsec`,
    /// `rms_dec_arcsec`, `fit_acceptable`); `None` when the fit has none and
    /// on a failed object.
    pub alternate_law_fit: Option<String>,
}

/// The path columns of one delivered fit.
struct PathColumns {
    non_grav_model_source: Option<String>,
    non_grav_model_comparison: Option<String>,
    non_grav_model_comparison_detail: Option<String>,
    gn_rescues: Option<usize>,
    n_ladder_merges: Option<usize>,
    ladder_merges: Option<String>,
    truncation_escalation: Option<String>,
    truncation_escalation_detail: Option<String>,
    alternate_law_fit: Option<String>,
}

/// A number as a JSON value, `null` when it is not finite.
fn json_value(v: f64) -> String {
    json_number(v)
}

/// A string as a JSON value: quoted and escaped.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// An optional string as a JSON value: `null` for `None`.
fn json_opt_str(s: Option<&str>) -> String {
    s.map_or("null".to_string(), json_str)
}

/// An optional number as a JSON value: `null` for `None`.
fn json_opt_number(v: Option<f64>) -> String {
    v.map_or("null".to_string(), json_number)
}

/// An object from `(key, already-encoded value)` pairs, in order.
fn json_object(pairs: &[(&str, String)]) -> String {
    let body: Vec<String> = pairs
        .iter()
        .map(|(k, v)| format!("{}:{v}", json_str(k)))
        .collect();
    format!("{{{}}}", body.join(","))
}

impl PathColumns {
    fn of(fit: &crate::od::DetermineResult) -> Self {
        let comparison = fit.non_grav_model_comparison.as_ref();
        let truncation = fit.truncation_escalation.as_ref();
        Self {
            non_grav_model_source: fit.non_grav_model_source.map(|s| s.as_str().to_string()),
            non_grav_model_comparison: comparison.map(|c| c.verdict.as_str().to_string()),
            non_grav_model_comparison_detail: comparison.map(|c| {
                let families: Vec<String> = c
                    .families
                    .iter()
                    .map(|f| {
                        json_object(&[
                            ("family", json_str(f.family.as_str())),
                            ("inverse_square_chi2", json_value(f.inverse_square_chi2)),
                            ("water_ice_chi2", json_value(f.water_ice_chi2)),
                            ("row_count", f.row_count.to_string()),
                            (
                                "inverse_square_accepted",
                                f.inverse_square_accepted.to_string(),
                            ),
                            ("water_ice_accepted", f.water_ice_accepted.to_string()),
                            ("c_hat", json_value(f.c_hat)),
                            ("scaled_difference", json_value(f.scaled_difference)),
                        ])
                    })
                    .collect();
                json_object(&[
                    ("verdict", json_str(c.verdict.as_str())),
                    (
                        "summed_scaled_difference",
                        json_opt_number(c.summed_scaled_difference),
                    ),
                    ("threshold", json_value(c.threshold)),
                    ("reason", json_opt_str(c.verdict.reason())),
                    ("not_delivered", json_opt_str(c.not_delivered.as_deref())),
                    ("families", format!("[{}]", families.join(","))),
                ])
            }),
            gn_rescues: Some(fit.gn_rescues),
            n_ladder_merges: Some(fit.ladder_merges.len()),
            ladder_merges: Some({
                let merges: Vec<String> = fit
                    .ladder_merges
                    .iter()
                    .map(|m| {
                        let null_direction: Vec<String> =
                            m.null_direction.iter().map(|v| json_value(*v)).collect();
                        json_object(&[
                            ("merged_group", m.merged_group.to_string()),
                            ("kind", json_str(m.kind.as_str())),
                            ("undetermined_rows", m.undetermined_rows.to_string()),
                            ("width", m.width.to_string()),
                            ("rank", m.rank.to_string()),
                            ("smallest_eigenvalue", json_value(m.smallest_eigenvalue)),
                            ("cut", json_value(m.cut)),
                            ("null_direction", format!("[{}]", null_direction.join(","))),
                            (
                                "after_rejection_pass",
                                m.after_rejection_pass
                                    .map_or("null".to_string(), |p| p.to_string()),
                            ),
                        ])
                    })
                    .collect();
                format!("[{}]", merges.join(","))
            }),
            truncation_escalation: truncation.map(|t| t.outcome.as_str().to_string()),
            truncation_escalation_detail: truncation.map(|t| {
                let message = match &t.outcome {
                    crate::od::ArcTruncationOutcome::Refused { reason, .. } => {
                        Some(reason.as_str())
                    }
                    crate::od::ArcTruncationOutcome::Failed { error } => Some(error.as_str()),
                    _ => None,
                };
                json_object(&[
                    ("structural_rows", t.structural_rows.to_string()),
                    ("n_obs", t.n_obs.to_string()),
                    ("structural_fraction", json_value(t.structural_fraction)),
                    (
                        "structural_fraction_threshold",
                        json_value(t.structural_fraction_threshold),
                    ),
                    ("min_structural_rows", t.min_structural_rows.to_string()),
                    ("fit_acceptable_before", t.fit_acceptable_before.to_string()),
                    ("triggered", t.triggered.to_string()),
                    ("outcome", json_str(t.outcome.as_str())),
                    (
                        "structural_fraction_after",
                        json_opt_number(t.outcome.structural_fraction_after()),
                    ),
                    ("message", json_opt_str(message)),
                ])
            }),
            alternate_law_fit: fit.alternate_law_fit.as_ref().map(|a| {
                json_object(&[
                    ("converged", a.converged.to_string()),
                    ("iterations", a.iterations.to_string()),
                    ("n_obs", a.summary.num_obs.to_string()),
                    ("n_selected", a.summary.num_selected.to_string()),
                    ("reduced_chi2", json_value(a.summary.reduced_chi2)),
                    ("rms_ra_arcsec", json_value(a.summary.rms_ra_arcsec)),
                    ("rms_dec_arcsec", json_value(a.summary.rms_dec_arcsec)),
                    ("fit_acceptable", a.acceptability.fit_acceptable.to_string()),
                ])
            }),
        }
    }

    const ABSENT: Self = Self {
        non_grav_model_source: None,
        non_grav_model_comparison: None,
        non_grav_model_comparison_detail: None,
        gn_rescues: None,
        n_ladder_merges: None,
        ladder_merges: None,
        truncation_escalation: None,
        truncation_escalation_detail: None,
        alternate_law_fit: None,
    };
}

/// A number as a JSON value: a destruction probability that was not
/// measured is `null`, never the text `NaN`, and never zero.
fn json_number(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".to_string()
    }
}

/// The delivery columns of one delivered fit.
struct DeliveryColumns {
    delivery: Option<String>,
    fit_epoch_mjd_tdb: Option<f64>,
    transport_kind: Option<String>,
    transport_auto_basis: Option<String>,
    transport_climb: Option<String>,
    destruction_bodies: Option<String>,
    destruction_epochs_mjd_tdb: Option<String>,
    destruction_probabilities: Option<String>,
    destruction_probabilities_upper: Option<String>,
}

impl DeliveryColumns {
    fn of(fit: &crate::od::DetermineResult) -> Self {
        let fit_epoch_mjd_tdb = fit.fit_epoch.mjd_tdb().ok();
        match &fit.delivery {
            crate::od::Delivery::Solved => Self {
                delivery: Some("solved".to_string()),
                fit_epoch_mjd_tdb,
                transport_kind: None,
                transport_auto_basis: None,
                transport_climb: None,
                destruction_bodies: None,
                destruction_epochs_mjd_tdb: None,
                destruction_probabilities: None,
                destruction_probabilities_upper: None,
            },
            crate::od::Delivery::Transported {
                kind,
                auto_basis,
                possible_destructions,
            } => {
                // Body names are plain identifiers and every number is finite or
                // `null`, so the arrays are written out directly.
                let array = |items: Vec<String>| format!("[{}]", items.join(","));
                Self {
                    delivery: Some("transported".to_string()),
                    fit_epoch_mjd_tdb,
                    transport_kind: Some(kind.name().to_string()),
                    transport_auto_basis: auto_basis.as_ref().map(|b| b.base.name().to_string()),
                    transport_climb: auto_basis
                        .as_ref()
                        .and_then(|b| b.climb.as_ref())
                        .map(|c| c.name().to_string()),
                    destruction_bodies: Some(array(
                        possible_destructions
                            .iter()
                            .map(|d| format!("\"{}\"", d.body))
                            .collect(),
                    )),
                    destruction_epochs_mjd_tdb: Some(array(
                        possible_destructions
                            .iter()
                            .map(|d| {
                                d.encounter_epoch
                                    .mjd_tdb()
                                    .map_or("null".to_string(), |v| format!("{v:?}"))
                            })
                            .collect(),
                    )),
                    destruction_probabilities: Some(array(
                        possible_destructions
                            .iter()
                            .map(|d| json_number(d.destruction_probability))
                            .collect(),
                    )),
                    destruction_probabilities_upper: Some(array(
                        possible_destructions
                            .iter()
                            .map(|d| json_number(d.destruction_probability_upper))
                            .collect(),
                    )),
                }
            }
        }
    }

    const ABSENT: Self = Self {
        delivery: None,
        fit_epoch_mjd_tdb: None,
        transport_kind: None,
        transport_auto_basis: None,
        transport_climb: None,
        destruction_bodies: None,
        destruction_epochs_mjd_tdb: None,
        destruction_probabilities: None,
        destruction_probabilities_upper: None,
    };
}

impl FitSummaryRow {
    /// The row describing one slot of a batch determine.
    pub fn from_entry(entry: &DetermineEntry) -> Self {
        match &entry.outcome {
            Ok(fit) => {
                let a = &fit.acceptability;
                let delivery = DeliveryColumns::of(fit);
                let path = PathColumns::of(fit);
                Self {
                    object_id: entry.object_id.clone(),
                    status: "delivered".to_string(),
                    converged: fit.converged,
                    iterations: fit.iterations,
                    n_obs: fit.summary.num_obs,
                    n_selected: fit.summary.num_selected,
                    rms_ra_arcsec: fit.summary.rms_ra_arcsec,
                    rms_dec_arcsec: fit.summary.rms_dec_arcsec,
                    reduced_chi2: fit.summary.reduced_chi2,
                    fit_acceptable: a.fit_acceptable,
                    extrapolation_acceptable: a.extrapolation_acceptable,
                    selection_fraction_ok: a.selection_fraction_ok,
                    selection_fraction: a.selection_fraction_value,
                    selection_fraction_threshold: a.selection_fraction_threshold,
                    selected_arc_coverage_ok: a.selected_arc_coverage_ok,
                    selected_arc_days: a.selected_arc_days_value,
                    selected_arc_fraction: a.selected_arc_fraction_value,
                    selected_arc_fraction_threshold: a.selected_arc_fraction_threshold,
                    trailing_gap_ok: a.trailing_gap_ok,
                    trailing_gap_days: a.trailing_gap_days_value,
                    trailing_gap_threshold_days: a.trailing_gap_threshold,
                    fractional_sigma_a_ok: a.fractional_sigma_a_ok,
                    fractional_sigma_a: a.fractional_sigma_a_value,
                    fractional_sigma_a_threshold: a.fractional_sigma_a_threshold,
                    // A state-only fit reports no tagged solved
                    // covariance; its solved width is the 6-element state.
                    solve_for_width: fit
                        .solved_covariance
                        .as_ref()
                        .map(|sc| sc.width as u32)
                        .unwrap_or(6),
                    error: None,
                    n_warnings: Some(fit.od_warnings.len()),
                    warnings: (!fit.od_warnings.is_empty()).then(|| {
                        fit.od_warnings
                            .iter()
                            .map(|w| w.message.as_str())
                            .collect::<Vec<_>>()
                            .join("; ")
                    }),
                    n_alternate_solutions: fit.alternate_solutions.as_ref().map(Vec::len),
                    non_grav_significance_test: fit
                        .non_grav_significance
                        .as_ref()
                        .map(|n| n.test.as_str().to_string()),
                    non_grav_significance_statistic: fit
                        .non_grav_significance
                        .as_ref()
                        .and_then(|n| n.statistic),
                    non_grav_significance_critical: fit
                        .non_grav_significance
                        .as_ref()
                        .and_then(|n| n.critical),
                    prior_outcome: Some(fit.prior_outcome.as_str().to_string()),
                    rejection_schedule: Some(fit.rejection_schedule.tag().to_string()),
                    weighting_table: Some(fit.weighting_used.table.name().to_string()),
                    sigma_policy: Some(fit.weighting_used.sigma_policy.name().to_string()),
                    nightly_scheme: fit
                        .weighting_used
                        .nightly
                        .map(|n| n.scheme.name().to_string()),
                    nightly_scope: fit
                        .weighting_used
                        .nightly
                        .map(|n| n.scope.name().to_string()),
                    nightly_gap_days: fit.weighting_used.nightly.map(|n| n.max_gap_days),
                    rejection: Some(fit.rejection_name()),
                    n_geodesic_declines: Some(fit.geodesic_declines.count),
                    n_nuisance_columns: Some(
                        fit.nuisance_covariance
                            .as_ref()
                            .map_or(0, |c| c.columns.len()),
                    ),
                    n_tt_minus_ut1_offsets: Some(fit.tt_minus_ut1_offsets.len()),
                    residuals_acceptable: a.residuals_acceptable,
                    kept_coverage_ok: a.kept_coverage_ok,
                    kept_coverage: a.kept_coverage_value,
                    kept_coverage_threshold: a.kept_coverage_threshold,
                    non_grav_capture: fit
                        .non_grav_selection
                        .as_ref()
                        .map(|s| s.capture.name().to_string()),
                    non_grav_delivered_model: fit
                        .non_grav_selection
                        .as_ref()
                        .map(|s| s.delivered.name().to_string()),
                    cr_area_to_mass: fit.cr_area_to_mass.map(|c| c.value),
                    cr_area_to_mass_sigma: fit.cr_area_to_mass.map(|c| c.sigma),
                    delivery: delivery.delivery,
                    fit_epoch_mjd_tdb: delivery.fit_epoch_mjd_tdb,
                    transport_kind: delivery.transport_kind,
                    transport_auto_basis: delivery.transport_auto_basis,
                    transport_climb: delivery.transport_climb,
                    destruction_bodies: delivery.destruction_bodies,
                    destruction_epochs_mjd_tdb: delivery.destruction_epochs_mjd_tdb,
                    destruction_probabilities: delivery.destruction_probabilities,
                    destruction_probabilities_upper: delivery.destruction_probabilities_upper,
                    non_grav_model_source: path.non_grav_model_source,
                    non_grav_model_comparison: path.non_grav_model_comparison,
                    non_grav_model_comparison_detail: path.non_grav_model_comparison_detail,
                    gn_rescues: path.gn_rescues,
                    n_ladder_merges: path.n_ladder_merges,
                    ladder_merges: path.ladder_merges,
                    truncation_escalation: path.truncation_escalation,
                    truncation_escalation_detail: path.truncation_escalation_detail,
                    alternate_law_fit: path.alternate_law_fit,
                }
            }
            Err(failure) => Self {
                object_id: entry.object_id.clone(),
                status: "failed".to_string(),
                converged: false,
                iterations: 0,
                n_obs: 0,
                n_selected: 0,
                rms_ra_arcsec: f64::NAN,
                rms_dec_arcsec: f64::NAN,
                reduced_chi2: f64::NAN,
                fit_acceptable: false,
                extrapolation_acceptable: false,
                selection_fraction_ok: false,
                selection_fraction: f64::NAN,
                selection_fraction_threshold: f64::NAN,
                selected_arc_coverage_ok: false,
                selected_arc_days: f64::NAN,
                selected_arc_fraction: f64::NAN,
                selected_arc_fraction_threshold: f64::NAN,
                trailing_gap_ok: false,
                trailing_gap_days: f64::NAN,
                trailing_gap_threshold_days: f64::NAN,
                fractional_sigma_a_ok: false,
                fractional_sigma_a: f64::NAN,
                fractional_sigma_a_threshold: f64::NAN,
                solve_for_width: 0,
                error: Some(failure.message.clone()),
                n_warnings: None,
                warnings: None,
                n_alternate_solutions: None,
                non_grav_significance_test: None,
                non_grav_significance_statistic: None,
                non_grav_significance_critical: None,
                prior_outcome: None,
                rejection_schedule: None,
                weighting_table: None,
                sigma_policy: None,
                nightly_scheme: None,
                nightly_scope: None,
                nightly_gap_days: None,
                rejection: None,
                n_geodesic_declines: None,
                n_nuisance_columns: None,
                n_tt_minus_ut1_offsets: None,
                residuals_acceptable: false,
                kept_coverage_ok: false,
                kept_coverage: f64::NAN,
                kept_coverage_threshold: f64::NAN,
                non_grav_capture: None,
                non_grav_delivered_model: None,
                cr_area_to_mass: None,
                cr_area_to_mass_sigma: None,
                delivery: DeliveryColumns::ABSENT.delivery,
                fit_epoch_mjd_tdb: DeliveryColumns::ABSENT.fit_epoch_mjd_tdb,
                transport_kind: DeliveryColumns::ABSENT.transport_kind,
                transport_auto_basis: DeliveryColumns::ABSENT.transport_auto_basis,
                transport_climb: DeliveryColumns::ABSENT.transport_climb,
                destruction_bodies: DeliveryColumns::ABSENT.destruction_bodies,
                destruction_epochs_mjd_tdb: DeliveryColumns::ABSENT.destruction_epochs_mjd_tdb,
                destruction_probabilities: DeliveryColumns::ABSENT.destruction_probabilities,
                destruction_probabilities_upper: DeliveryColumns::ABSENT
                    .destruction_probabilities_upper,
                non_grav_model_source: PathColumns::ABSENT.non_grav_model_source,
                non_grav_model_comparison: PathColumns::ABSENT.non_grav_model_comparison,
                non_grav_model_comparison_detail: PathColumns::ABSENT
                    .non_grav_model_comparison_detail,
                gn_rescues: PathColumns::ABSENT.gn_rescues,
                n_ladder_merges: PathColumns::ABSENT.n_ladder_merges,
                ladder_merges: PathColumns::ABSENT.ladder_merges,
                truncation_escalation: PathColumns::ABSENT.truncation_escalation,
                truncation_escalation_detail: PathColumns::ABSENT.truncation_escalation_detail,
                alternate_law_fit: PathColumns::ABSENT.alternate_law_fit,
            },
        }
    }

    /// One row per object in a batch, in table order.
    pub fn from_results(results: &DetermineResults) -> Vec<Self> {
        results.iter().map(Self::from_entry).collect()
    }
}

/// Build the C-ABI array. The strings are parked in `keep` so the
/// borrowed pointers stay valid for the duration of the FFI call.
fn rows_to_ffi_array(
    rows: &[FitSummaryRow],
    keep: &mut Vec<std::ffi::CString>,
) -> Result<Vec<empyrean_sys::EmpyreanFitSummary>> {
    fn str_ptr(s: &str, keep: &mut Vec<std::ffi::CString>) -> *const std::ffi::c_char {
        match std::ffi::CString::new(s) {
            Ok(c) => {
                let p = c.as_ptr();
                keep.push(c);
                p
            }
            Err(_) => std::ptr::null(),
        }
    }
    fn opt_str_ptr(
        s: &Option<String>,
        keep: &mut Vec<std::ffi::CString>,
    ) -> *const std::ffi::c_char {
        match s {
            Some(m) => str_ptr(m, keep),
            None => std::ptr::null(),
        }
    }
    Ok(rows
        .iter()
        .map(|r| empyrean_sys::EmpyreanFitSummary {
            object_id: str_ptr(&r.object_id, keep),
            status: str_ptr(&r.status, keep),
            converged: u8::from(r.converged),
            iterations: r.iterations,
            n_obs: r.n_obs,
            n_selected: r.n_selected,
            rms_ra_arcsec: r.rms_ra_arcsec,
            rms_dec_arcsec: r.rms_dec_arcsec,
            reduced_chi2: r.reduced_chi2,
            fit_acceptable: u8::from(r.fit_acceptable),
            extrapolation_acceptable: u8::from(r.extrapolation_acceptable),
            selection_fraction_ok: u8::from(r.selection_fraction_ok),
            selection_fraction: r.selection_fraction,
            selection_fraction_threshold: r.selection_fraction_threshold,
            selected_arc_coverage_ok: u8::from(r.selected_arc_coverage_ok),
            selected_arc_days: r.selected_arc_days,
            selected_arc_fraction: r.selected_arc_fraction,
            selected_arc_fraction_threshold: r.selected_arc_fraction_threshold,
            trailing_gap_ok: u8::from(r.trailing_gap_ok),
            trailing_gap_days: r.trailing_gap_days,
            trailing_gap_threshold_days: r.trailing_gap_threshold_days,
            fractional_sigma_a_ok: u8::from(r.fractional_sigma_a_ok),
            fractional_sigma_a: r.fractional_sigma_a,
            fractional_sigma_a_threshold: r.fractional_sigma_a_threshold,
            solve_for_width: r.solve_for_width,
            error: match &r.error {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            n_warnings: r.n_warnings.map_or(-1, |n| n as i64),
            warnings: match &r.warnings {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            n_alternate_solutions: r.n_alternate_solutions.map_or(-1, |n| n as i64),
            non_grav_significance_test: match &r.non_grav_significance_test {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            non_grav_significance_statistic: r.non_grav_significance_statistic.unwrap_or(f64::NAN),
            non_grav_significance_critical: r.non_grav_significance_critical.unwrap_or(f64::NAN),
            prior_outcome: match &r.prior_outcome {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            rejection_schedule: match &r.rejection_schedule {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            weighting_table: match &r.weighting_table {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            sigma_policy: match &r.sigma_policy {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            nightly_scheme: match &r.nightly_scheme {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            nightly_scope: match &r.nightly_scope {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            nightly_gap_days: r.nightly_gap_days.unwrap_or(f64::NAN),
            rejection: match &r.rejection {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            n_geodesic_declines: r.n_geodesic_declines.map_or(-1, |n| n as i64),
            n_nuisance_columns: r.n_nuisance_columns.map_or(-1, |n| n as i64),
            n_tt_minus_ut1_offsets: r.n_tt_minus_ut1_offsets.map_or(-1, |n| n as i64),
            kept_coverage: r.kept_coverage,
            kept_coverage_threshold: r.kept_coverage_threshold,
            residuals_acceptable: u8::from(r.residuals_acceptable),
            kept_coverage_ok: u8::from(r.kept_coverage_ok),
            non_grav_capture: match &r.non_grav_capture {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            non_grav_delivered_model: match &r.non_grav_delivered_model {
                Some(m) => str_ptr(m, keep),
                None => std::ptr::null(),
            },
            cr_area_to_mass: r.cr_area_to_mass.unwrap_or(f64::NAN),
            cr_area_to_mass_sigma: r.cr_area_to_mass_sigma.unwrap_or(f64::NAN),
            delivery: opt_str_ptr(&r.delivery, keep),
            fit_epoch_mjd_tdb: r.fit_epoch_mjd_tdb.unwrap_or(f64::NAN),
            transport_kind: opt_str_ptr(&r.transport_kind, keep),
            transport_auto_basis: opt_str_ptr(&r.transport_auto_basis, keep),
            transport_climb: opt_str_ptr(&r.transport_climb, keep),
            destruction_bodies: opt_str_ptr(&r.destruction_bodies, keep),
            destruction_epochs_mjd_tdb: opt_str_ptr(&r.destruction_epochs_mjd_tdb, keep),
            destruction_probabilities: opt_str_ptr(&r.destruction_probabilities, keep),
            destruction_probabilities_upper: opt_str_ptr(&r.destruction_probabilities_upper, keep),
            non_grav_model_source: opt_str_ptr(&r.non_grav_model_source, keep),
            non_grav_model_comparison: opt_str_ptr(&r.non_grav_model_comparison, keep),
            non_grav_model_comparison_detail: opt_str_ptr(
                &r.non_grav_model_comparison_detail,
                keep,
            ),
            gn_rescues: r.gn_rescues.map_or(-1, |n| n as i64),
            n_ladder_merges: r.n_ladder_merges.map_or(-1, |n| n as i64),
            ladder_merges: opt_str_ptr(&r.ladder_merges, keep),
            truncation_escalation: opt_str_ptr(&r.truncation_escalation, keep),
            truncation_escalation_detail: opt_str_ptr(&r.truncation_escalation_detail, keep),
            alternate_law_fit: opt_str_ptr(&r.alternate_law_fit, keep),
        })
        .collect())
}

fn write_via<F>(path: &Path, rows: &[FitSummaryRow], c_call: F) -> Result<()>
where
    F: FnOnce(*const std::ffi::c_char, *const empyrean_sys::EmpyreanFitSummary, usize) -> i32,
{
    let path_c = path_to_cstring(path)?;
    let mut keep: Vec<std::ffi::CString> = Vec::new();
    let ffi = rows_to_ffi_array(rows, &mut keep)?;
    let code = c_call(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    drop(keep); // strings outlived the C call; safe to free now
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write the per-object fit summary to a parquet file.
pub fn write_fit_summary_parquet(path: impl AsRef<Path>, rows: &[FitSummaryRow]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_via(path.as_ref(), rows, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_fit_summary_write_parquet(p, ptr, n)
    })
}

/// Write the per-object fit summary to JSON.
pub fn write_fit_summary_json(path: impl AsRef<Path>, rows: &[FitSummaryRow]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_via(path.as_ref(), rows, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_fit_summary_write_json(p, ptr, n)
    })
}

/// Write the per-object fit summary to CSV.
pub fn write_fit_summary_csv(path: impl AsRef<Path>, rows: &[FitSummaryRow]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_via(path.as_ref(), rows, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_fit_summary_write_csv(p, ptr, n)
    })
}
