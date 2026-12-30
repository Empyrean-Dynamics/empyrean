//! The record of the path a fit took, as the C result carries it (0.12).
//!
//! Everything here is appended to [`EmpyreanODResult`] after every earlier
//! field, in one block, so a later engine that records more of its path adds
//! its fields beside these without moving any offset. The pieces:
//!
//! - which law the fit's non-gravitational coefficients came from
//!   (`non_grav_model_source`) and the two-law comparison that may have
//!   chosen it (`non_grav_model_comparison`);
//! - the undamped Gauss-Newton restarts the fit took (`gn_rescues`);
//! - the merges the outward ladder made before its first fit
//!   (`ladder_merges`);
//! - what the arc-truncation policy read and delivered
//!   (`truncation_escalation`);
//! - the other law's converged fit (`alternate_law_fit`), a whole
//!   [`EmpyreanODResult`] that is never itself given an alternate.
//!
//! A value the engine did not give is null (pointers), `-1` (codes), NaN
//! (reals) or [`EMPYREAN_COUNT_NOT_APPLICABLE`] (counts), never zero.

use std::ffi::c_char;

use empyrean_core::determination::{
    ArcTruncationEscalation, ArcTruncationOutcome, LadderMerge, LadderMergeKind,
    NonGravModelComparison, NonGravModelFamilyScore, NonGravModelSource, NonGravModelVerdict,
    ODResult, ObservationFamily,
};

use super::{
    DeliveredBasis, EMPYREAN_COUNT_NOT_APPLICABLE, EmpyreanODResult, alloc_cstring,
    free_boxed_array, free_cstring, free_od_result_fields, poisoned_od_result,
    write_od_result_fields,
};

/// The code of an absent enumerated value on a result slot.
pub const EMPYREAN_FIT_PATH_CODE_ABSENT: i32 = -1;

/// The law came from the request ([`NonGravModelSource::Explicit`]):
/// `"explicit"`.
pub const EMPYREAN_NON_GRAV_MODEL_SOURCE_EXPLICIT: i32 = 1;
/// `Auto` took the law the starting orbit declared: `"starting_orbit"`.
pub const EMPYREAN_NON_GRAV_MODEL_SOURCE_STARTING_ORBIT: i32 = 2;
/// `Auto` chose the law by comparing the two presets on the astrometry:
/// `"fit_comparison"`.
pub const EMPYREAN_NON_GRAV_MODEL_SOURCE_FIT_COMPARISON: i32 = 3;
/// `Auto` fell back to the inverse-square default: `"default"`.
pub const EMPYREAN_NON_GRAV_MODEL_SOURCE_DEFAULT: i32 = 4;

/// The observation family a score describes: optical astrometry.
pub const EMPYREAN_OBSERVATION_FAMILY_OPTICAL: i32 = 1;
/// The observation family a score describes: radar.
pub const EMPYREAN_OBSERVATION_FAMILY_RADAR: i32 = 2;

/// Water-ice decisively fits better and is delivered:
/// `"water_ice_decisive"`.
pub const EMPYREAN_NON_GRAV_VERDICT_WATER_ICE_DECISIVE: i32 = 1;
/// Inverse-square decisively fits better: `"inverse_square_decisive"`.
pub const EMPYREAN_NON_GRAV_VERDICT_INVERSE_SQUARE_DECISIVE: i32 = 2;
/// Neither law is decisive, inverse-square is delivered: `"not_decisive"`.
pub const EMPYREAN_NON_GRAV_VERDICT_NOT_DECISIVE: i32 = 3;
/// The comparison was refused before a verdict: `"refused"`. `reason` is set.
pub const EMPYREAN_NON_GRAV_VERDICT_REFUSED: i32 = 4;
/// The second fit failed: `"failed"`. `reason` is set.
pub const EMPYREAN_NON_GRAV_VERDICT_FAILED: i32 = 5;

/// A ladder merge of a kind a later engine added: not named by this build.
pub const EMPYREAN_LADDER_MERGE_KIND_UNRECOGNIZED: i32 = 0;
/// The rows inside the seed window's span that the seed did not use:
/// `"seed_window_rows"`.
pub const EMPYREAN_LADDER_MERGE_KIND_SEED_WINDOW_ROWS: i32 = 1;
/// A 30-day chunk of rows before or after the seed window:
/// `"outward_chunk"`.
pub const EMPYREAN_LADDER_MERGE_KIND_OUTWARD_CHUNK: i32 = 2;

/// The trigger declined and no extra fit ran: `"not_triggered"`.
pub const EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED: i32 = 1;
/// The wider fit was a significant improvement and was delivered:
/// `"delivered"`.
pub const EMPYREAN_TRUNCATION_OUTCOME_DELIVERED: i32 = 2;
/// The wider fit was refused and the narrow fit delivered: `"refused"`.
/// `message` is the reason.
pub const EMPYREAN_TRUNCATION_OUTCOME_REFUSED: i32 = 3;
/// The wider fit errored and the narrow fit was delivered: `"failed"`.
/// `message` is the error.
pub const EMPYREAN_TRUNCATION_OUTCOME_FAILED: i32 = 4;

/// One observation family's scores in the two-law comparison, read from each
/// law's own converged orbit on the shared row set.
#[repr(C)]
pub struct EmpyreanNonGravFamilyScore {
    /// `EMPYREAN_OBSERVATION_FAMILY_*`.
    pub family: i32,
    /// The inverse-square fit's \\( \chi^2 \\) summed over the scored rows
    /// (dimensionless).
    pub inverse_square_chi2: f64,
    /// The water-ice fit's \\( \chi^2 \\) summed over the scored rows
    /// (dimensionless).
    pub water_ice_chi2: f64,
    /// Rows scored: the union of the two fits' accepted rows.
    pub row_count: u64,
    /// Rows of the scored set the inverse-square fit accepted.
    pub inverse_square_accepted: u64,
    /// Rows of the scored set the water-ice fit accepted.
    pub water_ice_accepted: u64,
    /// The inflation \\( \hat c = \max(1, \chi^2_{better} / \mathrm{dof}) \\)
    /// of this family (dimensionless, at least 1).
    pub c_hat: f64,
    /// \\( (\chi^2_{inv} - \chi^2_{wi}) / \hat c \\), positive when
    /// water-ice fits this family better (dimensionless).
    pub scaled_difference: f64,
}

/// The two-law comparison an Auto fit ran, with every family's scores, the
/// threshold and the verdict. Owned by the result and freed with it.
#[repr(C)]
pub struct EmpyreanNonGravModelComparison {
    /// Per-family scores; null with `num_families == 0` when the comparison
    /// was refused or failed before scoring.
    pub families: *mut EmpyreanNonGravFamilyScore,
    pub num_families: usize,
    /// The scaled differences summed over the families, positive favouring
    /// water-ice (dimensionless). NaN when the comparison was refused or
    /// failed: nothing was scored, which is not a sum of zero.
    pub summed_scaled_difference: f64,
    /// The decisive threshold the sum was read against (dimensionless).
    pub threshold: f64,
    /// `EMPYREAN_NON_GRAV_VERDICT_*`.
    pub verdict: i32,
    /// For a refused or failed comparison: why. Null otherwise.
    pub reason: *mut c_char,
    /// For a scored verdict whose escalated fit a later delivery guard
    /// reverted: the guard, so the delivered orbit is the narrower fit the
    /// comparison did not pick. Null when the compared fit was delivered.
    pub not_delivered: *mut c_char,
}

/// One merge the outward ladder made into an undetermined first set. Every
/// quantity is in correlation units, as on the refusal it answers.
#[repr(C)]
pub struct EmpyreanLadderMerge {
    /// The caller's index of the group merged into the first set.
    pub merged_group: u64,
    /// `EMPYREAN_LADDER_MERGE_KIND_*`.
    pub kind: i32,
    /// The rows of the undetermined set before the merge.
    pub undetermined_rows: u64,
    /// The solved axes of the refused solve.
    pub width: u64,
    /// The eigenvalues of its unit-diagonal form above the cut.
    pub rank: u64,
    /// The smallest eigenvalue of its unit-diagonal form.
    pub smallest_eigenvalue: f64,
    /// The cut: the determinacy margin times its rounding level.
    pub cut: f64,
    /// Its weakest direction over the solved axes, unit, largest entry
    /// positive; `num_null_direction` entries. Owned by the result.
    pub null_direction: *mut f64,
    pub num_null_direction: usize,
    /// For a merge after a rejection removal: the pass (from 0 within its
    /// run) whose removal left the first set undetermined;
    /// [`EMPYREAN_COUNT_NOT_APPLICABLE`] for the merge before the first fit.
    pub after_rejection_pass: u64,
}

/// What the arc-truncation policy read, tried and delivered. Owned by the
/// result and freed with it.
#[repr(C)]
pub struct EmpyreanTruncationEscalation {
    /// Rows of the gravity-only fit the trigger read as removed.
    pub structural_rows: u64,
    /// Fittable rows the fraction was taken over.
    pub n_obs: u64,
    /// `structural_rows / n_obs`, the number the trigger was tested against
    /// (dimensionless, 0 to 1).
    pub structural_fraction: f64,
    /// The bar it was tested against (dimensionless, 0 to 1).
    pub structural_fraction_threshold: f64,
    /// The independent row-count floor the rows were tested against.
    pub min_structural_rows: u64,
    /// 1 when the gravity-only fit the trigger read was acceptable.
    pub fit_acceptable_before: u8,
    /// 1 when the trigger fired and the wider ladder was run.
    pub triggered: u8,
    /// `EMPYREAN_TRUNCATION_OUTCOME_*`.
    pub outcome: i32,
    /// The wider fit's own removed fraction (dimensionless, 0 to 1) when a
    /// wider fit was produced (delivered or refused); NaN otherwise.
    pub structural_fraction_after: f64,
    /// For a refused outcome the reason, for a failed one the error text.
    /// Null otherwise.
    pub message: *mut c_char,
}

fn source_to_c(s: NonGravModelSource) -> i32 {
    match s {
        NonGravModelSource::Explicit => EMPYREAN_NON_GRAV_MODEL_SOURCE_EXPLICIT,
        NonGravModelSource::StartingOrbit => EMPYREAN_NON_GRAV_MODEL_SOURCE_STARTING_ORBIT,
        NonGravModelSource::FitComparison => EMPYREAN_NON_GRAV_MODEL_SOURCE_FIT_COMPARISON,
        NonGravModelSource::Default => EMPYREAN_NON_GRAV_MODEL_SOURCE_DEFAULT,
    }
}

fn family_to_c(f: ObservationFamily) -> i32 {
    match f {
        ObservationFamily::Optical => EMPYREAN_OBSERVATION_FAMILY_OPTICAL,
        ObservationFamily::Radar => EMPYREAN_OBSERVATION_FAMILY_RADAR,
    }
}

fn verdict_to_c(v: &NonGravModelVerdict) -> i32 {
    match v {
        NonGravModelVerdict::WaterIceDecisive => EMPYREAN_NON_GRAV_VERDICT_WATER_ICE_DECISIVE,
        NonGravModelVerdict::InverseSquareDecisive => {
            EMPYREAN_NON_GRAV_VERDICT_INVERSE_SQUARE_DECISIVE
        }
        NonGravModelVerdict::NotDecisive => EMPYREAN_NON_GRAV_VERDICT_NOT_DECISIVE,
        NonGravModelVerdict::Refused { .. } => EMPYREAN_NON_GRAV_VERDICT_REFUSED,
        NonGravModelVerdict::Failed { .. } => EMPYREAN_NON_GRAV_VERDICT_FAILED,
    }
}

fn merge_kind_to_c(k: LadderMergeKind) -> i32 {
    match k {
        LadderMergeKind::SeedWindowRows => EMPYREAN_LADDER_MERGE_KIND_SEED_WINDOW_ROWS,
        LadderMergeKind::OutwardChunk => EMPYREAN_LADDER_MERGE_KIND_OUTWARD_CHUNK,
        // `#[non_exhaustive]` upstream: a kind added after this build is
        // named as unrecognized, never read as another.
        _ => EMPYREAN_LADDER_MERGE_KIND_UNRECOGNIZED,
    }
}

fn family_score_to_c(s: &NonGravModelFamilyScore) -> EmpyreanNonGravFamilyScore {
    EmpyreanNonGravFamilyScore {
        family: family_to_c(s.family),
        inverse_square_chi2: s.inverse_square_chi2,
        water_ice_chi2: s.water_ice_chi2,
        row_count: s.row_count as u64,
        inverse_square_accepted: s.inverse_square_accepted as u64,
        water_ice_accepted: s.water_ice_accepted as u64,
        c_hat: s.c_hat,
        scaled_difference: s.scaled_difference,
    }
}

fn comparison_to_c(c: &Option<NonGravModelComparison>) -> *mut EmpyreanNonGravModelComparison {
    let Some(c) = c else {
        return std::ptr::null_mut();
    };
    let scores: Vec<EmpyreanNonGravFamilyScore> =
        c.families.iter().map(family_score_to_c).collect();
    let num_families = scores.len();
    let families = if num_families == 0 {
        std::ptr::null_mut()
    } else {
        Box::into_raw(scores.into_boxed_slice()) as *mut EmpyreanNonGravFamilyScore
    };
    // A refused or failed comparison scored nothing: its engine sum is a
    // placeholder zero, which is not a measured sum, so it is delivered NaN.
    let summed = if c.verdict.is_scored() {
        c.summed_scaled_difference
    } else {
        f64::NAN
    };
    let rec = EmpyreanNonGravModelComparison {
        families,
        num_families,
        summed_scaled_difference: summed,
        threshold: c.threshold,
        verdict: verdict_to_c(&c.verdict),
        reason: c
            .verdict
            .reason()
            .map_or(std::ptr::null_mut(), alloc_cstring),
        not_delivered: c
            .not_delivered
            .as_deref()
            .map_or(std::ptr::null_mut(), alloc_cstring),
    };
    Box::into_raw(Box::new(rec))
}

unsafe fn free_comparison(p: *mut EmpyreanNonGravModelComparison) {
    if p.is_null() {
        return;
    }
    let rec = unsafe { Box::from_raw(p) };
    unsafe {
        free_boxed_array(rec.families, rec.num_families);
        free_cstring(rec.reason);
        free_cstring(rec.not_delivered);
    }
}

fn merges_to_c(merges: &[LadderMerge]) -> (*mut EmpyreanLadderMerge, usize) {
    if merges.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let out: Vec<EmpyreanLadderMerge> = merges
        .iter()
        .map(|m| {
            let null: Vec<f64> = m.null_direction.clone();
            let n = null.len();
            let null_ptr = if n == 0 {
                std::ptr::null_mut()
            } else {
                Box::into_raw(null.into_boxed_slice()) as *mut f64
            };
            EmpyreanLadderMerge {
                merged_group: m.merged_group as u64,
                kind: merge_kind_to_c(m.kind),
                undetermined_rows: m.undetermined_rows as u64,
                width: m.width as u64,
                rank: m.rank as u64,
                smallest_eigenvalue: m.smallest_eigenvalue,
                cut: m.cut,
                null_direction: null_ptr,
                num_null_direction: n,
                after_rejection_pass: m
                    .after_rejection_pass
                    .map_or(EMPYREAN_COUNT_NOT_APPLICABLE, |p| p as u64),
            }
        })
        .collect();
    let n = out.len();
    (
        Box::into_raw(out.into_boxed_slice()) as *mut EmpyreanLadderMerge,
        n,
    )
}

unsafe fn free_merges(p: *mut EmpyreanLadderMerge, n: usize) {
    if p.is_null() || n == 0 {
        return;
    }
    let records = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) };
    for r in records.iter() {
        unsafe { free_boxed_array(r.null_direction, r.num_null_direction) };
    }
}

fn truncation_to_c(t: &Option<ArcTruncationEscalation>) -> *mut EmpyreanTruncationEscalation {
    let Some(t) = t else {
        return std::ptr::null_mut();
    };
    let (outcome, message) = match &t.outcome {
        ArcTruncationOutcome::NotTriggered => (EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED, None),
        ArcTruncationOutcome::Delivered { .. } => (EMPYREAN_TRUNCATION_OUTCOME_DELIVERED, None),
        ArcTruncationOutcome::Refused { reason, .. } => {
            (EMPYREAN_TRUNCATION_OUTCOME_REFUSED, Some(*reason))
        }
        ArcTruncationOutcome::Failed { error } => {
            (EMPYREAN_TRUNCATION_OUTCOME_FAILED, Some(error.as_str()))
        }
    };
    let rec = EmpyreanTruncationEscalation {
        structural_rows: t.structural_rows as u64,
        n_obs: t.n_obs as u64,
        structural_fraction: t.structural_fraction,
        structural_fraction_threshold: t.structural_fraction_threshold,
        min_structural_rows: t.min_structural_rows as u64,
        fit_acceptable_before: u8::from(t.fit_acceptable_before),
        triggered: u8::from(t.triggered),
        outcome,
        structural_fraction_after: t.outcome.structural_fraction_after().unwrap_or(f64::NAN),
        message: message.map_or(std::ptr::null_mut(), alloc_cstring),
    };
    Box::into_raw(Box::new(rec))
}

unsafe fn free_truncation(p: *mut EmpyreanTruncationEscalation) {
    if p.is_null() {
        return;
    }
    let rec = unsafe { Box::from_raw(p) };
    unsafe { free_cstring(rec.message) };
}

/// Write the whole block for `od` onto `result_out`. Every field is written:
/// the absent form where the engine gave none.
///
/// The alternate law's fit is a whole result written by the same writer,
/// on the delivery basis `basis` carries for it; on a failure nothing is
/// left allocated on `result_out`'s block.
///
/// # Safety
/// `result_out` must point at a result whose block holds no live allocation
/// (a poisoned or freshly zeroed one).
pub(super) unsafe fn write_fit_path_fields(
    result_out: *mut EmpyreanODResult,
    od: &ODResult,
    basis: &DeliveredBasis,
    object_id: Option<&str>,
) -> Result<(), String> {
    let alternate: *mut EmpyreanODResult = match &od.alternate_law_fit {
        None => std::ptr::null_mut(),
        Some(alt) => {
            let alt_basis = basis.alternate_law.as_deref().ok_or_else(|| {
                "the alternate law's fit was not put on the delivery basis".to_string()
            })?;
            let mut nested = Box::new(poisoned_od_result());
            match unsafe { write_od_result_fields(&mut *nested, alt, alt_basis, object_id) } {
                Ok(()) => Box::into_raw(nested),
                Err(e) => {
                    unsafe { free_od_result_fields(&mut *nested) };
                    return Err(e);
                }
            }
        }
    };
    let (merges, num_merges) = merges_to_c(&od.ladder_merges);
    unsafe {
        (*result_out).non_grav_model_source = od
            .non_grav_model_source
            .map_or(EMPYREAN_FIT_PATH_CODE_ABSENT, source_to_c);
        (*result_out).gn_rescues = od.gn_rescues as u64;
        (*result_out).ladder_merges = merges;
        (*result_out).num_ladder_merges = num_merges;
        (*result_out).non_grav_model_comparison = comparison_to_c(&od.non_grav_model_comparison);
        (*result_out).truncation_escalation = truncation_to_c(&od.truncation_escalation);
        (*result_out).alternate_law_fit = alternate;
    }
    Ok(())
}

/// Free the block's allocations and null them. Idempotent.
///
/// # Safety
/// `result` must point at a result written by [`write_fit_path_fields`] or
/// poisoned.
pub(super) unsafe fn free_fit_path_fields(result: *mut EmpyreanODResult) {
    unsafe {
        free_merges((*result).ladder_merges, (*result).num_ladder_merges);
        free_comparison((*result).non_grav_model_comparison);
        free_truncation((*result).truncation_escalation);
        let nested = (*result).alternate_law_fit;
        if !nested.is_null() {
            free_od_result_fields(nested);
            drop(Box::from_raw(nested));
        }
        (*result).ladder_merges = std::ptr::null_mut();
        (*result).num_ladder_merges = 0;
        (*result).non_grav_model_comparison = std::ptr::null_mut();
        (*result).truncation_escalation = std::ptr::null_mut();
        (*result).alternate_law_fit = std::ptr::null_mut();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family(f: ObservationFamily) -> NonGravModelFamilyScore {
        NonGravModelFamilyScore {
            family: f,
            inverse_square_chi2: 120.5,
            water_ice_chi2: 118.25,
            row_count: 40,
            inverse_square_accepted: 39,
            water_ice_accepted: 38,
            c_hat: 1.5,
            scaled_difference: 1.5,
        }
    }

    fn comparison(verdict: NonGravModelVerdict, summed: f64) -> NonGravModelComparison {
        let scored = verdict.is_scored();
        NonGravModelComparison {
            families: if scored {
                vec![
                    family(ObservationFamily::Optical),
                    family(ObservationFamily::Radar),
                ]
            } else {
                Vec::new()
            },
            summed_scaled_difference: summed,
            threshold: 4.0,
            verdict,
            not_delivered: None,
        }
    }

    /// Every enumerated engine value has its own code, and no two share one.
    #[test]
    fn every_enumerated_value_has_its_own_code() {
        let sources = [
            NonGravModelSource::Explicit,
            NonGravModelSource::StartingOrbit,
            NonGravModelSource::FitComparison,
            NonGravModelSource::Default,
        ]
        .map(source_to_c);
        assert_eq!(sources, [1, 2, 3, 4]);
        let verdicts = [
            NonGravModelVerdict::WaterIceDecisive,
            NonGravModelVerdict::InverseSquareDecisive,
            NonGravModelVerdict::NotDecisive,
            NonGravModelVerdict::Refused { reason: "r".into() },
            NonGravModelVerdict::Failed { reason: "f".into() },
        ]
        .map(|v| verdict_to_c(&v));
        assert_eq!(verdicts, [1, 2, 3, 4, 5]);
        assert_eq!(
            [ObservationFamily::Optical, ObservationFamily::Radar].map(family_to_c),
            [1, 2]
        );
        assert_eq!(
            [
                LadderMergeKind::SeedWindowRows,
                LadderMergeKind::OutwardChunk
            ]
            .map(merge_kind_to_c),
            [1, 2]
        );
        // None of them is the absent code.
        for c in sources.into_iter().chain(verdicts) {
            assert_ne!(c, EMPYREAN_FIT_PATH_CODE_ABSENT);
        }
    }

    /// A scored comparison carries its sum, its threshold, its verdict and
    /// every family's numbers; a refused one carries NaN for the sum (nothing
    /// was scored) and the reason, never a zero.
    #[test]
    fn a_comparison_reads_back_field_for_field() {
        let mut scored = comparison(NonGravModelVerdict::NotDecisive, 2.25);
        scored.not_delivered = Some("the significance test reverted the escalation".into());
        let p = comparison_to_c(&Some(scored));
        let c = unsafe { &*p };
        assert_eq!(c.verdict, EMPYREAN_NON_GRAV_VERDICT_NOT_DECISIVE);
        assert_eq!(c.summed_scaled_difference, 2.25);
        assert_eq!(c.threshold, 4.0);
        assert!(c.reason.is_null(), "a scored verdict has no reason");
        let note = unsafe { std::ffi::CStr::from_ptr(c.not_delivered) };
        assert_eq!(
            note.to_str().unwrap(),
            "the significance test reverted the escalation"
        );
        assert_eq!(c.num_families, 2);
        let f = unsafe { std::slice::from_raw_parts(c.families, c.num_families) };
        assert_eq!(f[0].family, EMPYREAN_OBSERVATION_FAMILY_OPTICAL);
        assert_eq!(f[1].family, EMPYREAN_OBSERVATION_FAMILY_RADAR);
        assert_eq!(f[0].inverse_square_chi2, 120.5);
        assert_eq!(f[0].water_ice_chi2, 118.25);
        assert_eq!(
            (
                f[0].row_count,
                f[0].inverse_square_accepted,
                f[0].water_ice_accepted
            ),
            (40, 39, 38)
        );
        assert_eq!((f[0].c_hat, f[0].scaled_difference), (1.5, 1.5));
        unsafe { free_comparison(p) };

        // The engine writes a placeholder 0 for a refusal's sum; it is not a
        // measurement and is delivered NaN.
        let refused = comparison(
            NonGravModelVerdict::Refused {
                reason: "the noise law is not Gaussian".into(),
            },
            0.0,
        );
        let p = comparison_to_c(&Some(refused));
        let c = unsafe { &*p };
        assert_eq!(c.verdict, EMPYREAN_NON_GRAV_VERDICT_REFUSED);
        assert!(c.summed_scaled_difference.is_nan());
        assert_eq!(c.threshold, 4.0);
        assert!(c.families.is_null() && c.num_families == 0);
        assert!(c.not_delivered.is_null());
        let reason = unsafe { std::ffi::CStr::from_ptr(c.reason) };
        assert_eq!(reason.to_str().unwrap(), "the noise law is not Gaussian");
        unsafe { free_comparison(p) };

        let failed = comparison(
            NonGravModelVerdict::Failed {
                reason: "the water-ice ladder failed".into(),
            },
            0.0,
        );
        let p = comparison_to_c(&Some(failed));
        assert_eq!(unsafe { &*p }.verdict, EMPYREAN_NON_GRAV_VERDICT_FAILED);
        unsafe { free_comparison(p) };

        assert!(comparison_to_c(&None).is_null());
    }

    fn merge(group: usize, after: Option<usize>, direction: Vec<f64>) -> LadderMerge {
        LadderMerge {
            merged_group: group,
            kind: LadderMergeKind::OutwardChunk,
            undetermined_rows: 9,
            width: 6,
            rank: 5,
            smallest_eigenvalue: 3.5e-9,
            cut: 1.0e-8,
            null_direction: direction,
            after_rejection_pass: after,
        }
    }

    /// The ladder merges keep their order and their numbers; the merge before
    /// the first fit has no rejection pass, which is not pass 0.
    #[test]
    fn ladder_merges_read_back_in_order() {
        let (p, n) = merges_to_c(&[
            merge(2, None, vec![0.6, 0.8, 0.0]),
            merge(5, Some(0), vec![1.0]),
        ]);
        assert_eq!(n, 2);
        let m = unsafe { std::slice::from_raw_parts(p, n) };
        assert_eq!((m[0].merged_group, m[1].merged_group), (2, 5));
        assert_eq!(m[0].kind, EMPYREAN_LADDER_MERGE_KIND_OUTWARD_CHUNK);
        assert_eq!((m[0].undetermined_rows, m[0].width, m[0].rank), (9, 6, 5));
        assert_eq!((m[0].smallest_eigenvalue, m[0].cut), (3.5e-9, 1.0e-8));
        let dir =
            unsafe { std::slice::from_raw_parts(m[0].null_direction, m[0].num_null_direction) };
        assert_eq!(dir, &[0.6, 0.8, 0.0]);
        assert_eq!(m[0].after_rejection_pass, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert_eq!(m[1].after_rejection_pass, 0, "pass 0 is a real pass");
        unsafe { free_merges(p, n) };
        // No merges: a null pointer and a zero count, which the result's
        // delivered flag distinguishes from a failed slot.
        let (p, n) = merges_to_c(&[]);
        assert!(p.is_null() && n == 0);
    }

    fn escalation(outcome: ArcTruncationOutcome, triggered: bool) -> ArcTruncationEscalation {
        ArcTruncationEscalation {
            structural_rows: 12,
            n_obs: 80,
            structural_fraction: 0.15,
            structural_fraction_threshold: 0.1,
            min_structural_rows: 10,
            fit_acceptable_before: false,
            triggered,
            outcome,
        }
    }

    /// Each outcome keeps its own code, the wider fit's fraction exactly when
    /// one was produced, and its message exactly when it has one.
    #[test]
    fn a_truncation_record_reads_back_for_every_outcome() {
        let cases: [(ArcTruncationOutcome, i32, Option<f64>, Option<&str>); 4] = [
            (
                ArcTruncationOutcome::NotTriggered,
                EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED,
                None,
                None,
            ),
            (
                ArcTruncationOutcome::Delivered {
                    structural_fraction_after: 0.02,
                },
                EMPYREAN_TRUNCATION_OUTCOME_DELIVERED,
                Some(0.02),
                None,
            ),
            (
                ArcTruncationOutcome::Refused {
                    structural_fraction_after: 0.04,
                    reason: "not a significant improvement",
                },
                EMPYREAN_TRUNCATION_OUTCOME_REFUSED,
                Some(0.04),
                Some("not a significant improvement"),
            ),
            (
                ArcTruncationOutcome::Failed {
                    error: "the ladder failed".into(),
                },
                EMPYREAN_TRUNCATION_OUTCOME_FAILED,
                None,
                Some("the ladder failed"),
            ),
        ];
        for (outcome, code, after, message) in cases {
            let triggered = !matches!(outcome, ArcTruncationOutcome::NotTriggered);
            let p = truncation_to_c(&Some(escalation(outcome, triggered)));
            let t = unsafe { &*p };
            assert_eq!(t.outcome, code);
            assert_eq!(t.structural_rows, 12);
            assert_eq!(t.n_obs, 80);
            assert_eq!(t.structural_fraction, 0.15);
            assert_eq!(t.structural_fraction_threshold, 0.1);
            assert_eq!(t.min_structural_rows, 10);
            assert_eq!(t.fit_acceptable_before, 0);
            assert_eq!(t.triggered, u8::from(triggered));
            match after {
                Some(v) => assert_eq!(t.structural_fraction_after, v),
                None => assert!(t.structural_fraction_after.is_nan()),
            }
            match message {
                Some(m) => assert_eq!(
                    unsafe { std::ffi::CStr::from_ptr(t.message) }
                        .to_str()
                        .unwrap(),
                    m
                ),
                None => assert!(t.message.is_null()),
            }
            unsafe { free_truncation(p) };
        }
        assert!(truncation_to_c(&None).is_null());
    }

    /// A poisoned slot carries the absent form of the whole block, and
    /// freeing it is a no-op that leaves the block absent.
    #[test]
    fn a_poisoned_slot_carries_the_absent_form() {
        let mut r = poisoned_od_result();
        assert_eq!(r.non_grav_model_source, EMPYREAN_FIT_PATH_CODE_ABSENT);
        assert_eq!(r.gn_rescues, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert!(r.ladder_merges.is_null() && r.num_ladder_merges == 0);
        assert!(r.non_grav_model_comparison.is_null());
        assert!(r.truncation_escalation.is_null());
        assert!(r.alternate_law_fit.is_null());
        unsafe { free_fit_path_fields(&mut r) };
        assert!(r.alternate_law_fit.is_null());
    }

    /// The block freed by `free_fit_path_fields` includes a nested result, and
    /// the nested one is freed with everything it owns.
    #[test]
    fn a_nested_alternate_is_freed_with_its_parent() {
        let mut parent = poisoned_od_result();
        let mut nested = Box::new(poisoned_od_result());
        let (merges, n) = merges_to_c(&[merge(1, None, vec![1.0, 0.0])]);
        nested.ladder_merges = merges;
        nested.num_ladder_merges = n;
        nested.non_grav_model_comparison = comparison_to_c(&Some(comparison(
            NonGravModelVerdict::WaterIceDecisive,
            5.0,
        )));
        parent.alternate_law_fit = Box::into_raw(nested);
        parent.truncation_escalation =
            truncation_to_c(&Some(escalation(ArcTruncationOutcome::NotTriggered, false)));
        unsafe { free_fit_path_fields(&mut parent) };
        assert!(parent.alternate_law_fit.is_null());
        assert!(parent.truncation_escalation.is_null());
    }
}
