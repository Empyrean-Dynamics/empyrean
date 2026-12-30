//! The path a fit took: the engine's record of the law it fitted, the
//! restarts it needed and the arc it gave up.
//!
//! These fields ride on every [`DetermineResult`](super::DetermineResult)
//! beside the orbit (`determine`, `refine`, a session fit, single or batch):
//!
//! - [`NonGravModelSource`]: where the delivered non-gravitational law came
//!   from;
//! - [`NonGravModelComparison`]: the two-law comparison an Auto fit ran;
//! - `gn_rescues`: the undamped Gauss-Newton restarts the fit took;
//! - [`LadderMerge`]: the merges the outward ladder made before its first fit;
//! - [`ArcTruncationEscalation`]: what the arc-truncation policy read, tried
//!   and delivered;
//! - `alternate_law_fit`: the other law's converged fit, a whole result.
//!
//! Each mirrors the engine's type. A value the engine did not give is `None`,
//! never zero; the enumerated values carry the same snake_case names on every
//! channel ([`NonGravModelSource::as_str`] and the like).

use std::ffi::{CStr, c_char};

use empyrean_sys as sys;

use crate::error::{Error, Result};

fn opt_string(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

fn count(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v)
        .map_err(|_| Error::invalid_input(format!("C ABI returned an out-of-range {what}")))
}

fn not_nan(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

/// Where the delivered non-gravitational law of a fit came from. `None` on
/// the result when the delivered fit carries no \\( A_1, A_2, A_3 \\).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonGravModelSource {
    /// The caller named the law.
    Explicit,
    /// `Auto` took the law the starting orbit declared.
    StartingOrbit,
    /// `Auto` chose the law by comparing the two presets on the astrometry
    /// and the scored verdict picked one (or kept inverse-square when the
    /// comparison was not decisive).
    FitComparison,
    /// `Auto` fell back to the inverse-square default: no law was declared
    /// and none was chosen, or the two-law comparison was refused or failed.
    Default,
}

impl NonGravModelSource {
    /// The engine's wire name: `"explicit"`, `"starting_orbit"`,
    /// `"fit_comparison"` or `"default"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::StartingOrbit => "starting_orbit",
            Self::FitComparison => "fit_comparison",
            Self::Default => "default",
        }
    }

    /// The source a result slot names; `None` for the absent code.
    pub(crate) fn from_ffi(code: i32) -> Result<Option<Self>> {
        if code == sys::EMPYREAN_FIT_PATH_CODE_ABSENT {
            return Ok(None);
        }
        match code as u32 {
            sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_EXPLICIT => Ok(Some(Self::Explicit)),
            sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_STARTING_ORBIT => Ok(Some(Self::StartingOrbit)),
            sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_FIT_COMPARISON => Ok(Some(Self::FitComparison)),
            sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_DEFAULT => Ok(Some(Self::Default)),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown non-gravitational model source code: {code}"
            ))),
        }
    }
}

/// An observation family a comparison scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationFamily {
    /// Optical astrometry.
    Optical,
    /// Radar delay and Doppler.
    Radar,
}

impl ObservationFamily {
    /// The engine's wire name: `"optical"` or `"radar"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optical => "optical",
            Self::Radar => "radar",
        }
    }

    fn from_ffi(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_OBSERVATION_FAMILY_OPTICAL => Ok(Self::Optical),
            sys::EMPYREAN_OBSERVATION_FAMILY_RADAR => Ok(Self::Radar),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown observation family code: {code}"
            ))),
        }
    }
}

/// What a two-law comparison decided, and the law it delivers.
#[derive(Debug, Clone, PartialEq)]
pub enum NonGravModelVerdict {
    /// Water-ice decisively fits better and is delivered.
    WaterIceDecisive,
    /// Inverse-square decisively fits better and is delivered.
    InverseSquareDecisive,
    /// Neither law is decisive: inverse-square is delivered and the
    /// water-ice fit is kept as the alternate law's fit.
    NotDecisive,
    /// The comparison was refused before a verdict; inverse-square is kept.
    Refused {
        /// Why it was refused.
        reason: String,
    },
    /// The second fit failed; inverse-square is kept.
    Failed {
        /// Why the second fit could not be produced.
        reason: String,
    },
}

impl NonGravModelVerdict {
    /// The engine's wire name: `"water_ice_decisive"`,
    /// `"inverse_square_decisive"`, `"not_decisive"`, `"refused"` or
    /// `"failed"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::WaterIceDecisive => "water_ice_decisive",
            Self::InverseSquareDecisive => "inverse_square_decisive",
            Self::NotDecisive => "not_decisive",
            Self::Refused { .. } => "refused",
            Self::Failed { .. } => "failed",
        }
    }

    /// The reason of a refused or failed comparison; `None` on a scored
    /// verdict.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Refused { reason } | Self::Failed { reason } => Some(reason),
            _ => None,
        }
    }

    /// Whether the comparison reached a scored verdict.
    pub fn is_scored(&self) -> bool {
        self.reason().is_none()
    }
}

/// One observation family's scores in the two-law comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct NonGravModelFamilyScore {
    /// The family these numbers describe.
    pub family: ObservationFamily,
    /// The inverse-square fit's \\( \chi^2 \\) over the scored rows
    /// (dimensionless).
    pub inverse_square_chi2: f64,
    /// The water-ice fit's \\( \chi^2 \\) over the scored rows
    /// (dimensionless).
    pub water_ice_chi2: f64,
    /// Rows scored: the union of the two fits' accepted rows.
    pub row_count: usize,
    /// Rows of the scored set the inverse-square fit accepted.
    pub inverse_square_accepted: usize,
    /// Rows of the scored set the water-ice fit accepted.
    pub water_ice_accepted: usize,
    /// The inflation \\( \hat c = \max(1, \chi^2_{better} / \mathrm{dof}) \\)
    /// of this family (dimensionless, at least 1).
    pub c_hat: f64,
    /// \\( (\chi^2_{inv} - \chi^2_{wi}) / \hat c \\), positive when
    /// water-ice fits this family better (dimensionless).
    pub scaled_difference: f64,
}

/// The two-law \\( g(r) \\) comparison an Auto fit ran: per-family scores, the
/// summed scaled difference, the threshold and the verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct NonGravModelComparison {
    /// Per-family scores; empty when the comparison was refused or failed
    /// before scoring.
    pub families: Vec<NonGravModelFamilyScore>,
    /// The scaled differences summed over the families, positive favouring
    /// water-ice (dimensionless). `None` when the comparison was refused or
    /// failed: nothing was scored, which is not a sum of zero.
    pub summed_scaled_difference: Option<f64>,
    /// The decisive threshold the sum was read against (dimensionless).
    pub threshold: f64,
    /// The verdict, and the delivered law it implies.
    pub verdict: NonGravModelVerdict,
    /// For a scored verdict whose escalated fit a later delivery guard
    /// reverted: the guard, so the delivered orbit is the narrower fit the
    /// comparison did not pick. `None` when the compared fit was delivered.
    pub not_delivered: Option<String>,
}

impl NonGravModelComparison {
    pub(crate) fn from_ffi(c: &sys::EmpyreanNonGravModelComparison) -> Result<Self> {
        let families = if c.families.is_null() || c.num_families == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(c.families, c.num_families) }
                .iter()
                .map(|s| {
                    Ok(NonGravModelFamilyScore {
                        family: ObservationFamily::from_ffi(s.family)?,
                        inverse_square_chi2: s.inverse_square_chi2,
                        water_ice_chi2: s.water_ice_chi2,
                        row_count: count(s.row_count, "comparison row count")?,
                        inverse_square_accepted: count(
                            s.inverse_square_accepted,
                            "comparison accepted-row count",
                        )?,
                        water_ice_accepted: count(
                            s.water_ice_accepted,
                            "comparison accepted-row count",
                        )?,
                        c_hat: s.c_hat,
                        scaled_difference: s.scaled_difference,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let reason = |what: &str| {
            opt_string(c.reason).ok_or_else(|| {
                Error::invalid_input(format!("C ABI returned a {what} comparison with no reason"))
            })
        };
        let verdict = match c.verdict as u32 {
            sys::EMPYREAN_NON_GRAV_VERDICT_WATER_ICE_DECISIVE => {
                NonGravModelVerdict::WaterIceDecisive
            }
            sys::EMPYREAN_NON_GRAV_VERDICT_INVERSE_SQUARE_DECISIVE => {
                NonGravModelVerdict::InverseSquareDecisive
            }
            sys::EMPYREAN_NON_GRAV_VERDICT_NOT_DECISIVE => NonGravModelVerdict::NotDecisive,
            sys::EMPYREAN_NON_GRAV_VERDICT_REFUSED => NonGravModelVerdict::Refused {
                reason: reason("refused")?,
            },
            sys::EMPYREAN_NON_GRAV_VERDICT_FAILED => NonGravModelVerdict::Failed {
                reason: reason("failed")?,
            },
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown non-gravitational verdict code: {other}"
                )));
            }
        };
        Ok(Self {
            families,
            summed_scaled_difference: not_nan(c.summed_scaled_difference),
            threshold: c.threshold,
            verdict,
            not_delivered: opt_string(c.not_delivered),
        })
    }
}

/// What kind of group the outward ladder merged into an undetermined first
/// set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LadderMergeKind {
    /// The rows inside the seed window's span that the seed did not use.
    SeedWindowRows,
    /// A 30-day chunk of rows before or after the seed window.
    OutwardChunk,
    /// A kind a newer engine reports that this release has no name for.
    Unrecognized,
}

impl LadderMergeKind {
    /// The engine's wire name: `"seed_window_rows"` or `"outward_chunk"`;
    /// `"unrecognized"` for a kind this release does not name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SeedWindowRows => "seed_window_rows",
            Self::OutwardChunk => "outward_chunk",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// One merge of the outward ladder's first set: the set held
/// `undetermined_rows` rows and its solve was refused as rank deficient, so
/// the ladder merged the next group and solved the union. Every quantity is
/// in correlation units, as on the refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct LadderMerge {
    /// The caller's index of the group merged into the first set.
    pub merged_group: usize,
    /// What kind of group it is.
    pub kind: LadderMergeKind,
    /// The rows of the undetermined set before the merge.
    pub undetermined_rows: usize,
    /// The solved axes of the refused solve.
    pub width: usize,
    /// The eigenvalues of its unit-diagonal form above the cut.
    pub rank: usize,
    /// The smallest eigenvalue of its unit-diagonal form.
    pub smallest_eigenvalue: f64,
    /// The cut: the determinacy margin times its rounding level.
    pub cut: f64,
    /// Its weakest direction over the solved axes, unit, largest entry
    /// positive.
    pub null_direction: Vec<f64>,
    /// `None` for the merge before the first fit; `Some(p)` when the removal
    /// of rejection pass `p` (counted from 0 within its run) left the first
    /// set undetermined.
    pub after_rejection_pass: Option<usize>,
}

impl LadderMerge {
    fn from_ffi(m: &sys::EmpyreanLadderMerge) -> Result<Self> {
        let kind = match m.kind as u32 {
            sys::EMPYREAN_LADDER_MERGE_KIND_SEED_WINDOW_ROWS => LadderMergeKind::SeedWindowRows,
            sys::EMPYREAN_LADDER_MERGE_KIND_OUTWARD_CHUNK => LadderMergeKind::OutwardChunk,
            sys::EMPYREAN_LADDER_MERGE_KIND_UNRECOGNIZED => LadderMergeKind::Unrecognized,
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown ladder merge kind code: {other}"
                )));
            }
        };
        let null_direction = if m.null_direction.is_null() || m.num_null_direction == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(m.null_direction, m.num_null_direction) }.to_vec()
        };
        Ok(Self {
            merged_group: count(m.merged_group, "merged group index")?,
            kind,
            undetermined_rows: count(m.undetermined_rows, "undetermined row count")?,
            width: count(m.width, "merge width")?,
            rank: count(m.rank, "merge rank")?,
            smallest_eigenvalue: m.smallest_eigenvalue,
            cut: m.cut,
            null_direction,
            after_rejection_pass: (m.after_rejection_pass != sys::EMPYREAN_COUNT_NOT_APPLICABLE)
                .then(|| count(m.after_rejection_pass, "rejection pass"))
                .transpose()?,
        })
    }
}

/// What came of the arc-truncation escalation.
#[derive(Debug, Clone, PartialEq)]
pub enum ArcTruncationOutcome {
    /// The trigger declined; no extra fit ran.
    NotTriggered,
    /// The wider fit was a significant improvement and was delivered.
    Delivered {
        /// The delivered wider fit's own removed fraction (0 to 1).
        structural_fraction_after: f64,
    },
    /// The wider fit came back but was refused; the gravity-only fit was
    /// delivered unchanged.
    Refused {
        /// The wider fit's own removed fraction (0 to 1).
        structural_fraction_after: f64,
        /// Why it was refused.
        reason: String,
    },
    /// The wider fit errored; the gravity-only fit was delivered unchanged.
    Failed {
        /// The error the ladder ended on.
        error: String,
    },
}

impl ArcTruncationOutcome {
    /// The engine's wire name: `"not_triggered"`, `"delivered"`, `"refused"`
    /// or `"failed"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NotTriggered => "not_triggered",
            Self::Delivered { .. } => "delivered",
            Self::Refused { .. } => "refused",
            Self::Failed { .. } => "failed",
        }
    }

    /// The wider fit's removed fraction, when a wider fit was produced.
    pub fn structural_fraction_after(&self) -> Option<f64> {
        match self {
            Self::Delivered {
                structural_fraction_after,
            }
            | Self::Refused {
                structural_fraction_after,
                ..
            } => Some(*structural_fraction_after),
            Self::NotTriggered | Self::Failed { .. } => None,
        }
    }
}

/// What the arc-truncation policy read, tried and delivered. Present on a
/// result whenever the policy was evaluated, a declining trigger included;
/// `None` means the policy never looked, which is not "the fit abandoned
/// nothing".
#[derive(Debug, Clone, PartialEq)]
pub struct ArcTruncationEscalation {
    /// Rows of the gravity-only fit the trigger read as removed.
    pub structural_rows: usize,
    /// Fittable rows the fraction was taken over.
    pub n_obs: usize,
    /// `structural_rows / n_obs`, the number the trigger was tested against
    /// (dimensionless, 0 to 1).
    pub structural_fraction: f64,
    /// The bar it was tested against (dimensionless, 0 to 1).
    pub structural_fraction_threshold: f64,
    /// The independent row-count floor.
    pub min_structural_rows: usize,
    /// Whether the gravity-only fit the trigger read was acceptable: the
    /// counterfactual verdict.
    pub fit_acceptable_before: bool,
    /// Whether the trigger fired and the wider ladder was run.
    pub triggered: bool,
    /// What came of it.
    pub outcome: ArcTruncationOutcome,
}

impl ArcTruncationEscalation {
    pub(crate) fn from_ffi(t: &sys::EmpyreanTruncationEscalation) -> Result<Self> {
        let after = || {
            not_nan(t.structural_fraction_after).ok_or_else(|| {
                Error::invalid_input("C ABI returned a wider-fit outcome with no removed fraction")
            })
        };
        let message = |what: &str| {
            opt_string(t.message).ok_or_else(|| {
                Error::invalid_input(format!("C ABI returned a {what} outcome with no message"))
            })
        };
        let outcome = match t.outcome as u32 {
            sys::EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED => ArcTruncationOutcome::NotTriggered,
            sys::EMPYREAN_TRUNCATION_OUTCOME_DELIVERED => ArcTruncationOutcome::Delivered {
                structural_fraction_after: after()?,
            },
            sys::EMPYREAN_TRUNCATION_OUTCOME_REFUSED => ArcTruncationOutcome::Refused {
                structural_fraction_after: after()?,
                reason: message("refused")?,
            },
            sys::EMPYREAN_TRUNCATION_OUTCOME_FAILED => ArcTruncationOutcome::Failed {
                error: message("failed")?,
            },
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown arc-truncation outcome code: {other}"
                )));
            }
        };
        Ok(Self {
            structural_rows: count(t.structural_rows, "structural row count")?,
            n_obs: count(t.n_obs, "observation count")?,
            structural_fraction: t.structural_fraction,
            structural_fraction_threshold: t.structural_fraction_threshold,
            min_structural_rows: count(t.min_structural_rows, "structural row floor")?,
            fit_acceptable_before: t.fit_acceptable_before != 0,
            triggered: t.triggered != 0,
            outcome,
        })
    }
}

/// The block of path fields, read from one C result. The alternate law's fit
/// is read by the caller (it is a whole result, read by the same function).
pub(crate) struct FitPath {
    pub non_grav_model_source: Option<NonGravModelSource>,
    pub non_grav_model_comparison: Option<NonGravModelComparison>,
    pub gn_rescues: usize,
    pub ladder_merges: Vec<LadderMerge>,
    pub truncation_escalation: Option<ArcTruncationEscalation>,
}

impl FitPath {
    pub(crate) fn from_ffi(r: &sys::EmpyreanODResult) -> Result<Self> {
        if r.gn_rescues == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
            return Err(Error::invalid_input(
                "C ABI returned a delivered fit with no Gauss-Newton rescue count",
            ));
        }
        let ladder_merges = if r.ladder_merges.is_null() || r.num_ladder_merges == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(r.ladder_merges, r.num_ladder_merges) }
                .iter()
                .map(LadderMerge::from_ffi)
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            non_grav_model_source: NonGravModelSource::from_ffi(r.non_grav_model_source)?,
            non_grav_model_comparison: (!r.non_grav_model_comparison.is_null())
                .then(|| NonGravModelComparison::from_ffi(unsafe { &*r.non_grav_model_comparison }))
                .transpose()?,
            gn_rescues: count(r.gn_rescues, "Gauss-Newton rescue count")?,
            ladder_merges,
            truncation_escalation: (!r.truncation_escalation.is_null())
                .then(|| ArcTruncationEscalation::from_ffi(unsafe { &*r.truncation_escalation }))
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn absent_result() -> sys::EmpyreanODResult {
        sys::EmpyreanODResult {
            non_grav_model_source: sys::EMPYREAN_FIT_PATH_CODE_ABSENT,
            gn_rescues: 0,
            ..Default::default()
        }
    }

    #[test]
    fn an_absent_block_reads_as_none_and_a_real_zero() {
        let p = FitPath::from_ffi(&absent_result()).unwrap();
        assert_eq!(p.non_grav_model_source, None);
        assert!(p.non_grav_model_comparison.is_none());
        assert_eq!(p.gn_rescues, 0, "a rescue count of zero is a real zero");
        assert!(p.ladder_merges.is_empty());
        assert!(p.truncation_escalation.is_none());
    }

    #[test]
    fn a_count_not_applicable_is_refused_on_a_delivered_fit() {
        let r = sys::EmpyreanODResult {
            gn_rescues: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            ..absent_result()
        };
        let err = FitPath::from_ffi(&r).err().expect("refused");
        assert!(err.message.contains("rescue"), "{}", err.message);
    }

    #[test]
    fn every_source_code_names_its_own_source() {
        let codes = [
            (
                sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_EXPLICIT,
                NonGravModelSource::Explicit,
                "explicit",
            ),
            (
                sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_STARTING_ORBIT,
                NonGravModelSource::StartingOrbit,
                "starting_orbit",
            ),
            (
                sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_FIT_COMPARISON,
                NonGravModelSource::FitComparison,
                "fit_comparison",
            ),
            (
                sys::EMPYREAN_NON_GRAV_MODEL_SOURCE_DEFAULT,
                NonGravModelSource::Default,
                "default",
            ),
        ];
        for (code, want, name) in codes {
            let got = NonGravModelSource::from_ffi(code as i32).unwrap().unwrap();
            assert_eq!(got, want);
            assert_eq!(got.as_str(), name);
        }
        assert!(
            NonGravModelSource::from_ffi(0).is_err(),
            "0 is not a source"
        );
        assert!(NonGravModelSource::from_ffi(99).is_err());
    }

    #[test]
    fn a_comparison_decodes_its_verdicts_scores_and_reasons() {
        let reason = CString::new("the noise law is not Gaussian").unwrap();
        let mut scores = vec![sys::EmpyreanNonGravFamilyScore {
            family: sys::EMPYREAN_OBSERVATION_FAMILY_RADAR as i32,
            inverse_square_chi2: 10.0,
            water_ice_chi2: 8.0,
            row_count: 7,
            inverse_square_accepted: 6,
            water_ice_accepted: 5,
            c_hat: 1.25,
            scaled_difference: 1.6,
        }];
        let scored = sys::EmpyreanNonGravModelComparison {
            families: scores.as_mut_ptr(),
            num_families: 1,
            summed_scaled_difference: 1.6,
            threshold: 4.0,
            verdict: sys::EMPYREAN_NON_GRAV_VERDICT_NOT_DECISIVE as i32,
            reason: std::ptr::null_mut(),
            not_delivered: std::ptr::null_mut(),
        };
        let c = NonGravModelComparison::from_ffi(&scored).unwrap();
        assert_eq!(c.verdict, NonGravModelVerdict::NotDecisive);
        assert_eq!(c.verdict.as_str(), "not_decisive");
        assert!(c.verdict.is_scored());
        assert_eq!(c.summed_scaled_difference, Some(1.6));
        assert_eq!(c.families.len(), 1);
        assert_eq!(c.families[0].family, ObservationFamily::Radar);
        assert_eq!(c.families[0].row_count, 7);
        assert_eq!(c.not_delivered, None);

        // A refusal: the sum is absent (NaN), the reason is the verdict's.
        let refused = sys::EmpyreanNonGravModelComparison {
            families: std::ptr::null_mut(),
            num_families: 0,
            summed_scaled_difference: f64::NAN,
            threshold: 4.0,
            verdict: sys::EMPYREAN_NON_GRAV_VERDICT_REFUSED as i32,
            reason: reason.as_ptr() as *mut _,
            not_delivered: std::ptr::null_mut(),
        };
        let c = NonGravModelComparison::from_ffi(&refused).unwrap();
        assert_eq!(c.summed_scaled_difference, None, "not a sum of zero");
        assert_eq!(c.verdict.reason(), Some("the noise law is not Gaussian"));
        assert!(!c.verdict.is_scored() && c.families.is_empty());

        // A refusal with no reason, and an unknown verdict, are refused.
        let no_reason = sys::EmpyreanNonGravModelComparison {
            reason: std::ptr::null_mut(),
            ..refused
        };
        assert!(NonGravModelComparison::from_ffi(&no_reason).is_err());
        let unknown = sys::EmpyreanNonGravModelComparison {
            verdict: 77,
            reason: std::ptr::null_mut(),
            ..refused
        };
        assert!(NonGravModelComparison::from_ffi(&unknown).is_err());
    }

    #[test]
    fn a_merge_decodes_its_kind_direction_and_pass() {
        let mut direction = vec![0.6, 0.8];
        let m = sys::EmpyreanLadderMerge {
            merged_group: 3,
            kind: sys::EMPYREAN_LADDER_MERGE_KIND_SEED_WINDOW_ROWS as i32,
            undetermined_rows: 8,
            width: 6,
            rank: 5,
            smallest_eigenvalue: 1.0e-9,
            cut: 2.0e-9,
            null_direction: direction.as_mut_ptr(),
            num_null_direction: 2,
            after_rejection_pass: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
        };
        let got = LadderMerge::from_ffi(&m).unwrap();
        assert_eq!(got.merged_group, 3);
        assert_eq!(got.kind, LadderMergeKind::SeedWindowRows);
        assert_eq!(got.kind.as_str(), "seed_window_rows");
        assert_eq!(got.null_direction, vec![0.6, 0.8]);
        assert_eq!(got.after_rejection_pass, None);
        let later = sys::EmpyreanLadderMerge {
            after_rejection_pass: 0,
            ..m
        };
        assert_eq!(
            LadderMerge::from_ffi(&later).unwrap().after_rejection_pass,
            Some(0),
            "pass 0 is a real pass"
        );
        let bad = sys::EmpyreanLadderMerge { kind: 9, ..m };
        assert!(LadderMerge::from_ffi(&bad).is_err());
    }

    fn truncation(
        outcome: u32,
        after: f64,
        message: *mut c_char,
    ) -> sys::EmpyreanTruncationEscalation {
        sys::EmpyreanTruncationEscalation {
            structural_rows: 12,
            n_obs: 80,
            structural_fraction: 0.15,
            structural_fraction_threshold: 0.1,
            min_structural_rows: 10,
            fit_acceptable_before: 1,
            triggered: 1,
            outcome: outcome as i32,
            structural_fraction_after: after,
            message,
        }
    }

    #[test]
    fn a_truncation_record_decodes_every_outcome_with_what_it_carries() {
        let text = CString::new("why").unwrap();
        let p = text.as_ptr() as *mut c_char;
        let nt = ArcTruncationEscalation::from_ffi(&truncation(
            sys::EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED,
            f64::NAN,
            std::ptr::null_mut(),
        ))
        .unwrap();
        assert_eq!(nt.outcome, ArcTruncationOutcome::NotTriggered);
        assert_eq!(nt.outcome.structural_fraction_after(), None);
        assert!(nt.fit_acceptable_before && nt.triggered);
        let d = ArcTruncationEscalation::from_ffi(&truncation(
            sys::EMPYREAN_TRUNCATION_OUTCOME_DELIVERED,
            0.02,
            std::ptr::null_mut(),
        ))
        .unwrap();
        assert_eq!(d.outcome.structural_fraction_after(), Some(0.02));
        assert_eq!(d.outcome.as_str(), "delivered");
        let r = ArcTruncationEscalation::from_ffi(&truncation(
            sys::EMPYREAN_TRUNCATION_OUTCOME_REFUSED,
            0.04,
            p,
        ))
        .unwrap();
        assert_eq!(
            r.outcome,
            ArcTruncationOutcome::Refused {
                structural_fraction_after: 0.04,
                reason: "why".into()
            }
        );
        let f = ArcTruncationEscalation::from_ffi(&truncation(
            sys::EMPYREAN_TRUNCATION_OUTCOME_FAILED,
            f64::NAN,
            p,
        ))
        .unwrap();
        assert_eq!(
            f.outcome,
            ArcTruncationOutcome::Failed {
                error: "why".into()
            }
        );
        // A refused outcome with no wider-fit fraction, or no message, and an
        // unknown outcome, are refused.
        assert!(
            ArcTruncationEscalation::from_ffi(&truncation(
                sys::EMPYREAN_TRUNCATION_OUTCOME_REFUSED,
                f64::NAN,
                p
            ))
            .is_err()
        );
        assert!(
            ArcTruncationEscalation::from_ffi(&truncation(
                sys::EMPYREAN_TRUNCATION_OUTCOME_FAILED,
                f64::NAN,
                std::ptr::null_mut()
            ))
            .is_err()
        );
        assert!(
            ArcTruncationEscalation::from_ffi(&truncation(42, f64::NAN, std::ptr::null_mut()))
                .is_err()
        );
    }
}
