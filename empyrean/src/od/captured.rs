//! The model of a captured object under `Auto`: the record of how the fit
//! decided whether a body bound to a planet carries a radial acceleration.
//!
//! An orbit the fit shows bound to a planet always tries one candidate beyond
//! gravity, \\( A_1 \\) on the inverse-square law. The record carries the
//! capture check, every candidate with what came of it, the radial test and
//! the model delivered. Every real the engine did not form is `None`, never
//! zero.

use empyrean_sys as sys;

use crate::error::{Error, Result};

fn opt_f64(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

fn req_string(p: *mut std::ffi::c_char, what: &str) -> Result<String> {
    if p.is_null() {
        return Err(Error::invalid_input(format!(
            "C ABI returned a captured-object record without {what}"
        )));
    }
    Ok(unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned())
}

/// Where the bound state was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CaptureFound {
    /// At the fit's epoch.
    FitEpoch,
    /// At a capture event of the propagation over the arc.
    CaptureEvent,
    /// At the end of the arc.
    ArcEnd,
    /// A place a newer engine reports that this release has no name for.
    Unrecognized,
}

impl CaptureFound {
    /// The stable snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FitEpoch => "fit_epoch",
            Self::CaptureEvent => "capture_event",
            Self::ArcEnd => "arc_end",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// Whether the fitted orbit is bound to a planet.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CaptureCheck {
    /// Bound to a planet.
    Bound {
        /// The body's NAIF id.
        body_naif_id: i32,
        /// The epoch of the state found (MJD TDB).
        epoch_mjd_tdb: f64,
        /// Where it was found.
        found: CaptureFound,
    },
    /// Bound to no planet over the span of its rows.
    NotBound,
    /// The check could not be made; the gravity-only fit is delivered.
    Failed {
        /// The failure's variant name.
        kind: String,
        /// The failure's text.
        detail: String,
    },
    /// A check a newer engine reports that this release has no name for.
    Unrecognized,
}

impl CaptureCheck {
    /// The stable snake_case name of the verdict.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bound { .. } => "bound",
            Self::NotBound => "not_bound",
            Self::Failed { .. } => "failed",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// The brightness check that bounds \\( A_1 \\).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagnitudeCheck {
    /// The absolute magnitude.
    pub h: f64,
    /// Its uncertainty.
    pub sigma_h: f64,
    /// The smallest diameter a body of that brightness can have (m).
    pub min_diameter_m: f64,
    /// The largest \\( A_1 \\) such a body could feel.
    pub max_a1: f64,
    /// The radiation-pressure coefficient times area over mass the fitted
    /// \\( A_1 \\) implies.
    pub cr_area_to_mass: f64,
}

impl MagnitudeCheck {
    fn from_ffi(m: &sys::EmpyreanMagnitudeCheck) -> Self {
        Self {
            h: m.h,
            sigma_h: m.sigma_h,
            min_diameter_m: m.min_diameter_m,
            max_a1: m.max_a1,
            cr_area_to_mass: m.cr_area_to_mass,
        }
    }
}

/// The radial law of a candidate: the Marsden-Sekanina parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadialLaw {
    /// Normalisation.
    pub alpha: f64,
    /// Scale distance (au).
    pub r0: f64,
    /// Exponent m.
    pub m: f64,
    /// Exponent n.
    pub n: f64,
    /// Exponent k.
    pub k: f64,
}

/// A model the selection fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CandidateModel {
    /// Gravity only.
    GravityOnly,
    /// \\( A_1 \\) alone under `law`.
    Radial(RadialLaw),
    /// A model a newer engine reports that this release has no name for.
    Unrecognized,
}

impl CandidateModel {
    /// The stable snake_case name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::GravityOnly => "gravity_only",
            Self::Radial(_) => "radial",
            Self::Unrecognized => "unrecognized",
        }
    }

    fn from_parts(code: i32, law: [f64; 5]) -> Result<Self> {
        match code {
            c if c == sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY as i32 => {
                Ok(Self::GravityOnly)
            }
            c if c == sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL as i32 => {
                Ok(Self::Radial(RadialLaw {
                    alpha: law[0],
                    r0: law[1],
                    m: law[2],
                    n: law[3],
                    k: law[4],
                }))
            }
            c if c == sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_UNRECOGNIZED as i32 => {
                Ok(Self::Unrecognized)
            }
            other => Err(Error::invalid_input(format!(
                "C ABI returned unknown non-gravitational model code: {other}"
            ))),
        }
    }
}

/// Why a significant candidate was refused by name.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CandidateRefusal {
    /// The likelihood ratio and the Wald statistic disagreed on significance.
    StatisticsDisagree {
        /// The capped likelihood ratio.
        likelihood_ratio: f64,
        /// The Wald statistic.
        wald: f64,
    },
    /// \\( A_1 \\) larger than any compact body of the fitted brightness
    /// could feel.
    ImplausibleMagnitude(MagnitudeCheck),
    /// The brightness was unknown.
    BrightnessUnknown {
        /// The reason's name.
        reason: String,
        /// The engine's detail.
        detail: String,
    },
    /// The two fits could not be scored on one row set.
    Unscored {
        /// The engine's text.
        detail: String,
    },
    /// The over-dispersion could not be formed.
    CorrelationScaleUnavailable,
    /// A refusal a newer engine reports that this release has no name for.
    Unrecognized,
}

/// Why a candidate's fit did not converge.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CandidateNonConvergence {
    /// A fit of the candidate failed.
    Fit {
        /// The stage that failed.
        stage: String,
        /// The engine's detail.
        detail: String,
    },
    /// The alternation did not settle.
    NotSettled {
        /// The refits tried.
        refits: usize,
    },
    /// A cause a newer engine reports that this release has no name for.
    Unrecognized,
}

/// What came of a candidate.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CandidateOutcome {
    /// Delivered.
    Kept,
    /// The data did not call for it.
    NotSignificant,
    /// Refused by name.
    Refused(CandidateRefusal),
    /// Its fit did not converge.
    DidNotConverge(CandidateNonConvergence),
    /// An outcome a newer engine reports that this release has no name for.
    Unrecognized,
}

impl CandidateOutcome {
    /// The stable snake_case name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::NotSignificant => "not_significant",
            Self::Refused(_) => "refused",
            Self::DidNotConverge(_) => "did_not_converge",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// A candidate beyond gravity and what came of it.
#[derive(Debug, Clone, PartialEq)]
pub struct NonGravCandidate {
    /// The model.
    pub model: CandidateModel,
    /// What came of it.
    pub outcome: CandidateOutcome,
    /// The fits of this model the selection scored.
    pub fits: usize,
}

impl NonGravCandidate {
    fn from_ffi(c: &sys::EmpyreanNonGravCandidate) -> Result<Self> {
        let model = CandidateModel::from_parts(
            c.model,
            [c.law_alpha, c.law_r0, c.law_m, c.law_n, c.law_k],
        )?;
        let outcome = match c.outcome {
            o if o == sys::EMPYREAN_CANDIDATE_OUTCOME_KEPT as i32 => CandidateOutcome::Kept,
            o if o == sys::EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT as i32 => {
                CandidateOutcome::NotSignificant
            }
            o if o == sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED as i32 => {
                CandidateOutcome::Refused(match c.refusal {
                    r if r == sys::EMPYREAN_CANDIDATE_REFUSAL_STATISTICS_DISAGREE as i32 => {
                        CandidateRefusal::StatisticsDisagree {
                            likelihood_ratio: c.likelihood_ratio,
                            wald: c.wald,
                        }
                    }
                    r if r == sys::EMPYREAN_CANDIDATE_REFUSAL_IMPLAUSIBLE_MAGNITUDE as i32 => {
                        CandidateRefusal::ImplausibleMagnitude(MagnitudeCheck::from_ffi(
                            &c.magnitude,
                        ))
                    }
                    r if r == sys::EMPYREAN_CANDIDATE_REFUSAL_BRIGHTNESS_UNKNOWN as i32 => {
                        CandidateRefusal::BrightnessUnknown {
                            reason: req_string(c.reason, "a reason")?,
                            detail: req_string(c.detail, "a detail")?,
                        }
                    }
                    r if r == sys::EMPYREAN_CANDIDATE_REFUSAL_UNSCORED as i32 => {
                        CandidateRefusal::Unscored {
                            detail: req_string(c.detail, "a detail")?,
                        }
                    }
                    r if r
                        == sys::EMPYREAN_CANDIDATE_REFUSAL_CORRELATION_SCALE_UNAVAILABLE as i32 =>
                    {
                        CandidateRefusal::CorrelationScaleUnavailable
                    }
                    r if r == sys::EMPYREAN_CANDIDATE_REFUSAL_UNRECOGNIZED as i32 => {
                        CandidateRefusal::Unrecognized
                    }
                    other => {
                        return Err(Error::invalid_input(format!(
                            "C ABI returned unknown candidate refusal code: {other}"
                        )));
                    }
                })
            }
            o if o == sys::EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE as i32 => {
                CandidateOutcome::DidNotConverge(match c.non_convergence {
                    n if n == sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_FIT as i32 => {
                        CandidateNonConvergence::Fit {
                            stage: req_string(c.reason, "a stage")?,
                            detail: req_string(c.detail, "a detail")?,
                        }
                    }
                    n if n == sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_NOT_SETTLED as i32 => {
                        if c.refits == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
                            return Err(Error::invalid_input(
                                "C ABI returned a not-settled candidate without its refit count",
                            ));
                        }
                        CandidateNonConvergence::NotSettled {
                            refits: c.refits as usize,
                        }
                    }
                    n if n == sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_UNRECOGNIZED as i32 => {
                        CandidateNonConvergence::Unrecognized
                    }
                    other => {
                        return Err(Error::invalid_input(format!(
                            "C ABI returned unknown candidate non-convergence code: {other}"
                        )));
                    }
                })
            }
            o if o == sys::EMPYREAN_CANDIDATE_OUTCOME_UNRECOGNIZED as i32 => {
                CandidateOutcome::Unrecognized
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown candidate outcome code: {other}"
                )));
            }
        };
        Ok(Self {
            model,
            outcome,
            fits: c.fits as usize,
        })
    }
}

/// The test that decided whether the radial candidate stays.
#[derive(Debug, Clone, PartialEq)]
pub struct RadialTest {
    /// The capped likelihood ratio.
    pub likelihood_ratio: f64,
    /// Its one-sided form (\\( A_1 > 0 \\)).
    pub one_sided: f64,
    /// The over-dispersion over station-nights.
    pub c_hat_night: f64,
    /// The over-dispersion over station-months.
    pub c_hat_month: f64,
    /// The over-dispersion divided out.
    pub c_hat: f64,
    /// The statistic held against the critical value.
    pub statistic: f64,
    /// The Wald form.
    pub wald: f64,
    /// The critical value.
    pub critical: f64,
    /// The significance level.
    pub level: f64,
    /// The fitted \\( A_1 \\).
    pub a1: f64,
    /// Its standard deviation.
    pub sigma_a1: f64,
    /// The robust scale of the optical residuals.
    pub scale: f64,
    /// The radar scale; `None` without radar rows.
    pub radar_scale: Option<f64>,
    /// The cap of the capped ratio; `None` when rejection did not run.
    pub cap: Option<f64>,
    /// The rows the test read.
    pub rows: usize,
    /// The gravity-only fit's score.
    pub gravity_only_score: f64,
    /// The radial fit's score.
    pub radial_score: f64,
    /// The brightness check; `None` when none was made.
    pub magnitude: Option<MagnitudeCheck>,
}

impl RadialTest {
    fn from_ffi(t: &sys::EmpyreanRadialTest) -> Self {
        Self {
            likelihood_ratio: t.likelihood_ratio,
            one_sided: t.one_sided,
            c_hat_night: t.c_hat_night,
            c_hat_month: t.c_hat_month,
            c_hat: t.c_hat,
            statistic: t.statistic,
            wald: t.wald,
            critical: t.critical,
            level: t.level,
            a1: t.a1,
            sigma_a1: t.sigma_a1,
            scale: t.scale,
            radar_scale: opt_f64(t.radar_scale),
            cap: opt_f64(t.cap),
            rows: t.rows as usize,
            gravity_only_score: t.gravity_only_score,
            radial_score: t.radial_score,
            magnitude: (t.has_magnitude != 0).then(|| MagnitudeCheck::from_ffi(&t.magnitude)),
        }
    }
}

/// The record of the captured-object model: the capture check, every
/// candidate beyond gravity, the radial test and the model delivered.
#[derive(Debug, Clone, PartialEq)]
pub struct NonGravSelection {
    /// Whether the fitted orbit is bound to a planet.
    pub capture: CaptureCheck,
    /// Every candidate beyond gravity and what came of it.
    pub candidates: Vec<NonGravCandidate>,
    /// The gravity-only fits scored.
    pub gravity_only_fits: usize,
    /// Whether the gravity-only refit improved on the first fit.
    pub gravity_only_refit_improved: bool,
    /// The radial test; `None` when none was formed.
    pub test: Option<RadialTest>,
    /// The model delivered.
    pub delivered: CandidateModel,
    /// The solves the selection ran.
    pub solves: usize,
}

impl NonGravSelection {
    pub(crate) fn from_ffi(s: &sys::EmpyreanNonGravSelection) -> Result<Self> {
        let capture = match s.capture {
            c if c == sys::EMPYREAN_CAPTURE_CHECK_BOUND as i32 => CaptureCheck::Bound {
                body_naif_id: s.capture_body_naif_id,
                epoch_mjd_tdb: s.capture_epoch_mjd_tdb,
                found: match s.capture_found {
                    f if f == sys::EMPYREAN_CAPTURE_FOUND_FIT_EPOCH as i32 => {
                        CaptureFound::FitEpoch
                    }
                    f if f == sys::EMPYREAN_CAPTURE_FOUND_CAPTURE_EVENT as i32 => {
                        CaptureFound::CaptureEvent
                    }
                    f if f == sys::EMPYREAN_CAPTURE_FOUND_ARC_END as i32 => CaptureFound::ArcEnd,
                    f if f == sys::EMPYREAN_CAPTURE_FOUND_UNRECOGNIZED as i32 => {
                        CaptureFound::Unrecognized
                    }
                    other => {
                        return Err(Error::invalid_input(format!(
                            "C ABI returned unknown capture-found code: {other}"
                        )));
                    }
                },
            },
            c if c == sys::EMPYREAN_CAPTURE_CHECK_NOT_BOUND as i32 => CaptureCheck::NotBound,
            c if c == sys::EMPYREAN_CAPTURE_CHECK_FAILED as i32 => CaptureCheck::Failed {
                kind: req_string(s.capture_failure_kind, "a failure kind")?,
                detail: req_string(s.capture_failure_detail, "a failure text")?,
            },
            c if c == sys::EMPYREAN_CAPTURE_CHECK_UNRECOGNIZED as i32 => CaptureCheck::Unrecognized,
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown capture-check code: {other}"
                )));
            }
        };
        let candidates = if s.candidates.is_null() || s.num_candidates == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(s.candidates, s.num_candidates) }
                .iter()
                .map(NonGravCandidate::from_ffi)
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            capture,
            candidates,
            gravity_only_fits: s.gravity_only_fits as usize,
            gravity_only_refit_improved: s.gravity_only_refit_improved != 0,
            test: (s.has_test != 0).then(|| RadialTest::from_ffi(&s.test)),
            delivered: CandidateModel::from_parts(
                s.delivered_model,
                [
                    s.delivered_law_alpha,
                    s.delivered_law_r0,
                    s.delivered_law_m,
                    s.delivered_law_n,
                    s.delivered_law_k,
                ],
            )?,
            solves: s.solves as usize,
        })
    }
}

/// The radiation-pressure coefficient times area over mass the delivered
/// \\( A_1 \\) implies (m^2/kg), with its one-sigma uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrAreaToMass {
    /// The value.
    pub value: f64,
    /// Its one-sigma uncertainty.
    pub sigma: f64,
}

impl CrAreaToMass {
    pub(crate) fn from_ffi(r: &sys::EmpyreanODResult) -> Option<Self> {
        opt_f64(r.cr_area_to_mass).map(|value| Self {
            value,
            sigma: r.cr_area_to_mass_sigma,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn blank_candidate(model: u32, outcome: u32) -> sys::EmpyreanNonGravCandidate {
        let mut c: sys::EmpyreanNonGravCandidate = unsafe { std::mem::zeroed() };
        c.model = model as i32;
        c.outcome = outcome as i32;
        c.refusal = -1;
        c.non_convergence = -1;
        c.refits = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        c.likelihood_ratio = f64::NAN;
        c.wald = f64::NAN;
        c.law_alpha = f64::NAN;
        c.law_r0 = f64::NAN;
        c.law_m = f64::NAN;
        c.law_n = f64::NAN;
        c.law_k = f64::NAN;
        c.magnitude = sys::EmpyreanMagnitudeCheck {
            h: f64::NAN,
            sigma_h: f64::NAN,
            min_diameter_m: f64::NAN,
            max_a1: f64::NAN,
            cr_area_to_mass: f64::NAN,
        };
        c
    }

    fn blank_selection(capture: u32) -> sys::EmpyreanNonGravSelection {
        let mut s: sys::EmpyreanNonGravSelection = unsafe { std::mem::zeroed() };
        s.capture = capture as i32;
        s.capture_body_naif_id = -1;
        s.capture_found = -1;
        s.delivered_model = sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY as i32;
        s.capture_epoch_mjd_tdb = f64::NAN;
        s.delivered_law_alpha = f64::NAN;
        s.delivered_law_r0 = f64::NAN;
        s.delivered_law_m = f64::NAN;
        s.delivered_law_n = f64::NAN;
        s.delivered_law_k = f64::NAN;
        s
    }

    /// Every capture-check kind reads back as itself with its own fields; a
    /// failure without its text is refused, and a code outside the table is
    /// refused rather than read as any kind.
    ///
    /// Mutations that must fail it: map a code to another kind; read the
    /// absent epoch as zero.
    #[test]
    fn every_capture_check_reads_back_as_itself() {
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_BOUND);
        s.capture_body_naif_id = 399;
        s.capture_found = sys::EMPYREAN_CAPTURE_FOUND_CAPTURE_EVENT as i32;
        s.capture_epoch_mjd_tdb = 60123.5;
        assert_eq!(
            NonGravSelection::from_ffi(&s).unwrap().capture,
            CaptureCheck::Bound {
                body_naif_id: 399,
                epoch_mjd_tdb: 60123.5,
                found: CaptureFound::CaptureEvent
            }
        );
        let s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_NOT_BOUND);
        assert_eq!(
            NonGravSelection::from_ffi(&s).unwrap().capture,
            CaptureCheck::NotBound
        );
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_FAILED);
        assert!(
            NonGravSelection::from_ffi(&s).is_err(),
            "a failure with no text"
        );
        let kind = CString::new("propagation").unwrap();
        let detail = CString::new("step failed").unwrap();
        s.capture_failure_kind = kind.as_ptr() as *mut _;
        s.capture_failure_detail = detail.as_ptr() as *mut _;
        assert_eq!(
            NonGravSelection::from_ffi(&s).unwrap().capture,
            CaptureCheck::Failed {
                kind: "propagation".into(),
                detail: "step failed".into()
            }
        );
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_BOUND);
        s.capture_found = 77;
        assert!(NonGravSelection::from_ffi(&s).is_err());
        s.capture = 99;
        assert!(NonGravSelection::from_ffi(&s).is_err());
    }

    /// Every candidate outcome, refusal and non-convergence reads back with
    /// the fields its kind carries, and the delivered law arrives whole.
    #[test]
    fn every_candidate_reads_back_with_its_fields() {
        let reason = CString::new("no_h").unwrap();
        let detail = CString::new("d").unwrap();
        let mut kept = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_KEPT,
        );
        kept.law_alpha = 0.1;
        kept.law_r0 = 2.808;
        kept.law_m = 2.15;
        kept.law_n = 5.093;
        kept.law_k = 4.6142;
        kept.fits = 3;
        let mut disagree = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
        );
        disagree.refusal = sys::EMPYREAN_CANDIDATE_REFUSAL_STATISTICS_DISAGREE as i32;
        disagree.likelihood_ratio = 20.0;
        disagree.wald = 5.0;
        let mut implausible = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
        );
        implausible.refusal = sys::EMPYREAN_CANDIDATE_REFUSAL_IMPLAUSIBLE_MAGNITUDE as i32;
        implausible.magnitude = sys::EmpyreanMagnitudeCheck {
            h: 15.0,
            sigma_h: 0.2,
            min_diameter_m: 800.0,
            max_a1: 1e-12,
            cr_area_to_mass: 0.5,
        };
        let mut unknown = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
        );
        unknown.refusal = sys::EMPYREAN_CANDIDATE_REFUSAL_BRIGHTNESS_UNKNOWN as i32;
        unknown.reason = reason.as_ptr() as *mut _;
        unknown.detail = detail.as_ptr() as *mut _;
        let mut unscored = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
        );
        unscored.refusal = sys::EMPYREAN_CANDIDATE_REFUSAL_UNSCORED as i32;
        unscored.detail = detail.as_ptr() as *mut _;
        let mut scale = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
        );
        scale.refusal = sys::EMPYREAN_CANDIDATE_REFUSAL_CORRELATION_SCALE_UNAVAILABLE as i32;
        let mut fit = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE,
        );
        fit.non_convergence = sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_FIT as i32;
        fit.reason = reason.as_ptr() as *mut _;
        fit.detail = detail.as_ptr() as *mut _;
        let mut unsettled = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE,
        );
        unsettled.non_convergence = sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_NOT_SETTLED as i32;
        unsettled.refits = 6;
        let mut not_significant = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY,
            sys::EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT,
        );
        not_significant.fits = 1;
        let list = [
            kept,
            disagree,
            implausible,
            unknown,
            unscored,
            scale,
            fit,
            unsettled,
            not_significant,
        ];
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_NOT_BOUND);
        s.candidates = list.as_ptr() as *mut _;
        s.num_candidates = list.len();
        let got = NonGravSelection::from_ffi(&s).unwrap().candidates;
        let law = RadialLaw {
            alpha: 0.1,
            r0: 2.808,
            m: 2.15,
            n: 5.093,
            k: 4.6142,
        };
        assert_eq!(got[0].model, CandidateModel::Radial(law));
        assert_eq!(got[0].outcome, CandidateOutcome::Kept);
        assert_eq!(got[0].fits, 3);
        assert_eq!(
            got[1].outcome,
            CandidateOutcome::Refused(CandidateRefusal::StatisticsDisagree {
                likelihood_ratio: 20.0,
                wald: 5.0
            })
        );
        assert_eq!(
            got[2].outcome,
            CandidateOutcome::Refused(CandidateRefusal::ImplausibleMagnitude(MagnitudeCheck {
                h: 15.0,
                sigma_h: 0.2,
                min_diameter_m: 800.0,
                max_a1: 1e-12,
                cr_area_to_mass: 0.5
            }))
        );
        assert_eq!(
            got[3].outcome,
            CandidateOutcome::Refused(CandidateRefusal::BrightnessUnknown {
                reason: "no_h".into(),
                detail: "d".into()
            })
        );
        assert_eq!(
            got[4].outcome,
            CandidateOutcome::Refused(CandidateRefusal::Unscored { detail: "d".into() })
        );
        assert_eq!(
            got[5].outcome,
            CandidateOutcome::Refused(CandidateRefusal::CorrelationScaleUnavailable)
        );
        assert_eq!(
            got[6].outcome,
            CandidateOutcome::DidNotConverge(CandidateNonConvergence::Fit {
                stage: "no_h".into(),
                detail: "d".into()
            })
        );
        assert_eq!(
            got[7].outcome,
            CandidateOutcome::DidNotConverge(CandidateNonConvergence::NotSettled { refits: 6 })
        );
        assert_eq!(got[8].model, CandidateModel::GravityOnly);
        assert_eq!(got[8].outcome, CandidateOutcome::NotSignificant);

        // A refusal that names a missing field is refused, never defaulted.
        let mut bad = blank_candidate(
            sys::EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            sys::EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE,
        );
        bad.non_convergence = sys::EMPYREAN_CANDIDATE_NON_CONVERGENCE_NOT_SETTLED as i32;
        let list = [bad];
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_NOT_BOUND);
        s.candidates = list.as_ptr() as *mut _;
        s.num_candidates = 1;
        assert!(NonGravSelection::from_ffi(&s).is_err());
    }

    /// The radial test and the area-to-mass: an absent real is `None`.
    #[test]
    fn the_radial_test_and_the_area_to_mass_read_back() {
        let mut s = blank_selection(sys::EMPYREAN_CAPTURE_CHECK_NOT_BOUND);
        s.has_test = 1;
        s.test.statistic = 20.0;
        s.test.radar_scale = f64::NAN;
        s.test.cap = 3.0;
        s.test.rows = 80;
        s.test.has_magnitude = 0;
        let t = NonGravSelection::from_ffi(&s).unwrap().test.unwrap();
        assert_eq!(
            (t.statistic, t.radar_scale, t.cap, t.rows),
            (20.0, None, Some(3.0), 80)
        );
        assert!(t.magnitude.is_none());
        let mut r: sys::EmpyreanODResult = sys::EmpyreanODResult {
            cr_area_to_mass: f64::NAN,
            ..Default::default()
        };
        assert!(CrAreaToMass::from_ffi(&r).is_none());
        r.cr_area_to_mass = 0.0044;
        r.cr_area_to_mass_sigma = 0.0003;
        assert_eq!(
            CrAreaToMass::from_ffi(&r),
            Some(CrAreaToMass {
                value: 0.0044,
                sigma: 0.0003
            })
        );
    }
}
