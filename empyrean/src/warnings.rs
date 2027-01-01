//! Typed warnings from propagation, ephemeris generation and transforms.
//!
//! The engine raises typed warnings per orbit: a covariance it withheld or
//! conditioned, a Monte Carlo run below its ensemble floor, an
//! Earth-orientation fallback, an encounter it could not resolve. Each one
//! arrives here as a [`PropagationWarning`]: a [`PropagationWarningKind`]
//! naming the condition with its typed fields (and the orbit it names), and
//! the engine's own message. A warning kind a newer engine adds arrives as
//! [`PropagationWarningKind::Unrecognized`] with its message, never dropped.
//!
//! They ride [`PropagationResult::warnings`](crate::propagate::PropagationResult::warnings),
//! [`EphemerisResult::warnings`](crate::EphemerisResult::warnings) and the
//! transform results' `warnings`.

use std::ffi::{CStr, c_char};

use crate::Epoch;
use crate::coordinate::{Frame, Origin, int_to_frame};
use crate::error::{Error, Result};
use crate::propagate::CovarianceKind;

fn ffi_opt_string(p: *mut c_char) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

fn ffi_req_string(p: *mut c_char, what: &str) -> Result<String> {
    ffi_opt_string(p)
        .ok_or_else(|| Error::invalid_input(format!("C ABI returned no {what} on a warning")))
}

fn ffi_opt_count(v: u64, what: &str) -> Result<Option<usize>> {
    if v == empyrean_sys::EMPYREAN_COUNT_NOT_APPLICABLE {
        return Ok(None);
    }
    usize::try_from(v)
        .map(Some)
        .map_err(|_| Error::invalid_input(format!("C ABI returned an out-of-range {what}")))
}

fn ffi_req_count(v: u64, what: &str) -> Result<usize> {
    ffi_opt_count(v, what)?
        .ok_or_else(|| Error::invalid_input(format!("C ABI returned no {what} on a warning")))
}

fn ffi_epoch(mjd_tdb: f64, request: crate::TimeScale, what: &str) -> Result<Epoch> {
    if mjd_tdb.is_nan() {
        return Err(Error::invalid_input(format!(
            "C ABI returned no {what} on a warning"
        )));
    }
    Epoch::from_mjd_tdb(mjd_tdb).to_scale(request)
}

pub(crate) fn ffi_origin(naif: i32, what: &str) -> Result<Origin> {
    if naif == empyrean_sys::EMPYREAN_NAIF_ID_NOT_APPLICABLE {
        return Err(Error::invalid_input(format!(
            "C ABI returned no {what} on a warning (an origin with no NAIF id)"
        )));
    }
    Origin::from_naif_id(naif).ok_or_else(|| {
        Error::invalid_input(format!(
            "C ABI returned unknown body code {naif} for {what}"
        ))
    })
}

fn ffi_naif(naif: i32, what: &str) -> Result<i32> {
    if naif == empyrean_sys::EMPYREAN_NAIF_ID_NOT_APPLICABLE {
        return Err(Error::invalid_input(format!(
            "C ABI returned no {what} on a warning"
        )));
    }
    Ok(naif)
}

fn ffi_frame_id(code: i32, what: &str) -> Result<i32> {
    if code == empyrean_sys::EMPYREAN_WARNING_NOT_APPLICABLE {
        return Err(Error::invalid_input(format!(
            "C ABI returned no {what} on a warning"
        )));
    }
    Ok(code)
}

fn ffi_frame(code: i32, what: &str) -> Result<Frame> {
    if code == empyrean_sys::EMPYREAN_WARNING_NOT_APPLICABLE {
        return Err(Error::invalid_input(format!(
            "C ABI returned no {what} on a warning"
        )));
    }
    int_to_frame(code)
}

fn ffi_flag(code: i32, what: &str) -> Result<bool> {
    match code {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(Error::invalid_input(format!(
            "C ABI returned flag {other} for {what} on a warning (expected 0 or 1)"
        ))),
    }
}

fn ffi_covariance_kind(code: i32) -> Result<CovarianceKind> {
    let tag = u8::try_from(code)
        .map_err(|_| Error::invalid_input(format!("C ABI returned covariance kind code {code}")))?;
    CovarianceKind::from_u8(tag)
}

fn ffi_indices(p: *mut u64, n: usize) -> Result<Vec<usize>> {
    if p.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(p, n) }
        .iter()
        .map(|&v| {
            usize::try_from(v)
                .map_err(|_| Error::invalid_input("C ABI returned an out-of-range index"))
        })
        .collect()
}

fn ffi_f64s(p: *mut f64, n: usize) -> Vec<f64> {
    if p.is_null() || n == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
    }
}

fn ffi_member_failures(p: *mut i32, n: usize) -> Result<Vec<MemberFailure>> {
    if p.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(p, n) }
        .iter()
        .map(|&c| MemberFailure::from_code(c))
        .collect()
}

macro_rules! coded_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $what:literal {
            $( $(#[$vmeta:meta])* $variant:ident = $sys:ident => $text:literal ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[non_exhaustive]
        pub enum $name {
            $( $(#[$vmeta])* $variant, )+
            /// A value a newer engine reports that this release has no name for.
            Unrecognized,
        }

        impl $name {
            pub(crate) fn from_code(code: i32) -> Result<Self> {
                $( if code == empyrean_sys::$sys as i32 { return Ok(Self::$variant); } )+
                if code == 0 {
                    return Ok(Self::Unrecognized);
                }
                Err(Error::invalid_input(format!(
                    concat!("C ABI returned unknown ", $what, " code: {}"),
                    code
                )))
            }

            /// The value's stable snake_case name.
            pub fn name(&self) -> &'static str {
                match self {
                    $( Self::$variant => $text, )+
                    Self::Unrecognized => "unrecognized",
                }
            }

            /// Every named value with its C code, so a channel that prints
            /// names reads them from here rather than keeping a second table.
            pub fn named_codes() -> Vec<(i32, &'static str)> {
                vec![ $( (empyrean_sys::$sys as i32, $text), )+ ]
            }

            /// The value's C code, to write it back across the boundary. A
            /// value this release has no name for has no code.
            pub fn code(&self) -> Result<i32> {
                match self {
                    $( Self::$variant => Ok(empyrean_sys::$sys as i32), )+
                    Self::Unrecognized => Err(Error::invalid_input(concat!(
                        "an unrecognised ", $what, " has no code to write"
                    ))),
                }
            }
        }
    };
}

pub(crate) use coded_enum;

coded_enum! {
    /// The event a stop condition named.
    StopEvent, "stop event" {
        /// An impact.
        Impact = EMPYREAN_STOP_EVENT_IMPACT => "impact",
        /// Atmospheric entry.
        AtmosphericEntry = EMPYREAN_STOP_EVENT_ATMOSPHERIC_ENTRY => "atmospheric_entry",
        /// A periapsis.
        Periapsis = EMPYREAN_STOP_EVENT_PERIAPSIS => "periapsis",
        /// The start of a close approach.
        CloseApproachStart = EMPYREAN_STOP_EVENT_CLOSE_APPROACH_START => "close_approach_start",
        /// The end of a close approach.
        CloseApproachEnd = EMPYREAN_STOP_EVENT_CLOSE_APPROACH_END => "close_approach_end",
    }
}

coded_enum! {
    /// Why one ensemble member failed.
    MemberFailure, "member failure" {
        /// The integrator's step fell below its floor.
        StepSizeTooSmall = EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL => "step_size_too_small",
        /// The step budget ran out.
        MaxStepsExceeded = EMPYREAN_MEMBER_FAILURE_MAX_STEPS_EXCEEDED => "max_steps_exceeded",
        /// The force model failed.
        ForceModelError = EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_ERROR => "force_model_error",
        /// The wall-time budget ran out.
        WallTimeExceeded = EMPYREAN_MEMBER_FAILURE_WALL_TIME_EXCEEDED => "wall_time_exceeded",
        /// A perturber's state was unavailable.
        MissingBodyState = EMPYREAN_MEMBER_FAILURE_MISSING_BODY_STATE => "missing_body_state",
        /// The error estimate was not finite.
        NonFiniteEstimate = EMPYREAN_MEMBER_FAILURE_NON_FINITE_ESTIMATE => "non_finite_estimate",
        /// The state was not finite.
        NonFiniteState = EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE => "non_finite_state",
        /// The dense-output step budget ran out.
        MaxDenseStepsExceeded = EMPYREAN_MEMBER_FAILURE_MAX_DENSE_STEPS_EXCEEDED => "max_dense_steps_exceeded",
        /// The force model refused the state.
        ForceModelRefusal = EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_REFUSAL => "force_model_refusal",
        /// Another integration failure.
        OtherIntegrationError = EMPYREAN_MEMBER_FAILURE_OTHER_INTEGRATION_ERROR => "other_integration_error",
        /// A failure outside the integration.
        NonIntegration = EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION => "non_integration",
        /// The member's own state was not finite.
        NonFiniteMember = EMPYREAN_MEMBER_FAILURE_NON_FINITE_MEMBER => "non_finite_member",
        /// The member stopped without a recorded destruction.
        StoppedWithoutDestruction = EMPYREAN_MEMBER_FAILURE_STOPPED_WITHOUT_DESTRUCTION => "stopped_without_destruction",
        /// A contact the run may have missed.
        SuspectedUndetectedContact = EMPYREAN_MEMBER_FAILURE_SUSPECTED_UNDETECTED_CONTACT => "suspected_undetected_contact",
    }
}

coded_enum! {
    /// The dense solve a body-state failure names.
    DenseSolveKind, "dense solve kind" {
        /// A zone crossing.
        ZoneCrossing = EMPYREAN_DENSE_SOLVE_KIND_ZONE_CROSSING => "zone_crossing",
        /// A periapsis.
        Periapsis = EMPYREAN_DENSE_SOLVE_KIND_PERIAPSIS => "periapsis",
        /// The B-plane reference epoch.
        BPlaneReference = EMPYREAN_DENSE_SOLVE_KIND_B_PLANE_REFERENCE => "b_plane_reference",
        /// An atmosphere crossing.
        AtmosphereCrossing = EMPYREAN_DENSE_SOLVE_KIND_ATMOSPHERE_CROSSING => "atmosphere_crossing",
        /// A surface crossing.
        SurfaceCrossing = EMPYREAN_DENSE_SOLVE_KIND_SURFACE_CROSSING => "surface_crossing",
    }
}

coded_enum! {
    /// How a capture-transition bisection ended.
    BisectionExit, "bisection exit" {
        /// The bisection converged.
        Converged = EMPYREAN_BISECTION_EXIT_CONVERGED => "converged",
        /// The step-size budget ran out.
        HBudget = EMPYREAN_BISECTION_EXIT_H_BUDGET => "h_budget",
        /// The iteration cap was reached.
        MaxIter = EMPYREAN_BISECTION_EXIT_MAX_ITER => "max_iter",
        /// A body state was unavailable.
        BodyStateUnavailable = EMPYREAN_BISECTION_EXIT_BODY_STATE_UNAVAILABLE => "body_state_unavailable",
        /// The field was not finite.
        NonFiniteField = EMPYREAN_BISECTION_EXIT_NON_FINITE_FIELD => "non_finite_field",
    }
}

/// Why a covariance was withheld, with the numbers the engine carries.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CovarianceRefusal {
    /// The supplied joint is not positive semidefinite.
    ParameterBlockNotPositiveSemidefinite {
        /// The engine's reason.
        reason: String,
    },
    /// The sigma-point set could not be constructed.
    SigmaPointConstruction {
        /// The engine's reason.
        reason: String,
    },
    /// A sampled draw left a solved parameter's domain.
    SampledParameterOutOfDomain {
        /// The engine's reason.
        reason: String,
    },
    /// The state covariance is not positive definite.
    StateCovarianceNotPositiveDefinite {
        /// The smallest correlation-space eigenvalue.
        min_correlation_eigenvalue: f64,
        /// The state axis it loads on (0 x, 1 y, 2 z, 3 vx, 4 vy, 5 vz).
        axis: usize,
    },
    /// The state covariance declares an axis exactly known.
    StateCovarianceZeroVarianceAxis {
        /// The state axis (0 x, 1 y, 2 z, 3 vx, 4 vy, 5 vz).
        axis: usize,
    },
    /// A row's covariance cannot be published with its provenance.
    RowCovarianceUnpublishable {
        /// The row's epoch.
        epoch: Epoch,
        /// The engine's reason.
        reason: String,
    },
    /// A row carries a covariance with no chain to derive it from.
    RowCovarianceWithoutProvenance {
        /// The row's epoch.
        epoch: Epoch,
    },
    /// No mixture component survived the row.
    MixtureNoSurvivingComponent {
        /// The row's epoch.
        epoch: Epoch,
        /// Components the mixture held.
        n_components_total: usize,
        /// Components that failed.
        n_failed: usize,
        /// Components refused for curvature.
        n_curvature_refused: usize,
        /// Components that overflowed the flat-sky linearization.
        n_sky_linearization_refused: usize,
    },
    /// Auto condemned rows and could fly no Monte Carlo run to climb them to.
    AutoMonteCarloUnavailable {
        /// The rows it withheld.
        epochs: Vec<Epoch>,
        /// Why no run could be flown.
        why: String,
    },
    /// A sampled member carries no aberrated state at the row.
    SampledMemberAberratedStateMissing,
    /// The nominal carries no aberrated state to state the mean offset against.
    NominalAberratedStateMissing,
    /// A sampled member's aberrated state is not finite at the row.
    SampledMemberAberratedStateNonFinite,
    /// A refusal a newer engine reports that this release has no name for;
    /// the warning's message states it.
    Unrecognized,
}

impl CovarianceRefusal {
    /// The refusal's stable snake_case name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ParameterBlockNotPositiveSemidefinite { .. } => {
                "parameter_block_not_positive_semidefinite"
            }
            Self::SigmaPointConstruction { .. } => "sigma_point_construction",
            Self::SampledParameterOutOfDomain { .. } => "sampled_parameter_out_of_domain",
            Self::StateCovarianceNotPositiveDefinite { .. } => {
                "state_covariance_not_positive_definite"
            }
            Self::StateCovarianceZeroVarianceAxis { .. } => "state_covariance_zero_variance_axis",
            Self::RowCovarianceUnpublishable { .. } => "row_covariance_unpublishable",
            Self::RowCovarianceWithoutProvenance { .. } => "row_covariance_without_provenance",
            Self::MixtureNoSurvivingComponent { .. } => "mixture_no_surviving_component",
            Self::AutoMonteCarloUnavailable { .. } => "auto_monte_carlo_unavailable",
            Self::SampledMemberAberratedStateMissing => "sampled_member_aberrated_state_missing",
            Self::NominalAberratedStateMissing => "nominal_aberrated_state_missing",
            Self::SampledMemberAberratedStateNonFinite => {
                "sampled_member_aberrated_state_non_finite"
            }
            Self::Unrecognized => "unrecognized",
        }
    }

    pub(crate) fn from_ffi(
        r: &empyrean_sys::EmpyreanCovarianceRefusal,
        request: crate::TimeScale,
    ) -> Result<Self> {
        use empyrean_sys as sys;
        let detail = |what: &str| ffi_req_string(r.detail, what);
        Ok(match r.code as u32 {
            sys::EMPYREAN_COVARIANCE_REFUSAL_PARAMETER_BLOCK_NOT_POSITIVE_SEMIDEFINITE => {
                Self::ParameterBlockNotPositiveSemidefinite {
                    reason: detail("reason")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_SIGMA_POINT_CONSTRUCTION => {
                Self::SigmaPointConstruction {
                    reason: detail("reason")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_PARAMETER_OUT_OF_DOMAIN => {
                Self::SampledParameterOutOfDomain {
                    reason: detail("reason")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_NOT_POSITIVE_DEFINITE => {
                Self::StateCovarianceNotPositiveDefinite {
                    min_correlation_eigenvalue: r.value,
                    axis: ffi_req_count(r.axis, "axis")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS => {
                Self::StateCovarianceZeroVarianceAxis {
                    axis: ffi_req_count(r.axis, "axis")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_UNPUBLISHABLE => {
                Self::RowCovarianceUnpublishable {
                    epoch: ffi_epoch(r.epoch, request, "epoch")?,
                    reason: detail("reason")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_WITHOUT_PROVENANCE => {
                Self::RowCovarianceWithoutProvenance {
                    epoch: ffi_epoch(r.epoch, request, "epoch")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_MIXTURE_NO_SURVIVING_COMPONENT => {
                Self::MixtureNoSurvivingComponent {
                    epoch: ffi_epoch(r.epoch, request, "epoch")?,
                    n_components_total: ffi_req_count(r.n_components_total, "component count")?,
                    n_failed: ffi_req_count(r.n_failed, "failed count")?,
                    n_curvature_refused: ffi_req_count(
                        r.n_curvature_refused,
                        "curvature-refused count",
                    )?,
                    n_sky_linearization_refused: ffi_req_count(
                        r.n_sky_linearization_refused,
                        "sky-linearization-refused count",
                    )?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE => {
                let epochs = ffi_f64s(r.epochs, r.num_epochs)
                    .into_iter()
                    .map(|m| ffi_epoch(m, request, "epoch"))
                    .collect::<Result<Vec<_>>>()?;
                Self::AutoMonteCarloUnavailable {
                    epochs,
                    why: detail("reason")?,
                }
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_MISSING => {
                Self::SampledMemberAberratedStateMissing
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_NOMINAL_ABERRATED_STATE_MISSING => {
                Self::NominalAberratedStateMissing
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_NON_FINITE => {
                Self::SampledMemberAberratedStateNonFinite
            }
            sys::EMPYREAN_COVARIANCE_REFUSAL_UNRECOGNIZED => Self::Unrecognized,
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown covariance refusal code: {other}"
                )));
            }
        })
    }
}

/// One field value of a warning, as a flat table or a file carries it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum WarningValue {
    /// Text: a name, an id, a reason.
    Text(String),
    /// A real number (an epoch is MJD TDB).
    Real(f64),
    /// A count or an index.
    Count(u64),
    /// A signed integer (a NAIF id, a frame id, an axis).
    Int(i64),
    /// A flag.
    Flag(bool),
    /// A list of counts or indices.
    Counts(Vec<u64>),
    /// A list of reals.
    Reals(Vec<f64>),
    /// A list of names.
    Texts(Vec<String>),
}

impl CovarianceRefusal {
    /// Push the refusal as flat pairs: `refusal` (its name) and its own
    /// `refusal_*` fields; a field the refusal does not carry is absent.
    pub(crate) fn push_fields(&self, v: &mut Vec<(&'static str, WarningValue)>) -> Result<()> {
        v.push(("refusal", WarningValue::Text(self.name().to_string())));
        match self {
            Self::ParameterBlockNotPositiveSemidefinite { reason }
            | Self::SigmaPointConstruction { reason }
            | Self::SampledParameterOutOfDomain { reason } => {
                v.push(("refusal_detail", WarningValue::Text(reason.clone())));
            }
            Self::StateCovarianceNotPositiveDefinite {
                min_correlation_eigenvalue,
                axis,
            } => {
                v.push((
                    "refusal_value",
                    WarningValue::Real(*min_correlation_eigenvalue),
                ));
                v.push(("refusal_axis", WarningValue::Int(*axis as i64)));
            }
            Self::StateCovarianceZeroVarianceAxis { axis } => {
                v.push(("refusal_axis", WarningValue::Int(*axis as i64)));
            }
            Self::RowCovarianceUnpublishable { epoch, reason } => {
                v.push((
                    "refusal_epoch_mjd_tdb",
                    WarningValue::Real(epoch.mjd_tdb()?),
                ));
                v.push(("refusal_detail", WarningValue::Text(reason.clone())));
            }
            Self::RowCovarianceWithoutProvenance { epoch } => {
                v.push((
                    "refusal_epoch_mjd_tdb",
                    WarningValue::Real(epoch.mjd_tdb()?),
                ));
            }
            Self::MixtureNoSurvivingComponent {
                epoch,
                n_components_total,
                n_failed,
                n_curvature_refused,
                n_sky_linearization_refused,
            } => {
                v.push((
                    "refusal_epoch_mjd_tdb",
                    WarningValue::Real(epoch.mjd_tdb()?),
                ));
                v.push((
                    "refusal_n_components_total",
                    WarningValue::Count(*n_components_total as u64),
                ));
                v.push(("refusal_n_failed", WarningValue::Count(*n_failed as u64)));
                v.push((
                    "refusal_n_curvature_refused",
                    WarningValue::Count(*n_curvature_refused as u64),
                ));
                v.push((
                    "refusal_n_sky_linearization_refused",
                    WarningValue::Count(*n_sky_linearization_refused as u64),
                ));
            }
            Self::AutoMonteCarloUnavailable { epochs, why } => {
                let mjds = epochs
                    .iter()
                    .map(|e| e.mjd_tdb())
                    .collect::<Result<Vec<f64>>>()?;
                v.push(("refusal_epochs_mjd_tdb", WarningValue::Reals(mjds)));
                v.push(("refusal_detail", WarningValue::Text(why.clone())));
            }
            Self::SampledMemberAberratedStateMissing
            | Self::NominalAberratedStateMissing
            | Self::SampledMemberAberratedStateNonFinite
            | Self::Unrecognized => {}
        }
        Ok(())
    }
}

/// One non-fatal condition a propagation, an ephemeris or a transform raised:
/// its typed kind and the engine's message for it.
#[derive(Debug, Clone, PartialEq)]
pub struct PropagationWarning {
    /// What the run warns about, with the numbers it carries.
    pub kind: PropagationWarningKind,
    /// The engine's message for the whole warning.
    pub message: String,
}

impl std::fmt::Display for PropagationWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl PropagationWarning {
    /// The orbit the warning names, when it names one.
    pub fn orbit_id(&self) -> Option<&str> {
        self.kind.orbit_id()
    }
}

/// Read an array of warning records from the C ABI.
pub(crate) fn read_warnings(
    p: *const empyrean_sys::EmpyreanPropagationWarning,
    n: usize,
    request: crate::TimeScale,
) -> Result<Vec<PropagationWarning>> {
    if p.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(p, n) }
        .iter()
        .map(|w| PropagationWarning::from_ffi(w, request))
        .collect()
}

/// What a propagation or ephemeris run warns about, with the numbers it
/// carries.
///
/// One variant per engine warning. A warning from a newer engine than this
/// release knows arrives as [`PropagationWarningKind::Unrecognized`] with its
/// message in [`PropagationWarning::message`]. Epochs are in the request
/// scale; a body is a typed [`Origin`](crate::Origin).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PropagationWarningKind {
    /// The engine's "BPC fallback to IAU" warning.
    BPCFallbackToIAU {
        /// Body.
        body_naif_id: i32,
        /// Frame.
        frame_id: i32,
        /// First epoch (request scale).
        first_epoch: crate::Epoch,
        /// Last epoch (request scale).
        last_epoch: crate::Epoch,
        /// Number of samples read.
        sample_count: usize,
    },
    /// The engine's "encounter under resolved" warning.
    EncounterUnderResolved {
        /// The orbit the warning names.
        orbit_id: String,
        /// Number of integration steps.
        n_steps: usize,
        /// Worst error over epsilon.
        worst_error_over_epsilon: Option<f64>,
        /// Worst epoch (request scale).
        worst_epoch: crate::Epoch,
    },
    /// The engine's "enrichment BPC out of range" warning.
    EnrichmentBPCOutOfRange {
        /// Body.
        body: crate::Origin,
        /// The orbit the warning names.
        orbit_id: String,
        /// Event epoch (request scale).
        event_epoch: crate::Epoch,
    },
    /// The engine's "enrichment body not in catalog" warning.
    EnrichmentBodyNotInCatalog {
        /// Body.
        body: crate::Origin,
        /// Number of events affected.
        n_events: usize,
    },
    /// The engine's "enrichment distance threshold skip" warning.
    EnrichmentDistanceThresholdSkip {
        /// Body.
        body: crate::Origin,
        /// Number of events affected.
        n_events: usize,
        /// The distance threshold, in body radii.
        threshold_radii: f64,
    },
    /// The engine's "enrichment possible impact unmatched" warning.
    EnrichmentPossibleImpactUnmatched {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body.
        body: crate::Origin,
        /// Epoch (request scale).
        epoch: crate::Epoch,
    },
    /// The engine's "resolved kind length mismatch" warning.
    ResolvedKindLengthMismatch {
        /// The orbit the warning names.
        orbit_id: String,
        /// Expected chain len.
        expected_chain_len: usize,
        /// Got kinds len.
        got_kinds_len: usize,
    },
    /// The engine's "backward trigger not applied" warning.
    BackwardTriggerNotApplied {
        /// The orbit the warning names.
        orbit_id: String,
        /// Event.
        event: StopEvent,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Applied trigger epoch (request scale).
        applied_trigger_epoch: crate::Epoch,
    },
    /// The engine's "sigma point cloud incomplete" warning.
    SigmaPointCloudIncomplete {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Nodes delivered.
        nodes_delivered: usize,
        /// Nodes expected.
        nodes_expected: usize,
        /// Nodes impacted.
        nodes_impacted: usize,
        /// Nodes failed.
        nodes_failed: usize,
        /// Failed node indices.
        failed_node_indices: Vec<usize>,
        /// Failed node reasons.
        failed_node_reasons: Vec<MemberFailure>,
    },
    /// The engine's "sigma point cloud non finite" warning.
    SigmaPointCloudNonFinite {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Nodes delivered.
        nodes_delivered: usize,
    },
    /// The engine's "covariance withheld" warning.
    CovarianceWithheld {
        /// The orbit the warning names.
        orbit_id: String,
        /// The engine's reason.
        refusal: CovarianceRefusal,
    },
    /// The engine's "monte carlo ensemble incomplete" warning.
    MonteCarloEnsembleIncomplete {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Samples delivered.
        samples_delivered: usize,
        /// Samples expected.
        samples_expected: usize,
        /// Samples impacted.
        samples_impacted: usize,
        /// Samples failed.
        samples_failed: usize,
    },
    /// The engine's "monte carlo encounter unseeded" warning.
    MonteCarloEncounterUnseeded {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// Leg end (request scale).
        leg_end: crate::Epoch,
        /// Samples with close approaches.
        samples_with_close_approaches: usize,
        /// Samples with contacts.
        samples_with_contacts: usize,
        /// Members unresolved.
        unresolved: usize,
        /// Members that failed.
        failed: usize,
        /// Samples expected.
        samples_expected: usize,
    },
    /// The engine's "encounter timing not separable" warning.
    EncounterTimingNotSeparable {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// One-sigma timing spread, in days.
        sigma_t_days: f64,
        /// Neighbour t ca (request scale).
        neighbour_t_ca: crate::Epoch,
    },
    /// The engine's "ensemble unresolved at horizon" warning.
    EnsembleUnresolvedAtHorizon {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// The uncertainty method the warning concerns.
        method: String,
        /// Members unresolved.
        unresolved: usize,
        /// Members that failed.
        failed: usize,
        /// Members resolved.
        resolved: usize,
        /// Members in total.
        total: usize,
    },
    /// The engine's "mixture component curvature refused" warning.
    MixtureComponentCurvatureRefused {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// Refused leaves.
        refused_leaves: usize,
        /// Refused weight.
        refused_weight: f64,
        /// Total leaves.
        total_leaves: usize,
    },
    /// The engine's "mixture component budget exhausted" warning.
    MixtureComponentBudgetExhausted {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// Depth.
        depth: usize,
        /// Split criterion.
        split_criterion: f64,
        /// Entropy split indicated.
        entropy_split_indicated: bool,
    },
    /// The engine's "close approach zone origin unreachable" warning.
    CloseApproachZoneOriginUnreachable {
        /// The orbit the warning names.
        orbit_id: String,
        /// Origin.
        body: crate::Origin,
        /// Context.
        context: String,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "monte carlo no sampled periapsis" warning.
    MonteCarloNoSampledPeriapsis {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// Nominal miss distance km.
        nominal_miss_distance_km: f64,
        /// Members resolved.
        resolved: usize,
        /// Members in total.
        total: usize,
    },
    /// The engine's "monte carlo crossing ambiguous" warning.
    MonteCarloCrossingAmbiguous {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// Member index.
        member_index: usize,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "ensemble horizon refused" warning.
    EnsembleHorizonRefused {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// The uncertainty method the warning concerns.
        method: String,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "mixture split refused" warning.
    MixtureSplitRefused {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// Depth.
        depth: usize,
        /// The engine's reason.
        reason: String,
        /// Note.
        note: String,
    },
    /// The engine's "close approach open at horizon" warning.
    CloseApproachOpenAtHorizon {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T entry (request scale).
        t_entry: crate::Epoch,
        /// Last distance km.
        last_distance_km: f64,
    },
    /// The engine's "monte carlo ensemble below floor" warning.
    MonteCarloEnsembleBelowFloor {
        /// The orbit the warning names.
        orbit_id: String,
        /// The run's requested draw count.
        n_samples: usize,
        /// The minimum count the engine publishes at.
        floor: usize,
    },
    /// The engine's "monte carlo conditioned on survival" warning.
    MonteCarloConditionedOnSurvival {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Samples survived.
        samples_survived: usize,
        /// Samples impacted.
        samples_impacted: usize,
        /// Samples expected.
        samples_expected: usize,
    },
    /// The engine's "monte carlo conditioned on physical history" warning.
    MonteCarloConditionedOnPhysicalHistory {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Members kept.
        members_kept: usize,
        /// Members removed.
        members_removed: usize,
        /// Samples expected.
        samples_expected: usize,
    },
    /// The engine's "monte carlo members failed" warning.
    MonteCarloMembersFailed {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Samples failed.
        samples_failed: usize,
        /// Failed member indices.
        failed_member_indices: Vec<usize>,
        /// Failed member reasons.
        failed_member_reasons: Vec<MemberFailure>,
        /// Samples impacted.
        samples_impacted: usize,
        /// Samples expected.
        samples_expected: usize,
    },
    /// The engine's "monte carlo survivors below floor" warning.
    MonteCarloSurvivorsBelowFloor {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Samples survived.
        samples_survived: usize,
        /// Samples impacted.
        samples_impacted: usize,
        /// The minimum count the engine publishes at.
        floor: usize,
    },
    /// The engine's "row past nominal impact" warning.
    RowPastNominalImpact {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Impact epoch (request scale).
        impact_epoch: crate::Epoch,
        /// Body origin.
        body: crate::Origin,
    },
    /// The engine's "pinned state without BPC" warning.
    PinnedStateWithoutBPC {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Impact epoch (request scale).
        impact_epoch: crate::Epoch,
        /// Body origin.
        body: crate::Origin,
        /// Bpc loaded.
        bpc_loaded: bool,
    },
    /// The engine's "row before nominal egress" warning.
    RowBeforeNominalEgress {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Egress epoch (request scale).
        egress_epoch: crate::Epoch,
        /// Body origin.
        body: crate::Origin,
    },
    /// The engine's "pinned state before egress without BPC" warning.
    PinnedStateBeforeEgressWithoutBPC {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Egress epoch (request scale).
        egress_epoch: crate::Epoch,
        /// Body origin.
        body: crate::Origin,
        /// Bpc loaded.
        bpc_loaded: bool,
    },
    /// The engine's "second order refused at close approach" warning.
    SecondOrderRefusedAtCloseApproach {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// T ca (request scale).
        t_ca: crate::Epoch,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "dense encounter marginal refused foreign cache" warning.
    DenseEncounterMarginalRefusedForeignCache {
        /// The orbit the warning names.
        orbit_id: String,
        /// Cache owner orbit id.
        cache_owner_orbit_id: String,
        /// Number of nodes.
        n_nodes: usize,
    },
    /// The engine's "dense encounter covariance unpublishable" warning.
    DenseEncounterCovarianceUnpublishable {
        /// The orbit the warning names.
        orbit_id: String,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "dense encounter skipped no trajectory" warning.
    DenseEncounterSkippedNoTrajectory {
        /// The orbit the warning names.
        orbit_id: String,
        /// N close approaches.
        n_close_approaches: usize,
        /// N encounter spans.
        n_encounter_spans: usize,
    },
    /// The engine's "state covariance clamped to positive semidefinite" warning.
    StateCovarianceClampedToPositiveSemidefinite {
        /// The orbit the warning names.
        orbit_id: String,
        /// Min correlation eigenvalue.
        min_correlation_eigenvalue: f64,
        /// Clamped count.
        clamped_count: usize,
    },
    /// The engine's "parameter joint clamped to positive semidefinite" warning.
    ParameterJointClampedToPositiveSemidefinite {
        /// The orbit the warning names.
        orbit_id: String,
        /// Min correlation eigenvalue.
        min_correlation_eigenvalue: f64,
        /// Clamped count.
        clamped_count: usize,
    },
    /// The engine's "auto capture without ladder zone" warning.
    AutoCaptureWithoutLadderZone {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// Segment start (request scale).
        segment_start: crate::Epoch,
        /// Segment end (request scale).
        segment_end: crate::Epoch,
        /// N suppressed close approaches.
        n_suppressed_close_approaches: usize,
    },
    /// The engine's "sigma point nodes from eigen factor" warning.
    SigmaPointNodesFromEigenFactor {
        /// The orbit the warning names.
        orbit_id: String,
        /// Estimated axes.
        estimated_axes: usize,
        /// Numerical rank.
        numerical_rank: usize,
        /// Min correlation eigenvalue.
        min_correlation_eigenvalue: f64,
        /// Clamped count.
        clamped_count: usize,
    },
    /// The engine's "monte carlo members from eigen factor" warning.
    MonteCarloMembersFromEigenFactor {
        /// The orbit the warning names.
        orbit_id: String,
        /// Estimated axes.
        estimated_axes: usize,
        /// Min correlation eigenvalue.
        min_correlation_eigenvalue: f64,
        /// Clamped count.
        clamped_count: usize,
    },
    /// The engine's "input recentred on first moment" warning.
    InputRecentredOnFirstMoment {
        /// The orbit the warning names.
        orbit_id: String,
        /// Kind.
        kind: CovarianceKind,
        /// Shift.
        shift: Vec<f64>,
    },
    /// The engine's "expansion assessment failed" warning.
    ExpansionAssessmentFailed {
        /// The orbit the warning names.
        orbit_id: String,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "capture transition unconverged" warning.
    CaptureTransitionUnconverged {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Exit.
        exit: BisectionExit,
        /// Residual.
        residual: f64,
    },
    /// The engine's "dense solve body state unavailable" warning.
    DenseSolveBodyStateUnavailable {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body origin.
        body: crate::Origin,
        /// Kind.
        kind: DenseSolveKind,
        /// Epoch (request scale).
        epoch: crate::Epoch,
    },
    /// The engine's "auto monte carlo target not met" warning.
    AutoMonteCarloTargetNotMet {
        /// The orbit the warning names.
        orbit_id: String,
        /// The count the warning reports.
        n: usize,
        /// The value achieved.
        achieved: f64,
        /// The tolerance the comparison is held to.
        tolerance: f64,
    },
    /// An explicit moment method's rows past an encounter carry a Gaussian
    /// with too large a tail below the loss surface (the body's surface plus
    /// its modelled atmosphere): the object may have been destroyed there. One
    /// per orbit and encounter. The rows are delivered unchanged; `Auto`
    /// climbs such rows to Monte Carlo instead.
    RowsPastPossibleDestruction {
        /// The orbit whose rows are past the encounter.
        orbit_id: String,
        /// The encounter's epoch, its periapsis (request scale).
        encounter_epoch: crate::Epoch,
        /// The body encountered.
        body: crate::Origin,
        /// The best estimate of the probability that the object was
        /// destroyed at this encounter, in \\([0, 1]\\).
        destruction_probability: f64,
        /// A bound on that probability, equal to `destruction_probability` unless the
        /// object is captured, or an encounter's target-plane covariance is stretched so
        /// far that its determinant is rounding error and the bound also covers the
        /// minor axis the rounding hides. It is what the decision reads.
        destruction_probability_upper: f64,
        /// The first perigee at which the bound is too large (request scale).
        /// The rows counted lie past it, which inside a capture can come
        /// before or after `encounter_epoch`.
        onset_epoch: crate::Epoch,
        /// The rows past the onset that carry a covariance.
        n_rows: usize,
        /// The perigees of the orbit the bound ran over.
        n_perigees: usize,
    },
    /// The destruction probability at a perigee of a captured object was
    /// not measured by the method the rows were propagated with. This is
    /// never zero: `Auto` climbs such rows to Monte Carlo. One per orbit
    /// and encounter.
    DestructionProbabilityNotMeasured {
        /// The orbit whose rows are past the encounter.
        orbit_id: String,
        /// The encounter's epoch, its periapsis (request scale).
        encounter_epoch: crate::Epoch,
        /// The body encountered.
        body: crate::Origin,
        /// The rung the perigee was read at.
        method: CovarianceKind,
        /// The rows past the encounter that carry a covariance.
        n_rows: usize,
    },
    /// An orbit's own joint states a thrust covariance that differs from the
    /// record's by more than a change of frame explains. The joint's block
    /// flew; the record's was only compared with it. One per orbit.
    ThrustCovarianceDisagreesWithRecord {
        /// The orbit whose joint and record disagree.
        orbit_id: String,
        /// The burn with the largest difference: its index in the record's
        /// correction covariances.
        segment: usize,
        /// The largest excess of an entry over the rounding of a turn between
        /// the integration frames, in sigma units.
        sigma: f64,
    },
    /// The engine's "auto uncertainty resolved to first order" warning.
    AutoUncertaintyResolvedToFirstOrder {
        /// Entry point.
        entry_point: String,
    },
    /// The engine's "sensitivity chain skipped" warning.
    SensitivityChainSkipped {
        /// Row index.
        row_index: usize,
        /// The orbit the warning names.
        orbit_id: String,
        /// Obs code.
        obs_code: Option<String>,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "cache update skipped" warning.
    CacheUpdateSkipped {
        /// Obs code.
        obs_code: Option<String>,
        /// The engine's reason.
        reason: String,
    },
    /// The engine's "cache update used cached joint" warning.
    CacheUpdateUsedCachedJoint {
        /// Solved width.
        solved_width: usize,
    },
    /// The engine's "cache update delta exceeds active width" warning.
    CacheUpdateDeltaExceedsActiveWidth {
        /// Active width.
        active_width: usize,
        /// Delta len.
        delta_len: usize,
    },
    /// The engine's "ephemeris overlap substitution" warning.
    EphemerisOverlapSubstitution {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body name.
        body_name: String,
        /// Declared covariance dropped.
        declared_covariance_dropped: bool,
    },
    /// The engine's "ephemeris overlap excluded" warning.
    EphemerisOverlapExcluded {
        /// The orbit the warning names.
        orbit_id: String,
        /// Body name.
        body_name: String,
    },
    /// The engine's "horizon undecidable" warning.
    HorizonUndecidable {
        /// Obs code.
        obs_code: String,
        /// Geocentric radius km.
        geocentric_radius_km: f64,
        /// Site band km.
        site_band_km: (f64, f64),
    },
    /// The engine's "wide hessian publication refused" warning.
    WideHessianPublicationRefused {
        /// The orbit the warning names.
        orbit_id: String,
        /// Active width.
        active_width: usize,
        /// From.
        from_frame: crate::Frame,
        /// To.
        to_frame: crate::Frame,
    },
    /// The engine's "sampled sky row linearization exceeded" warning.
    SampledSkyRowLinearizationExceeded {
        /// The orbit the warning names.
        orbit_id: String,
        /// Zero-based index of the observation (the observer row) the warning names.
        obs_index: usize,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// Largest separation, in radians.
        max_separation_rad: f64,
        /// The bound it exceeded, in radians.
        bound_rad: f64,
    },
    /// The engine's "sampled sky row member non finite" warning.
    SampledSkyRowMemberNonFinite {
        /// The orbit the warning names.
        orbit_id: String,
        /// Zero-based index of the observation (the observer row) the warning names.
        obs_index: usize,
        /// Epoch (request scale).
        epoch: crate::Epoch,
    },
    /// The engine's "sampled aberrated covariance withheld" warning.
    SampledAberratedCovarianceWithheld {
        /// The orbit the warning names.
        orbit_id: String,
        /// Zero-based index of the observation (the observer row) the warning names.
        obs_index: usize,
        /// Epoch (request scale).
        epoch: crate::Epoch,
        /// The engine's reason.
        refusal: CovarianceRefusal,
    },
    /// The engine's "wide hand in covariance withheld" warning.
    WideHandInCovarianceWithheld {
        /// The orbit the warning names.
        orbit_id: String,
        /// The width of the joint handed in.
        handed_in_width: usize,
        /// The width the trajectory solved at.
        trajectory_solved_width: Option<usize>,
        /// Whether the trajectory declares a joint.
        trajectory_declares_joint: bool,
    },
    /// The engine's "auto monte carlo target not met" warning.
    EphemerisAutoMonteCarloTargetNotMet {
        /// The orbit the warning names.
        orbit_id: String,
        /// The count the warning reports.
        n: usize,
        /// The value achieved.
        achieved: f64,
        /// The tolerance the comparison is held to.
        tolerance: f64,
    },
    /// A warning kind this release has no name for; read the message.
    Unrecognized,
}

impl PropagationWarningKind {
    /// The kind's stable snake_case name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::BPCFallbackToIAU { .. } => "bpc_fallback_to_iau",
            Self::EncounterUnderResolved { .. } => "encounter_under_resolved",
            Self::EnrichmentBPCOutOfRange { .. } => "enrichment_bpc_out_of_range",
            Self::EnrichmentBodyNotInCatalog { .. } => "enrichment_body_not_in_catalog",
            Self::EnrichmentDistanceThresholdSkip { .. } => "enrichment_distance_threshold_skip",
            Self::EnrichmentPossibleImpactUnmatched { .. } => {
                "enrichment_possible_impact_unmatched"
            }
            Self::ResolvedKindLengthMismatch { .. } => "resolved_kind_length_mismatch",
            Self::BackwardTriggerNotApplied { .. } => "backward_trigger_not_applied",
            Self::SigmaPointCloudIncomplete { .. } => "sigma_point_cloud_incomplete",
            Self::SigmaPointCloudNonFinite { .. } => "sigma_point_cloud_non_finite",
            Self::CovarianceWithheld { .. } => "covariance_withheld",
            Self::MonteCarloEnsembleIncomplete { .. } => "monte_carlo_ensemble_incomplete",
            Self::MonteCarloEncounterUnseeded { .. } => "monte_carlo_encounter_unseeded",
            Self::EncounterTimingNotSeparable { .. } => "encounter_timing_not_separable",
            Self::EnsembleUnresolvedAtHorizon { .. } => "ensemble_unresolved_at_horizon",
            Self::MixtureComponentCurvatureRefused { .. } => "mixture_component_curvature_refused",
            Self::MixtureComponentBudgetExhausted { .. } => "mixture_component_budget_exhausted",
            Self::CloseApproachZoneOriginUnreachable { .. } => {
                "close_approach_zone_origin_unreachable"
            }
            Self::MonteCarloNoSampledPeriapsis { .. } => "monte_carlo_no_sampled_periapsis",
            Self::MonteCarloCrossingAmbiguous { .. } => "monte_carlo_crossing_ambiguous",
            Self::EnsembleHorizonRefused { .. } => "ensemble_horizon_refused",
            Self::MixtureSplitRefused { .. } => "mixture_split_refused",
            Self::CloseApproachOpenAtHorizon { .. } => "close_approach_open_at_horizon",
            Self::MonteCarloEnsembleBelowFloor { .. } => "monte_carlo_ensemble_below_floor",
            Self::MonteCarloConditionedOnSurvival { .. } => "monte_carlo_conditioned_on_survival",
            Self::MonteCarloConditionedOnPhysicalHistory { .. } => {
                "monte_carlo_conditioned_on_physical_history"
            }
            Self::MonteCarloMembersFailed { .. } => "monte_carlo_members_failed",
            Self::MonteCarloSurvivorsBelowFloor { .. } => "monte_carlo_survivors_below_floor",
            Self::RowPastNominalImpact { .. } => "row_past_nominal_impact",
            Self::PinnedStateWithoutBPC { .. } => "pinned_state_without_bpc",
            Self::RowBeforeNominalEgress { .. } => "row_before_nominal_egress",
            Self::PinnedStateBeforeEgressWithoutBPC { .. } => {
                "pinned_state_before_egress_without_bpc"
            }
            Self::SecondOrderRefusedAtCloseApproach { .. } => {
                "second_order_refused_at_close_approach"
            }
            Self::DenseEncounterMarginalRefusedForeignCache { .. } => {
                "dense_encounter_marginal_refused_foreign_cache"
            }
            Self::DenseEncounterCovarianceUnpublishable { .. } => {
                "dense_encounter_covariance_unpublishable"
            }
            Self::DenseEncounterSkippedNoTrajectory { .. } => {
                "dense_encounter_skipped_no_trajectory"
            }
            Self::StateCovarianceClampedToPositiveSemidefinite { .. } => {
                "state_covariance_clamped_to_positive_semidefinite"
            }
            Self::ParameterJointClampedToPositiveSemidefinite { .. } => {
                "parameter_joint_clamped_to_positive_semidefinite"
            }
            Self::AutoCaptureWithoutLadderZone { .. } => "auto_capture_without_ladder_zone",
            Self::SigmaPointNodesFromEigenFactor { .. } => "sigma_point_nodes_from_eigen_factor",
            Self::MonteCarloMembersFromEigenFactor { .. } => {
                "monte_carlo_members_from_eigen_factor"
            }
            Self::InputRecentredOnFirstMoment { .. } => "input_recentred_on_first_moment",
            Self::ExpansionAssessmentFailed { .. } => "expansion_assessment_failed",
            Self::CaptureTransitionUnconverged { .. } => "capture_transition_unconverged",
            Self::DenseSolveBodyStateUnavailable { .. } => "dense_solve_body_state_unavailable",
            Self::AutoMonteCarloTargetNotMet { .. } => "auto_monte_carlo_target_not_met",
            Self::RowsPastPossibleDestruction { .. } => "rows_past_possible_destruction",
            Self::DestructionProbabilityNotMeasured { .. } => {
                "destruction_probability_not_measured"
            }
            Self::ThrustCovarianceDisagreesWithRecord { .. } => {
                "thrust_covariance_disagrees_with_record"
            }
            Self::AutoUncertaintyResolvedToFirstOrder { .. } => {
                "auto_uncertainty_resolved_to_first_order"
            }
            Self::SensitivityChainSkipped { .. } => "sensitivity_chain_skipped",
            Self::CacheUpdateSkipped { .. } => "cache_update_skipped",
            Self::CacheUpdateUsedCachedJoint { .. } => "cache_update_used_cached_joint",
            Self::CacheUpdateDeltaExceedsActiveWidth { .. } => {
                "cache_update_delta_exceeds_active_width"
            }
            Self::EphemerisOverlapSubstitution { .. } => "ephemeris_overlap_substitution",
            Self::EphemerisOverlapExcluded { .. } => "ephemeris_overlap_excluded",
            Self::HorizonUndecidable { .. } => "horizon_undecidable",
            Self::WideHessianPublicationRefused { .. } => "wide_hessian_publication_refused",
            Self::SampledSkyRowLinearizationExceeded { .. } => {
                "sampled_sky_row_linearization_exceeded"
            }
            Self::SampledSkyRowMemberNonFinite { .. } => "sampled_sky_row_member_non_finite",
            Self::SampledAberratedCovarianceWithheld { .. } => {
                "sampled_aberrated_covariance_withheld"
            }
            Self::WideHandInCovarianceWithheld { .. } => "wide_hand_in_covariance_withheld",
            Self::EphemerisAutoMonteCarloTargetNotMet { .. } => {
                "ephemeris_auto_monte_carlo_target_not_met"
            }
            Self::Unrecognized => "unrecognized",
        }
    }

    /// The orbit the warning names, when it names one.
    pub fn orbit_id(&self) -> Option<&str> {
        match self {
            Self::EncounterUnderResolved { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EnrichmentBPCOutOfRange { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EnrichmentPossibleImpactUnmatched { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::ResolvedKindLengthMismatch { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::BackwardTriggerNotApplied { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SigmaPointCloudIncomplete { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SigmaPointCloudNonFinite { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::CovarianceWithheld { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloEnsembleIncomplete { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloEncounterUnseeded { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EncounterTimingNotSeparable { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EnsembleUnresolvedAtHorizon { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MixtureComponentCurvatureRefused { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MixtureComponentBudgetExhausted { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::CloseApproachZoneOriginUnreachable { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloNoSampledPeriapsis { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloCrossingAmbiguous { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EnsembleHorizonRefused { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MixtureSplitRefused { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::CloseApproachOpenAtHorizon { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloEnsembleBelowFloor { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloConditionedOnSurvival { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloConditionedOnPhysicalHistory { orbit_id, .. } => {
                Some(orbit_id.as_str())
            }
            Self::MonteCarloMembersFailed { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloSurvivorsBelowFloor { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::RowPastNominalImpact { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::PinnedStateWithoutBPC { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::RowBeforeNominalEgress { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::PinnedStateBeforeEgressWithoutBPC { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SecondOrderRefusedAtCloseApproach { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::DenseEncounterMarginalRefusedForeignCache { orbit_id, .. } => {
                Some(orbit_id.as_str())
            }
            Self::DenseEncounterCovarianceUnpublishable { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::DenseEncounterSkippedNoTrajectory { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::StateCovarianceClampedToPositiveSemidefinite { orbit_id, .. } => {
                Some(orbit_id.as_str())
            }
            Self::ParameterJointClampedToPositiveSemidefinite { orbit_id, .. } => {
                Some(orbit_id.as_str())
            }
            Self::AutoCaptureWithoutLadderZone { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SigmaPointNodesFromEigenFactor { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::MonteCarloMembersFromEigenFactor { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::InputRecentredOnFirstMoment { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::ExpansionAssessmentFailed { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::CaptureTransitionUnconverged { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::DenseSolveBodyStateUnavailable { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::AutoMonteCarloTargetNotMet { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::RowsPastPossibleDestruction { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::DestructionProbabilityNotMeasured { orbit_id, .. }
            | Self::ThrustCovarianceDisagreesWithRecord { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SensitivityChainSkipped { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EphemerisOverlapSubstitution { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EphemerisOverlapExcluded { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::WideHessianPublicationRefused { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SampledSkyRowLinearizationExceeded { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SampledSkyRowMemberNonFinite { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::SampledAberratedCovarianceWithheld { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::WideHandInCovarianceWithheld { orbit_id, .. } => Some(orbit_id.as_str()),
            Self::EphemerisAutoMonteCarloTargetNotMet { orbit_id, .. } => Some(orbit_id.as_str()),
            _ => None,
        }
    }

    /// The kind's own fields as flat `(key, value)` pairs in declaration order:
    /// a field that does not apply is absent, never zero. Epochs read as
    /// `<name>_mjd_tdb` reals (MJD TDB); a body as its name; a covariance
    /// refusal as `refusal` plus its own `refusal_*` pairs.
    ///
    /// # Errors
    ///
    /// An epoch whose scale conversion is undefined.
    pub fn fields(&self) -> crate::error::Result<Vec<(&'static str, WarningValue)>> {
        let mut v: Vec<(&'static str, WarningValue)> = Vec::new();
        match self {
            Self::BPCFallbackToIAU {
                body_naif_id,
                frame_id,
                first_epoch,
                last_epoch,
                sample_count,
            } => {
                v.push(("body_naif_id", WarningValue::Int(i64::from(*body_naif_id))));
                v.push(("frame_id", WarningValue::Int(i64::from(*frame_id))));
                v.push((
                    "first_epoch_mjd_tdb",
                    WarningValue::Real(first_epoch.mjd_tdb()?),
                ));
                v.push((
                    "last_epoch_mjd_tdb",
                    WarningValue::Real(last_epoch.mjd_tdb()?),
                ));
                v.push(("sample_count", WarningValue::Count(*sample_count as u64)));
            }
            Self::EncounterUnderResolved {
                orbit_id,
                n_steps,
                worst_error_over_epsilon,
                worst_epoch,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("n_steps", WarningValue::Count(*n_steps as u64)));
                if let Some(r) = worst_error_over_epsilon {
                    v.push(("worst_error_over_epsilon", WarningValue::Real(*r)));
                }
                v.push((
                    "worst_epoch_mjd_tdb",
                    WarningValue::Real(worst_epoch.mjd_tdb()?),
                ));
            }
            Self::EnrichmentBPCOutOfRange {
                body,
                orbit_id,
                event_epoch,
            } => {
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "event_epoch_mjd_tdb",
                    WarningValue::Real(event_epoch.mjd_tdb()?),
                ));
            }
            Self::EnrichmentBodyNotInCatalog { body, n_events } => {
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("n_events", WarningValue::Count(*n_events as u64)));
            }
            Self::EnrichmentDistanceThresholdSkip {
                body,
                n_events,
                threshold_radii,
            } => {
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("n_events", WarningValue::Count(*n_events as u64)));
                v.push(("threshold_radii", WarningValue::Real(*threshold_radii)));
            }
            Self::EnrichmentPossibleImpactUnmatched {
                orbit_id,
                body,
                epoch,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
            }
            Self::ResolvedKindLengthMismatch {
                orbit_id,
                expected_chain_len,
                got_kinds_len,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "expected_chain_len",
                    WarningValue::Count(*expected_chain_len as u64),
                ));
                v.push(("got_kinds_len", WarningValue::Count(*got_kinds_len as u64)));
            }
            Self::BackwardTriggerNotApplied {
                orbit_id,
                event,
                epoch,
                applied_trigger_epoch,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("event", WarningValue::Text(event.name().to_string())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "applied_trigger_epoch_mjd_tdb",
                    WarningValue::Real(applied_trigger_epoch.mjd_tdb()?),
                ));
            }
            Self::SigmaPointCloudIncomplete {
                orbit_id,
                epoch,
                nodes_delivered,
                nodes_expected,
                nodes_impacted,
                nodes_failed,
                failed_node_indices,
                failed_node_reasons,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "nodes_delivered",
                    WarningValue::Count(*nodes_delivered as u64),
                ));
                v.push((
                    "nodes_expected",
                    WarningValue::Count(*nodes_expected as u64),
                ));
                v.push((
                    "nodes_impacted",
                    WarningValue::Count(*nodes_impacted as u64),
                ));
                v.push(("nodes_failed", WarningValue::Count(*nodes_failed as u64)));
                v.push((
                    "failed_node_indices",
                    WarningValue::Counts(failed_node_indices.iter().map(|i| *i as u64).collect()),
                ));
                v.push((
                    "failed_node_reasons",
                    WarningValue::Texts(
                        failed_node_reasons
                            .iter()
                            .map(|m| m.name().to_string())
                            .collect(),
                    ),
                ));
            }
            Self::SigmaPointCloudNonFinite {
                orbit_id,
                epoch,
                nodes_delivered,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "nodes_delivered",
                    WarningValue::Count(*nodes_delivered as u64),
                ));
            }
            Self::CovarianceWithheld { orbit_id, refusal } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                refusal.push_fields(&mut v)?;
            }
            Self::MonteCarloEnsembleIncomplete {
                orbit_id,
                epoch,
                samples_delivered,
                samples_expected,
                samples_impacted,
                samples_failed,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "samples_delivered",
                    WarningValue::Count(*samples_delivered as u64),
                ));
                v.push((
                    "samples_expected",
                    WarningValue::Count(*samples_expected as u64),
                ));
                v.push((
                    "samples_impacted",
                    WarningValue::Count(*samples_impacted as u64),
                ));
                v.push((
                    "samples_failed",
                    WarningValue::Count(*samples_failed as u64),
                ));
            }
            Self::MonteCarloEncounterUnseeded {
                orbit_id,
                body,
                leg_end,
                samples_with_close_approaches,
                samples_with_contacts,
                unresolved,
                failed,
                samples_expected,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("leg_end_mjd_tdb", WarningValue::Real(leg_end.mjd_tdb()?)));
                v.push((
                    "samples_with_close_approaches",
                    WarningValue::Count(*samples_with_close_approaches as u64),
                ));
                v.push((
                    "samples_with_contacts",
                    WarningValue::Count(*samples_with_contacts as u64),
                ));
                v.push(("unresolved", WarningValue::Count(*unresolved as u64)));
                v.push(("failed", WarningValue::Count(*failed as u64)));
                v.push((
                    "samples_expected",
                    WarningValue::Count(*samples_expected as u64),
                ));
            }
            Self::EncounterTimingNotSeparable {
                orbit_id,
                body,
                t_ca,
                sigma_t_days,
                neighbour_t_ca,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("sigma_t_days", WarningValue::Real(*sigma_t_days)));
                v.push((
                    "neighbour_t_ca_mjd_tdb",
                    WarningValue::Real(neighbour_t_ca.mjd_tdb()?),
                ));
            }
            Self::EnsembleUnresolvedAtHorizon {
                orbit_id,
                body,
                t_ca,
                method,
                unresolved,
                failed,
                resolved,
                total,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("method", WarningValue::Text(method.clone())));
                v.push(("unresolved", WarningValue::Count(*unresolved as u64)));
                v.push(("failed", WarningValue::Count(*failed as u64)));
                v.push(("resolved", WarningValue::Count(*resolved as u64)));
                v.push(("total", WarningValue::Count(*total as u64)));
            }
            Self::MixtureComponentCurvatureRefused {
                orbit_id,
                body,
                t_ca,
                refused_leaves,
                refused_weight,
                total_leaves,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push((
                    "refused_leaves",
                    WarningValue::Count(*refused_leaves as u64),
                ));
                v.push(("refused_weight", WarningValue::Real(*refused_weight)));
                v.push(("total_leaves", WarningValue::Count(*total_leaves as u64)));
            }
            Self::MixtureComponentBudgetExhausted {
                orbit_id,
                body,
                t_ca,
                depth,
                split_criterion,
                entropy_split_indicated,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("depth", WarningValue::Count(*depth as u64)));
                v.push(("split_criterion", WarningValue::Real(*split_criterion)));
                v.push((
                    "entropy_split_indicated",
                    WarningValue::Flag(*entropy_split_indicated),
                ));
            }
            Self::CloseApproachZoneOriginUnreachable {
                orbit_id,
                body,
                context,
                reason,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("context", WarningValue::Text(context.clone())));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::MonteCarloNoSampledPeriapsis {
                orbit_id,
                body,
                t_ca,
                nominal_miss_distance_km,
                resolved,
                total,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push((
                    "nominal_miss_distance_km",
                    WarningValue::Real(*nominal_miss_distance_km),
                ));
                v.push(("resolved", WarningValue::Count(*resolved as u64)));
                v.push(("total", WarningValue::Count(*total as u64)));
            }
            Self::MonteCarloCrossingAmbiguous {
                orbit_id,
                body,
                t_ca,
                member_index,
                reason,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("member_index", WarningValue::Count(*member_index as u64)));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::EnsembleHorizonRefused {
                orbit_id,
                body,
                t_ca,
                method,
                reason,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("method", WarningValue::Text(method.clone())));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::MixtureSplitRefused {
                orbit_id,
                body,
                t_ca,
                depth,
                reason,
                note,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("depth", WarningValue::Count(*depth as u64)));
                v.push(("reason", WarningValue::Text(reason.clone())));
                v.push(("note", WarningValue::Text(note.clone())));
            }
            Self::CloseApproachOpenAtHorizon {
                orbit_id,
                body,
                t_entry,
                last_distance_km,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_entry_mjd_tdb", WarningValue::Real(t_entry.mjd_tdb()?)));
                v.push(("last_distance_km", WarningValue::Real(*last_distance_km)));
            }
            Self::MonteCarloEnsembleBelowFloor {
                orbit_id,
                n_samples,
                floor,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("n_samples", WarningValue::Count(*n_samples as u64)));
                v.push(("floor", WarningValue::Count(*floor as u64)));
            }
            Self::MonteCarloConditionedOnSurvival {
                orbit_id,
                epoch,
                samples_survived,
                samples_impacted,
                samples_expected,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "samples_survived",
                    WarningValue::Count(*samples_survived as u64),
                ));
                v.push((
                    "samples_impacted",
                    WarningValue::Count(*samples_impacted as u64),
                ));
                v.push((
                    "samples_expected",
                    WarningValue::Count(*samples_expected as u64),
                ));
            }
            Self::MonteCarloConditionedOnPhysicalHistory {
                orbit_id,
                epoch,
                members_kept,
                members_removed,
                samples_expected,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push(("members_kept", WarningValue::Count(*members_kept as u64)));
                v.push((
                    "members_removed",
                    WarningValue::Count(*members_removed as u64),
                ));
                v.push((
                    "samples_expected",
                    WarningValue::Count(*samples_expected as u64),
                ));
            }
            Self::MonteCarloMembersFailed {
                orbit_id,
                epoch,
                samples_failed,
                failed_member_indices,
                failed_member_reasons,
                samples_impacted,
                samples_expected,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "samples_failed",
                    WarningValue::Count(*samples_failed as u64),
                ));
                v.push((
                    "failed_member_indices",
                    WarningValue::Counts(failed_member_indices.iter().map(|i| *i as u64).collect()),
                ));
                v.push((
                    "failed_member_reasons",
                    WarningValue::Texts(
                        failed_member_reasons
                            .iter()
                            .map(|m| m.name().to_string())
                            .collect(),
                    ),
                ));
                v.push((
                    "samples_impacted",
                    WarningValue::Count(*samples_impacted as u64),
                ));
                v.push((
                    "samples_expected",
                    WarningValue::Count(*samples_expected as u64),
                ));
            }
            Self::MonteCarloSurvivorsBelowFloor {
                orbit_id,
                epoch,
                samples_survived,
                samples_impacted,
                floor,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "samples_survived",
                    WarningValue::Count(*samples_survived as u64),
                ));
                v.push((
                    "samples_impacted",
                    WarningValue::Count(*samples_impacted as u64),
                ));
                v.push(("floor", WarningValue::Count(*floor as u64)));
            }
            Self::RowPastNominalImpact {
                orbit_id,
                epoch,
                impact_epoch,
                body,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "impact_epoch_mjd_tdb",
                    WarningValue::Real(impact_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
            }
            Self::PinnedStateWithoutBPC {
                orbit_id,
                epoch,
                impact_epoch,
                body,
                bpc_loaded,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "impact_epoch_mjd_tdb",
                    WarningValue::Real(impact_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("bpc_loaded", WarningValue::Flag(*bpc_loaded)));
            }
            Self::RowBeforeNominalEgress {
                orbit_id,
                epoch,
                egress_epoch,
                body,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "egress_epoch_mjd_tdb",
                    WarningValue::Real(egress_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
            }
            Self::PinnedStateBeforeEgressWithoutBPC {
                orbit_id,
                epoch,
                egress_epoch,
                body,
                bpc_loaded,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "egress_epoch_mjd_tdb",
                    WarningValue::Real(egress_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("bpc_loaded", WarningValue::Flag(*bpc_loaded)));
            }
            Self::SecondOrderRefusedAtCloseApproach {
                orbit_id,
                body,
                t_ca,
                reason,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("t_ca_mjd_tdb", WarningValue::Real(t_ca.mjd_tdb()?)));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::DenseEncounterMarginalRefusedForeignCache {
                orbit_id,
                cache_owner_orbit_id,
                n_nodes,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "cache_owner_orbit_id",
                    WarningValue::Text(cache_owner_orbit_id.clone()),
                ));
                v.push(("n_nodes", WarningValue::Count(*n_nodes as u64)));
            }
            Self::DenseEncounterCovarianceUnpublishable {
                orbit_id,
                epoch,
                reason,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::DenseEncounterSkippedNoTrajectory {
                orbit_id,
                n_close_approaches,
                n_encounter_spans,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "n_close_approaches",
                    WarningValue::Count(*n_close_approaches as u64),
                ));
                v.push((
                    "n_encounter_spans",
                    WarningValue::Count(*n_encounter_spans as u64),
                ));
            }
            Self::StateCovarianceClampedToPositiveSemidefinite {
                orbit_id,
                min_correlation_eigenvalue,
                clamped_count,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "min_correlation_eigenvalue",
                    WarningValue::Real(*min_correlation_eigenvalue),
                ));
                v.push(("clamped_count", WarningValue::Count(*clamped_count as u64)));
            }
            Self::ParameterJointClampedToPositiveSemidefinite {
                orbit_id,
                min_correlation_eigenvalue,
                clamped_count,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "min_correlation_eigenvalue",
                    WarningValue::Real(*min_correlation_eigenvalue),
                ));
                v.push(("clamped_count", WarningValue::Count(*clamped_count as u64)));
            }
            Self::AutoCaptureWithoutLadderZone {
                orbit_id,
                body,
                segment_start,
                segment_end,
                n_suppressed_close_approaches,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push((
                    "segment_start_mjd_tdb",
                    WarningValue::Real(segment_start.mjd_tdb()?),
                ));
                v.push((
                    "segment_end_mjd_tdb",
                    WarningValue::Real(segment_end.mjd_tdb()?),
                ));
                v.push((
                    "n_suppressed_close_approaches",
                    WarningValue::Count(*n_suppressed_close_approaches as u64),
                ));
            }
            Self::SigmaPointNodesFromEigenFactor {
                orbit_id,
                estimated_axes,
                numerical_rank,
                min_correlation_eigenvalue,
                clamped_count,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "estimated_axes",
                    WarningValue::Count(*estimated_axes as u64),
                ));
                v.push((
                    "numerical_rank",
                    WarningValue::Count(*numerical_rank as u64),
                ));
                v.push((
                    "min_correlation_eigenvalue",
                    WarningValue::Real(*min_correlation_eigenvalue),
                ));
                v.push(("clamped_count", WarningValue::Count(*clamped_count as u64)));
            }
            Self::MonteCarloMembersFromEigenFactor {
                orbit_id,
                estimated_axes,
                min_correlation_eigenvalue,
                clamped_count,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "estimated_axes",
                    WarningValue::Count(*estimated_axes as u64),
                ));
                v.push((
                    "min_correlation_eigenvalue",
                    WarningValue::Real(*min_correlation_eigenvalue),
                ));
                v.push(("clamped_count", WarningValue::Count(*clamped_count as u64)));
            }
            Self::InputRecentredOnFirstMoment {
                orbit_id,
                kind,
                shift,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("kind", WarningValue::Text(kind.name().to_string())));
                v.push(("shift", WarningValue::Reals(shift.clone())));
            }
            Self::ExpansionAssessmentFailed { orbit_id, reason } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::CaptureTransitionUnconverged {
                orbit_id,
                body,
                epoch,
                exit,
                residual,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push(("exit", WarningValue::Text(exit.name().to_string())));
                v.push(("residual", WarningValue::Real(*residual)));
            }
            Self::DenseSolveBodyStateUnavailable {
                orbit_id,
                body,
                kind,
                epoch,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("kind", WarningValue::Text(kind.name().to_string())));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
            }
            Self::AutoMonteCarloTargetNotMet {
                orbit_id,
                n,
                achieved,
                tolerance,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("n", WarningValue::Count(*n as u64)));
                v.push(("achieved", WarningValue::Real(*achieved)));
                v.push(("tolerance", WarningValue::Real(*tolerance)));
            }
            Self::RowsPastPossibleDestruction {
                orbit_id,
                encounter_epoch,
                body,
                destruction_probability,
                destruction_probability_upper,
                onset_epoch,
                n_rows,
                n_perigees,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "encounter_epoch_mjd_tdb",
                    WarningValue::Real(encounter_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push((
                    "destruction_probability",
                    WarningValue::Real(*destruction_probability),
                ));
                v.push((
                    "destruction_probability_upper",
                    WarningValue::Real(*destruction_probability_upper),
                ));
                v.push((
                    "onset_epoch_mjd_tdb",
                    WarningValue::Real(onset_epoch.mjd_tdb()?),
                ));
                v.push(("n_rows", WarningValue::Count(*n_rows as u64)));
                v.push(("n_perigees", WarningValue::Count(*n_perigees as u64)));
            }
            Self::DestructionProbabilityNotMeasured {
                orbit_id,
                encounter_epoch,
                body,
                method,
                n_rows,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "encounter_epoch_mjd_tdb",
                    WarningValue::Real(encounter_epoch.mjd_tdb()?),
                ));
                v.push(("body", WarningValue::Text(body.to_string())));
                v.push(("method", WarningValue::Text(method.name().to_string())));
                v.push(("n_rows", WarningValue::Count(*n_rows as u64)));
            }
            Self::ThrustCovarianceDisagreesWithRecord {
                orbit_id,
                segment,
                sigma,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("segment", WarningValue::Count(*segment as u64)));
                v.push(("sigma", WarningValue::Real(*sigma)));
            }
            Self::AutoUncertaintyResolvedToFirstOrder { entry_point } => {
                v.push(("entry_point", WarningValue::Text(entry_point.clone())));
            }
            Self::SensitivityChainSkipped {
                row_index,
                orbit_id,
                obs_code,
                reason,
            } => {
                v.push(("row_index", WarningValue::Count(*row_index as u64)));
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                if let Some(s) = obs_code {
                    v.push(("obs_code", WarningValue::Text(s.clone())));
                }
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::CacheUpdateSkipped { obs_code, reason } => {
                if let Some(s) = obs_code {
                    v.push(("obs_code", WarningValue::Text(s.clone())));
                }
                v.push(("reason", WarningValue::Text(reason.clone())));
            }
            Self::CacheUpdateUsedCachedJoint { solved_width } => {
                v.push(("solved_width", WarningValue::Count(*solved_width as u64)));
            }
            Self::CacheUpdateDeltaExceedsActiveWidth {
                active_width,
                delta_len,
            } => {
                v.push(("active_width", WarningValue::Count(*active_width as u64)));
                v.push(("delta_len", WarningValue::Count(*delta_len as u64)));
            }
            Self::EphemerisOverlapSubstitution {
                orbit_id,
                body_name,
                declared_covariance_dropped,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body_name", WarningValue::Text(body_name.clone())));
                v.push((
                    "declared_covariance_dropped",
                    WarningValue::Flag(*declared_covariance_dropped),
                ));
            }
            Self::EphemerisOverlapExcluded {
                orbit_id,
                body_name,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("body_name", WarningValue::Text(body_name.clone())));
            }
            Self::HorizonUndecidable {
                obs_code,
                geocentric_radius_km,
                site_band_km,
            } => {
                v.push(("obs_code", WarningValue::Text(obs_code.clone())));
                v.push((
                    "geocentric_radius_km",
                    WarningValue::Real(*geocentric_radius_km),
                ));
                v.push(("site_band_km_lo", WarningValue::Real(site_band_km.0)));
                v.push(("site_band_km_hi", WarningValue::Real(site_band_km.1)));
            }
            Self::WideHessianPublicationRefused {
                orbit_id,
                active_width,
                from_frame,
                to_frame,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("active_width", WarningValue::Count(*active_width as u64)));
                v.push(("from_frame", WarningValue::Text(from_frame.to_string())));
                v.push(("to_frame", WarningValue::Text(to_frame.to_string())));
            }
            Self::SampledSkyRowLinearizationExceeded {
                orbit_id,
                obs_index,
                epoch,
                max_separation_rad,
                bound_rad,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("obs_index", WarningValue::Count(*obs_index as u64)));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                v.push((
                    "max_separation_rad",
                    WarningValue::Real(*max_separation_rad),
                ));
                v.push(("bound_rad", WarningValue::Real(*bound_rad)));
            }
            Self::SampledSkyRowMemberNonFinite {
                orbit_id,
                obs_index,
                epoch,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("obs_index", WarningValue::Count(*obs_index as u64)));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
            }
            Self::SampledAberratedCovarianceWithheld {
                orbit_id,
                obs_index,
                epoch,
                refusal,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("obs_index", WarningValue::Count(*obs_index as u64)));
                v.push(("epoch_mjd_tdb", WarningValue::Real(epoch.mjd_tdb()?)));
                refusal.push_fields(&mut v)?;
            }
            Self::WideHandInCovarianceWithheld {
                orbit_id,
                handed_in_width,
                trajectory_solved_width,
                trajectory_declares_joint,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push((
                    "handed_in_width",
                    WarningValue::Count(*handed_in_width as u64),
                ));
                if let Some(c) = trajectory_solved_width {
                    v.push(("trajectory_solved_width", WarningValue::Count(*c as u64)));
                }
                v.push((
                    "trajectory_declares_joint",
                    WarningValue::Flag(*trajectory_declares_joint),
                ));
            }
            Self::EphemerisAutoMonteCarloTargetNotMet {
                orbit_id,
                n,
                achieved,
                tolerance,
            } => {
                v.push(("orbit_id", WarningValue::Text(orbit_id.clone())));
                v.push(("n", WarningValue::Count(*n as u64)));
                v.push(("achieved", WarningValue::Real(*achieved)));
                v.push(("tolerance", WarningValue::Real(*tolerance)));
            }
            Self::Unrecognized => {}
        }
        Ok(v)
    }
}

impl PropagationWarning {
    /// Read one typed warning record from the C ABI.
    pub(crate) fn from_ffi(
        w: &empyrean_sys::EmpyreanPropagationWarning,
        request: crate::TimeScale,
    ) -> crate::error::Result<Self> {
        use empyrean_sys as sys;
        let message = ffi_opt_string(w.message).ok_or_else(|| {
            crate::error::Error::invalid_input("C ABI returned a warning without a message")
        })?;
        let kind = match w.code as u32 {
            sys::EMPYREAN_PROPAGATION_WARNING_BPC_FALLBACK_TO_IAU => {
                PropagationWarningKind::BPCFallbackToIAU {
                    body_naif_id: ffi_naif(w.body, "body_naif_id")?,
                    frame_id: ffi_frame_id(w.frame, "frame_id")?,
                    first_epoch: ffi_epoch(w.epoch, request, "first_epoch")?,
                    last_epoch: ffi_epoch(w.other_epoch, request, "last_epoch")?,
                    sample_count: ffi_req_count(w.count, "sample_count")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_UNDER_RESOLVED => {
                PropagationWarningKind::EncounterUnderResolved {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    n_steps: ffi_req_count(w.count, "n_steps")?,
                    worst_error_over_epsilon: (!w.value.is_nan()).then_some(w.value),
                    worst_epoch: ffi_epoch(w.epoch, request, "worst_epoch")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BPC_OUT_OF_RANGE => {
                PropagationWarningKind::EnrichmentBPCOutOfRange {
                    body: ffi_origin(w.body, "body")?,
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    event_epoch: ffi_epoch(w.epoch, request, "event_epoch")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BODY_NOT_IN_CATALOG => {
                PropagationWarningKind::EnrichmentBodyNotInCatalog {
                    body: ffi_origin(w.body, "body")?,
                    n_events: ffi_req_count(w.count, "n_events")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_DISTANCE_THRESHOLD_SKIP => {
                PropagationWarningKind::EnrichmentDistanceThresholdSkip {
                    body: ffi_origin(w.body, "body")?,
                    n_events: ffi_req_count(w.count, "n_events")?,
                    threshold_radii: w.value,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_POSSIBLE_IMPACT_UNMATCHED => {
                PropagationWarningKind::EnrichmentPossibleImpactUnmatched {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_RESOLVED_KIND_LENGTH_MISMATCH => {
                PropagationWarningKind::ResolvedKindLengthMismatch {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    expected_chain_len: ffi_req_count(w.count, "expected_chain_len")?,
                    got_kinds_len: ffi_req_count(w.other_count, "got_kinds_len")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_BACKWARD_TRIGGER_NOT_APPLIED => {
                PropagationWarningKind::BackwardTriggerNotApplied {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    event: StopEvent::from_code(w.event)?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    applied_trigger_epoch: ffi_epoch(
                        w.other_epoch,
                        request,
                        "applied_trigger_epoch",
                    )?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_INCOMPLETE => {
                PropagationWarningKind::SigmaPointCloudIncomplete {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    nodes_delivered: ffi_req_count(w.count, "nodes_delivered")?,
                    nodes_expected: ffi_req_count(w.other_count, "nodes_expected")?,
                    nodes_impacted: ffi_req_count(w.third_count, "nodes_impacted")?,
                    nodes_failed: ffi_req_count(w.fourth_count, "nodes_failed")?,
                    failed_node_indices: ffi_indices(w.member_indices, w.num_member_indices)?,
                    failed_node_reasons: ffi_member_failures(
                        w.member_failures,
                        w.num_member_failures,
                    )?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_NON_FINITE => {
                PropagationWarningKind::SigmaPointCloudNonFinite {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    nodes_delivered: ffi_req_count(w.count, "nodes_delivered")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_COVARIANCE_WITHHELD => {
                PropagationWarningKind::CovarianceWithheld {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    refusal: CovarianceRefusal::from_ffi(&w.refusal, request)?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_INCOMPLETE => {
                PropagationWarningKind::MonteCarloEnsembleIncomplete {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    samples_delivered: ffi_req_count(w.count, "samples_delivered")?,
                    samples_expected: ffi_req_count(w.other_count, "samples_expected")?,
                    samples_impacted: ffi_req_count(w.third_count, "samples_impacted")?,
                    samples_failed: ffi_req_count(w.fourth_count, "samples_failed")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENCOUNTER_UNSEEDED => {
                PropagationWarningKind::MonteCarloEncounterUnseeded {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    leg_end: ffi_epoch(w.epoch, request, "leg_end")?,
                    samples_with_close_approaches: ffi_req_count(
                        w.count,
                        "samples_with_close_approaches",
                    )?,
                    samples_with_contacts: ffi_req_count(w.other_count, "samples_with_contacts")?,
                    unresolved: ffi_req_count(w.third_count, "unresolved")?,
                    failed: ffi_req_count(w.fourth_count, "failed")?,
                    samples_expected: ffi_req_count(w.fifth_count, "samples_expected")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_TIMING_NOT_SEPARABLE => {
                PropagationWarningKind::EncounterTimingNotSeparable {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    sigma_t_days: w.value,
                    neighbour_t_ca: ffi_epoch(w.other_epoch, request, "neighbour_t_ca")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_UNRESOLVED_AT_HORIZON => {
                PropagationWarningKind::EnsembleUnresolvedAtHorizon {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    method: ffi_req_string(w.label, "method")?,
                    unresolved: ffi_req_count(w.count, "unresolved")?,
                    failed: ffi_req_count(w.other_count, "failed")?,
                    resolved: ffi_req_count(w.third_count, "resolved")?,
                    total: ffi_req_count(w.fourth_count, "total")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_CURVATURE_REFUSED => {
                PropagationWarningKind::MixtureComponentCurvatureRefused {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    refused_leaves: ffi_req_count(w.count, "refused_leaves")?,
                    refused_weight: w.value,
                    total_leaves: ffi_req_count(w.other_count, "total_leaves")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_BUDGET_EXHAUSTED => {
                PropagationWarningKind::MixtureComponentBudgetExhausted {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    depth: ffi_req_count(w.count, "depth")?,
                    split_criterion: w.value,
                    entropy_split_indicated: ffi_flag(w.flag, "entropy_split_indicated")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_ZONE_ORIGIN_UNREACHABLE => {
                PropagationWarningKind::CloseApproachZoneOriginUnreachable {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    context: ffi_req_string(w.label, "context")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_NO_SAMPLED_PERIAPSIS => {
                PropagationWarningKind::MonteCarloNoSampledPeriapsis {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    nominal_miss_distance_km: w.value,
                    resolved: ffi_req_count(w.count, "resolved")?,
                    total: ffi_req_count(w.other_count, "total")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CROSSING_AMBIGUOUS => {
                PropagationWarningKind::MonteCarloCrossingAmbiguous {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    member_index: ffi_req_count(w.index, "member_index")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_HORIZON_REFUSED => {
                PropagationWarningKind::EnsembleHorizonRefused {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    method: ffi_req_string(w.label, "method")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_SPLIT_REFUSED => {
                PropagationWarningKind::MixtureSplitRefused {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    depth: ffi_req_count(w.count, "depth")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                    note: ffi_req_string(w.label, "note")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_OPEN_AT_HORIZON => {
                PropagationWarningKind::CloseApproachOpenAtHorizon {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_entry: ffi_epoch(w.epoch, request, "t_entry")?,
                    last_distance_km: w.value,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR => {
                PropagationWarningKind::MonteCarloEnsembleBelowFloor {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    n_samples: ffi_req_count(w.count, "n_samples")?,
                    floor: ffi_req_count(w.other_count, "floor")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL => {
                PropagationWarningKind::MonteCarloConditionedOnSurvival {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    samples_survived: ffi_req_count(w.count, "samples_survived")?,
                    samples_impacted: ffi_req_count(w.other_count, "samples_impacted")?,
                    samples_expected: ffi_req_count(w.third_count, "samples_expected")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY => {
                PropagationWarningKind::MonteCarloConditionedOnPhysicalHistory {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    members_kept: ffi_req_count(w.count, "members_kept")?,
                    members_removed: ffi_req_count(w.other_count, "members_removed")?,
                    samples_expected: ffi_req_count(w.third_count, "samples_expected")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FAILED => {
                PropagationWarningKind::MonteCarloMembersFailed {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    samples_failed: ffi_req_count(w.count, "samples_failed")?,
                    failed_member_indices: ffi_indices(w.member_indices, w.num_member_indices)?,
                    failed_member_reasons: ffi_member_failures(
                        w.member_failures,
                        w.num_member_failures,
                    )?,
                    samples_impacted: ffi_req_count(w.other_count, "samples_impacted")?,
                    samples_expected: ffi_req_count(w.third_count, "samples_expected")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_SURVIVORS_BELOW_FLOOR => {
                PropagationWarningKind::MonteCarloSurvivorsBelowFloor {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    samples_survived: ffi_req_count(w.count, "samples_survived")?,
                    samples_impacted: ffi_req_count(w.other_count, "samples_impacted")?,
                    floor: ffi_req_count(w.third_count, "floor")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ROW_PAST_NOMINAL_IMPACT => {
                PropagationWarningKind::RowPastNominalImpact {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    impact_epoch: ffi_epoch(w.other_epoch, request, "impact_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_WITHOUT_BPC => {
                PropagationWarningKind::PinnedStateWithoutBPC {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    impact_epoch: ffi_epoch(w.other_epoch, request, "impact_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                    bpc_loaded: ffi_flag(w.flag, "bpc_loaded")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ROW_BEFORE_NOMINAL_EGRESS => {
                PropagationWarningKind::RowBeforeNominalEgress {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    egress_epoch: ffi_epoch(w.other_epoch, request, "egress_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC => {
                PropagationWarningKind::PinnedStateBeforeEgressWithoutBPC {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    egress_epoch: ffi_epoch(w.other_epoch, request, "egress_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                    bpc_loaded: ffi_flag(w.flag, "bpc_loaded")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_SECOND_ORDER_REFUSED_AT_CLOSE_APPROACH => {
                PropagationWarningKind::SecondOrderRefusedAtCloseApproach {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    t_ca: ffi_epoch(w.epoch, request, "t_ca")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_MARGINAL_REFUSED_FOREIGN_CACHE => {
                PropagationWarningKind::DenseEncounterMarginalRefusedForeignCache {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    cache_owner_orbit_id: ffi_req_string(w.other_orbit_id, "cache_owner_orbit_id")?,
                    n_nodes: ffi_req_count(w.count, "n_nodes")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_COVARIANCE_UNPUBLISHABLE => {
                PropagationWarningKind::DenseEncounterCovarianceUnpublishable {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_SKIPPED_NO_TRAJECTORY => {
                PropagationWarningKind::DenseEncounterSkippedNoTrajectory {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    n_close_approaches: ffi_req_count(w.count, "n_close_approaches")?,
                    n_encounter_spans: ffi_req_count(w.other_count, "n_encounter_spans")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_STATE_COVARIANCE_CLAMPED_TO_POSITIVE_SEMIDEFINITE => {
                PropagationWarningKind::StateCovarianceClampedToPositiveSemidefinite {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    min_correlation_eigenvalue: w.value,
                    clamped_count: ffi_req_count(w.count, "clamped_count")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_PARAMETER_JOINT_CLAMPED_TO_POSITIVE_SEMIDEFINITE => {
                PropagationWarningKind::ParameterJointClampedToPositiveSemidefinite {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    min_correlation_eigenvalue: w.value,
                    clamped_count: ffi_req_count(w.count, "clamped_count")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_AUTO_CAPTURE_WITHOUT_LADDER_ZONE => {
                PropagationWarningKind::AutoCaptureWithoutLadderZone {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    segment_start: ffi_epoch(w.epoch, request, "segment_start")?,
                    segment_end: ffi_epoch(w.other_epoch, request, "segment_end")?,
                    n_suppressed_close_approaches: ffi_req_count(
                        w.count,
                        "n_suppressed_close_approaches",
                    )?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_NODES_FROM_EIGEN_FACTOR => {
                PropagationWarningKind::SigmaPointNodesFromEigenFactor {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    estimated_axes: ffi_req_count(w.count, "estimated_axes")?,
                    numerical_rank: ffi_req_count(w.other_count, "numerical_rank")?,
                    min_correlation_eigenvalue: w.value,
                    clamped_count: ffi_req_count(w.third_count, "clamped_count")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR => {
                PropagationWarningKind::MonteCarloMembersFromEigenFactor {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    estimated_axes: ffi_req_count(w.count, "estimated_axes")?,
                    min_correlation_eigenvalue: w.value,
                    clamped_count: ffi_req_count(w.other_count, "clamped_count")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_INPUT_RECENTRED_ON_FIRST_MOMENT => {
                PropagationWarningKind::InputRecentredOnFirstMoment {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    kind: ffi_covariance_kind(w.kind)?,
                    shift: ffi_f64s(w.values, w.num_values),
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_EXPANSION_ASSESSMENT_FAILED => {
                PropagationWarningKind::ExpansionAssessmentFailed {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    reason: ffi_req_string(w.detail, "reason")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_CAPTURE_TRANSITION_UNCONVERGED => {
                PropagationWarningKind::CaptureTransitionUnconverged {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    exit: BisectionExit::from_code(w.kind)?,
                    residual: w.value,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_DENSE_SOLVE_BODY_STATE_UNAVAILABLE => {
                PropagationWarningKind::DenseSolveBodyStateUnavailable {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body: ffi_origin(w.body, "body")?,
                    kind: DenseSolveKind::from_code(w.kind)?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET => {
                PropagationWarningKind::AutoMonteCarloTargetNotMet {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    n: ffi_req_count(w.count, "n")?,
                    achieved: w.value,
                    tolerance: w.other_value,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION => {
                PropagationWarningKind::RowsPastPossibleDestruction {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    encounter_epoch: ffi_epoch(w.epoch, request, "encounter_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                    destruction_probability: w.value,
                    destruction_probability_upper: w.other_value,
                    onset_epoch: ffi_epoch(w.other_epoch, request, "onset_epoch")?,
                    n_rows: ffi_req_count(w.count, "n_rows")?,
                    n_perigees: ffi_req_count(w.other_count, "n_perigees")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED => {
                PropagationWarningKind::DestructionProbabilityNotMeasured {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    encounter_epoch: ffi_epoch(w.epoch, request, "encounter_epoch")?,
                    body: ffi_origin(w.body, "body")?,
                    method: ffi_covariance_kind(w.kind)?,
                    n_rows: ffi_req_count(w.count, "n_rows")?,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_THRUST_COVARIANCE_DISAGREES_WITH_RECORD => {
                PropagationWarningKind::ThrustCovarianceDisagreesWithRecord {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    segment: ffi_req_count(w.index, "segment")?,
                    sigma: w.value,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER => {
                PropagationWarningKind::AutoUncertaintyResolvedToFirstOrder {
                    entry_point: ffi_req_string(w.label, "entry_point")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_SENSITIVITY_CHAIN_SKIPPED => {
                PropagationWarningKind::SensitivityChainSkipped {
                    row_index: ffi_req_count(w.index, "row_index")?,
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    obs_code: ffi_opt_string(w.obs_code),
                    reason: ffi_req_string(w.label, "reason")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_SKIPPED => {
                PropagationWarningKind::CacheUpdateSkipped {
                    obs_code: ffi_opt_string(w.obs_code),
                    reason: ffi_req_string(w.label, "reason")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_USED_CACHED_JOINT => {
                PropagationWarningKind::CacheUpdateUsedCachedJoint {
                    solved_width: ffi_req_count(w.count, "solved_width")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_DELTA_EXCEEDS_ACTIVE_WIDTH => {
                PropagationWarningKind::CacheUpdateDeltaExceedsActiveWidth {
                    active_width: ffi_req_count(w.count, "active_width")?,
                    delta_len: ffi_req_count(w.other_count, "delta_len")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_OVERLAP_SUBSTITUTION => {
                PropagationWarningKind::EphemerisOverlapSubstitution {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body_name: ffi_req_string(w.body_name, "body_name")?,
                    declared_covariance_dropped: ffi_flag(w.flag, "declared_covariance_dropped")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_OVERLAP_EXCLUDED => {
                PropagationWarningKind::EphemerisOverlapExcluded {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    body_name: ffi_req_string(w.body_name, "body_name")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_HORIZON_UNDECIDABLE => {
                PropagationWarningKind::HorizonUndecidable {
                    obs_code: ffi_req_string(w.obs_code, "obs_code")?,
                    geocentric_radius_km: w.value,
                    site_band_km: (w.other_value, w.third_value),
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_WIDE_HESSIAN_PUBLICATION_REFUSED => {
                PropagationWarningKind::WideHessianPublicationRefused {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    active_width: ffi_req_count(w.count, "active_width")?,
                    from_frame: ffi_frame(w.frame, "from_frame")?,
                    to_frame: ffi_frame(w.to_frame, "to_frame")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_LINEARIZATION_EXCEEDED => {
                PropagationWarningKind::SampledSkyRowLinearizationExceeded {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    obs_index: ffi_req_count(w.index, "obs_index")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    max_separation_rad: w.value,
                    bound_rad: w.other_value,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_MEMBER_NON_FINITE => {
                PropagationWarningKind::SampledSkyRowMemberNonFinite {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    obs_index: ffi_req_count(w.index, "obs_index")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_ABERRATED_COVARIANCE_WITHHELD => {
                PropagationWarningKind::SampledAberratedCovarianceWithheld {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    obs_index: ffi_req_count(w.index, "obs_index")?,
                    epoch: ffi_epoch(w.epoch, request, "epoch")?,
                    refusal: CovarianceRefusal::from_ffi(&w.refusal, request)?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_WIDE_HAND_IN_COVARIANCE_WITHHELD => {
                PropagationWarningKind::WideHandInCovarianceWithheld {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    handed_in_width: ffi_req_count(w.count, "handed_in_width")?,
                    trajectory_solved_width: ffi_opt_count(
                        w.other_count,
                        "trajectory_solved_width",
                    )?,
                    trajectory_declares_joint: ffi_flag(w.flag, "trajectory_declares_joint")?,
                }
            }
            sys::EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET => {
                PropagationWarningKind::EphemerisAutoMonteCarloTargetNotMet {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit_id")?,
                    n: ffi_req_count(w.count, "n")?,
                    achieved: w.value,
                    tolerance: w.other_value,
                }
            }
            sys::EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED => PropagationWarningKind::Unrecognized,
            other => {
                return Err(crate::error::Error::invalid_input(format!(
                    "C ABI returned unknown propagation warning code: {other}"
                )));
            }
        };
        Ok(PropagationWarning { kind, message })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empyrean_sys as sys;
    use std::ffi::CString;

    fn blank() -> sys::EmpyreanPropagationWarning {
        Default::default()
    }

    fn set_str(keep: &mut Vec<CString>, slot: &mut *mut c_char, s: &str) {
        let c = CString::new(s).unwrap();
        *slot = c.as_ptr() as *mut c_char;
        keep.push(c);
    }

    /// A code outside the table is refused by name, never read as a kind.
    #[test]
    fn an_unknown_code_is_refused() {
        let mut keep = Vec::new();
        let mut w = blank();
        w.code = 9999;
        set_str(&mut keep, &mut w.message, "m");
        let e = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).unwrap_err();
        assert!(e.to_string().contains("9999"), "{e}");
    }

    /// An engine kind this build has no code for arrives, with its message.
    #[test]
    fn the_unrecognized_code_keeps_its_message() {
        let mut keep = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED as i32;
        set_str(&mut keep, &mut w.message, "a newer engine says this");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).unwrap();
        assert_eq!(r.kind, PropagationWarningKind::Unrecognized);
        assert_eq!(r.message, "a newer engine says this");
        assert_eq!(r.to_string(), "a newer engine says this");
    }

    /// A required field the engine left not applicable is an error, never a
    /// zero.
    #[test]
    fn a_missing_required_field_is_refused() {
        let mut keep = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR as i32;
        set_str(&mut keep, &mut w.message, "m");
        set_str(&mut keep, &mut w.orbit_id, "a");
        w.count = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        w.other_count = 100;
        let e = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).unwrap_err();
        assert!(e.to_string().contains("n_samples"), "{e}");
    }

    /// Every refusal the engine can name reads back with its fields.
    #[test]
    fn the_covariance_refusal_reads_its_fields() {
        let mut keep = Vec::new();
        let r = sys::EmpyreanCovarianceRefusal {
            code: sys::EMPYREAN_COVARIANCE_REFUSAL_MIXTURE_NO_SURVIVING_COMPONENT as i32,
            epoch: 60001.5,
            n_components_total: 9,
            n_failed: 2,
            n_curvature_refused: 3,
            n_sky_linearization_refused: 4,
            ..Default::default()
        };
        let got = CovarianceRefusal::from_ffi(&r, crate::TimeScale::TDB).unwrap();
        assert_eq!(
            got,
            CovarianceRefusal::MixtureNoSurvivingComponent {
                epoch: crate::Epoch::from_mjd_tdb(60001.5),
                n_components_total: 9,
                n_failed: 2,
                n_curvature_refused: 3,
                n_sky_linearization_refused: 4,
            }
        );
        let eps: Vec<f64> = vec![60000.5, 60001.5];
        let mut r = sys::EmpyreanCovarianceRefusal {
            code: sys::EMPYREAN_COVARIANCE_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE as i32,
            epochs: eps.as_ptr() as *mut f64,
            num_epochs: 2,
            ..Default::default()
        };
        set_str(&mut keep, &mut r.detail, "no run");
        let got = CovarianceRefusal::from_ffi(&r, crate::TimeScale::TDB).unwrap();
        assert_eq!(
            got,
            CovarianceRefusal::AutoMonteCarloUnavailable {
                epochs: vec![
                    crate::Epoch::from_mjd_tdb(60000.5),
                    crate::Epoch::from_mjd_tdb(60001.5)
                ],
                why: "no run".to_string(),
            }
        );
        let r = sys::EmpyreanCovarianceRefusal {
            code: 4242,
            ..Default::default()
        };
        assert!(CovarianceRefusal::from_ffi(&r, crate::TimeScale::TDB).is_err());
    }

    #[test]
    fn reads_bpc_fallback_to_iau() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_BPC_FALLBACK_TO_IAU as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.body = 399;
        w.frame = 2;
        w.epoch = 60002.25;
        w.other_epoch = 60003.25;
        w.count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::BPCFallbackToIAU {
                body_naif_id: 399,
                frame_id: 2,
                first_epoch: crate::Epoch::from_mjd_tdb(60002.25),
                last_epoch: crate::Epoch::from_mjd_tdb(60003.25),
                sample_count: 15
            }
        );
        assert_eq!(r.kind.name(), "bpc_fallback_to_iau");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_encounter_under_resolved() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_UNDER_RESOLVED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.value = 2.5;
        w.epoch = 60003.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EncounterUnderResolved {
                orbit_id: "s_orbit_id".to_string(),
                n_steps: 12,
                worst_error_over_epsilon: Some(2.5),
                worst_epoch: crate::Epoch::from_mjd_tdb(60003.25)
            }
        );
        assert_eq!(r.kind.name(), "encounter_under_resolved");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_enrichment_bpc_out_of_range() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BPC_OUT_OF_RANGE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.body = 399;
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60002.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnrichmentBPCOutOfRange {
                body: crate::Origin::Earth,
                orbit_id: "s_orbit_id".to_string(),
                event_epoch: crate::Epoch::from_mjd_tdb(60002.25)
            }
        );
        assert_eq!(r.kind.name(), "enrichment_bpc_out_of_range");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_enrichment_body_not_in_catalog() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BODY_NOT_IN_CATALOG as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.body = 399;
        w.count = 12;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnrichmentBodyNotInCatalog {
                body: crate::Origin::Earth,
                n_events: 12
            }
        );
        assert_eq!(r.kind.name(), "enrichment_body_not_in_catalog");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_enrichment_distance_threshold_skip() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_DISTANCE_THRESHOLD_SKIP as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.body = 399;
        w.count = 12;
        w.value = 2.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnrichmentDistanceThresholdSkip {
                body: crate::Origin::Earth,
                n_events: 12,
                threshold_radii: 2.5
            }
        );
        assert_eq!(r.kind.name(), "enrichment_distance_threshold_skip");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_enrichment_possible_impact_unmatched() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_POSSIBLE_IMPACT_UNMATCHED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnrichmentPossibleImpactUnmatched {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                epoch: crate::Epoch::from_mjd_tdb(60002.25)
            }
        );
        assert_eq!(r.kind.name(), "enrichment_possible_impact_unmatched");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_resolved_kind_length_mismatch() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_RESOLVED_KIND_LENGTH_MISMATCH as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.other_count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::ResolvedKindLengthMismatch {
                orbit_id: "s_orbit_id".to_string(),
                expected_chain_len: 12,
                got_kinds_len: 13
            }
        );
        assert_eq!(r.kind.name(), "resolved_kind_length_mismatch");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_backward_trigger_not_applied() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_BACKWARD_TRIGGER_NOT_APPLIED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.event = sys::EMPYREAN_STOP_EVENT_PERIAPSIS as i32;
        w.epoch = 60002.25;
        w.other_epoch = 60003.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::BackwardTriggerNotApplied {
                orbit_id: "s_orbit_id".to_string(),
                event: StopEvent::Periapsis,
                epoch: crate::Epoch::from_mjd_tdb(60002.25),
                applied_trigger_epoch: crate::Epoch::from_mjd_tdb(60003.25)
            }
        );
        assert_eq!(r.kind.name(), "backward_trigger_not_applied");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sigma_point_cloud_incomplete() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_INCOMPLETE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        w.other_count = 14;
        w.third_count = 15;
        w.fourth_count = 16;
        let idx: Vec<u64> = vec![1, 2, 3];
        w.member_indices = idx.as_ptr() as *mut u64;
        w.num_member_indices = 3;
        let mf: Vec<i32> = vec![
            sys::EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL as i32,
            sys::EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE as i32,
            sys::EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION as i32,
        ];
        w.member_failures = mf.as_ptr() as *mut i32;
        w.num_member_failures = 3;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SigmaPointCloudIncomplete {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                nodes_delivered: 13,
                nodes_expected: 14,
                nodes_impacted: 15,
                nodes_failed: 16,
                failed_node_indices: vec![1, 2, 3],
                failed_node_reasons: vec![
                    MemberFailure::StepSizeTooSmall,
                    MemberFailure::NonFiniteState,
                    MemberFailure::NonIntegration
                ]
            }
        );
        assert_eq!(r.kind.name(), "sigma_point_cloud_incomplete");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sigma_point_cloud_non_finite() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_NON_FINITE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SigmaPointCloudNonFinite {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                nodes_delivered: 13
            }
        );
        assert_eq!(r.kind.name(), "sigma_point_cloud_non_finite");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_covariance_withheld() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_COVARIANCE_WITHHELD as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.refusal.code =
            sys::EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS as i32;
        w.refusal.axis = 4;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CovarianceWithheld {
                orbit_id: "s_orbit_id".to_string(),
                refusal: CovarianceRefusal::StateCovarianceZeroVarianceAxis { axis: 4 }
            }
        );
        assert_eq!(r.kind.name(), "covariance_withheld");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_ensemble_incomplete() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_INCOMPLETE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        w.other_count = 14;
        w.third_count = 15;
        w.fourth_count = 16;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloEnsembleIncomplete {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                samples_delivered: 13,
                samples_expected: 14,
                samples_impacted: 15,
                samples_failed: 16
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_ensemble_incomplete");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_encounter_unseeded() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENCOUNTER_UNSEEDED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.count = 14;
        w.other_count = 15;
        w.third_count = 16;
        w.fourth_count = 17;
        w.fifth_count = 18;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloEncounterUnseeded {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                leg_end: crate::Epoch::from_mjd_tdb(60002.25),
                samples_with_close_approaches: 14,
                samples_with_contacts: 15,
                unresolved: 16,
                failed: 17,
                samples_expected: 18
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_encounter_unseeded");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_encounter_timing_not_separable() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_TIMING_NOT_SEPARABLE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.value = 3.5;
        w.other_epoch = 60004.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EncounterTimingNotSeparable {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                sigma_t_days: 3.5,
                neighbour_t_ca: crate::Epoch::from_mjd_tdb(60004.25)
            }
        );
        assert_eq!(r.kind.name(), "encounter_timing_not_separable");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_ensemble_unresolved_at_horizon() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_UNRESOLVED_AT_HORIZON as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        set_str(&mut keep, &mut w.label, "s_method");
        w.count = 15;
        w.other_count = 16;
        w.third_count = 17;
        w.fourth_count = 18;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnsembleUnresolvedAtHorizon {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                method: "s_method".to_string(),
                unresolved: 15,
                failed: 16,
                resolved: 17,
                total: 18
            }
        );
        assert_eq!(r.kind.name(), "ensemble_unresolved_at_horizon");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_mixture_component_curvature_refused() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_CURVATURE_REFUSED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.count = 14;
        w.value = 4.5;
        w.other_count = 16;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MixtureComponentCurvatureRefused {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                refused_leaves: 14,
                refused_weight: 4.5,
                total_leaves: 16
            }
        );
        assert_eq!(r.kind.name(), "mixture_component_curvature_refused");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_mixture_component_budget_exhausted() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_BUDGET_EXHAUSTED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.count = 14;
        w.value = 4.5;
        w.flag = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MixtureComponentBudgetExhausted {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                depth: 14,
                split_criterion: 4.5,
                entropy_split_indicated: true
            }
        );
        assert_eq!(r.kind.name(), "mixture_component_budget_exhausted");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_close_approach_zone_origin_unreachable() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_ZONE_ORIGIN_UNREACHABLE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        set_str(&mut keep, &mut w.label, "s_context");
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CloseApproachZoneOriginUnreachable {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                context: "s_context".to_string(),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "close_approach_zone_origin_unreachable");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_no_sampled_periapsis() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_NO_SAMPLED_PERIAPSIS as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.value = 3.5;
        w.count = 15;
        w.other_count = 16;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloNoSampledPeriapsis {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                nominal_miss_distance_km: 3.5,
                resolved: 15,
                total: 16
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_no_sampled_periapsis");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_crossing_ambiguous() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CROSSING_AMBIGUOUS as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.index = 14;
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloCrossingAmbiguous {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                member_index: 14,
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_crossing_ambiguous");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_ensemble_horizon_refused() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_HORIZON_REFUSED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        set_str(&mut keep, &mut w.label, "s_method");
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EnsembleHorizonRefused {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                method: "s_method".to_string(),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "ensemble_horizon_refused");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_mixture_split_refused() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MIXTURE_SPLIT_REFUSED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.count = 14;
        set_str(&mut keep, &mut w.detail, "s_reason");
        set_str(&mut keep, &mut w.label, "s_note");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MixtureSplitRefused {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                depth: 14,
                reason: "s_reason".to_string(),
                note: "s_note".to_string()
            }
        );
        assert_eq!(r.kind.name(), "mixture_split_refused");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_close_approach_open_at_horizon() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_OPEN_AT_HORIZON as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.value = 3.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CloseApproachOpenAtHorizon {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_entry: crate::Epoch::from_mjd_tdb(60002.25),
                last_distance_km: 3.5
            }
        );
        assert_eq!(r.kind.name(), "close_approach_open_at_horizon");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_ensemble_below_floor() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.other_count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloEnsembleBelowFloor {
                orbit_id: "s_orbit_id".to_string(),
                n_samples: 12,
                floor: 13
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_ensemble_below_floor");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_conditioned_on_survival() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        w.other_count = 14;
        w.third_count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloConditionedOnSurvival {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                samples_survived: 13,
                samples_impacted: 14,
                samples_expected: 15
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_conditioned_on_survival");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_conditioned_on_physical_history() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code =
            sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        w.other_count = 14;
        w.third_count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloConditionedOnPhysicalHistory {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                members_kept: 13,
                members_removed: 14,
                samples_expected: 15
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_conditioned_on_physical_history");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_members_failed() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FAILED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        let idx: Vec<u64> = vec![1, 2, 3];
        w.member_indices = idx.as_ptr() as *mut u64;
        w.num_member_indices = 3;
        let mf: Vec<i32> = vec![
            sys::EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL as i32,
            sys::EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE as i32,
            sys::EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION as i32,
        ];
        w.member_failures = mf.as_ptr() as *mut i32;
        w.num_member_failures = 3;
        w.other_count = 16;
        w.third_count = 17;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloMembersFailed {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                samples_failed: 13,
                failed_member_indices: vec![1, 2, 3],
                failed_member_reasons: vec![
                    MemberFailure::StepSizeTooSmall,
                    MemberFailure::NonFiniteState,
                    MemberFailure::NonIntegration
                ],
                samples_impacted: 16,
                samples_expected: 17
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_members_failed");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_survivors_below_floor() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_SURVIVORS_BELOW_FLOOR as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.count = 13;
        w.other_count = 14;
        w.third_count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloSurvivorsBelowFloor {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                samples_survived: 13,
                samples_impacted: 14,
                floor: 15
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_survivors_below_floor");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_row_past_nominal_impact() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ROW_PAST_NOMINAL_IMPACT as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.other_epoch = 60002.25;
        w.body = 399;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::RowPastNominalImpact {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                impact_epoch: crate::Epoch::from_mjd_tdb(60002.25),
                body: crate::Origin::Earth
            }
        );
        assert_eq!(r.kind.name(), "row_past_nominal_impact");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_pinned_state_without_bpc() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_WITHOUT_BPC as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.other_epoch = 60002.25;
        w.body = 399;
        w.flag = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::PinnedStateWithoutBPC {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                impact_epoch: crate::Epoch::from_mjd_tdb(60002.25),
                body: crate::Origin::Earth,
                bpc_loaded: true
            }
        );
        assert_eq!(r.kind.name(), "pinned_state_without_bpc");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_row_before_nominal_egress() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ROW_BEFORE_NOMINAL_EGRESS as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.other_epoch = 60002.25;
        w.body = 399;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::RowBeforeNominalEgress {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                egress_epoch: crate::Epoch::from_mjd_tdb(60002.25),
                body: crate::Origin::Earth
            }
        );
        assert_eq!(r.kind.name(), "row_before_nominal_egress");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_pinned_state_before_egress_without_bpc() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.other_epoch = 60002.25;
        w.body = 399;
        w.flag = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::PinnedStateBeforeEgressWithoutBPC {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                egress_epoch: crate::Epoch::from_mjd_tdb(60002.25),
                body: crate::Origin::Earth,
                bpc_loaded: true
            }
        );
        assert_eq!(r.kind.name(), "pinned_state_before_egress_without_bpc");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_second_order_refused_at_close_approach() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_SECOND_ORDER_REFUSED_AT_CLOSE_APPROACH as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SecondOrderRefusedAtCloseApproach {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                t_ca: crate::Epoch::from_mjd_tdb(60002.25),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "second_order_refused_at_close_approach");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_dense_encounter_marginal_refused_foreign_cache() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code =
            sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_MARGINAL_REFUSED_FOREIGN_CACHE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        set_str(&mut keep, &mut w.other_orbit_id, "s_cache_owner_orbit_id");
        w.count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::DenseEncounterMarginalRefusedForeignCache {
                orbit_id: "s_orbit_id".to_string(),
                cache_owner_orbit_id: "s_cache_owner_orbit_id".to_string(),
                n_nodes: 13
            }
        );
        assert_eq!(
            r.kind.name(),
            "dense_encounter_marginal_refused_foreign_cache"
        );
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_dense_encounter_covariance_unpublishable() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_COVARIANCE_UNPUBLISHABLE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::DenseEncounterCovarianceUnpublishable {
                orbit_id: "s_orbit_id".to_string(),
                epoch: crate::Epoch::from_mjd_tdb(60001.25),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "dense_encounter_covariance_unpublishable");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_dense_encounter_skipped_no_trajectory() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_SKIPPED_NO_TRAJECTORY as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.other_count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::DenseEncounterSkippedNoTrajectory {
                orbit_id: "s_orbit_id".to_string(),
                n_close_approaches: 12,
                n_encounter_spans: 13
            }
        );
        assert_eq!(r.kind.name(), "dense_encounter_skipped_no_trajectory");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_state_covariance_clamped_to_positive_semidefinite() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_STATE_COVARIANCE_CLAMPED_TO_POSITIVE_SEMIDEFINITE
            as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.value = 1.5;
        w.count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::StateCovarianceClampedToPositiveSemidefinite {
                orbit_id: "s_orbit_id".to_string(),
                min_correlation_eigenvalue: 1.5,
                clamped_count: 13
            }
        );
        assert_eq!(
            r.kind.name(),
            "state_covariance_clamped_to_positive_semidefinite"
        );
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_parameter_joint_clamped_to_positive_semidefinite() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_PARAMETER_JOINT_CLAMPED_TO_POSITIVE_SEMIDEFINITE
            as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.value = 1.5;
        w.count = 13;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::ParameterJointClampedToPositiveSemidefinite {
                orbit_id: "s_orbit_id".to_string(),
                min_correlation_eigenvalue: 1.5,
                clamped_count: 13
            }
        );
        assert_eq!(
            r.kind.name(),
            "parameter_joint_clamped_to_positive_semidefinite"
        );
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_auto_capture_without_ladder_zone() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_AUTO_CAPTURE_WITHOUT_LADDER_ZONE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.other_epoch = 60003.25;
        w.count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::AutoCaptureWithoutLadderZone {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                segment_start: crate::Epoch::from_mjd_tdb(60002.25),
                segment_end: crate::Epoch::from_mjd_tdb(60003.25),
                n_suppressed_close_approaches: 15
            }
        );
        assert_eq!(r.kind.name(), "auto_capture_without_ladder_zone");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sigma_point_nodes_from_eigen_factor() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_NODES_FROM_EIGEN_FACTOR as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.other_count = 13;
        w.value = 3.5;
        w.third_count = 15;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SigmaPointNodesFromEigenFactor {
                orbit_id: "s_orbit_id".to_string(),
                estimated_axes: 12,
                numerical_rank: 13,
                min_correlation_eigenvalue: 3.5,
                clamped_count: 15
            }
        );
        assert_eq!(r.kind.name(), "sigma_point_nodes_from_eigen_factor");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_monte_carlo_members_from_eigen_factor() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.value = 2.5;
        w.other_count = 14;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::MonteCarloMembersFromEigenFactor {
                orbit_id: "s_orbit_id".to_string(),
                estimated_axes: 12,
                min_correlation_eigenvalue: 2.5,
                clamped_count: 14
            }
        );
        assert_eq!(r.kind.name(), "monte_carlo_members_from_eigen_factor");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_input_recentred_on_first_moment() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_INPUT_RECENTRED_ON_FIRST_MOMENT as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.kind = sys::EMPYREAN_COVARIANCE_KIND_SECOND_ORDER as i32;
        let vals: Vec<f64> = vec![0.25, -0.5, 1.5];
        w.values = vals.as_ptr() as *mut f64;
        w.num_values = 3;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::InputRecentredOnFirstMoment {
                orbit_id: "s_orbit_id".to_string(),
                kind: CovarianceKind::SecondOrder,
                shift: vec![0.25, -0.5, 1.5]
            }
        );
        assert_eq!(r.kind.name(), "input_recentred_on_first_moment");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_expansion_assessment_failed() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_EXPANSION_ASSESSMENT_FAILED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        set_str(&mut keep, &mut w.detail, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::ExpansionAssessmentFailed {
                orbit_id: "s_orbit_id".to_string(),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "expansion_assessment_failed");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_capture_transition_unconverged() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_CAPTURE_TRANSITION_UNCONVERGED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.epoch = 60002.25;
        w.kind = sys::EMPYREAN_BISECTION_EXIT_MAX_ITER as i32;
        w.value = 4.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CaptureTransitionUnconverged {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                epoch: crate::Epoch::from_mjd_tdb(60002.25),
                exit: BisectionExit::MaxIter,
                residual: 4.5
            }
        );
        assert_eq!(r.kind.name(), "capture_transition_unconverged");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_dense_solve_body_state_unavailable() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_DENSE_SOLVE_BODY_STATE_UNAVAILABLE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.body = 399;
        w.kind = sys::EMPYREAN_DENSE_SOLVE_KIND_PERIAPSIS as i32;
        w.epoch = 60003.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::DenseSolveBodyStateUnavailable {
                orbit_id: "s_orbit_id".to_string(),
                body: crate::Origin::Earth,
                kind: DenseSolveKind::Periapsis,
                epoch: crate::Epoch::from_mjd_tdb(60003.25)
            }
        );
        assert_eq!(r.kind.name(), "dense_solve_body_state_unavailable");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_auto_monte_carlo_target_not_met() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.value = 2.5;
        w.other_value = 3.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::AutoMonteCarloTargetNotMet {
                orbit_id: "s_orbit_id".to_string(),
                n: 12,
                achieved: 2.5,
                tolerance: 3.5
            }
        );
        assert_eq!(r.kind.name(), "auto_monte_carlo_target_not_met");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_rows_past_possible_destruction() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.body = 399;
        w.value = 0.306;
        w.other_value = 0.5;
        w.other_epoch = 60000.75;
        w.count = 3;
        w.other_count = 2;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        let PropagationWarningKind::RowsPastPossibleDestruction {
            orbit_id,
            encounter_epoch,
            body,
            destruction_probability,
            destruction_probability_upper,
            onset_epoch,
            n_rows,
            n_perigees,
        } = &r.kind
        else {
            panic!("wrong kind {:?}", r.kind);
        };
        assert_eq!(orbit_id, "s_orbit_id");
        assert_eq!(encounter_epoch.mjd_tdb().unwrap(), 60001.25);
        assert_eq!(*body, crate::Origin::EARTH);
        assert_eq!(*destruction_probability, 0.306);
        assert_eq!(*destruction_probability_upper, 0.5);
        assert_eq!(onset_epoch.mjd_tdb().unwrap(), 60000.75);
        assert_eq!(*n_rows, 3);
        assert_eq!(*n_perigees, 2);
        assert_eq!(r.kind.name(), "rows_past_possible_destruction");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_thrust_covariance_disagrees_with_record() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_THRUST_COVARIANCE_DISAGREES_WITH_RECORD as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.index = 1;
        w.value = 7.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::ThrustCovarianceDisagreesWithRecord {
                orbit_id: "s_orbit_id".to_string(),
                segment: 1,
                sigma: 7.5,
            }
        );
        assert_eq!(r.kind.name(), "thrust_covariance_disagrees_with_record");
        assert_eq!(r.kind.orbit_id(), Some("s_orbit_id"));
        // A warning with no segment is refused, not read as segment zero.
        w.index = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        assert!(PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).is_err());
    }

    #[test]
    fn reads_destruction_probability_not_measured() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.epoch = 60001.25;
        w.body = 399;
        w.kind = i32::from(CovarianceKind::SigmaPoint.to_u8());
        w.count = 9;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        let PropagationWarningKind::DestructionProbabilityNotMeasured {
            orbit_id,
            encounter_epoch,
            body,
            method,
            n_rows,
        } = &r.kind
        else {
            panic!("wrong kind {:?}", r.kind);
        };
        assert_eq!(orbit_id, "s_orbit_id");
        assert_eq!(encounter_epoch.mjd_tdb().unwrap(), 60001.25);
        assert_eq!(*body, crate::Origin::EARTH);
        assert_eq!(*method, CovarianceKind::SigmaPoint);
        assert_eq!(*n_rows, 9);
        assert_eq!(r.kind.name(), "destruction_probability_not_measured");
        // Not measured carries no probability among its fields.
        let names: Vec<_> = r
            .kind
            .fields()
            .unwrap()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert!(
            !names
                .iter()
                .any(|n| n.starts_with("destruction_probability_")
                    && *n != "destruction_probability_not_measured")
        );
        assert!(!names.contains(&"destruction_probability"));
    }

    #[test]
    fn reads_auto_uncertainty_resolved_to_first_order() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.label, "s_entry_point");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::AutoUncertaintyResolvedToFirstOrder {
                entry_point: "s_entry_point".to_string()
            }
        );
        assert_eq!(r.kind.name(), "auto_uncertainty_resolved_to_first_order");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sensitivity_chain_skipped() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_SENSITIVITY_CHAIN_SKIPPED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.index = 11;
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        set_str(&mut keep, &mut w.obs_code, "s_obs_code");
        set_str(&mut keep, &mut w.label, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SensitivityChainSkipped {
                row_index: 11,
                orbit_id: "s_orbit_id".to_string(),
                obs_code: Some("s_obs_code".to_string()),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "sensitivity_chain_skipped");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_cache_update_skipped() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_SKIPPED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.obs_code, "s_obs_code");
        set_str(&mut keep, &mut w.label, "s_reason");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CacheUpdateSkipped {
                obs_code: Some("s_obs_code".to_string()),
                reason: "s_reason".to_string()
            }
        );
        assert_eq!(r.kind.name(), "cache_update_skipped");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_cache_update_used_cached_joint() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_USED_CACHED_JOINT as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.count = 11;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CacheUpdateUsedCachedJoint { solved_width: 11 }
        );
        assert_eq!(r.kind.name(), "cache_update_used_cached_joint");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_cache_update_delta_exceeds_active_width() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_DELTA_EXCEEDS_ACTIVE_WIDTH as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        w.count = 11;
        w.other_count = 12;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::CacheUpdateDeltaExceedsActiveWidth {
                active_width: 11,
                delta_len: 12
            }
        );
        assert_eq!(r.kind.name(), "cache_update_delta_exceeds_active_width");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_ephemeris_overlap_substitution() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_OVERLAP_SUBSTITUTION as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        set_str(&mut keep, &mut w.body_name, "s_body_name");
        w.flag = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EphemerisOverlapSubstitution {
                orbit_id: "s_orbit_id".to_string(),
                body_name: "s_body_name".to_string(),
                declared_covariance_dropped: true
            }
        );
        assert_eq!(r.kind.name(), "ephemeris_overlap_substitution");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_ephemeris_overlap_excluded() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_OVERLAP_EXCLUDED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        set_str(&mut keep, &mut w.body_name, "s_body_name");
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EphemerisOverlapExcluded {
                orbit_id: "s_orbit_id".to_string(),
                body_name: "s_body_name".to_string()
            }
        );
        assert_eq!(r.kind.name(), "ephemeris_overlap_excluded");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_horizon_undecidable() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_HORIZON_UNDECIDABLE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.obs_code, "s_obs_code");
        w.value = 1.5;
        w.other_value = 2.5;
        w.third_value = 3.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::HorizonUndecidable {
                obs_code: "s_obs_code".to_string(),
                geocentric_radius_km: 1.5,
                site_band_km: (2.5, 3.5)
            }
        );
        assert_eq!(r.kind.name(), "horizon_undecidable");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_wide_hessian_publication_refused() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_WIDE_HESSIAN_PUBLICATION_REFUSED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.frame = 0;
        w.to_frame = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::WideHessianPublicationRefused {
                orbit_id: "s_orbit_id".to_string(),
                active_width: 12,
                from_frame: crate::Frame::ICRF,
                to_frame: crate::Frame::EclipticJ2000
            }
        );
        assert_eq!(r.kind.name(), "wide_hessian_publication_refused");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sampled_sky_row_linearization_exceeded() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_LINEARIZATION_EXCEEDED as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.index = 12;
        w.epoch = 60002.25;
        w.value = 3.5;
        w.other_value = 4.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SampledSkyRowLinearizationExceeded {
                orbit_id: "s_orbit_id".to_string(),
                obs_index: 12,
                epoch: crate::Epoch::from_mjd_tdb(60002.25),
                max_separation_rad: 3.5,
                bound_rad: 4.5
            }
        );
        assert_eq!(r.kind.name(), "sampled_sky_row_linearization_exceeded");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sampled_sky_row_member_non_finite() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_MEMBER_NON_FINITE as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.index = 12;
        w.epoch = 60002.25;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SampledSkyRowMemberNonFinite {
                orbit_id: "s_orbit_id".to_string(),
                obs_index: 12,
                epoch: crate::Epoch::from_mjd_tdb(60002.25)
            }
        );
        assert_eq!(r.kind.name(), "sampled_sky_row_member_non_finite");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_sampled_aberrated_covariance_withheld() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_SAMPLED_ABERRATED_COVARIANCE_WITHHELD as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.index = 12;
        w.epoch = 60002.25;
        w.refusal.code =
            sys::EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS as i32;
        w.refusal.axis = 4;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::SampledAberratedCovarianceWithheld {
                orbit_id: "s_orbit_id".to_string(),
                obs_index: 12,
                epoch: crate::Epoch::from_mjd_tdb(60002.25),
                refusal: CovarianceRefusal::StateCovarianceZeroVarianceAxis { axis: 4 }
            }
        );
        assert_eq!(r.kind.name(), "sampled_aberrated_covariance_withheld");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_wide_hand_in_covariance_withheld() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_WIDE_HAND_IN_COVARIANCE_WITHHELD as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.other_count = 13;
        w.flag = 1;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::WideHandInCovarianceWithheld {
                orbit_id: "s_orbit_id".to_string(),
                handed_in_width: 12,
                trajectory_solved_width: Some(13),
                trajectory_declares_joint: true
            }
        );
        assert_eq!(r.kind.name(), "wide_hand_in_covariance_withheld");
        assert_eq!(r.message, "the engine message");
    }

    #[test]
    fn reads_ephemeris_auto_monte_carlo_target_not_met() {
        let mut keep: Vec<CString> = Vec::new();
        let mut w = blank();
        w.code = sys::EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET as i32;
        set_str(&mut keep, &mut w.message, "the engine message");
        set_str(&mut keep, &mut w.orbit_id, "s_orbit_id");
        w.count = 12;
        w.value = 2.5;
        w.other_value = 3.5;
        let r = PropagationWarning::from_ffi(&w, crate::TimeScale::TDB).expect("reads");
        assert_eq!(
            r.kind,
            PropagationWarningKind::EphemerisAutoMonteCarloTargetNotMet {
                orbit_id: "s_orbit_id".to_string(),
                n: 12,
                achieved: 2.5,
                tolerance: 3.5
            }
        );
        assert_eq!(r.kind.name(), "ephemeris_auto_monte_carlo_target_not_met");
        assert_eq!(r.message, "the engine message");
    }
}
