//! Typed propagation and ephemeris warnings.
//!
//! The engine raises typed warnings per orbit while it propagates, generates
//! an ephemeris or transforms: a covariance it withheld or conditioned, a
//! Monte Carlo run below its ensemble floor, an Earth-orientation fallback,
//! an encounter it could not resolve. Each one crosses the C ABI as one
//! [`EmpyreanPropagationWarning`]: a `code` naming the kind, the orbit it
//! names, the kind's typed fields and the engine's own message, never the
//! message alone.
//!
//! A field that does not apply to a kind is null (strings and arrays), NaN
//! (reals), [`EMPYREAN_COUNT_NOT_APPLICABLE`] (counts),
//! [`EMPYREAN_NAIF_ID_NOT_APPLICABLE`] (`body`) or
//! [`EMPYREAN_WARNING_NOT_APPLICABLE`] (every other integer field), never
//! zero. Epochs are MJD in TDB.
//!
//! A kind the engine adds after this build arrives as
//! [`EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED`] with its message, never
//! dropped.

use std::ffi::{CStr, CString, c_char};

use empyrean_core::Origin;
use empyrean_core::ephemeris::EphemerisWarning;
use empyrean_core::propagation::events::BisectionExit;
use empyrean_core::propagation::{
    CovarianceRefusal, DenseSolveKind, MemberFailure, PropagationWarning, StopEvent,
};

use crate::od::{EMPYREAN_COUNT_NOT_APPLICABLE, EMPYREAN_NAIF_ID_NOT_APPLICABLE};
use crate::propagate::covariance_kind_to_u8;

/// An integer field (frame, event, kind, flag) that does not apply to the
/// warning's kind.
pub const EMPYREAN_WARNING_NOT_APPLICABLE: i32 = -1;

/// A warning kind this build has no code for; read the message.
pub const EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED: i32 = 0;

// ---- the stop event a backward trigger names -----------------------------

/// A stop on an impact.
pub const EMPYREAN_STOP_EVENT_IMPACT: i32 = 1;
/// A stop on atmospheric entry.
pub const EMPYREAN_STOP_EVENT_ATMOSPHERIC_ENTRY: i32 = 2;
/// A stop on periapsis.
pub const EMPYREAN_STOP_EVENT_PERIAPSIS: i32 = 3;
/// A stop on the start of a close approach.
pub const EMPYREAN_STOP_EVENT_CLOSE_APPROACH_START: i32 = 4;
/// A stop on the end of a close approach.
pub const EMPYREAN_STOP_EVENT_CLOSE_APPROACH_END: i32 = 5;

// ---- why one ensemble member failed --------------------------------------

/// A member this build has no code for.
pub const EMPYREAN_MEMBER_FAILURE_UNRECOGNIZED: i32 = 0;
/// The integrator's step fell below its floor.
pub const EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL: i32 = 1;
/// The step budget ran out.
pub const EMPYREAN_MEMBER_FAILURE_MAX_STEPS_EXCEEDED: i32 = 2;
/// The force model failed.
pub const EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_ERROR: i32 = 3;
/// The wall-time budget ran out.
pub const EMPYREAN_MEMBER_FAILURE_WALL_TIME_EXCEEDED: i32 = 4;
/// A perturber's state was unavailable.
pub const EMPYREAN_MEMBER_FAILURE_MISSING_BODY_STATE: i32 = 5;
/// The error estimate was not finite.
pub const EMPYREAN_MEMBER_FAILURE_NON_FINITE_ESTIMATE: i32 = 6;
/// The state was not finite.
pub const EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE: i32 = 7;
/// The dense-output step budget ran out.
pub const EMPYREAN_MEMBER_FAILURE_MAX_DENSE_STEPS_EXCEEDED: i32 = 8;
/// The force model refused the state.
pub const EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_REFUSAL: i32 = 9;
/// Another integration failure.
pub const EMPYREAN_MEMBER_FAILURE_OTHER_INTEGRATION_ERROR: i32 = 10;
/// A failure outside the integration.
pub const EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION: i32 = 11;
/// The member's own state was not finite.
pub const EMPYREAN_MEMBER_FAILURE_NON_FINITE_MEMBER: i32 = 12;
/// The member stopped without a recorded destruction.
pub const EMPYREAN_MEMBER_FAILURE_STOPPED_WITHOUT_DESTRUCTION: i32 = 13;
/// A contact the run may have missed.
pub const EMPYREAN_MEMBER_FAILURE_SUSPECTED_UNDETECTED_CONTACT: i32 = 14;

// ---- the dense solve a body-state failure names --------------------------

/// A kind this build has no code for.
pub const EMPYREAN_DENSE_SOLVE_KIND_UNRECOGNIZED: i32 = 0;
/// A zone crossing.
pub const EMPYREAN_DENSE_SOLVE_KIND_ZONE_CROSSING: i32 = 1;
/// A periapsis.
pub const EMPYREAN_DENSE_SOLVE_KIND_PERIAPSIS: i32 = 2;
/// The B-plane reference epoch.
pub const EMPYREAN_DENSE_SOLVE_KIND_B_PLANE_REFERENCE: i32 = 3;
/// An atmosphere crossing.
pub const EMPYREAN_DENSE_SOLVE_KIND_ATMOSPHERE_CROSSING: i32 = 4;
/// A surface crossing.
pub const EMPYREAN_DENSE_SOLVE_KIND_SURFACE_CROSSING: i32 = 5;

// ---- how a capture-transition bisection ended -----------------------------

/// An exit this build has no code for; the engine's name for it rides `label`.
pub const EMPYREAN_BISECTION_EXIT_UNRECOGNIZED: i32 = 0;
/// The bisection converged.
pub const EMPYREAN_BISECTION_EXIT_CONVERGED: i32 = 1;
/// The step-size budget ran out.
pub const EMPYREAN_BISECTION_EXIT_H_BUDGET: i32 = 2;
/// The iteration cap was reached.
pub const EMPYREAN_BISECTION_EXIT_MAX_ITER: i32 = 3;
/// A body state was unavailable.
pub const EMPYREAN_BISECTION_EXIT_BODY_STATE_UNAVAILABLE: i32 = 4;
/// The field was not finite.
pub const EMPYREAN_BISECTION_EXIT_NON_FINITE_FIELD: i32 = 5;

// ---- why a covariance was withheld ---------------------------------------

/// A refusal this build has no code for.
pub const EMPYREAN_COVARIANCE_REFUSAL_UNRECOGNIZED: i32 = 0;
/// The supplied joint is not positive semidefinite. Field: `detail`.
pub const EMPYREAN_COVARIANCE_REFUSAL_PARAMETER_BLOCK_NOT_POSITIVE_SEMIDEFINITE: i32 = 1;
/// The sigma-point set could not be constructed. Field: `detail`.
pub const EMPYREAN_COVARIANCE_REFUSAL_SIGMA_POINT_CONSTRUCTION: i32 = 2;
/// A sampled draw left a solved parameter's domain. Field: `detail`.
pub const EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_PARAMETER_OUT_OF_DOMAIN: i32 = 3;
/// The state covariance is not positive definite. Fields: `value` (the
/// smallest correlation-space eigenvalue), `axis` (the axis it loads on).
pub const EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_NOT_POSITIVE_DEFINITE: i32 = 4;
/// The state covariance declares an axis exactly known. Field: `axis`.
pub const EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS: i32 = 5;
/// A row's covariance cannot be published with its provenance. Fields:
/// `epoch`, `detail`.
pub const EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_UNPUBLISHABLE: i32 = 6;
/// A row carries a covariance with no chain to derive it from. Field: `epoch`.
pub const EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_WITHOUT_PROVENANCE: i32 = 7;
/// No mixture component survived the row. Fields: `epoch`,
/// `n_components_total`, `n_failed`, `n_curvature_refused`,
/// `n_sky_linearization_refused`.
pub const EMPYREAN_COVARIANCE_REFUSAL_MIXTURE_NO_SURVIVING_COMPONENT: i32 = 8;
/// Auto condemned rows and could fly no Monte Carlo run to climb them to.
/// Fields: `epochs` (the rows), `detail` (why no run).
pub const EMPYREAN_COVARIANCE_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE: i32 = 9;
/// A sampled member carries no aberrated state at the row.
pub const EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_MISSING: i32 = 10;
/// The nominal carries no aberrated state to state the mean offset against.
pub const EMPYREAN_COVARIANCE_REFUSAL_NOMINAL_ABERRATED_STATE_MISSING: i32 = 11;
/// A sampled member's aberrated state is not finite at the row.
pub const EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_NON_FINITE: i32 = 12;

/// Why a covariance was withheld, typed. `code` is
/// `EMPYREAN_COVARIANCE_REFUSAL_*`, or [`EMPYREAN_WARNING_NOT_APPLICABLE`]
/// when the warning's kind carries no refusal; the other fields are the
/// code's own and read their not-applicable value otherwise.
#[repr(C)]
pub struct EmpyreanCovarianceRefusal {
    /// `EMPYREAN_COVARIANCE_REFUSAL_*`.
    pub code: i32,
    /// The state axis (0 x, 1 y, 2 z, 3 vx, 4 vy, 5 vz);
    /// `COUNT_NOT_APPLICABLE` otherwise.
    pub axis: u64,
    /// The smallest correlation-space eigenvalue; NaN otherwise.
    pub value: f64,
    /// The row's epoch, MJD TDB; NaN otherwise.
    pub epoch: f64,
    /// Components the mixture held; `COUNT_NOT_APPLICABLE` otherwise.
    pub n_components_total: u64,
    /// Components that failed; `COUNT_NOT_APPLICABLE` otherwise.
    pub n_failed: u64,
    /// Components refused for curvature; `COUNT_NOT_APPLICABLE` otherwise.
    pub n_curvature_refused: u64,
    /// Components that overflowed the flat-sky linearization;
    /// `COUNT_NOT_APPLICABLE` otherwise.
    pub n_sky_linearization_refused: u64,
    /// The engine's reason; null otherwise.
    pub detail: *mut c_char,
    /// The rows an Auto refusal withheld (MJD TDB); null otherwise.
    pub epochs: *mut f64,
    /// Length of `epochs`.
    pub num_epochs: usize,
}

/// One non-fatal condition a propagation, an ephemeris or a transform raised,
/// typed.
///
/// `code` selects the kind (`EMPYREAN_PROPAGATION_WARNING_*` for what the
/// propagator raises, `EMPYREAN_EPHEMERIS_WARNING_*` for what only the
/// ephemeris generator raises) and with it the fields that apply, listed on
/// each code. A field that does not apply is null, NaN or its not-applicable
/// value, never zero. `message` is the engine's own text for the whole
/// warning, always set. Free an array of these with
/// [`empyrean_propagation_warnings_free`], or with the result that owns it.
#[repr(C)]
pub struct EmpyreanPropagationWarning {
    /// `EMPYREAN_PROPAGATION_WARNING_*` or `EMPYREAN_EPHEMERIS_WARNING_*`.
    pub code: i32,
    /// NAIF id of the body the warning names; [`EMPYREAN_NAIF_ID_NOT_APPLICABLE`]
    /// otherwise.
    pub body: i32,
    /// A frame code (0 ICRF, 1 ecliptic J2000, 2 ITRF93) or an engine frame
    /// id (see the code); `EMPYREAN_WARNING_NOT_APPLICABLE` otherwise.
    pub frame: i32,
    /// The target frame code of a frame change; `NOT_APPLICABLE` otherwise.
    pub to_frame: i32,
    /// `EMPYREAN_STOP_EVENT_*`; `NOT_APPLICABLE` otherwise.
    pub event: i32,
    /// A kind code: the covariance kind (`EMPYREAN_COVARIANCE_KIND_*`),
    /// `EMPYREAN_DENSE_SOLVE_KIND_*` or `EMPYREAN_BISECTION_EXIT_*`, as the
    /// code says; `NOT_APPLICABLE` otherwise.
    pub kind: i32,
    /// A yes/no field (1 or 0); `NOT_APPLICABLE` otherwise.
    pub flag: i32,
    /// The orbit the warning names; null when it names none.
    pub orbit_id: *mut c_char,
    /// A second orbit (the owner of a cache); null otherwise.
    pub other_orbit_id: *mut c_char,
    /// A station's MPC code; null otherwise.
    pub obs_code: *mut c_char,
    /// A body's name; null otherwise.
    pub body_name: *mut c_char,
    /// A short engine label (a method, a context, a note); null otherwise.
    pub label: *mut c_char,
    /// The engine's free-text reason; null otherwise.
    pub detail: *mut c_char,
    /// The engine's message for the whole warning; always set.
    pub message: *mut c_char,
    /// An epoch, MJD TDB (see the code); NaN otherwise.
    pub epoch: f64,
    /// A second epoch, MJD TDB; NaN otherwise.
    pub other_epoch: f64,
    /// A real (see the code); NaN otherwise.
    pub value: f64,
    /// A second real; NaN otherwise.
    pub other_value: f64,
    /// A third real; NaN otherwise.
    pub third_value: f64,
    /// A row, observation or member index; `COUNT_NOT_APPLICABLE` otherwise.
    pub index: u64,
    /// The first count (see the code); `COUNT_NOT_APPLICABLE` otherwise.
    pub count: u64,
    /// The second count.
    pub other_count: u64,
    /// The third count.
    pub third_count: u64,
    /// The fourth count.
    pub fourth_count: u64,
    /// The fifth count.
    pub fifth_count: u64,
    /// Member or node indices (see the code); null otherwise.
    pub member_indices: *mut u64,
    /// Length of `member_indices`.
    pub num_member_indices: usize,
    /// `EMPYREAN_MEMBER_FAILURE_*` per failed member; null otherwise.
    pub member_failures: *mut i32,
    /// Length of `member_failures`.
    pub num_member_failures: usize,
    /// A real vector (see the code); null otherwise.
    pub values: *mut f64,
    /// Length of `values`.
    pub num_values: usize,
    /// The covariance refusal, for the kinds that carry one;
    /// `refusal.code == NOT_APPLICABLE` otherwise.
    pub refusal: EmpyreanCovarianceRefusal,
}

fn blank_refusal() -> EmpyreanCovarianceRefusal {
    EmpyreanCovarianceRefusal {
        code: EMPYREAN_WARNING_NOT_APPLICABLE,
        axis: EMPYREAN_COUNT_NOT_APPLICABLE,
        value: f64::NAN,
        epoch: f64::NAN,
        n_components_total: EMPYREAN_COUNT_NOT_APPLICABLE,
        n_failed: EMPYREAN_COUNT_NOT_APPLICABLE,
        n_curvature_refused: EMPYREAN_COUNT_NOT_APPLICABLE,
        n_sky_linearization_refused: EMPYREAN_COUNT_NOT_APPLICABLE,
        detail: std::ptr::null_mut(),
        epochs: std::ptr::null_mut(),
        num_epochs: 0,
    }
}

/// A record with every field at its not-applicable value and the code
/// unrecognized, carrying the message.
fn blank_warning(message: String) -> EmpyreanPropagationWarning {
    EmpyreanPropagationWarning {
        code: EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED,
        body: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        frame: EMPYREAN_WARNING_NOT_APPLICABLE,
        to_frame: EMPYREAN_WARNING_NOT_APPLICABLE,
        event: EMPYREAN_WARNING_NOT_APPLICABLE,
        kind: EMPYREAN_WARNING_NOT_APPLICABLE,
        flag: EMPYREAN_WARNING_NOT_APPLICABLE,
        orbit_id: std::ptr::null_mut(),
        other_orbit_id: std::ptr::null_mut(),
        obs_code: std::ptr::null_mut(),
        body_name: std::ptr::null_mut(),
        label: std::ptr::null_mut(),
        detail: std::ptr::null_mut(),
        message: warn_cstring(&message),
        epoch: f64::NAN,
        other_epoch: f64::NAN,
        value: f64::NAN,
        other_value: f64::NAN,
        third_value: f64::NAN,
        index: EMPYREAN_COUNT_NOT_APPLICABLE,
        count: EMPYREAN_COUNT_NOT_APPLICABLE,
        other_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        third_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        fourth_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        fifth_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        member_indices: std::ptr::null_mut(),
        num_member_indices: 0,
        member_failures: std::ptr::null_mut(),
        num_member_failures: 0,
        values: std::ptr::null_mut(),
        num_values: 0,
        refusal: blank_refusal(),
    }
}

/// An owned C string that is never null: an empty string stays empty (a
/// present, empty id is not an absent one) and an interior NUL, which a C
/// string cannot hold, becomes U+FFFD.
fn warn_cstring(s: &str) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => CString::new(s.replace('\0', "\u{FFFD}"))
            .expect("no NUL remains after the replacement")
            .into_raw(),
    }
}

/// An owned array behind a pointer and its length; an empty vector is a null
/// pointer with length zero.
pub(crate) fn boxed_slice<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let n = v.len();
    (Box::into_raw(v.into_boxed_slice()) as *mut T, n)
}

unsafe fn free_cstr(p: *mut c_char) {
    if !p.is_null() {
        drop(unsafe { CString::from_raw(p) });
    }
}

unsafe fn free_boxed_slice<T>(p: *mut T, n: usize) {
    if !p.is_null() && n > 0 {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
    }
}

/// The NAIF id of an origin; an origin with none (an observatory) reads
/// [`EMPYREAN_NAIF_ID_NOT_APPLICABLE`], which the wrapper refuses by name.
fn origin_naif(o: &Origin) -> i32 {
    o.try_naif_id().unwrap_or(EMPYREAN_NAIF_ID_NOT_APPLICABLE)
}

fn stop_event_to_c(e: &StopEvent) -> i32 {
    match e {
        StopEvent::Impact => EMPYREAN_STOP_EVENT_IMPACT,
        StopEvent::AtmosphericEntry => EMPYREAN_STOP_EVENT_ATMOSPHERIC_ENTRY,
        StopEvent::Periapsis => EMPYREAN_STOP_EVENT_PERIAPSIS,
        StopEvent::CloseApproachStart => EMPYREAN_STOP_EVENT_CLOSE_APPROACH_START,
        StopEvent::CloseApproachEnd => EMPYREAN_STOP_EVENT_CLOSE_APPROACH_END,
    }
}

fn member_failure_to_c(m: MemberFailure) -> i32 {
    match m {
        MemberFailure::StepSizeTooSmall => EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL,
        MemberFailure::MaxStepsExceeded => EMPYREAN_MEMBER_FAILURE_MAX_STEPS_EXCEEDED,
        MemberFailure::ForceModelError => EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_ERROR,
        MemberFailure::WallTimeExceeded => EMPYREAN_MEMBER_FAILURE_WALL_TIME_EXCEEDED,
        MemberFailure::MissingBodyState => EMPYREAN_MEMBER_FAILURE_MISSING_BODY_STATE,
        MemberFailure::NonFiniteEstimate => EMPYREAN_MEMBER_FAILURE_NON_FINITE_ESTIMATE,
        MemberFailure::NonFiniteState => EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE,
        MemberFailure::MaxDenseStepsExceeded => EMPYREAN_MEMBER_FAILURE_MAX_DENSE_STEPS_EXCEEDED,
        MemberFailure::ForceModelRefusal => EMPYREAN_MEMBER_FAILURE_FORCE_MODEL_REFUSAL,
        MemberFailure::OtherIntegrationError => EMPYREAN_MEMBER_FAILURE_OTHER_INTEGRATION_ERROR,
        MemberFailure::NonIntegration => EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION,
        MemberFailure::NonFiniteMember => EMPYREAN_MEMBER_FAILURE_NON_FINITE_MEMBER,
        MemberFailure::StoppedWithoutLoss => EMPYREAN_MEMBER_FAILURE_STOPPED_WITHOUT_DESTRUCTION,
        MemberFailure::SuspectedUndetectedContact => {
            EMPYREAN_MEMBER_FAILURE_SUSPECTED_UNDETECTED_CONTACT
        }
        // `#[non_exhaustive]` upstream: a failure added after this build is
        // named unrecognized, never an existing one.
        _ => EMPYREAN_MEMBER_FAILURE_UNRECOGNIZED,
    }
}

fn dense_solve_kind_to_c(k: DenseSolveKind) -> i32 {
    match k {
        DenseSolveKind::ZoneCrossing => EMPYREAN_DENSE_SOLVE_KIND_ZONE_CROSSING,
        DenseSolveKind::Periapsis => EMPYREAN_DENSE_SOLVE_KIND_PERIAPSIS,
        DenseSolveKind::BPlaneReference => EMPYREAN_DENSE_SOLVE_KIND_B_PLANE_REFERENCE,
        DenseSolveKind::AtmosphereCrossing => EMPYREAN_DENSE_SOLVE_KIND_ATMOSPHERE_CROSSING,
        DenseSolveKind::SurfaceCrossing => EMPYREAN_DENSE_SOLVE_KIND_SURFACE_CROSSING,
        _ => EMPYREAN_DENSE_SOLVE_KIND_UNRECOGNIZED,
    }
}

/// How a bisection ended, matched by path on the engine's own
/// [`BisectionExit`] (the engine facade names it). An exit this build does not
/// list reads unrecognized, and the exit's name rides `label`.
#[allow(unreachable_patterns)]
fn bisection_exit_to_c(exit: &BisectionExit) -> i32 {
    match exit {
        BisectionExit::Converged => EMPYREAN_BISECTION_EXIT_CONVERGED,
        BisectionExit::HBudget => EMPYREAN_BISECTION_EXIT_H_BUDGET,
        BisectionExit::MaxIter => EMPYREAN_BISECTION_EXIT_MAX_ITER,
        BisectionExit::BodyStateUnavailable => EMPYREAN_BISECTION_EXIT_BODY_STATE_UNAVAILABLE,
        BisectionExit::NonFiniteField => EMPYREAN_BISECTION_EXIT_NON_FINITE_FIELD,
        _ => EMPYREAN_BISECTION_EXIT_UNRECOGNIZED,
    }
}

#[allow(unreachable_patterns)]
fn covariance_refusal_to_c(refusal: &CovarianceRefusal) -> EmpyreanCovarianceRefusal {
    let mut r = blank_refusal();
    match refusal {
        CovarianceRefusal::ParameterBlockNotPositiveSemidefinite { reason } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_PARAMETER_BLOCK_NOT_POSITIVE_SEMIDEFINITE;
            r.detail = warn_cstring(reason);
        }
        CovarianceRefusal::SigmaPointConstruction { reason } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_SIGMA_POINT_CONSTRUCTION;
            r.detail = warn_cstring(reason);
        }
        CovarianceRefusal::SampledParameterOutOfDomain { reason } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_PARAMETER_OUT_OF_DOMAIN;
            r.detail = warn_cstring(reason);
        }
        CovarianceRefusal::StateCovarianceNotPositiveDefinite {
            min_correlation_eigenvalue,
            axis,
        } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_NOT_POSITIVE_DEFINITE;
            r.value = *min_correlation_eigenvalue;
            r.axis = *axis as u64;
        }
        CovarianceRefusal::StateCovarianceZeroVarianceAxis { axis } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS;
            r.axis = *axis as u64;
        }
        CovarianceRefusal::RowCovarianceUnpublishable { epoch, reason } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_UNPUBLISHABLE;
            r.epoch = epoch.mjd_tdb();
            r.detail = warn_cstring(reason);
        }
        CovarianceRefusal::RowCovarianceWithoutProvenance { epoch } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_WITHOUT_PROVENANCE;
            r.epoch = epoch.mjd_tdb();
        }
        CovarianceRefusal::MixtureNoSurvivingComponent {
            epoch,
            n_components_total,
            n_failed,
            n_curvature_refused,
            n_sky_linearization_refused,
        } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_MIXTURE_NO_SURVIVING_COMPONENT;
            r.epoch = epoch.mjd_tdb();
            r.n_components_total = *n_components_total as u64;
            r.n_failed = *n_failed as u64;
            r.n_curvature_refused = *n_curvature_refused as u64;
            r.n_sky_linearization_refused = *n_sky_linearization_refused as u64;
        }
        CovarianceRefusal::AutoMonteCarloUnavailable { epochs, why } => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE;
            (r.epochs, r.num_epochs) = boxed_slice(epochs.iter().map(|e| e.mjd_tdb()).collect());
            r.detail = warn_cstring(why);
        }
        CovarianceRefusal::SampledMemberAberratedStateMissing => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_MISSING;
        }
        CovarianceRefusal::NominalAberratedStateMissing => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_NOMINAL_ABERRATED_STATE_MISSING;
        }
        CovarianceRefusal::SampledMemberAberratedStateNonFinite => {
            r.code = EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_NON_FINITE;
        }
        // `#[non_exhaustive]` upstream: a refusal added after this build is
        // named unrecognized; the warning's message states it.
        _ => r.code = EMPYREAN_COVARIANCE_REFUSAL_UNRECOGNIZED,
    }
    r
}

unsafe fn free_warning_fields(r: &mut EmpyreanPropagationWarning) {
    for p in [
        r.orbit_id,
        r.other_orbit_id,
        r.obs_code,
        r.body_name,
        r.label,
        r.detail,
        r.message,
        r.refusal.detail,
    ] {
        unsafe { free_cstr(p) };
    }
    unsafe {
        free_boxed_slice(r.member_indices, r.num_member_indices);
        free_boxed_slice(r.member_failures, r.num_member_failures);
        free_boxed_slice(r.values, r.num_values);
        free_boxed_slice(r.refusal.epochs, r.refusal.num_epochs);
    }
}

/// Free an owned array of warning records and everything it owns.
pub(crate) unsafe fn free_warning_records(ptr: *mut EmpyreanPropagationWarning, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    let mut records = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    for r in records.iter_mut() {
        unsafe { free_warning_fields(r) };
    }
}

/// An owned array of records for the engine's propagation warnings, in the
/// engine's order; empty is a null pointer with count zero.
pub(crate) fn propagation_warnings_to_c(
    warnings: &[PropagationWarning],
) -> (*mut EmpyreanPropagationWarning, usize) {
    boxed_slice(warnings.iter().map(propagation_warning_to_c).collect())
}

/// An owned array of records for the engine's ephemeris warnings, in the
/// engine's order.
pub(crate) fn ephemeris_warnings_to_c(
    warnings: &[EphemerisWarning],
) -> (*mut EmpyreanPropagationWarning, usize) {
    boxed_slice(warnings.iter().map(ephemeris_warning_to_c).collect())
}

/// Rename the positional `"orbit_{i}"` ids the engine saw to the ids the
/// caller's batch carries.
///
/// An ephemeris batch reaches the engine under positional ids, so its
/// warnings name `"orbit_0"` where the caller said something else; this is
/// the inverse mapping, applied to both orbit slots of every record. Every id
/// the engine saw is positional, so a record's id of the form `"orbit_{i}"`
/// with `i` inside the batch is always the positional one, whatever the
/// caller's own ids look like; any other id is left as it is.
pub(crate) fn remap_positional_orbit_ids(
    records: *mut EmpyreanPropagationWarning,
    n: usize,
    caller_ids: &[String],
) {
    if records.is_null() || n == 0 {
        return;
    }
    let records = unsafe { std::slice::from_raw_parts_mut(records, n) };
    for r in records.iter_mut() {
        // The engine's own sentence names the orbit it saw. The positional id
        // is a token this boundary put there, so it is renamed as a whole
        // token in the sentence too, and anything that merely contains it
        // (`orbit_10` inside a batch of ten, a longer word) is left alone.
        if !r.message.is_null() {
            let text = unsafe { CStr::from_ptr(r.message) }
                .to_string_lossy()
                .into_owned();
            let renamed = rename_positional_tokens(&text, caller_ids);
            if renamed != text {
                unsafe { drop(CString::from_raw(r.message)) };
                r.message = warn_cstring(&renamed);
            }
        }
        for slot in [&mut r.orbit_id, &mut r.other_orbit_id] {
            if slot.is_null() {
                continue;
            }
            let current = unsafe { CStr::from_ptr(*slot) }
                .to_string_lossy()
                .into_owned();
            let Some(i) = current
                .strip_prefix("orbit_")
                .and_then(|t: &str| t.parse::<usize>().ok())
                .filter(|i| format!("orbit_{i}") == current)
            else {
                continue;
            };
            if let Some(caller) = caller_ids.get(i).filter(|c| **c != current) {
                unsafe { drop(CString::from_raw(*slot)) };
                *slot = warn_cstring(caller);
            }
        }
    }
}

/// `text` with every whole-token `orbit_{i}` (`i` inside the batch, no leading
/// zero) renamed to the caller's id `i`. A token is bounded by anything that
/// is not a letter, a digit or an underscore.
pub(crate) fn rename_positional_tokens(text: &str, caller_ids: &[String]) -> String {
    let bytes = text.as_bytes();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if text[i..].starts_with("orbit_") && (i == 0 || !word(bytes[i - 1])) {
            let digits = bytes[i + 6..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            let end = i + 6 + digits;
            if digits > 0 && (end == bytes.len() || !word(bytes[end])) {
                let token = &text[i..end];
                let renamed = token[6..]
                    .parse::<usize>()
                    .ok()
                    .filter(|k| format!("orbit_{k}") == token)
                    .and_then(|k| caller_ids.get(k));
                if let Some(caller) = renamed {
                    out.push_str(caller);
                    i = end;
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().expect("a char at a boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Free an array of warning records returned by a call that hands one out
/// directly (the coordinate and orbit transforms). A result that owns its
/// warnings frees them with itself; passing those here is a double free.
/// Null or a zero count is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_warnings_free(
    warnings: *mut EmpyreanPropagationWarning,
    num_warnings: usize,
) {
    let _ = std::panic::catch_unwind(|| unsafe { free_warning_records(warnings, num_warnings) });
}

// ---- codes ---------------------------------------------------------------

/// `BPCFallbackToIAU`. Fields: `body` in `body`; `frame` in `frame`; `first_epoch` in `epoch`; `last_epoch` in `other_epoch`; `sample_count` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_BPC_FALLBACK_TO_IAU: i32 = 1;
/// `EncounterUnderResolved`. Fields: `orbit_id` in `orbit_id`; `n_steps` in `count`; `worst_error_over_epsilon` in `value`; `worst_epoch` in `epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_UNDER_RESOLVED: i32 = 2;
/// `EnrichmentBPCOutOfRange`. Fields: `body` in `body`; `orbit_id` in `orbit_id`; `event_epoch` in `epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BPC_OUT_OF_RANGE: i32 = 3;
/// `EnrichmentBodyNotInCatalog`. Fields: `body` in `body`; `n_events` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BODY_NOT_IN_CATALOG: i32 = 4;
/// `EnrichmentDistanceThresholdSkip`. Fields: `body` in `body`; `n_events` in `count`; `threshold_radii` in `value`.
pub const EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_DISTANCE_THRESHOLD_SKIP: i32 = 5;
/// `EnrichmentPossibleImpactUnmatched`. Fields: `orbit_id` in `orbit_id`; `body` in `body`; `epoch` in `epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_POSSIBLE_IMPACT_UNMATCHED: i32 = 6;
/// `ResolvedKindLengthMismatch`. Fields: `orbit_id` in `orbit_id`; `expected_chain_len` in `count`; `got_kinds_len` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_RESOLVED_KIND_LENGTH_MISMATCH: i32 = 7;
/// `BackwardTriggerNotApplied`. Fields: `orbit_id` in `orbit_id`; `event` in `event`; `epoch` in `epoch`; `applied_trigger_epoch` in `other_epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_BACKWARD_TRIGGER_NOT_APPLIED: i32 = 8;
/// `SigmaPointCloudIncomplete`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `nodes_delivered` in `count`; `nodes_expected` in `other_count`; `nodes_impacted` in `third_count`; `nodes_failed` in `fourth_count`; `failed_node_indices` in `member_indices`; `failed_node_reasons` in `member_failures`.
pub const EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_INCOMPLETE: i32 = 9;
/// `SigmaPointCloudNonFinite`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `nodes_delivered` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_NON_FINITE: i32 = 10;
/// `CovarianceWithheld`. Fields: `orbit_id` in `orbit_id`; `reason` in `refusal`.
pub const EMPYREAN_PROPAGATION_WARNING_COVARIANCE_WITHHELD: i32 = 11;
/// `MonteCarloEnsembleIncomplete`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `samples_delivered` in `count`; `samples_expected` in `other_count`; `samples_impacted` in `third_count`; `samples_failed` in `fourth_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_INCOMPLETE: i32 = 12;
/// `MonteCarloEncounterUnseeded`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `leg_end` in `epoch`; `samples_with_close_approaches` in `count`; `samples_with_contacts` in `other_count`; `unresolved` in `third_count`; `failed` in `fourth_count`; `samples_expected` in `fifth_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENCOUNTER_UNSEEDED: i32 = 13;
/// `EncounterTimingNotSeparable`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `sigma_t_days` in `value`; `neighbour_t_ca` in `other_epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_TIMING_NOT_SEPARABLE: i32 = 14;
/// `EnsembleUnresolvedAtHorizon`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `method` in `label`; `unresolved` in `count`; `failed` in `other_count`; `resolved` in `third_count`; `total` in `fourth_count`.
pub const EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_UNRESOLVED_AT_HORIZON: i32 = 15;
/// `MixtureComponentCurvatureRefused`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `refused_leaves` in `count`; `refused_weight` in `value`; `total_leaves` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_CURVATURE_REFUSED: i32 = 16;
/// `MixtureComponentBudgetExhausted`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `depth` in `count`; `split_criterion` in `value`; `entropy_split_indicated` in `flag`.
pub const EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_BUDGET_EXHAUSTED: i32 = 17;
/// `CloseApproachZoneOriginUnreachable`. Fields: `orbit_id` in `orbit_id`; `origin` in `body`; `context` in `label`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_ZONE_ORIGIN_UNREACHABLE: i32 = 18;
/// `MonteCarloNoSampledPeriapsis`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `nominal_miss_distance_km` in `value`; `resolved` in `count`; `total` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_NO_SAMPLED_PERIAPSIS: i32 = 19;
/// `MonteCarloCrossingAmbiguous`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `member_index` in `index`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CROSSING_AMBIGUOUS: i32 = 20;
/// `EnsembleHorizonRefused`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `method` in `label`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_HORIZON_REFUSED: i32 = 21;
/// `MixtureSplitRefused`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `depth` in `count`; `reason` in `detail`; `note` in `label`.
pub const EMPYREAN_PROPAGATION_WARNING_MIXTURE_SPLIT_REFUSED: i32 = 22;
/// `CloseApproachOpenAtHorizon`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_entry` in `epoch`; `last_distance_km` in `value`.
pub const EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_OPEN_AT_HORIZON: i32 = 23;
/// `MonteCarloEnsembleBelowFloor`. Fields: `orbit_id` in `orbit_id`; `n_samples` in `count`; `floor` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR: i32 = 24;
/// `MonteCarloConditionedOnSurvival`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `samples_survived` in `count`; `samples_impacted` in `other_count`; `samples_expected` in `third_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL: i32 = 25;
/// `MonteCarloConditionedOnPhysicalHistory`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `members_kept` in `count`; `members_removed` in `other_count`; `samples_expected` in `third_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY: i32 = 26;
/// `MonteCarloMembersFailed`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `samples_failed` in `count`; `failed_member_indices` in `member_indices`; `failed_member_reasons` in `member_failures`; `samples_impacted` in `other_count`; `samples_expected` in `third_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FAILED: i32 = 27;
/// `MonteCarloSurvivorsBelowFloor`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `samples_survived` in `count`; `samples_impacted` in `other_count`; `floor` in `third_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_SURVIVORS_BELOW_FLOOR: i32 = 28;
/// `RowPastNominalImpact`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `impact_epoch` in `other_epoch`; `body_origin` in `body`.
pub const EMPYREAN_PROPAGATION_WARNING_ROW_PAST_NOMINAL_IMPACT: i32 = 29;
/// `PinnedStateWithoutBPC`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `impact_epoch` in `other_epoch`; `body_origin` in `body`; `bpc_loaded` in `flag`.
pub const EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_WITHOUT_BPC: i32 = 30;
/// `RowBeforeNominalEgress`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `egress_epoch` in `other_epoch`; `body_origin` in `body`.
pub const EMPYREAN_PROPAGATION_WARNING_ROW_BEFORE_NOMINAL_EGRESS: i32 = 31;
/// `PinnedStateBeforeEgressWithoutBPC`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `egress_epoch` in `other_epoch`; `body_origin` in `body`; `bpc_loaded` in `flag`.
pub const EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC: i32 = 32;
/// `SecondOrderRefusedAtCloseApproach`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `t_ca` in `epoch`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_SECOND_ORDER_REFUSED_AT_CLOSE_APPROACH: i32 = 33;
/// `DenseEncounterMarginalRefusedForeignCache`. Fields: `orbit_id` in `orbit_id`; `cache_owner_orbit_id` in `other_orbit_id`; `n_nodes` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_MARGINAL_REFUSED_FOREIGN_CACHE: i32 = 34;
/// `DenseEncounterCovarianceUnpublishable`. Fields: `orbit_id` in `orbit_id`; `epoch` in `epoch`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_COVARIANCE_UNPUBLISHABLE: i32 = 35;
/// `DenseEncounterSkippedNoTrajectory`. Fields: `orbit_id` in `orbit_id`; `n_close_approaches` in `count`; `n_encounter_spans` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_SKIPPED_NO_TRAJECTORY: i32 = 36;
/// `StateCovarianceClampedToPositiveSemidefinite`. Fields: `orbit_id` in `orbit_id`; `min_correlation_eigenvalue` in `value`; `clamped_count` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_STATE_COVARIANCE_CLAMPED_TO_POSITIVE_SEMIDEFINITE: i32 = 37;
/// `ParameterJointClampedToPositiveSemidefinite`. Fields: `orbit_id` in `orbit_id`; `min_correlation_eigenvalue` in `value`; `clamped_count` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_PARAMETER_JOINT_CLAMPED_TO_POSITIVE_SEMIDEFINITE: i32 = 38;
/// `AutoCaptureWithoutLadderZone`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `segment_start` in `epoch`; `segment_end` in `other_epoch`; `n_suppressed_close_approaches` in `count`.
pub const EMPYREAN_PROPAGATION_WARNING_AUTO_CAPTURE_WITHOUT_LADDER_ZONE: i32 = 39;
/// `SigmaPointNodesFromEigenFactor`. Fields: `orbit_id` in `orbit_id`; `estimated_axes` in `count`; `numerical_rank` in `other_count`; `min_correlation_eigenvalue` in `value`; `clamped_count` in `third_count`.
pub const EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_NODES_FROM_EIGEN_FACTOR: i32 = 40;
/// `MonteCarloMembersFromEigenFactor`. Fields: `orbit_id` in `orbit_id`; `estimated_axes` in `count`; `min_correlation_eigenvalue` in `value`; `clamped_count` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR: i32 = 41;
/// `InputRecentredOnFirstMoment`. Fields: `orbit_id` in `orbit_id`; `kind` in `kind`; `shift` in `values`.
pub const EMPYREAN_PROPAGATION_WARNING_INPUT_RECENTRED_ON_FIRST_MOMENT: i32 = 42;
/// `ExpansionAssessmentFailed`. Fields: `orbit_id` in `orbit_id`; `reason` in `detail`.
pub const EMPYREAN_PROPAGATION_WARNING_EXPANSION_ASSESSMENT_FAILED: i32 = 43;
/// `CaptureTransitionUnconverged`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `epoch` in `epoch`; `exit` in `kind`/`label`; `residual` in `value`.
pub const EMPYREAN_PROPAGATION_WARNING_CAPTURE_TRANSITION_UNCONVERGED: i32 = 44;
/// `DenseSolveBodyStateUnavailable`. Fields: `orbit_id` in `orbit_id`; `body_origin` in `body`; `kind` in `kind`; `epoch` in `epoch`.
pub const EMPYREAN_PROPAGATION_WARNING_DENSE_SOLVE_BODY_STATE_UNAVAILABLE: i32 = 45;
/// `AutoMonteCarloTargetNotMet`. Fields: `orbit_id` in `orbit_id`; `n` in `count`; `achieved` in `value`; `tolerance` in `other_value`.
pub const EMPYREAN_PROPAGATION_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET: i32 = 46;
/// `RowsPastPossibleDestruction`. Fields: `orbit_id` in `orbit_id`; `encounter_epoch` in `epoch`; `body_origin` in `body`; `destruction_probability` (the best estimate) in `value`; `destruction_probability_upper` (the bound the decision reads, equal to `destruction_probability` unless the object is captured, or an encounter's target-plane covariance is stretched so far that its determinant is rounding error and the bound also covers the minor axis the rounding hides) in `other_value`; `onset_epoch` (the first perigee at which the bound is too large; the rows counted lie past it, which inside a capture can come before or after `epoch`) in `other_epoch`; `n_rows` in `count`; `n_perigees` in `other_count`.
pub const EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION: i32 = 47;
/// `DestructionProbabilityNotMeasured`. Fields: `orbit_id` in `orbit_id`; `encounter_epoch` in `epoch`; `body_origin` in `body`; `method` (the rung the perigee was read at) in `kind`; `n_rows` in `count`. The destruction probability at this perigee was not measured, and is never to be read as zero: `Auto` climbs such rows to Monte Carlo.
pub const EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED: i32 = 48;
/// `ThrustCovarianceDisagreesWithRecord`. Fields: `orbit_id` in `orbit_id`;
/// `segment` (the burn with the largest difference, its index in the record's
/// correction covariances) in `index`; `sigma` (the largest excess of an entry
/// of the record's block over the joint's own, beyond what a turn between the
/// integration frames rounds, in sigma units) in `value`. The joint's own block
/// flew; the record's was only compared with it.
pub const EMPYREAN_PROPAGATION_WARNING_THRUST_COVARIANCE_DISAGREES_WITH_RECORD: i32 = 49;
/// `AutoUncertaintyResolvedToFirstOrder`. Fields: `entry_point` in `label`.
pub const EMPYREAN_EPHEMERIS_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER: i32 = 101;
/// `SensitivityChainSkipped`. Fields: `row_index` in `index`; `orbit_id` in `orbit_id`; `obs_code` in `obs_code`; `reason` in `label`.
pub const EMPYREAN_EPHEMERIS_WARNING_SENSITIVITY_CHAIN_SKIPPED: i32 = 102;
/// `CacheUpdateSkipped`. Fields: `obs_code` in `obs_code`; `reason` in `label`.
pub const EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_SKIPPED: i32 = 103;
/// `CacheUpdateUsedCachedJoint`. Fields: `solved_width` in `count`.
pub const EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_USED_CACHED_JOINT: i32 = 104;
/// `CacheUpdateDeltaExceedsActiveWidth`. Fields: `active_width` in `count`; `delta_len` in `other_count`.
pub const EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_DELTA_EXCEEDS_ACTIVE_WIDTH: i32 = 105;
/// `EphemerisOverlapSubstitution`. Fields: `orbit_id` in `orbit_id`; `body_name` in `body_name`; `declared_covariance_dropped` in `flag`.
pub const EMPYREAN_EPHEMERIS_WARNING_OVERLAP_SUBSTITUTION: i32 = 106;
/// `EphemerisOverlapExcluded`. Fields: `orbit_id` in `orbit_id`; `body_name` in `body_name`.
pub const EMPYREAN_EPHEMERIS_WARNING_OVERLAP_EXCLUDED: i32 = 107;
/// `HorizonUndecidable`. Fields: `obs_code` in `obs_code`; `geocentric_radius_km` in `value`; `site_band_km` in `other_value`/`third_value`.
pub const EMPYREAN_EPHEMERIS_WARNING_HORIZON_UNDECIDABLE: i32 = 108;
/// `WideHessianPublicationRefused`. Fields: `orbit_id` in `orbit_id`; `active_width` in `count`; `from` in `frame`; `to` in `to_frame`.
pub const EMPYREAN_EPHEMERIS_WARNING_WIDE_HESSIAN_PUBLICATION_REFUSED: i32 = 109;
/// `SampledSkyRowLinearizationExceeded`. Fields: `orbit_id` in `orbit_id`; `obs_index` in `index`; `epoch` in `epoch`; `max_separation_rad` in `value`; `bound_rad` in `other_value`.
pub const EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_LINEARIZATION_EXCEEDED: i32 = 110;
/// `SampledSkyRowMemberNonFinite`. Fields: `orbit_id` in `orbit_id`; `obs_index` in `index`; `epoch` in `epoch`.
pub const EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_MEMBER_NON_FINITE: i32 = 111;
/// `SampledAberratedCovarianceWithheld`. Fields: `orbit_id` in `orbit_id`; `obs_index` in `index`; `epoch` in `epoch`; `reason` in `refusal`.
pub const EMPYREAN_EPHEMERIS_WARNING_SAMPLED_ABERRATED_COVARIANCE_WITHHELD: i32 = 112;
/// `WideHandInCovarianceWithheld`. Fields: `orbit_id` in `orbit_id`; `handed_in_width` in `count`; `trajectory_solved_width` in `other_count`; `trajectory_declares_joint` in `flag`.
pub const EMPYREAN_EPHEMERIS_WARNING_WIDE_HAND_IN_COVARIANCE_WITHHELD: i32 = 113;
/// `AutoMonteCarloTargetNotMet`. Fields: `orbit_id` in `orbit_id`; `n` in `count`; `achieved` in `value`; `tolerance` in `other_value`.
pub const EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET: i32 = 114;

/// Fill one record from a propagation warning. `PropagationWarning` is matched
/// variant by variant; a variant a newer engine adds arrives under
/// [`EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED`] with its message, never
/// dropped.
#[allow(unreachable_patterns)]
pub(crate) fn propagation_warning_to_c(w: &PropagationWarning) -> EmpyreanPropagationWarning {
    let mut r = blank_warning(w.to_string());
    match w {
        PropagationWarning::BPCFallbackToIAU {
            body,
            frame,
            first_epoch,
            last_epoch,
            sample_count,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_BPC_FALLBACK_TO_IAU;
            r.body = *body;
            r.frame = *frame;
            r.epoch = first_epoch.mjd_tdb();
            r.other_epoch = last_epoch.mjd_tdb();
            r.count = *sample_count as u64;
        }
        PropagationWarning::EncounterUnderResolved {
            orbit_id,
            n_steps,
            worst_error_over_epsilon,
            worst_epoch,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_UNDER_RESOLVED;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *n_steps;
            r.value = (*worst_error_over_epsilon).unwrap_or(f64::NAN);
            r.epoch = worst_epoch.mjd_tdb();
        }
        PropagationWarning::EnrichmentBPCOutOfRange {
            body,
            orbit_id,
            event_epoch,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BPC_OUT_OF_RANGE;
            r.body = origin_naif(body);
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = event_epoch.mjd_tdb();
        }
        PropagationWarning::EnrichmentBodyNotInCatalog { body, n_events } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BODY_NOT_IN_CATALOG;
            r.body = origin_naif(body);
            r.count = *n_events as u64;
        }
        PropagationWarning::EnrichmentDistanceThresholdSkip {
            body,
            n_events,
            threshold_radii,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_DISTANCE_THRESHOLD_SKIP;
            r.body = origin_naif(body);
            r.count = *n_events as u64;
            r.value = *threshold_radii;
        }
        PropagationWarning::EnrichmentPossibleImpactUnmatched {
            orbit_id,
            body,
            epoch,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_POSSIBLE_IMPACT_UNMATCHED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body);
            r.epoch = epoch.mjd_tdb();
        }
        PropagationWarning::ResolvedKindLengthMismatch {
            orbit_id,
            expected_chain_len,
            got_kinds_len,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_RESOLVED_KIND_LENGTH_MISMATCH;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *expected_chain_len as u64;
            r.other_count = *got_kinds_len as u64;
        }
        PropagationWarning::BackwardTriggerNotApplied {
            orbit_id,
            event,
            epoch,
            applied_trigger_epoch,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_BACKWARD_TRIGGER_NOT_APPLIED;
            r.orbit_id = warn_cstring(orbit_id);
            r.event = stop_event_to_c(event);
            r.epoch = epoch.mjd_tdb();
            r.other_epoch = applied_trigger_epoch.mjd_tdb();
        }
        PropagationWarning::SigmaPointCloudIncomplete {
            orbit_id,
            epoch,
            nodes_delivered,
            nodes_expected,
            nodes_impacted,
            nodes_failed,
            failed_node_indices,
            failed_node_reasons,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_INCOMPLETE;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *nodes_delivered as u64;
            r.other_count = *nodes_expected as u64;
            r.third_count = *nodes_impacted as u64;
            r.fourth_count = *nodes_failed as u64;
            (r.member_indices, r.num_member_indices) =
                boxed_slice(failed_node_indices.iter().map(|v| *v as u64).collect());
            (r.member_failures, r.num_member_failures) = boxed_slice(
                failed_node_reasons
                    .iter()
                    .map(|m| member_failure_to_c(*m))
                    .collect(),
            );
        }
        PropagationWarning::SigmaPointCloudNonFinite {
            orbit_id,
            epoch,
            nodes_delivered,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_NON_FINITE;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *nodes_delivered as u64;
        }
        PropagationWarning::CovarianceWithheld { orbit_id, reason } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_COVARIANCE_WITHHELD;
            r.orbit_id = warn_cstring(orbit_id);
            r.refusal = covariance_refusal_to_c(reason);
        }
        PropagationWarning::MonteCarloEnsembleIncomplete {
            orbit_id,
            epoch,
            samples_delivered,
            samples_expected,
            samples_impacted,
            samples_failed,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_INCOMPLETE;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *samples_delivered as u64;
            r.other_count = *samples_expected as u64;
            r.third_count = *samples_impacted as u64;
            r.fourth_count = *samples_failed as u64;
        }
        PropagationWarning::MonteCarloEncounterUnseeded {
            orbit_id,
            body_origin,
            leg_end,
            samples_with_close_approaches,
            samples_with_contacts,
            unresolved,
            failed,
            samples_expected,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENCOUNTER_UNSEEDED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = leg_end.mjd_tdb();
            r.count = *samples_with_close_approaches as u64;
            r.other_count = *samples_with_contacts as u64;
            r.third_count = *unresolved as u64;
            r.fourth_count = *failed as u64;
            r.fifth_count = *samples_expected as u64;
        }
        PropagationWarning::EncounterTimingNotSeparable {
            orbit_id,
            body_origin,
            t_ca,
            sigma_t_days,
            neighbour_t_ca,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_TIMING_NOT_SEPARABLE;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.value = *sigma_t_days;
            r.other_epoch = neighbour_t_ca.mjd_tdb();
        }
        PropagationWarning::EnsembleUnresolvedAtHorizon {
            orbit_id,
            body_origin,
            t_ca,
            method,
            unresolved,
            failed,
            resolved,
            total,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_UNRESOLVED_AT_HORIZON;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.label = warn_cstring(method);
            r.count = *unresolved as u64;
            r.other_count = *failed as u64;
            r.third_count = *resolved as u64;
            r.fourth_count = *total as u64;
        }
        PropagationWarning::MixtureComponentCurvatureRefused {
            orbit_id,
            body_origin,
            t_ca,
            refused_leaves,
            refused_weight,
            total_leaves,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_CURVATURE_REFUSED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.count = *refused_leaves as u64;
            r.value = *refused_weight;
            r.other_count = *total_leaves as u64;
        }
        PropagationWarning::MixtureComponentBudgetExhausted {
            orbit_id,
            body_origin,
            t_ca,
            depth,
            split_criterion,
            entropy_split_indicated,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_BUDGET_EXHAUSTED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.count = *depth as u64;
            r.value = *split_criterion;
            r.flag = i32::from(*entropy_split_indicated);
        }
        PropagationWarning::CloseApproachZoneOriginUnreachable {
            orbit_id,
            origin,
            context,
            reason,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_ZONE_ORIGIN_UNREACHABLE;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(origin);
            r.label = warn_cstring(context);
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::MonteCarloNoSampledPeriapsis {
            orbit_id,
            body_origin,
            t_ca,
            nominal_miss_distance_km,
            resolved,
            total,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_NO_SAMPLED_PERIAPSIS;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.value = *nominal_miss_distance_km;
            r.count = *resolved as u64;
            r.other_count = *total as u64;
        }
        PropagationWarning::MonteCarloCrossingAmbiguous {
            orbit_id,
            body_origin,
            t_ca,
            member_index,
            reason,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CROSSING_AMBIGUOUS;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.index = *member_index as u64;
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::EnsembleHorizonRefused {
            orbit_id,
            body_origin,
            t_ca,
            method,
            reason,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_HORIZON_REFUSED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.label = warn_cstring(method);
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::MixtureSplitRefused {
            orbit_id,
            body_origin,
            t_ca,
            depth,
            reason,
            note,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MIXTURE_SPLIT_REFUSED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.count = *depth as u64;
            r.detail = warn_cstring(reason);
            r.label = warn_cstring(note);
        }
        PropagationWarning::CloseApproachOpenAtHorizon {
            orbit_id,
            body_origin,
            t_entry,
            last_distance_km,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_OPEN_AT_HORIZON;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_entry.mjd_tdb();
            r.value = *last_distance_km;
        }
        PropagationWarning::MonteCarloEnsembleBelowFloor {
            orbit_id,
            n_samples,
            floor,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *n_samples as u64;
            r.other_count = *floor as u64;
        }
        PropagationWarning::MonteCarloConditionedOnSurvival {
            orbit_id,
            epoch,
            samples_survived,
            samples_impacted,
            samples_expected,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *samples_survived as u64;
            r.other_count = *samples_impacted as u64;
            r.third_count = *samples_expected as u64;
        }
        PropagationWarning::MonteCarloConditionedOnPhysicalHistory {
            orbit_id,
            epoch,
            members_kept,
            members_removed,
            samples_expected,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *members_kept as u64;
            r.other_count = *members_removed as u64;
            r.third_count = *samples_expected as u64;
        }
        PropagationWarning::MonteCarloMembersFailed {
            orbit_id,
            epoch,
            samples_failed,
            failed_member_indices,
            failed_member_reasons,
            samples_impacted,
            samples_expected,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FAILED;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *samples_failed as u64;
            (r.member_indices, r.num_member_indices) =
                boxed_slice(failed_member_indices.iter().map(|v| *v as u64).collect());
            (r.member_failures, r.num_member_failures) = boxed_slice(
                failed_member_reasons
                    .iter()
                    .map(|m| member_failure_to_c(*m))
                    .collect(),
            );
            r.other_count = *samples_impacted as u64;
            r.third_count = *samples_expected as u64;
        }
        PropagationWarning::MonteCarloSurvivorsBelowFloor {
            orbit_id,
            epoch,
            samples_survived,
            samples_impacted,
            floor,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_SURVIVORS_BELOW_FLOOR;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.count = *samples_survived as u64;
            r.other_count = *samples_impacted as u64;
            r.third_count = *floor as u64;
        }
        PropagationWarning::RowPastNominalImpact {
            orbit_id,
            epoch,
            impact_epoch,
            body_origin,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ROW_PAST_NOMINAL_IMPACT;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.other_epoch = impact_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
        }
        PropagationWarning::PinnedStateWithoutBPC {
            orbit_id,
            epoch,
            impact_epoch,
            body_origin,
            bpc_loaded,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_WITHOUT_BPC;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.other_epoch = impact_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
            r.flag = i32::from(*bpc_loaded);
        }
        PropagationWarning::RowBeforeNominalEgress {
            orbit_id,
            epoch,
            egress_epoch,
            body_origin,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ROW_BEFORE_NOMINAL_EGRESS;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.other_epoch = egress_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
        }
        PropagationWarning::PinnedStateBeforeEgressWithoutBPC {
            orbit_id,
            epoch,
            egress_epoch,
            body_origin,
            bpc_loaded,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.other_epoch = egress_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
            r.flag = i32::from(*bpc_loaded);
        }
        PropagationWarning::SecondOrderRefusedAtCloseApproach {
            orbit_id,
            body_origin,
            t_ca,
            reason,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_SECOND_ORDER_REFUSED_AT_CLOSE_APPROACH;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = t_ca.mjd_tdb();
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::DenseEncounterMarginalRefusedForeignCache {
            orbit_id,
            cache_owner_orbit_id,
            n_nodes,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_MARGINAL_REFUSED_FOREIGN_CACHE;
            r.orbit_id = warn_cstring(orbit_id);
            r.other_orbit_id = warn_cstring(cache_owner_orbit_id);
            r.count = *n_nodes as u64;
        }
        PropagationWarning::DenseEncounterCovarianceUnpublishable {
            orbit_id,
            epoch,
            reason,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_COVARIANCE_UNPUBLISHABLE;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = epoch.mjd_tdb();
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::DenseEncounterSkippedNoTrajectory {
            orbit_id,
            n_close_approaches,
            n_encounter_spans,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_SKIPPED_NO_TRAJECTORY;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *n_close_approaches as u64;
            r.other_count = *n_encounter_spans as u64;
        }
        PropagationWarning::StateCovarianceClampedToPositiveSemidefinite {
            orbit_id,
            min_correlation_eigenvalue,
            clamped_count,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_STATE_COVARIANCE_CLAMPED_TO_POSITIVE_SEMIDEFINITE;
            r.orbit_id = warn_cstring(orbit_id);
            r.value = *min_correlation_eigenvalue;
            r.count = *clamped_count as u64;
        }
        PropagationWarning::ParameterJointClampedToPositiveSemidefinite {
            orbit_id,
            min_correlation_eigenvalue,
            clamped_count,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_PARAMETER_JOINT_CLAMPED_TO_POSITIVE_SEMIDEFINITE;
            r.orbit_id = warn_cstring(orbit_id);
            r.value = *min_correlation_eigenvalue;
            r.count = *clamped_count as u64;
        }
        PropagationWarning::AutoCaptureWithoutLadderZone {
            orbit_id,
            body_origin,
            segment_start,
            segment_end,
            n_suppressed_close_approaches,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_AUTO_CAPTURE_WITHOUT_LADDER_ZONE;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = segment_start.mjd_tdb();
            r.other_epoch = segment_end.mjd_tdb();
            r.count = *n_suppressed_close_approaches as u64;
        }
        PropagationWarning::SigmaPointNodesFromEigenFactor {
            orbit_id,
            estimated_axes,
            numerical_rank,
            min_correlation_eigenvalue,
            clamped_count,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_NODES_FROM_EIGEN_FACTOR;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *estimated_axes as u64;
            r.other_count = *numerical_rank as u64;
            r.value = *min_correlation_eigenvalue;
            r.third_count = *clamped_count as u64;
        }
        PropagationWarning::MonteCarloMembersFromEigenFactor {
            orbit_id,
            estimated_axes,
            min_correlation_eigenvalue,
            clamped_count,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *estimated_axes as u64;
            r.value = *min_correlation_eigenvalue;
            r.other_count = *clamped_count as u64;
        }
        PropagationWarning::InputRecentredOnFirstMoment {
            orbit_id,
            kind,
            shift,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_INPUT_RECENTRED_ON_FIRST_MOMENT;
            r.orbit_id = warn_cstring(orbit_id);
            r.kind = i32::from(covariance_kind_to_u8(*kind));
            (r.values, r.num_values) = boxed_slice(shift.clone());
        }
        PropagationWarning::ExpansionAssessmentFailed { orbit_id, reason } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_EXPANSION_ASSESSMENT_FAILED;
            r.orbit_id = warn_cstring(orbit_id);
            r.detail = warn_cstring(reason);
        }
        PropagationWarning::CaptureTransitionUnconverged {
            orbit_id,
            body_origin,
            epoch,
            exit,
            residual,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_CAPTURE_TRANSITION_UNCONVERGED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.epoch = epoch.mjd_tdb();
            r.kind = bisection_exit_to_c(exit);
            // The name rides along for a reader; the code is matched by path.
            r.label = warn_cstring(&format!("{exit:?}"));
            r.value = *residual;
        }
        PropagationWarning::DenseSolveBodyStateUnavailable {
            orbit_id,
            body_origin,
            kind,
            epoch,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_DENSE_SOLVE_BODY_STATE_UNAVAILABLE;
            r.orbit_id = warn_cstring(orbit_id);
            r.body = origin_naif(body_origin);
            r.kind = dense_solve_kind_to_c(*kind);
            r.epoch = epoch.mjd_tdb();
        }
        PropagationWarning::AutoMonteCarloTargetNotMet {
            orbit_id,
            n,
            achieved,
            tolerance,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *n as u64;
            r.value = *achieved;
            r.other_value = *tolerance;
        }
        PropagationWarning::RowsPastPossibleDestruction {
            orbit_id,
            encounter_epoch,
            body_origin,
            destruction_probability,
            destruction_probability_upper,
            n_perigees,
            onset_epoch,
            n_rows,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = encounter_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
            r.value = *destruction_probability;
            r.other_value = *destruction_probability_upper;
            r.other_epoch = onset_epoch.mjd_tdb();
            r.count = *n_rows as u64;
            r.other_count = *n_perigees as u64;
        }
        PropagationWarning::DestructionProbabilityNotMeasured {
            orbit_id,
            encounter_epoch,
            body_origin,
            method,
            n_rows,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED;
            r.orbit_id = warn_cstring(orbit_id);
            r.epoch = encounter_epoch.mjd_tdb();
            r.body = origin_naif(body_origin);
            r.kind = i32::from(covariance_kind_to_u8(*method));
            r.count = *n_rows as u64;
        }
        PropagationWarning::ThrustCovarianceDisagreesWithRecord {
            orbit_id,
            segment,
            sigma,
        } => {
            r.code = EMPYREAN_PROPAGATION_WARNING_THRUST_COVARIANCE_DISAGREES_WITH_RECORD;
            r.orbit_id = warn_cstring(orbit_id);
            r.index = *segment as u64;
            r.value = *sigma;
        }
        _ => {}
    }
    r
}

/// Fill one record from an ephemeris warning: the engine's relayed
/// propagation warnings keep their own codes, the ephemeris-only kinds take
/// the `EMPYREAN_EPHEMERIS_WARNING_*` range, and a kind a newer engine adds
/// arrives as unrecognized with its message.
#[allow(unreachable_patterns)]
pub(crate) fn ephemeris_warning_to_c(w: &EphemerisWarning) -> EmpyreanPropagationWarning {
    let mut r = blank_warning(w.to_string());
    match w {
        EphemerisWarning::Propagation(p) => return propagation_warning_to_c(p),
        EphemerisWarning::AutoUncertaintyResolvedToFirstOrder { entry_point } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER;
            r.label = warn_cstring(entry_point);
        }
        EphemerisWarning::SensitivityChainSkipped {
            row_index,
            orbit_id,
            obs_code,
            reason,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_SENSITIVITY_CHAIN_SKIPPED;
            r.index = *row_index as u64;
            r.orbit_id = warn_cstring(orbit_id);
            if let Some(v) = obs_code {
                r.obs_code = warn_cstring(v);
            }
            r.label = warn_cstring(reason);
        }
        EphemerisWarning::CacheUpdateSkipped { obs_code, reason } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_SKIPPED;
            if let Some(v) = obs_code {
                r.obs_code = warn_cstring(v);
            }
            r.label = warn_cstring(reason);
        }
        EphemerisWarning::CacheUpdateUsedCachedJoint { solved_width } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_USED_CACHED_JOINT;
            r.count = *solved_width as u64;
        }
        EphemerisWarning::CacheUpdateDeltaExceedsActiveWidth {
            active_width,
            delta_len,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_DELTA_EXCEEDS_ACTIVE_WIDTH;
            r.count = *active_width as u64;
            r.other_count = *delta_len as u64;
        }
        EphemerisWarning::EphemerisOverlapSubstitution {
            orbit_id,
            body_name,
            declared_covariance_dropped,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_OVERLAP_SUBSTITUTION;
            r.orbit_id = warn_cstring(orbit_id);
            r.body_name = warn_cstring(body_name);
            r.flag = i32::from(*declared_covariance_dropped);
        }
        EphemerisWarning::EphemerisOverlapExcluded {
            orbit_id,
            body_name,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_OVERLAP_EXCLUDED;
            r.orbit_id = warn_cstring(orbit_id);
            r.body_name = warn_cstring(body_name);
        }
        EphemerisWarning::HorizonUndecidable {
            obs_code,
            geocentric_radius_km,
            site_band_km,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_HORIZON_UNDECIDABLE;
            r.obs_code = warn_cstring(obs_code);
            r.value = *geocentric_radius_km;
            r.other_value = site_band_km.0;
            r.third_value = site_band_km.1;
        }
        EphemerisWarning::WideHessianPublicationRefused {
            orbit_id,
            active_width,
            from,
            to,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_WIDE_HESSIAN_PUBLICATION_REFUSED;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *active_width as u64;
            r.frame = *from as i32;
            r.to_frame = *to as i32;
        }
        EphemerisWarning::SampledSkyRowLinearizationExceeded {
            orbit_id,
            obs_index,
            epoch,
            max_separation_rad,
            bound_rad,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_LINEARIZATION_EXCEEDED;
            r.orbit_id = warn_cstring(orbit_id);
            r.index = *obs_index as u64;
            r.epoch = epoch.mjd_tdb();
            r.value = *max_separation_rad;
            r.other_value = *bound_rad;
        }
        EphemerisWarning::SampledSkyRowMemberNonFinite {
            orbit_id,
            obs_index,
            epoch,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_MEMBER_NON_FINITE;
            r.orbit_id = warn_cstring(orbit_id);
            r.index = *obs_index as u64;
            r.epoch = epoch.mjd_tdb();
        }
        EphemerisWarning::SampledAberratedCovarianceWithheld {
            orbit_id,
            obs_index,
            epoch,
            reason,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_SAMPLED_ABERRATED_COVARIANCE_WITHHELD;
            r.orbit_id = warn_cstring(orbit_id);
            r.index = *obs_index as u64;
            r.epoch = epoch.mjd_tdb();
            r.refusal = covariance_refusal_to_c(reason);
        }
        EphemerisWarning::WideHandInCovarianceWithheld {
            orbit_id,
            handed_in_width,
            trajectory_solved_width,
            trajectory_declares_joint,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_WIDE_HAND_IN_COVARIANCE_WITHHELD;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *handed_in_width as u64;
            if let Some(v) = trajectory_solved_width {
                r.other_count = *v as u64;
            }
            r.flag = i32::from(*trajectory_declares_joint);
        }
        EphemerisWarning::AutoMonteCarloTargetNotMet {
            orbit_id,
            n,
            achieved,
            tolerance,
        } => {
            r.code = EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET;
            r.orbit_id = warn_cstring(orbit_id);
            r.count = *n as u64;
            r.value = *achieved;
            r.other_value = *tolerance;
        }
        _ => {}
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::propagate::{
        EMPYREAN_COVARIANCE_KIND_SECOND_ORDER, EMPYREAN_COVARIANCE_KIND_UNKNOWN,
    };
    use empyrean_core::propagation::CovarianceKind;
    use empyrean_core::{Epoch, Frame};

    fn cstr(p: *mut c_char) -> String {
        assert!(!p.is_null(), "a string slot the variant fills was null");
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }

    /// A record starts with every field not applicable, so a field a kind
    /// does not carry can never read as zero.
    #[test]
    fn a_blank_record_is_unrecognized_and_every_field_is_not_applicable() {
        let r = blank_warning("a newer kind".to_string());
        assert_eq!(r.code, EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED);
        assert_eq!(cstr(r.message), "a newer kind");
        assert_eq!(r.body, EMPYREAN_NAIF_ID_NOT_APPLICABLE);
        for v in [r.frame, r.to_frame, r.event, r.kind, r.flag, r.refusal.code] {
            assert_eq!(v, EMPYREAN_WARNING_NOT_APPLICABLE);
        }
        for v in [
            r.epoch,
            r.other_epoch,
            r.value,
            r.other_value,
            r.third_value,
        ] {
            assert!(v.is_nan());
        }
        for v in [
            r.index,
            r.count,
            r.other_count,
            r.third_count,
            r.fourth_count,
            r.fifth_count,
        ] {
            assert_eq!(v, EMPYREAN_COUNT_NOT_APPLICABLE);
        }
        assert!(r.orbit_id.is_null() && r.member_indices.is_null() && r.values.is_null());
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    /// A present, empty string is not an absent one, and a C string cannot
    /// hold a NUL.
    #[test]
    fn strings_are_never_silently_null() {
        let p = warn_cstring("");
        assert!(!p.is_null());
        assert_eq!(cstr(p), "");
        unsafe { free_cstr(p) };
        let q = warn_cstring("a\0b");
        assert_eq!(cstr(q), "a\u{FFFD}b");
        unsafe { free_cstr(q) };
    }

    #[test]
    fn the_bisection_exit_names_map_and_an_unknown_one_is_unrecognized() {
        for (exit, code) in [
            (BisectionExit::Converged, EMPYREAN_BISECTION_EXIT_CONVERGED),
            (BisectionExit::HBudget, EMPYREAN_BISECTION_EXIT_H_BUDGET),
            (BisectionExit::MaxIter, EMPYREAN_BISECTION_EXIT_MAX_ITER),
            (
                BisectionExit::BodyStateUnavailable,
                EMPYREAN_BISECTION_EXIT_BODY_STATE_UNAVAILABLE,
            ),
            (
                BisectionExit::NonFiniteField,
                EMPYREAN_BISECTION_EXIT_NON_FINITE_FIELD,
            ),
        ] {
            assert_eq!(bisection_exit_to_c(&exit), code, "{exit:?}");
        }
    }

    #[test]
    fn every_covariance_refusal_maps_its_code_and_fields() {
        use CovarianceRefusal as C;
        let ep = Epoch::from_mjd(60000.5);
        let cases: Vec<(C, i32)> = vec![
            (
                C::ParameterBlockNotPositiveSemidefinite { reason: "r".into() },
                EMPYREAN_COVARIANCE_REFUSAL_PARAMETER_BLOCK_NOT_POSITIVE_SEMIDEFINITE,
            ),
            (
                C::SigmaPointConstruction { reason: "r".into() },
                EMPYREAN_COVARIANCE_REFUSAL_SIGMA_POINT_CONSTRUCTION,
            ),
            (
                C::SampledParameterOutOfDomain { reason: "r".into() },
                EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_PARAMETER_OUT_OF_DOMAIN,
            ),
            (
                C::StateCovarianceNotPositiveDefinite {
                    min_correlation_eigenvalue: -0.25,
                    axis: 3,
                },
                EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_NOT_POSITIVE_DEFINITE,
            ),
            (
                C::StateCovarianceZeroVarianceAxis { axis: 4 },
                EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS,
            ),
            (
                C::RowCovarianceUnpublishable {
                    epoch: ep,
                    reason: "r".into(),
                },
                EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_UNPUBLISHABLE,
            ),
            (
                C::RowCovarianceWithoutProvenance { epoch: ep },
                EMPYREAN_COVARIANCE_REFUSAL_ROW_COVARIANCE_WITHOUT_PROVENANCE,
            ),
            (
                C::MixtureNoSurvivingComponent {
                    epoch: ep,
                    n_components_total: 9,
                    n_failed: 2,
                    n_curvature_refused: 3,
                    n_sky_linearization_refused: 4,
                },
                EMPYREAN_COVARIANCE_REFUSAL_MIXTURE_NO_SURVIVING_COMPONENT,
            ),
            (
                C::AutoMonteCarloUnavailable {
                    epochs: vec![ep, Epoch::from_mjd(60001.5)],
                    why: "w".into(),
                },
                EMPYREAN_COVARIANCE_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE,
            ),
            (
                C::SampledMemberAberratedStateMissing,
                EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_MISSING,
            ),
            (
                C::NominalAberratedStateMissing,
                EMPYREAN_COVARIANCE_REFUSAL_NOMINAL_ABERRATED_STATE_MISSING,
            ),
            (
                C::SampledMemberAberratedStateNonFinite,
                EMPYREAN_COVARIANCE_REFUSAL_SAMPLED_MEMBER_ABERRATED_STATE_NON_FINITE,
            ),
        ];
        for (refusal, code) in &cases {
            let mut r = covariance_refusal_to_c(refusal);
            assert_eq!(r.code, *code, "{refusal:?}");
            match refusal {
                C::StateCovarianceNotPositiveDefinite { .. } => {
                    assert_eq!((r.value, r.axis), (-0.25, 3));
                }
                C::StateCovarianceZeroVarianceAxis { .. } => assert_eq!(r.axis, 4),
                C::MixtureNoSurvivingComponent { .. } => {
                    assert_eq!(r.epoch, 60000.5);
                    assert_eq!(
                        (
                            r.n_components_total,
                            r.n_failed,
                            r.n_curvature_refused,
                            r.n_sky_linearization_refused
                        ),
                        (9, 2, 3, 4)
                    );
                }
                C::AutoMonteCarloUnavailable { .. } => {
                    let e = unsafe { std::slice::from_raw_parts(r.epochs, r.num_epochs) };
                    assert_eq!(e, &[60000.5, 60001.5]);
                    assert_eq!(cstr(r.detail), "w");
                }
                C::RowCovarianceUnpublishable { .. } => {
                    assert_eq!(r.epoch, 60000.5);
                    assert_eq!(cstr(r.detail), "r");
                }
                C::RowCovarianceWithoutProvenance { .. } => assert_eq!(r.epoch, 60000.5),
                C::ParameterBlockNotPositiveSemidefinite { .. }
                | C::SigmaPointConstruction { .. }
                | C::SampledParameterOutOfDomain { .. } => assert_eq!(cstr(r.detail), "r"),
                _ => {}
            }
            unsafe {
                free_cstr(r.detail);
                free_boxed_slice(r.epochs, r.num_epochs);
            }
            r.detail = std::ptr::null_mut();
        }
    }

    #[test]
    fn the_covariance_kind_code_is_the_propagation_tag() {
        assert_eq!(
            i32::from(covariance_kind_to_u8(CovarianceKind::SecondOrder)),
            i32::from(EMPYREAN_COVARIANCE_KIND_SECOND_ORDER)
        );
        assert_eq!(i32::from(EMPYREAN_COVARIANCE_KIND_UNKNOWN), 0xFE);
    }

    #[test]
    fn an_array_of_records_frees_and_a_null_array_is_a_no_op() {
        let (p, n) = propagation_warnings_to_c(&[]);
        assert!(p.is_null() && n == 0);
        let w = PropagationWarning::MonteCarloEnsembleBelowFloor {
            orbit_id: "a".into(),
            n_samples: 5,
            floor: 100,
        };
        let (p, n) = propagation_warnings_to_c(&[w.clone(), w]);
        assert_eq!(n, 2);
        unsafe { empyrean_propagation_warnings_free(p, n) };
        unsafe { empyrean_propagation_warnings_free(std::ptr::null_mut(), 3) };
    }

    const _: fn(Frame) = |_| {};

    fn floor_warning(id: &str) -> PropagationWarning {
        PropagationWarning::MonteCarloEnsembleBelowFloor {
            orbit_id: id.into(),
            n_samples: 5,
            floor: 100,
        }
    }

    /// The engine saw the ephemeris batch under positional ids; the records
    /// name the caller's ids again, and an id that is not positional, or
    /// positional beyond the batch, is left as it was.
    #[test]
    fn positional_orbit_ids_go_back_to_the_callers_ids() {
        let (p, n) = propagation_warnings_to_c(&[
            floor_warning("orbit_1"),
            floor_warning("orbit_0"),
            floor_warning("already-named"),
            floor_warning("orbit_9"),
            floor_warning("orbit_01"),
        ]);
        remap_positional_orbit_ids(p, n, &["alpha".to_string(), "beta".to_string()]);
        let ids: Vec<String> = unsafe { std::slice::from_raw_parts(p, n) }
            .iter()
            .map(|r| cstr(r.orbit_id))
            .collect();
        assert_eq!(
            ids,
            ["beta", "alpha", "already-named", "orbit_9", "orbit_01"]
        );
        // The engine's sentence names the same orbit the same way, so it goes
        // back too, token by token.
        let messages: Vec<String> = unsafe { std::slice::from_raw_parts(p, n) }
            .iter()
            .map(|r| cstr(r.message))
            .collect();
        assert!(
            messages[0].contains("beta") && !messages[0].contains("orbit_1"),
            "{}",
            messages[0]
        );
        assert!(
            messages[1].contains("alpha") && !messages[1].contains("orbit_0"),
            "{}",
            messages[1]
        );
        assert!(messages[3].contains("orbit_9"), "{}", messages[3]);
        unsafe { empyrean_propagation_warnings_free(p, n) };
    }

    #[test]
    fn a_positional_token_is_renamed_whole_and_only_whole() {
        let ids = ["alpha".to_string(), "beta".to_string()];
        for (text, want) in [
            (
                "orbit orbit_0: destruction probability",
                "orbit alpha: destruction probability",
            ),
            ("orbit_1, orbit_0 and orbit_1.", "beta, alpha and beta."),
            (
                "my_orbit_0 and orbit_0x and orbit_00",
                "my_orbit_0 and orbit_0x and orbit_00",
            ),
            ("orbit_2 is beyond the batch", "orbit_2 is beyond the batch"),
            ("no id here, ünïcode ok", "no id here, ünïcode ok"),
            ("orbit_", "orbit_"),
        ] {
            assert_eq!(rename_positional_tokens(text, &ids), want, "{text}");
        }
    }

    // One test per engine variant: each field lands in the slot the code's
    // doc names, with its sample value.
    #[test]
    fn maps_bpc_fallback_to_iau() {
        let w = PropagationWarning::BPCFallbackToIAU {
            body: 399,
            frame: 2,
            first_epoch: Epoch::from_mjd(60002.25),
            last_epoch: Epoch::from_mjd(60003.25),
            sample_count: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_PROPAGATION_WARNING_BPC_FALLBACK_TO_IAU);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.body, 399);
        assert_eq!(r.frame, 2);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.other_epoch, 60003.25);
        assert_eq!(r.count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_encounter_under_resolved() {
        let w = PropagationWarning::EncounterUnderResolved {
            orbit_id: "s_orbit_id".to_string(),
            n_steps: 12,
            worst_error_over_epsilon: Some(2.5),
            worst_epoch: Epoch::from_mjd(60003.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_UNDER_RESOLVED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.value, 2.5);
        assert_eq!(r.epoch, 60003.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_enrichment_bpc_out_of_range() {
        let w = PropagationWarning::EnrichmentBPCOutOfRange {
            body: Origin::Earth,
            orbit_id: "s_orbit_id".to_string(),
            event_epoch: Epoch::from_mjd(60002.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BPC_OUT_OF_RANGE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.body, 399);
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60002.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_enrichment_body_not_in_catalog() {
        let w = PropagationWarning::EnrichmentBodyNotInCatalog {
            body: Origin::Earth,
            n_events: 12,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_BODY_NOT_IN_CATALOG
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.body, 399);
        assert_eq!(r.count, 12);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_enrichment_distance_threshold_skip() {
        let w = PropagationWarning::EnrichmentDistanceThresholdSkip {
            body: Origin::Earth,
            n_events: 12,
            threshold_radii: 2.5,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_DISTANCE_THRESHOLD_SKIP
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.body, 399);
        assert_eq!(r.count, 12);
        assert_eq!(r.value, 2.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_enrichment_possible_impact_unmatched() {
        let w = PropagationWarning::EnrichmentPossibleImpactUnmatched {
            orbit_id: "s_orbit_id".to_string(),
            body: Origin::Earth,
            epoch: Epoch::from_mjd(60002.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENRICHMENT_POSSIBLE_IMPACT_UNMATCHED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_resolved_kind_length_mismatch() {
        let w = PropagationWarning::ResolvedKindLengthMismatch {
            orbit_id: "s_orbit_id".to_string(),
            expected_chain_len: 12,
            got_kinds_len: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_RESOLVED_KIND_LENGTH_MISMATCH
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.other_count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_backward_trigger_not_applied() {
        let w = PropagationWarning::BackwardTriggerNotApplied {
            orbit_id: "s_orbit_id".to_string(),
            event: StopEvent::Periapsis,
            epoch: Epoch::from_mjd(60002.25),
            applied_trigger_epoch: Epoch::from_mjd(60003.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_BACKWARD_TRIGGER_NOT_APPLIED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.event, EMPYREAN_STOP_EVENT_PERIAPSIS);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.other_epoch, 60003.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sigma_point_cloud_incomplete() {
        let w = PropagationWarning::SigmaPointCloudIncomplete {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            nodes_delivered: 13,
            nodes_expected: 14,
            nodes_impacted: 15,
            nodes_failed: 16,
            failed_node_indices: vec![1, 2, 3],
            failed_node_reasons: vec![
                MemberFailure::StepSizeTooSmall,
                MemberFailure::NonFiniteState,
                MemberFailure::NonIntegration,
            ],
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_INCOMPLETE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(r.other_count, 14);
        assert_eq!(r.third_count, 15);
        assert_eq!(r.fourth_count, 16);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.member_indices, r.num_member_indices) },
            &[1u64, 2, 3]
        );
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.member_failures, r.num_member_failures) },
            &[
                EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL,
                EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE,
                EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION
            ]
        );
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sigma_point_cloud_non_finite() {
        let w = PropagationWarning::SigmaPointCloudNonFinite {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            nodes_delivered: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_CLOUD_NON_FINITE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_covariance_withheld() {
        let w = PropagationWarning::CovarianceWithheld {
            orbit_id: "s_orbit_id".to_string(),
            reason: CovarianceRefusal::StateCovarianceZeroVarianceAxis { axis: 4 },
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_PROPAGATION_WARNING_COVARIANCE_WITHHELD);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(
            r.refusal.code,
            EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS
        );
        assert_eq!(r.refusal.axis, 4);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_ensemble_incomplete() {
        let w = PropagationWarning::MonteCarloEnsembleIncomplete {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            samples_delivered: 13,
            samples_expected: 14,
            samples_impacted: 15,
            samples_failed: 16,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_INCOMPLETE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(r.other_count, 14);
        assert_eq!(r.third_count, 15);
        assert_eq!(r.fourth_count, 16);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_encounter_unseeded() {
        let w = PropagationWarning::MonteCarloEncounterUnseeded {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            leg_end: Epoch::from_mjd(60002.25),
            samples_with_close_approaches: 14,
            samples_with_contacts: 15,
            unresolved: 16,
            failed: 17,
            samples_expected: 18,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENCOUNTER_UNSEEDED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.count, 14);
        assert_eq!(r.other_count, 15);
        assert_eq!(r.third_count, 16);
        assert_eq!(r.fourth_count, 17);
        assert_eq!(r.fifth_count, 18);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_encounter_timing_not_separable() {
        let w = PropagationWarning::EncounterTimingNotSeparable {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            sigma_t_days: 3.5,
            neighbour_t_ca: Epoch::from_mjd(60004.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENCOUNTER_TIMING_NOT_SEPARABLE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.value, 3.5);
        assert_eq!(r.other_epoch, 60004.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_ensemble_unresolved_at_horizon() {
        let w = PropagationWarning::EnsembleUnresolvedAtHorizon {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            method: "s_method",
            unresolved: 15,
            failed: 16,
            resolved: 17,
            total: 18,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_UNRESOLVED_AT_HORIZON
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(cstr(r.label), "s_method");
        assert_eq!(r.count, 15);
        assert_eq!(r.other_count, 16);
        assert_eq!(r.third_count, 17);
        assert_eq!(r.fourth_count, 18);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_mixture_component_curvature_refused() {
        let w = PropagationWarning::MixtureComponentCurvatureRefused {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            refused_leaves: 14,
            refused_weight: 4.5,
            total_leaves: 16,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_CURVATURE_REFUSED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.count, 14);
        assert_eq!(r.value, 4.5);
        assert_eq!(r.other_count, 16);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_mixture_component_budget_exhausted() {
        let w = PropagationWarning::MixtureComponentBudgetExhausted {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            depth: 14,
            split_criterion: 4.5,
            entropy_split_indicated: true,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MIXTURE_COMPONENT_BUDGET_EXHAUSTED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.count, 14);
        assert_eq!(r.value, 4.5);
        assert_eq!(r.flag, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_close_approach_zone_origin_unreachable() {
        let w = PropagationWarning::CloseApproachZoneOriginUnreachable {
            orbit_id: "s_orbit_id".to_string(),
            origin: Origin::Earth,
            context: "s_context",
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_ZONE_ORIGIN_UNREACHABLE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(cstr(r.label), "s_context");
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_no_sampled_periapsis() {
        let w = PropagationWarning::MonteCarloNoSampledPeriapsis {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            nominal_miss_distance_km: 3.5,
            resolved: 15,
            total: 16,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_NO_SAMPLED_PERIAPSIS
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.value, 3.5);
        assert_eq!(r.count, 15);
        assert_eq!(r.other_count, 16);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_crossing_ambiguous() {
        let w = PropagationWarning::MonteCarloCrossingAmbiguous {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            member_index: 14,
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CROSSING_AMBIGUOUS
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.index, 14);
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_ensemble_horizon_refused() {
        let w = PropagationWarning::EnsembleHorizonRefused {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            method: "s_method",
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ENSEMBLE_HORIZON_REFUSED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(cstr(r.label), "s_method");
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_mixture_split_refused() {
        let w = PropagationWarning::MixtureSplitRefused {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            depth: 14,
            reason: "s_reason".to_string(),
            note: "s_note",
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_PROPAGATION_WARNING_MIXTURE_SPLIT_REFUSED);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.count, 14);
        assert_eq!(cstr(r.detail), "s_reason");
        assert_eq!(cstr(r.label), "s_note");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_close_approach_open_at_horizon() {
        let w = PropagationWarning::CloseApproachOpenAtHorizon {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_entry: Epoch::from_mjd(60002.25),
            last_distance_km: 3.5,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_CLOSE_APPROACH_OPEN_AT_HORIZON
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.value, 3.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_ensemble_below_floor() {
        let w = PropagationWarning::MonteCarloEnsembleBelowFloor {
            orbit_id: "s_orbit_id".to_string(),
            n_samples: 12,
            floor: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_ENSEMBLE_BELOW_FLOOR
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.other_count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_conditioned_on_survival() {
        let w = PropagationWarning::MonteCarloConditionedOnSurvival {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            samples_survived: 13,
            samples_impacted: 14,
            samples_expected: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(r.other_count, 14);
        assert_eq!(r.third_count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_conditioned_on_physical_history() {
        let w = PropagationWarning::MonteCarloConditionedOnPhysicalHistory {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            members_kept: 13,
            members_removed: 14,
            samples_expected: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(r.other_count, 14);
        assert_eq!(r.third_count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_members_failed() {
        let w = PropagationWarning::MonteCarloMembersFailed {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            samples_failed: 13,
            failed_member_indices: vec![1, 2, 3],
            failed_member_reasons: vec![
                MemberFailure::StepSizeTooSmall,
                MemberFailure::NonFiniteState,
                MemberFailure::NonIntegration,
            ],
            samples_impacted: 16,
            samples_expected: 17,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FAILED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.member_indices, r.num_member_indices) },
            &[1u64, 2, 3]
        );
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.member_failures, r.num_member_failures) },
            &[
                EMPYREAN_MEMBER_FAILURE_STEP_SIZE_TOO_SMALL,
                EMPYREAN_MEMBER_FAILURE_NON_FINITE_STATE,
                EMPYREAN_MEMBER_FAILURE_NON_INTEGRATION
            ]
        );
        assert_eq!(r.other_count, 16);
        assert_eq!(r.third_count, 17);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_survivors_below_floor() {
        let w = PropagationWarning::MonteCarloSurvivorsBelowFloor {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            samples_survived: 13,
            samples_impacted: 14,
            floor: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_SURVIVORS_BELOW_FLOOR
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.count, 13);
        assert_eq!(r.other_count, 14);
        assert_eq!(r.third_count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_rows_past_possible_destruction() {
        let w = PropagationWarning::RowsPastPossibleDestruction {
            orbit_id: "s_orbit_id".to_string(),
            encounter_epoch: Epoch::from_mjd(60001.25),
            body_origin: Origin::Earth,
            destruction_probability: 0.375,
            destruction_probability_upper: 0.5,
            n_perigees: 3,
            onset_epoch: Epoch::from_mjd(60000.75),
            n_rows: 7,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION
        );
        assert_eq!(r.code, 47);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.body, 399);
        assert_eq!(r.value, 0.375);
        assert_eq!(r.other_value, 0.5);
        assert_eq!(r.other_epoch, 60000.75);
        assert_eq!(r.count, 7);
        assert_eq!(r.other_count, 3);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_destruction_probability_not_measured() {
        let w = PropagationWarning::DestructionProbabilityNotMeasured {
            orbit_id: "s_orbit_id".to_string(),
            encounter_epoch: Epoch::from_mjd(60001.25),
            body_origin: Origin::Earth,
            method: CovarianceKind::SigmaPoint,
            n_rows: 9,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED
        );
        assert_eq!(r.code, 48);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.body, 399);
        assert_eq!(
            r.kind,
            i32::from(covariance_kind_to_u8(CovarianceKind::SigmaPoint))
        );
        assert_eq!(r.count, 9);
        // Not measured is not zero: no value rides the record.
        assert!(r.value.is_nan());
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_row_past_nominal_impact() {
        let w = PropagationWarning::RowPastNominalImpact {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            impact_epoch: Epoch::from_mjd(60002.25),
            body_origin: Origin::Earth,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_PROPAGATION_WARNING_ROW_PAST_NOMINAL_IMPACT);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.other_epoch, 60002.25);
        assert_eq!(r.body, 399);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_pinned_state_without_bpc() {
        let w = PropagationWarning::PinnedStateWithoutBPC {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            impact_epoch: Epoch::from_mjd(60002.25),
            body_origin: Origin::Earth,
            bpc_loaded: true,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_WITHOUT_BPC
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.other_epoch, 60002.25);
        assert_eq!(r.body, 399);
        assert_eq!(r.flag, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_row_before_nominal_egress() {
        let w = PropagationWarning::RowBeforeNominalEgress {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            egress_epoch: Epoch::from_mjd(60002.25),
            body_origin: Origin::Earth,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_ROW_BEFORE_NOMINAL_EGRESS
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.other_epoch, 60002.25);
        assert_eq!(r.body, 399);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_pinned_state_before_egress_without_bpc() {
        let w = PropagationWarning::PinnedStateBeforeEgressWithoutBPC {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            egress_epoch: Epoch::from_mjd(60002.25),
            body_origin: Origin::Earth,
            bpc_loaded: true,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(r.other_epoch, 60002.25);
        assert_eq!(r.body, 399);
        assert_eq!(r.flag, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_second_order_refused_at_close_approach() {
        let w = PropagationWarning::SecondOrderRefusedAtCloseApproach {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            t_ca: Epoch::from_mjd(60002.25),
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_SECOND_ORDER_REFUSED_AT_CLOSE_APPROACH
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_dense_encounter_marginal_refused_foreign_cache() {
        let w = PropagationWarning::DenseEncounterMarginalRefusedForeignCache {
            orbit_id: "s_orbit_id".to_string(),
            cache_owner_orbit_id: "s_cache_owner_orbit_id".to_string(),
            n_nodes: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_MARGINAL_REFUSED_FOREIGN_CACHE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(cstr(r.other_orbit_id), "s_cache_owner_orbit_id");
        assert_eq!(r.count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_dense_encounter_covariance_unpublishable() {
        let w = PropagationWarning::DenseEncounterCovarianceUnpublishable {
            orbit_id: "s_orbit_id".to_string(),
            epoch: Epoch::from_mjd(60001.25),
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_COVARIANCE_UNPUBLISHABLE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.epoch, 60001.25);
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_dense_encounter_skipped_no_trajectory() {
        let w = PropagationWarning::DenseEncounterSkippedNoTrajectory {
            orbit_id: "s_orbit_id".to_string(),
            n_close_approaches: 12,
            n_encounter_spans: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_DENSE_ENCOUNTER_SKIPPED_NO_TRAJECTORY
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.other_count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_state_covariance_clamped_to_positive_semidefinite() {
        let w = PropagationWarning::StateCovarianceClampedToPositiveSemidefinite {
            orbit_id: "s_orbit_id".to_string(),
            min_correlation_eigenvalue: 1.5,
            clamped_count: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_STATE_COVARIANCE_CLAMPED_TO_POSITIVE_SEMIDEFINITE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.value, 1.5);
        assert_eq!(r.count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_parameter_joint_clamped_to_positive_semidefinite() {
        let w = PropagationWarning::ParameterJointClampedToPositiveSemidefinite {
            orbit_id: "s_orbit_id".to_string(),
            min_correlation_eigenvalue: 1.5,
            clamped_count: 13,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_PARAMETER_JOINT_CLAMPED_TO_POSITIVE_SEMIDEFINITE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.value, 1.5);
        assert_eq!(r.count, 13);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_auto_capture_without_ladder_zone() {
        let w = PropagationWarning::AutoCaptureWithoutLadderZone {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            segment_start: Epoch::from_mjd(60002.25),
            segment_end: Epoch::from_mjd(60003.25),
            n_suppressed_close_approaches: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_AUTO_CAPTURE_WITHOUT_LADDER_ZONE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.other_epoch, 60003.25);
        assert_eq!(r.count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sigma_point_nodes_from_eigen_factor() {
        let w = PropagationWarning::SigmaPointNodesFromEigenFactor {
            orbit_id: "s_orbit_id".to_string(),
            estimated_axes: 12,
            numerical_rank: 13,
            min_correlation_eigenvalue: 3.5,
            clamped_count: 15,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_SIGMA_POINT_NODES_FROM_EIGEN_FACTOR
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.other_count, 13);
        assert_eq!(r.value, 3.5);
        assert_eq!(r.third_count, 15);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_monte_carlo_members_from_eigen_factor() {
        let w = PropagationWarning::MonteCarloMembersFromEigenFactor {
            orbit_id: "s_orbit_id".to_string(),
            estimated_axes: 12,
            min_correlation_eigenvalue: 2.5,
            clamped_count: 14,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.value, 2.5);
        assert_eq!(r.other_count, 14);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_input_recentred_on_first_moment() {
        let w = PropagationWarning::InputRecentredOnFirstMoment {
            orbit_id: "s_orbit_id".to_string(),
            kind: CovarianceKind::SecondOrder,
            shift: vec![0.25, -0.5, 1.5],
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_INPUT_RECENTRED_ON_FIRST_MOMENT
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.kind, i32::from(EMPYREAN_COVARIANCE_KIND_SECOND_ORDER));
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.values, r.num_values) },
            &[0.25, -0.5, 1.5]
        );
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_expansion_assessment_failed() {
        let w = PropagationWarning::ExpansionAssessmentFailed {
            orbit_id: "s_orbit_id".to_string(),
            reason: "s_reason".to_string(),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_EXPANSION_ASSESSMENT_FAILED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(cstr(r.detail), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_dense_solve_body_state_unavailable() {
        let w = PropagationWarning::DenseSolveBodyStateUnavailable {
            orbit_id: "s_orbit_id".to_string(),
            body_origin: Origin::Earth,
            kind: DenseSolveKind::Periapsis,
            epoch: Epoch::from_mjd(60003.25),
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_DENSE_SOLVE_BODY_STATE_UNAVAILABLE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.body, 399);
        assert_eq!(r.kind, EMPYREAN_DENSE_SOLVE_KIND_PERIAPSIS);
        assert_eq!(r.epoch, 60003.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_auto_monte_carlo_target_not_met() {
        let w = PropagationWarning::AutoMonteCarloTargetNotMet {
            orbit_id: "s_orbit_id".to_string(),
            n: 12,
            achieved: 2.5,
            tolerance: 3.5,
        };
        let r = propagation_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PROPAGATION_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.value, 2.5);
        assert_eq!(r.other_value, 3.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_auto_uncertainty_resolved_to_first_order() {
        let w = EphemerisWarning::AutoUncertaintyResolvedToFirstOrder {
            entry_point: "s_entry_point",
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.label), "s_entry_point");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sensitivity_chain_skipped() {
        let w = EphemerisWarning::SensitivityChainSkipped {
            row_index: 11,
            orbit_id: "s_orbit_id".to_string(),
            obs_code: Some("s_obs_code".to_string()),
            reason: "s_reason",
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_EPHEMERIS_WARNING_SENSITIVITY_CHAIN_SKIPPED);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.index, 11);
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(cstr(r.obs_code), "s_obs_code");
        assert_eq!(cstr(r.label), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_cache_update_skipped() {
        let w = EphemerisWarning::CacheUpdateSkipped {
            obs_code: Some("s_obs_code".to_string()),
            reason: "s_reason",
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_SKIPPED);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.obs_code), "s_obs_code");
        assert_eq!(cstr(r.label), "s_reason");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_cache_update_used_cached_joint() {
        let w = EphemerisWarning::CacheUpdateUsedCachedJoint { solved_width: 11 };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_USED_CACHED_JOINT
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.count, 11);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_cache_update_delta_exceeds_active_width() {
        let w = EphemerisWarning::CacheUpdateDeltaExceedsActiveWidth {
            active_width: 11,
            delta_len: 12,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_CACHE_UPDATE_DELTA_EXCEEDS_ACTIVE_WIDTH
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(r.count, 11);
        assert_eq!(r.other_count, 12);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_ephemeris_overlap_substitution() {
        let w = EphemerisWarning::EphemerisOverlapSubstitution {
            orbit_id: "s_orbit_id".to_string(),
            body_name: "s_body_name".to_string(),
            declared_covariance_dropped: true,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_EPHEMERIS_WARNING_OVERLAP_SUBSTITUTION);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(cstr(r.body_name), "s_body_name");
        assert_eq!(r.flag, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_ephemeris_overlap_excluded() {
        let w = EphemerisWarning::EphemerisOverlapExcluded {
            orbit_id: "s_orbit_id".to_string(),
            body_name: "s_body_name".to_string(),
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_EPHEMERIS_WARNING_OVERLAP_EXCLUDED);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(cstr(r.body_name), "s_body_name");
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_horizon_undecidable() {
        let w = EphemerisWarning::HorizonUndecidable {
            obs_code: "s_obs_code".to_string(),
            geocentric_radius_km: 1.5,
            site_band_km: (2.5, 3.5),
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_EPHEMERIS_WARNING_HORIZON_UNDECIDABLE);
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.obs_code), "s_obs_code");
        assert_eq!(r.value, 1.5);
        assert_eq!(r.other_value, 2.5);
        assert_eq!(r.third_value, 3.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_wide_hessian_publication_refused() {
        let w = EphemerisWarning::WideHessianPublicationRefused {
            orbit_id: "s_orbit_id".to_string(),
            active_width: 12,
            from: Frame::ICRF,
            to: Frame::EclipticJ2000,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_WIDE_HESSIAN_PUBLICATION_REFUSED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.frame, 0);
        assert_eq!(r.to_frame, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sampled_sky_row_linearization_exceeded() {
        let w = EphemerisWarning::SampledSkyRowLinearizationExceeded {
            orbit_id: "s_orbit_id".to_string(),
            obs_index: 12,
            epoch: Epoch::from_mjd(60002.25),
            max_separation_rad: 3.5,
            bound_rad: 4.5,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_LINEARIZATION_EXCEEDED
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.index, 12);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(r.value, 3.5);
        assert_eq!(r.other_value, 4.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sampled_sky_row_member_non_finite() {
        let w = EphemerisWarning::SampledSkyRowMemberNonFinite {
            orbit_id: "s_orbit_id".to_string(),
            obs_index: 12,
            epoch: Epoch::from_mjd(60002.25),
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_SAMPLED_SKY_ROW_MEMBER_NON_FINITE
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.index, 12);
        assert_eq!(r.epoch, 60002.25);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_sampled_aberrated_covariance_withheld() {
        let w = EphemerisWarning::SampledAberratedCovarianceWithheld {
            orbit_id: "s_orbit_id".to_string(),
            obs_index: 12,
            epoch: Epoch::from_mjd(60002.25),
            reason: CovarianceRefusal::StateCovarianceZeroVarianceAxis { axis: 4 },
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_SAMPLED_ABERRATED_COVARIANCE_WITHHELD
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.index, 12);
        assert_eq!(r.epoch, 60002.25);
        assert_eq!(
            r.refusal.code,
            EMPYREAN_COVARIANCE_REFUSAL_STATE_COVARIANCE_ZERO_VARIANCE_AXIS
        );
        assert_eq!(r.refusal.axis, 4);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_wide_hand_in_covariance_withheld() {
        let w = EphemerisWarning::WideHandInCovarianceWithheld {
            orbit_id: "s_orbit_id".to_string(),
            handed_in_width: 12,
            trajectory_solved_width: Some(13),
            trajectory_declares_joint: true,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_WIDE_HAND_IN_COVARIANCE_WITHHELD
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.other_count, 13);
        assert_eq!(r.flag, 1);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn maps_ephemeris_auto_monte_carlo_target_not_met() {
        let w = EphemerisWarning::AutoMonteCarloTargetNotMet {
            orbit_id: "s_orbit_id".to_string(),
            n: 12,
            achieved: 2.5,
            tolerance: 3.5,
        };
        let r = ephemeris_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET
        );
        assert_eq!(cstr(r.message), w.to_string());
        assert_eq!(cstr(r.orbit_id), "s_orbit_id");
        assert_eq!(r.count, 12);
        assert_eq!(r.value, 2.5);
        assert_eq!(r.other_value, 3.5);
        unsafe { free_warning_records(Box::into_raw(Box::new(r)), 1) };
    }
}
