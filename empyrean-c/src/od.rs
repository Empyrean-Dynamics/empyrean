use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::panic::AssertUnwindSafe;

use empyrean_core::ForceModelTier;
use empyrean_core::convert::{coordinate_state_to_coordinates, frame_to_int};
use empyrean_core::coordinates::{AU, CoordinateRepresentation, Coordinates, Origin};
use empyrean_core::determination::captured;
use empyrean_core::determination::{
    AcceptabilityReport, AdaptiveRejectionConfig, AlternateOutcome, AlternateSolution, BiasKind,
    BiasScope, CMC2003Config, CovarianceInformation, CovarianceTrust, DetermineError,
    GeodesicDecline, GeodesicDeclines, NoiseModel, NonGravSignificance, NonGravSignificanceTest,
    NonGravSignificanceUnscored, NuisanceColumnKind, NuisanceCovariance, NuisanceUnit, ODConfig,
    ODError, ODResult, ODWarning, ObservationResidualSummary, ObservationResult, Observations,
    OffsetConditioning, OriginPolicy, OutputEpoch, ParamDisposition, PriorOutcome,
    RadarMeasurement, RadarObservation, RadarResidual, RejectionConfig, RejectionKind,
    RejectionReason, RejectionScheduleRun, SeedGateQuantity, SigmaSource, SolveFor, SolveForParams,
    SolvedCovariance, SolverStop, TTMinusUT1Offset, TrustGateEvent, UpstreamForceModelTier,
    determine, evaluate_single, od_warning_name, refine_single,
};
use empyrean_core::io::{ADESObservations, parse_ades};
use empyrean_core::nongrav::NonGravModel;
use empyrean_core::orbits::Orbits;
use empyrean_core::photometry::{
    BandConversion, BandConversions, FittedPhotometryModel, PhotometryConfig, PhotometryModel,
    PhotometryResult,
};
use empyrean_core::propagation::CovarianceKind;
use empyrean_core::time::ObservationEpoch;

use crate::propagate::{
    EmpyreanOrbit, EmpyreanPropagatedState, EmpyreanUncertaintyMethod, covariance_kind_to_u8,
    flat_to_uncertainty_method, int_to_force_model,
};
use crate::time::EmpyreanTimeScale;
use crate::{EmpyreanContext, set_last_error};

mod fit_path;

pub use fit_path::*;

// ── C-compatible types ──────────────────────────────────────

/// A single optical observation for orbit determination: full ADES schema.
///
/// String fields are nullable (`null` pointer = absent). Float fields
/// use NaN as the absent sentinel. The `n_stars` integer uses `-1` as
/// the absent sentinel (since `u32::MAX` is a valid count). The
/// `obs_code` is a fixed-size 4-byte field, left-aligned and NUL-padded,
/// to keep the common case allocation-free. A 4-character code fills all
/// four bytes; a code longer than four bytes is refused by name at the
/// FFI boundary, never truncated.
///
/// Mirrors scott's `OpticalObservation` field-for-field; every named
/// PSV column round-trips losslessly except for ADES extension fields
/// not yet in the upstream schema.
#[repr(C)]
pub struct EmpyreanObservation {
    // ── Identification ────────────────────────────────────
    /// IAU permanent designation (nullable).
    pub perm_id: *mut c_char,
    /// MPC provisional designation (nullable).
    pub prov_id: *mut c_char,
    /// Observer-assigned tracklet identifier (nullable).
    pub trk_sub: *mut c_char,
    /// MPC-assigned observation identifier (`obsid`, nullable).
    pub obs_id: *mut c_char,
    /// Observer-assigned sub-identifier (`obsSubID`, nullable).
    pub obs_sub_id: *mut c_char,
    /// Track identifier (`trkID`, nullable).
    pub trk_id: *mut c_char,

    // ── Observer ──────────────────────────────────────────
    /// MPC observatory code: left-aligned and NUL-padded in a 4-byte
    /// field. A 4-character code fills all four bytes (no terminator); a
    /// code longer than four bytes is refused by name, never truncated.
    pub obs_code: [u8; 4],
    /// Observation mode (CCD, CMOS, etc.) (nullable).
    pub mode: *mut c_char,
    /// MPC program code (nullable).
    pub prog: *mut c_char,

    // ── Observer location (roving / spacecraft) ──────────
    /// Coordinate system for observer position (nullable).
    pub sys: *mut c_char,
    /// Center body NAIF ID. NaN if unset.
    pub ctr: f64,
    /// Position component 1 (lon for WGS84, X for ICRF_KM). NaN if unset.
    pub pos1: f64,
    /// Position component 2 (lat for WGS84, Y for ICRF_KM). NaN if unset.
    pub pos2: f64,
    /// Position component 3 (alt for WGS84, Z for ICRF_KM). NaN if unset.
    pub pos3: f64,

    // ── Core astrometry ──────────────────────────────────
    /// Observation time as ISO 8601 UTC string.
    pub obs_time: *mut c_char,
    /// Right ascension (degrees).
    pub ra_deg: f64,
    /// Declination (degrees).
    pub dec_deg: f64,

    // ── Uncertainties ────────────────────────────────────
    /// RA·cos(Dec) uncertainty (arcseconds). NaN if unavailable.
    pub rms_ra_arcsec: f64,
    /// Dec uncertainty (arcseconds). NaN if unavailable.
    pub rms_dec_arcsec: f64,
    /// RA-Dec correlation coefficient [-1, 1]. NaN if unavailable.
    pub rms_corr: f64,

    // ── Astrometric catalog ──────────────────────────────
    /// Star catalog used for astrometric reduction (nullable).
    pub ast_cat: *mut c_char,

    // ── Photometry ───────────────────────────────────────
    /// Apparent magnitude. NaN if unavailable.
    pub mag: f64,
    /// Magnitude uncertainty. NaN if unavailable.
    pub rms_mag: f64,
    /// Photometric passband (nullable).
    pub band: *mut c_char,
    /// Photometric catalog (nullable).
    pub phot_cat: *mut c_char,
    /// Photometric aperture (arcseconds). NaN if unavailable.
    pub phot_ap: f64,

    // ── Supplementary diagnostics ────────────────────────
    /// log10(SNR) of the detection. NaN if unavailable.
    pub log_snr: f64,
    /// Seeing FWHM (arcseconds). NaN if unavailable.
    pub seeing: f64,
    /// Exposure time (seconds). NaN if unavailable.
    pub exp: f64,
    /// RMS of astrometric fit (arcseconds). NaN if unavailable.
    pub rms_fit: f64,
    /// Number of reference stars in astrometric fit. -1 if unavailable.
    pub n_stars: i32,
    /// MPC note flags (nullable).
    pub notes: *mut c_char,
    /// Free-text observer remarks (nullable).
    pub remarks: *mut c_char,

    // ── Archive and submission (ADES, carried by every channel; the fit
    //    reads none of them but `deprecated`) ─────────────────────────────
    /// The MPC's tracklet grouping (ADES `trkMPC`; nullable).
    pub trk_mpc: *mut c_char,
    /// Precision of the stated RA, seconds of time (ADES `precRA`). NaN if
    /// unavailable.
    pub prec_ra: f64,
    /// Precision of the stated Dec, arcseconds (ADES `precDec`). NaN if
    /// unavailable.
    pub prec_dec: f64,
    /// The observer's estimate of a systematic clock error, seconds (ADES
    /// `uncTime`). NaN if unavailable.
    pub unc_time: f64,
    /// The publication that carries the observation (ADES `ref`; nullable).
    pub reference: *mut c_char,
    /// Discovery flag (ADES `disc`, `*` or `+`; nullable).
    pub disc: *mut c_char,
    /// The frame the angles were first submitted in (ADES `subFrm`;
    /// nullable).
    pub sub_frm: *mut c_char,
    /// The format the observation was first submitted in (ADES `subFmt`;
    /// nullable).
    pub sub_fmt: *mut c_char,
    /// The MPC's deprecation mark (ADES `deprecated`, `X`; nullable). A row
    /// that states one is never fitted: it comes back as a named, unselected
    /// row (rejection reason `EMPYREAN_REJECTION_DEPRECATED_OBSERVATION`).
    pub deprecated: *mut c_char,

    // ── Observation time error (ADES rmsTime, precTime) ──
    /// The random error of the observation time, seconds (ADES `rmsTime`).
    /// NaN if unavailable. The fit carries it into the row's weight through
    /// the object's sky rate; a stated value must be finite and positive.
    pub rms_time_s: f64,
    /// The precision of the stated observation time, millionths of a day
    /// (ADES `precTime`; 10 for a stamp to 1e-5 day). NaN if unavailable.
    /// The fit carries the stamp's rounding, \\(\Delta^2/12\\), into the
    /// row's weight beside `rms_time_s`; a stated value must be finite and
    /// positive.
    pub prec_time_microday: f64,
}

// ── Radar measurement kinds (the ADES `RadarValue` choice discriminator) ──
//
// Pinned integer codes selecting which delay/Doppler pair on
// [`EmpyreanRadarObservation`] is live. A radar record carries a delay
// **XOR** a Doppler value, never both.

/// Round-trip time-delay measurement: `delay_seconds` / `rms_delay_microseconds`
/// are valid; the Doppler pair is `f64::NAN`.
pub const EMPYREAN_RADAR_KIND_DELAY: u8 = 0;
/// Doppler-shift measurement: `doppler_hz` / `rms_doppler_hz` are valid;
/// the delay pair is `f64::NAN`.
pub const EMPYREAN_RADAR_KIND_DOPPLER: u8 = 1;

/// Covariance-trust verdict: the call path ran no trust gate; absence
/// of a verdict is NOT trust (e.g. `empyrean_refine`, session paths).
pub const EMPYREAN_COVARIANCE_TRUST_NOT_EVALUATED: i32 = 0;
/// Covariance-trust verdict: no intervening close approach and a
/// 6-state solve; the linear covariance may be used as delivered.
pub const EMPYREAN_COVARIANCE_TRUST_TRUSTED: i32 = 1;
/// Covariance-trust verdict: a close approach (or high-nonlinearity
/// crossing) lies inside the covariance validity window; do not
/// extrapolate the linear covariance across it.
pub const EMPYREAN_COVARIANCE_TRUST_ENCOUNTER_INTERVENES: i32 = 2;
/// Covariance-trust verdict: the fit solved more than the 6-state, so
/// the delivered 6×6 is a marginal of a wider fit (conservative flag).
pub const EMPYREAN_COVARIANCE_TRUST_WEAKLY_DETERMINED_HIGH_N: i32 = 3;

/// Intervening trust-gate event kind: none.
pub const EMPYREAN_TRUST_EVENT_NONE: i32 = 0;
/// Intervening trust-gate event kind: close approach to a body.
pub const EMPYREAN_TRUST_EVENT_CLOSE_APPROACH: i32 = 1;
/// Intervening trust-gate event kind: high-nonlinearity crossing.
pub const EMPYREAN_TRUST_EVENT_HIGH_NONLINEARITY: i32 = 2;

// ── Solver stopping criteria (EmpyreanODResult::termination) ──
//
// Which criterion ended the solve that produced the published state.
// The payloads the engine's own enum carries on two of these arms (the
// damping value, the trial count) are not encoded in the code itself:
// μ at termination is published separately as
// [`EmpyreanODResult::mu_final`], and the trial count has no ABI field.
//
// Read this rather than inferring convergence from
// [`EmpyreanODResult::update_norm`], which is the μ-damped accepted
// step and is not comparable to `convergence_tol` in either direction.

/// No termination was reported: the result did not come from a solver
/// run (a rebuild or a test fixture). **Not** a stopping criterion, and
/// deliberately the zero value so a zero-initialized struct reads as
/// "nothing was reported" rather than as some specific verdict.
pub const EMPYREAN_SOLVER_STOP_NOT_REPORTED: i32 = 0;
/// The scaled gradient at the accepted point fell below `gtol` (MINPACK
/// cosine form). Tested before the step test, so it says nothing about
/// how large the remaining Gauss-Newton step was.
pub const EMPYREAN_SOLVER_STOP_GRADIENT_TOLERANCE: i32 = 1;
/// The **undamped** Gauss-Newton step's quadratic form fell below
/// [`EmpyreanODConfig::convergence_tol`]. The only stop on the ordinary
/// LM path under which [`EmpyreanODResult::gn_step_qnorm`] is bounded by
/// that tolerance.
pub const EMPYREAN_SOLVER_STOP_STEP_TOLERANCE: i32 = 2;
/// Actual and predicted reduction of the last accepted step both fell
/// below `ftol`·Φ under a consistent model.
pub const EMPYREAN_SOLVER_STOP_COST_TOLERANCE: i32 = 3;
/// The outer iteration budget ([`EmpyreanODConfig::max_iterations`]) ran
/// out while the solve was still moving. **Not** a convergence.
pub const EMPYREAN_SOLVER_STOP_MAX_ITERATIONS: i32 = 4;
/// Damping exceeded the driver's cap while rejecting trials: no
/// improving step exists from that point at any μ. Not a convergence,
/// but see [`EMPYREAN_SOLVER_STOP_STALLED_DELIVERED`], the verdict when
/// such a point is nonetheless statistically stationary. The μ that
/// exceeded the cap is [`EmpyreanODResult::mu_final`].
pub const EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED: i32 = 5;
/// The inner trial budget ran out inside one outer iteration without an
/// acceptance. Not a convergence; same caveat as
/// [`EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED`].
pub const EMPYREAN_SOLVER_STOP_INNER_TRIALS_EXHAUSTED: i32 = 6;
/// No solver criterion latched, and the iterate was delivered anyway by
/// the stable-stall acceptance. The numbers that earned it are the
/// `stall_*` fields on [`EmpyreanODResult`], including
/// [`EmpyreanODResult::stall_underlying_stop`]: what the solver itself
/// reported before the acceptance overrode the verdict.
pub const EMPYREAN_SOLVER_STOP_STALLED_DELIVERED: i32 = 7;
// Code 8 was `EMPYREAN_SOLVER_STOP_SCHUR_STEP_TOLERANCE`: the engine no
// longer reports a separate Schur-loop stop. 8 is retired and is never
// reissued.
/// The solver reported a termination this engine build does not know how
/// to name; the optimizer grew a variant ahead of the mapping.
///
/// Never folded into one of the codes above, and never reported as
/// [`EMPYREAN_SOLVER_STOP_NOT_REPORTED`]: a stop that fired but cannot
/// be named is not the same as no stop at all, and reporting an
/// unrecognized stop as something specific would be a diagnostic that
/// lies.
pub const EMPYREAN_SOLVER_STOP_UNRECOGNIZED: i32 = 9;
/// The published solve was polished by exact undamped Gauss-Newton steps and
/// ended above the convergence tolerance because the steps stopped
/// contracting (two in a row did not lower the step decrement fourfold, one
/// did not lower it, an exact evaluation failed, or the step budget ran
/// out). That is all it states: it does not say why the steps did not
/// contract. A convergence, delivered with no chi-squared gate, but not one
/// of the solver's own criteria: the criterion that latched was the
/// statistical one and not the one asked for. The last step that was kept
/// is the delivered point.
pub const EMPYREAN_SOLVER_STOP_NOISE_FLOOR: i32 = 10;

/// A single radar (delay or Doppler) observation for orbit determination:
/// the ADES `<radar>` schema.
///
/// ADES models radar astrometry as its own top-level table, parallel to
/// `<optical>` (not as an optical `mode`). A record carries a round-trip
/// time **delay** *or* a **Doppler** shift (the ADES `RadarValue` is an
/// XSD `<choice>`), referred to a transmitting (`trx`) and receiving
/// (`rcv`) station, equal for a monostatic observation, distinct for a
/// bistatic one.
///
/// **Units are ADES-native through this FFI: the C ABI performs ZERO unit
/// conversion.** The delay *value* is in **seconds** while its uncertainty
/// `rms_delay_microseconds` is in **microseconds** (this asymmetry is
/// intentional in the ADES schema, verified against the IAU-ADES
/// `a4179_radar` reference data and the JPL SSD radar API); Doppler value
/// and uncertainty are both in **Hz**; `frq_mhz` is in **MHz**. The single
/// SI normalisation happens once downstream in scott's
/// `Observation::from_radar`, never here.
///
/// String fields are nullable (`null` pointer = absent). The `trx`/`rcv`
/// station codes are fixed-size 4-byte null-padded (like `obs_code`).
/// Absent f64 fields use `f64::NAN`. The `com` flag is a tri-state `i8`.
/// No field is silently zeroed or defaulted.
///
/// Mirrors scott's `RadarObservation` field-for-field.
#[repr(C)]
pub struct EmpyreanRadarObservation {
    // ── Identification ────────────────────────────────────
    /// IAU permanent designation (nullable).
    pub perm_id: *mut c_char,
    /// MPC provisional designation (nullable).
    pub prov_id: *mut c_char,
    /// Observer-assigned tracklet identifier (nullable).
    pub trk_sub: *mut c_char,

    // ── Bistatic geometry ─────────────────────────────────
    /// MPC station code of the **transmitting** antenna (ADES `trx`),
    /// left-aligned and NUL-padded in a 4-byte field. A 4-character code
    /// fills all four bytes; a longer code is refused by name, never
    /// truncated.
    pub trx: [u8; 4],
    /// MPC station code of the **receiving** antenna (ADES `rcv`),
    /// left-aligned and NUL-padded in a 4-byte field (same width/refusal
    /// contract as `trx`). Equal to `trx` for a monostatic observation;
    /// differs for a bistatic one.
    pub rcv: [u8; 4],

    // ── Core measurement ──────────────────────────────────
    /// Observation epoch as an ISO 8601 UTC string. For radar this is the
    /// **receive** epoch (the time the returned signal is recorded).
    /// Required, non-null.
    pub obs_time: *mut c_char,
    /// Measurement kind: `EMPYREAN_RADAR_KIND_DELAY` (0) or
    /// `EMPYREAN_RADAR_KIND_DOPPLER` (1). Selects which value pair is live.
    pub kind: u8,
    /// Round-trip time delay in **seconds** (ADES-native). Valid iff
    /// `kind == EMPYREAN_RADAR_KIND_DELAY`, else `f64::NAN`.
    pub delay_seconds: f64,
    /// 1σ uncertainty of the delay in **microseconds** (ADES-native; the
    /// asymmetry vs `delay_seconds` is intentional). Valid iff
    /// `kind == EMPYREAN_RADAR_KIND_DELAY`, else `f64::NAN`.
    pub rms_delay_microseconds: f64,
    /// Doppler shift in **Hz** (ADES-native, signed). Valid iff
    /// `kind == EMPYREAN_RADAR_KIND_DOPPLER`, else `f64::NAN`.
    pub doppler_hz: f64,
    /// 1σ uncertainty of the Doppler shift in **Hz** (ADES-native). Valid
    /// iff `kind == EMPYREAN_RADAR_KIND_DOPPLER`, else `f64::NAN`.
    pub rms_doppler_hz: f64,

    // ── Reduction metadata ────────────────────────────────
    /// Transmit carrier reference frequency in **MHz** (ADES `frq`).
    /// Required; relates a Doppler shift to a range rate.
    pub frq_mhz: f64,
    /// Center-of-mass flag (ADES `com`), tri-state: `-1` = absent,
    /// `0` = false (peak-power / leading-edge reduction), `1` = true
    /// (reduced to target center of mass). Mirrors `Option<bool>`; a
    /// missing flag MUST map to `-1` (never `0`); the ADES center-of-mass
    /// default is applied explicitly downstream, not silently here.
    pub com: i8,
    /// log10(SNR) of the echo, if reported. `f64::NAN` if absent.
    pub log_snr: f64,
    /// Free-text observer remarks (nullable).
    pub remarks: *mut c_char,
}

// ── Rejection-reason codes (mirrors scott::rejection::RejectionReason) ──
//
// Pinned integer codes so the Python layer can decode without needing
// the scott enum visible. Add new variants by appending; never reorder.

/// Observation passed all rejection criteria (or evaluate did not run rejection).
pub const EMPYREAN_REJECTION_ACCEPTED: i32 = 0;
/// Rejected by chi-squared threshold (Layer 1).
pub const EMPYREAN_REJECTION_CHI_SQUARED: i32 = 1;
/// Rejected by sigma-clipping (Layer 1).
pub const EMPYREAN_REJECTION_SIGMA_CLIP: i32 = 2;
// Code 3 (the Cook's distance reason) is retired and never reissued.
/// Rejected by information-aware adaptive criterion (Layer 3).
pub const EMPYREAN_REJECTION_ADAPTIVE: i32 = 4;
/// Observatory could not be resolved.
pub const EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY: i32 = 5;
/// Rejected by Carpino-Milani-Chesley (2003) χ²-with-hysteresis scheme.
pub const EMPYREAN_REJECTION_CMC2003: i32 = 6;
/// Skipped because the observation mode is `RAD` (radar). scott's
/// optical-only fitter can't fold radar range / Doppler measurements;
/// radar observations are surfaced with NaN residuals and this code.
pub const EMPYREAN_REJECTION_RADAR_UNSUPPORTED: i32 = 7;
/// Skipped because the observation mode is `OCC` (stellar
/// occultation). scott's optical-only fitter can't fold occultation
/// chord timings; occultation observations are surfaced with NaN
/// residuals and this code.
pub const EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED: i32 = 8;
/// The observation belongs to an opposition group / sub-arc that
/// could not be reconciled with the converged fit. The observation
/// is not necessarily noisy; it is incompatible with the dynamical
/// regime of the in-arc fit (e.g. cross-Hill-sphere transition,
/// chaotic-capture interior, regime change between pre- and
/// post-encounter geometry).
pub const EMPYREAN_REJECTION_OUTSIDE_ARC: i32 = 9;
/// The observation's χ² against the published orbit is non-finite (NaN
/// or infinite residual / weight product), so it cannot participate in
/// any fit statistic. Every summary already excluded it from χ²/dof;
/// this code makes the exclusion visible instead of letting the row
/// read as used ("48 of 48 used" for a fit that used 42).
pub const EMPYREAN_REJECTION_NON_FINITE_CHI2: i32 = 10;
/// The propagation retained no Jacobian / STM at this observation's
/// epoch, so the observation contributed no row to the normal equations;
/// it was never part of the fit and its per-obs χ² is NaN.
pub const EMPYREAN_REJECTION_MISSING_JACOBIAN: i32 = 11;
/// The observation's observatory is a spacecraft whose SPK kernel is not
/// loaded, so its position could not be constructed. Distinct from
/// [`EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY`] (a code the engine does
/// not model at all): this one is a **data-provisioning** gap the caller
/// can close by loading the kernel, not a property of the observation.
pub const EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING: i32 = 12;
/// The observer position could not be constructed for a reason specific
/// to this row (bad roving-observer record, epoch outside the loaded
/// Earth-orientation coverage, …). The engine's per-row explanation is
/// not carried across the ABI as a string; consult the batch-level error
/// or the engine log for the detail.
pub const EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED: i32 = 13;
/// The observation was never absorbed into the fit: it reached no
/// iteration that could have used it. Distinct from a rejection (no
/// criterion was ever tested against it) and distinct from
/// [`EMPYREAN_REJECTION_NOT_EVALUATED`], which means the call path ran
/// no rejection pass at all.
pub const EMPYREAN_REJECTION_NEVER_ABSORBED: i32 = 14;
/// The observation names a **per-observation site**, the roving-observer
/// codes `247` / `270` and the occultation code `275`, whose position
/// travels with each observation, so the MPC publishes no planetodetic
/// constants for it and there is nothing to look up.
///
/// Distinct from [`EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY`]: the code
/// is perfectly well known, and what is missing is the observation's own
/// longitude / latitude / altitude, not a registry entry. Distinct from
/// [`EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING`] too: that is a
/// data-provisioning gap closed by loading a kernel, whereas this one is
/// closed by supplying the coordinates the ADES record already carries
/// per observation, which routes the row through the geodetic-observer
/// path and fits it.
pub const EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED: i32 = 15;
/// Rejected by the blunder gate: the Carpino-Milani-Chesley (2003)
/// hysteresis mechanics run at blunder scale (\\(\chi^2\\) 100 / 81:
/// reject past \\(10\sigma\\), recover below \\(9\sigma\\)). Distinct from
/// [`EMPYREAN_REJECTION_CMC2003`] (the same mechanics at outlier
/// \\(3\sigma\\) scale): a row tagged here failed a \\(10\sigma\\) test, so
/// it is a data error (a transcription slip, a misidentification, another
/// object's row), not a statistical outlier under the fitted model. It is
/// the rejection half of the robust recipe Student-t plus blunder
/// rejection: the heavy-tailed law absorbs the tail of the error
/// distribution, this gate removes what is not drawn from that
/// distribution at all.
pub const EMPYREAN_REJECTION_BLUNDER: i32 = 16;
/// The MPC marks the observation deprecated: it is no fit input and comes
/// back as a stub, not selected.
pub const EMPYREAN_REJECTION_DEPRECATED_OBSERVATION: i32 = 17;
/// Rejection was not evaluated for this observation (e.g. evaluate path).
pub const EMPYREAN_REJECTION_NOT_EVALUATED: i32 = -1;

// ── Rejection-strategy kinds (selects which fields of EmpyreanRejectionConfig apply) ──
//
// `kind` discriminator on [`EmpyreanRejectionConfig`]. Default `0` keeps
// backward compatibility with C callers that zero-init the struct.

/// Information-loss-weighted adaptive rejection. Uses
/// `chi2_base` / `lambda` / `max_threshold`. Default.
pub const EMPYREAN_REJECTION_KIND_ADAPTIVE: u8 = 0;
/// Carpino-Milani-Chesley (2003) χ²-with-hysteresis. Uses
/// `chi2_rej` / `chi2_rec` (the upper / lower hysteresis thresholds).
pub const EMPYREAN_REJECTION_KIND_CMC2003: u8 = 1;
/// The blunder gate: the [`EMPYREAN_REJECTION_KIND_CMC2003`] hysteresis
/// mechanics at blunder scale (\\(\chi^2\\) 100 / 81). Carries no
/// thresholds of its own (the `chi2_*` fields are ignored), because
/// "blunder" is deliberately one fixed thing on every fit. Removes data
/// errors and leaves every statistical outlier in the fit; a row it
/// removes is tagged [`EMPYREAN_REJECTION_BLUNDER`]. The recommended
/// pairing for a heavy-tailed noise model.
pub const EMPYREAN_REJECTION_KIND_BLUNDER: u8 = 2;

// ── Rejection enable tri-state (EmpyreanRejectionConfig::enabled) ──
//
// The three-value `enabled` selector. A zero-initialized struct means
// "engine default", matching `EMPYREAN_ORIGIN_SWITCHING_*` and the sentinel
// convention used across this ABI.

/// Engine default: the caller expresses no opinion and the engine decides
/// whether rejection runs (today it runs [`kind`](EmpyreanRejectionConfig::kind)).
/// The zero-initialized value. A non-Gaussian [`EmpyreanNoiseModel`] with
/// `enabled` left here is refused; the engine will not silently choose.
pub const EMPYREAN_REJECTION_ENABLED_DEFAULT: u8 = 0;
/// Run rejection, declared.
pub const EMPYREAN_REJECTION_ENABLED_ON: u8 = 1;
/// Do not run rejection: a single fit, no outlier removal.
pub const EMPYREAN_REJECTION_ENABLED_OFF: u8 = 2;

// ── Noise model (mirrors scott::noise_model::NoiseModel) ──────────
//
// The observation-error **law** (the shape axis of the error model).
// Selectable globally on [`EmpyreanWeightingConfig::noise_model`] and per
// station on [`EmpyreanWeightingLayer`]. A zero-initialized
// [`EmpyreanNoiseModel`] is [`EMPYREAN_NOISE_MODEL_GAUSSIAN`], under which
// the fit is bit-identical to the pre-noise-model engine.

/// The classical Gaussian (normal) error law. Default; runs no
/// iteratively-reweighted least-squares pass; every `robust_weight` is
/// `1.0` and the covariance is the ordinary Gauss-Newton posterior.
/// [`EmpyreanNoiseModel::nu`] must be unset (0.0 or NaN); a finite `nu`
/// paired with this tag is refused, never silently dropped.
pub const EMPYREAN_NOISE_MODEL_GAUSSIAN: u8 = 0;
/// A Student-t error law with [`EmpyreanNoiseModel::nu`] \\(> 2\\) degrees
/// of freedom, fitted by iteratively-reweighted least squares. Heavy
/// tailed: a residual at squared distance \\(\delta^2\\) carries robust
/// weight \\(\nu/(\nu+\delta^2) \in (0,1]\\), so a large residual is
/// down-weighted rather than removed. \\(\nu \le 2\\) (no finite variance)
/// is refused by name.
pub const EMPYREAN_NOISE_MODEL_STUDENT_T: u8 = 1;
/// A per-station-night latent-scale mixture with
/// [`EmpyreanNoiseModel::nu`] \\(> 2\\). The **variant is accepted** so the
/// ABI is stable, but a fit configured with it is refused by the engine at
/// fit time (the calibration that would let it replace the nightly
/// de-weighting is downstream work). Use [`EMPYREAN_NOISE_MODEL_STUDENT_T`]
/// with the nightly de-weighting layer until then.
pub const EMPYREAN_NOISE_MODEL_NIGHT_SCALE: u8 = 2;

/// Which information matrix the fit inverts for the posterior covariance
/// under a non-Gaussian [`EmpyreanNoiseModel`]. **Observed** information:
/// the negative Hessian of the robust log-likelihood at the solution
/// (Efron & Hinkley 1978); the default. It conditions on which rows this
/// fit down-weighted; its per-row rank-1 correction can push it
/// non-positive-definite, which is refused by name and never repaired.
/// Both choices reduce to the Gauss-Newton normal matrix under the
/// Gaussian law.
pub const EMPYREAN_COVARIANCE_INFORMATION_OBSERVED: u8 = 0;
/// **Expected** (Fisher) information: a scalar multiple of the Gaussian
/// normal matrix, always positive definite when that is, but blind to
/// which rows were down-weighted. The named option, not the default.
pub const EMPYREAN_COVARIANCE_INFORMATION_EXPECTED: u8 = 1;

// ── Sigma provenance (mirrors scott::weighting::SigmaSource) ──────
//
// Which branch of the weighting pipeline supplied a delivered row's base
// σ, reported on [`EmpyreanObservationResult::sigma_source`]. Not
// recoverable from the σ itself: a floor destroys the value it replaced,
// so the branch is recorded where it is taken.

/// The record's own reported σ (ADES `rmsRA` / `rmsDec`), used verbatim.
/// Also every delivered radar row (fitted at its reported σ).
pub const EMPYREAN_SIGMA_SOURCE_REPORTED: u8 = 0;
/// A station rule a preset constructor installed from a published floors
/// table (VFCC2017).
pub const EMPYREAN_SIGMA_SOURCE_PRESET: u8 = 1;
/// A caller-written [`EmpyreanWeightingLayer`] observatory rule carrying no
/// preset stamp.
pub const EMPYREAN_SIGMA_SOURCE_LAYER: u8 = 2;
/// [`EmpyreanWeightingConfig::default_sigma_arcsec`]: neither the record
/// nor any rule supplied a σ, or, under the floor policy, applied as the
/// fallback floor.
pub const EMPYREAN_SIGMA_SOURCE_DEFAULT: u8 = 3;
/// The row carries no weighted σ at all (its σ columns are NaN): a skipped
/// stub, an IOD output, or a span-grouped row the accumulation never
/// evaluated.
pub const EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED: u8 = 4;
/// The engine reported a σ-provenance the ABI does not model: a variant
/// added upstream after this ABI was generated (scott's
/// [`SigmaSource`](scott::weighting::SigmaSource) is `#[non_exhaustive]`).
/// Reported as its own code so an unknown branch is never misreported as
/// [`EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED`]: a row weighted by an unknown
/// branch was still weighted. Its appearance means this ABI is older than
/// the engine and should be regenerated.
pub const EMPYREAN_SIGMA_SOURCE_UNKNOWN: u8 = 5;

// ── Observation-type reading (mirrors scott's Vfcc2017TypeReading) ──
//
// Reported on [`EmpyreanObservationResult::type_reading`], beside the
// weight it explains: the reading a row's observation type rests on when a
// VFCC2017 rule weighted it and the row did not state one of the paper's
// types itself.

/// The row stated its own type, or no VFCC2017 rule weighted it (a skipped
/// stub, a radar row, a station rule of the caller's).
pub const EMPYREAN_TYPE_READING_NONE: u8 = 0;
/// The row states ADES `mode` `UNK` and is read as photographic, the paper's
/// rule by epoch.
pub const EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC: u8 = 1;
/// A reading the engine names that this ABI has no code for (a variant added
/// upstream after this ABI was generated). Never reported as
/// [`EMPYREAN_TYPE_READING_NONE`].
pub const EMPYREAN_TYPE_READING_UNRECOGNIZED: u8 = 2;

// ── Weighting (mirrors scott::weighting::WeightingConfig) ─────────
//
// The C ABI exposes weighting as a preset selector + an optional
// list of additional layers. Presets seed the chain with scott's
// curated layer sets; additional_layers go AHEAD of the preset's
// rules (their relative order preserved), so user rules win their
// stations under first-match-wins sigma resolution and the preset
// is the fallback. `preset = NONE` = build from scratch: only
// additional_layers contribute rules, and with an empty list the
// caller's `default_sigma_arcsec` applies uniformly.

/// No weighting preset: the engine's explicit **uniform** primitive. Only
/// `additional_layers` contribute rules; with an empty list every row is
/// weighted at `default_sigma_arcsec` whatever sigma the row states
/// (`SigmaPolicy::Replace`, unless `sigma_policy` names another) and reports
/// its σ source as `default`. It
/// does NOT substitute a station-floors preset: a caller who wants VFCC2017
/// floors must request `EMPYREAN_WEIGHTING_PRESET_VFCC2017`.
pub const EMPYREAN_WEIGHTING_PRESET_NONE: u8 = 0;
/// VFCC2017: the Vereš, Farnocchia, Chesley & Chamberlin (2017) weighting
/// scheme as the paper states it: its station and catalogue rules, by
/// observation type, and its nightly law for CCD-class rows (the preset's
/// own last layer), and nothing else: the paper alone. A row of a station
/// the paper does not list (the James Webb Space Telescope, station 274) is
/// weighted at the paper's satellite floor of 1.5 arcsec whatever σ it
/// states; a caller who wants the engine's default requests
/// `EMPYREAN_WEIGHTING_PRESET_EMPYREAN`.
pub const EMPYREAN_WEIGHTING_PRESET_VFCC2017: u8 = 1;
// Preset 2 was `EMPYREAN_WEIGHTING_PRESET_NEODYS`. The NEODyS weight-file
// preset is retired; 2 is never reissued.
/// empyrean: the engine's default weighting. The VFCC2017 rules and nightly
/// law of `EMPYREAN_WEIGHTING_PRESET_VFCC2017`, with empyrean's stated-sigma
/// rule for the James Webb Space Telescope (station 274, floor 0.010
/// arcsec) ahead of them. The default of every channel, with no layer
/// added.
pub const EMPYREAN_WEIGHTING_PRESET_EMPYREAN: u8 = 3;

/// `\sigma = \text{reported}` if present, else `\sigma = \text{rule}`.
pub const EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY: i32 = 0;
/// `\sigma = \max(\text{reported}, \text{rule})` (production presets).
pub const EMPYREAN_SIGMA_POLICY_FLOOR: i32 = 1;
/// `\sigma = \text{rule}`: the rule's sigma replaces a reported one
/// wholesale. Only for data whose stated sigmas are known to be wrong.
pub const EMPYREAN_SIGMA_POLICY_REPLACE: i32 = 2;

/// [`EmpyreanWeightingLayer::sigma_scope`]: a station rule's sigma applies to
/// every matched row, assigning it to a row that states none. The engine's
/// own default and the zero value.
pub const EMPYREAN_SIGMA_SCOPE_EVERY_ROW: u8 = 0;
/// [`EmpyreanWeightingLayer::sigma_scope`]: a station rule's sigma applies
/// only to rows that state a sigma (both `rmsRA` and `rmsDec`); a row that
/// states none falls through to the next rule or the default sigma. Scale and
/// error-law resolution are unaffected.
pub const EMPYREAN_SIGMA_SCOPE_STATED_ONLY: u8 = 1;

/// [`EmpyreanWeightingLayer::nightly_scheme`]: the paper's law (Veres et al.
/// 2017): sigma unchanged for a night of four rows or fewer, then
/// `\sigma\sqrt{N/4}`. The default and the zero value.
pub const EMPYREAN_NIGHTLY_SCHEME_PAPER: u8 = 0;
/// [`EmpyreanWeightingLayer::nightly_scheme`]: the older full-batch law,
/// `\sigma\sqrt{N}` for a night of `N` rows.
pub const EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH: u8 = 1;

/// [`EmpyreanRejectionConfig::schedule`]: the engine's own choice (worst row
/// first, falling back by its swamping test). The default and the zero value.
pub const EMPYREAN_REJECTION_REQUEST_SCHEDULE_ENGINE: u8 = 0;
/// [`EmpyreanRejectionConfig::schedule`]: remove the worst row first, one row
/// per pass.
pub const EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST: u8 = 1;
/// [`EmpyreanRejectionConfig::schedule`]: remove every row over its gate at
/// once.
pub const EMPYREAN_REJECTION_REQUEST_SCHEDULE_SIMULTANEOUS: u8 = 2;

/// `kind` discriminator on [`EmpyreanWeightingLayer`].
pub const EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE: i32 = 0;
pub const EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING: i32 = 1;

/// [`EmpyreanWeightingLayer::nightly_scope`]: the nightly law batches and
/// deweights every optical row. The engine's own default and the zero value.
pub const EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW: u8 = 0;
/// [`EmpyreanWeightingLayer::nightly_scope`]: the nightly law batches and
/// deweights only the CCD-class rows (ADES `mode` `CCD`, `TDI` or `CMO`), as
/// the paper states it and as the VFCC2017 preset installs it. A row of any
/// other type, or of none, is neither counted in a batch nor deweighted.
pub const EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS: u8 = 1;

/// An observation-error **law**: the shape axis of the error model.
///
/// A tagged value: [`tag`](Self::tag) selects the law and [`nu`](Self::nu)
/// carries its degrees of freedom. A zero-initialized struct is
/// [`EMPYREAN_NOISE_MODEL_GAUSSIAN`] with `nu` unset, the default under
/// which the fit is bit-identical to the pre-noise-model engine.
///
/// # Loud refusals (no silent fallback)
///
/// - a finite `nu` paired with [`EMPYREAN_NOISE_MODEL_GAUSSIAN`] is an
///   error; the Gaussian law has no degrees-of-freedom parameter, and a
///   stray `nu` signals a caller mistake rather than a Gaussian request;
/// - `nu ≤ 2` (or non-finite) on [`EMPYREAN_NOISE_MODEL_STUDENT_T`] /
///   [`EMPYREAN_NOISE_MODEL_NIGHT_SCALE`] is an error; such a law has no
///   finite variance, so there is no Gaussian-equivalent σ to reinterpret;
/// - an unknown `tag` is an error.
///
/// None of these falls back to Gaussian.
#[repr(C)]
pub struct EmpyreanNoiseModel {
    /// The law: one of the `EMPYREAN_NOISE_MODEL_*` constants. Zero-init =
    /// [`EMPYREAN_NOISE_MODEL_GAUSSIAN`].
    pub tag: u8,
    /// Degrees of freedom \\(\nu > 2\\). Read only for
    /// [`EMPYREAN_NOISE_MODEL_STUDENT_T`] /
    /// [`EMPYREAN_NOISE_MODEL_NIGHT_SCALE`]; must be unset (0.0 or NaN) for
    /// [`EMPYREAN_NOISE_MODEL_GAUSSIAN`].
    pub nu: f64,
}

/// One element of [`EmpyreanWeightingConfig::additional_layers`].
/// Tagged-union shape: the active fields depend on `kind`, and the
/// inactive fields MUST be left at their unset values (zeroed bytes /
/// 0.0 / NaN epochs); a layer carrying fields its kind does not read
/// is rejected with an error rather than silently ignored. In
/// particular a `NIGHTLY_DEWEIGHTING` layer reads only `max_gap_days` and
/// `nightly_scope`: nightly de-weighting cannot be scoped by station or time
/// range.
#[repr(C)]
pub struct EmpyreanWeightingLayer {
    /// Layer kind discriminator: one of
    /// `EMPYREAN_WEIGHTING_LAYER_*`.
    pub kind: i32,
    // ── ObservatoryRule fields ─────────────────────────────────
    /// MPC observatory code: printable ASCII, no whitespace,
    /// left-aligned and NUL-padded to 4 bytes. Station matching is
    /// exact and case-sensitive; malformed codes are rejected with an
    /// error (never repaired or trimmed).
    pub obs_code: [u8; 4],
    /// 1σ RA·cos(δ) in arcsec, or **NaN** for a law-only (or scale-only)
    /// rule that carries no σ of its own. A NaN pair leaves the row's σ to
    /// the earlier layers, the preset, or its reported value, so a rule
    /// added purely to set this station's [`noise_model`](Self::noise_model)
    /// inherits the preset σ rather than resetting it to 1″. Both axes must
    /// agree: exactly one of `sigma_ra_arcsec` / `sigma_dec_arcsec` being
    /// NaN is rejected.
    pub sigma_ra_arcsec: f64,
    /// 1σ Dec in arcsec, or NaN; see [`sigma_ra_arcsec`](Self::sigma_ra_arcsec).
    pub sigma_dec_arcsec: f64,
    /// Start of applicable time range (MJD TDB). NaN = unbounded.
    pub start_epoch_mjd_tdb: f64,
    /// End of applicable time range (MJD TDB). NaN = unbounded.
    pub end_epoch_mjd_tdb: f64,
    /// Scale factor on the resulting weight. Must be finite and > 0;
    /// use 1.0 for no scaling. Non-positive or non-finite values
    /// are rejected with an error (0.0 no longer silently maps to
    /// 1.0).
    pub scale: f64,
    // ── NightlyDeweighting fields ──────────────────────────────
    /// Maximum gap between observations to count as the same night
    /// (days). Must be finite and > 0; the production value is 0.5.
    /// Non-positive or non-finite values are rejected with an error
    /// (0.0 no longer silently maps to 0.5).
    ///
    /// The de-weighting **law** is [`nightly_scheme`](Self::nightly_scheme):
    /// the paper's (Vereš, Farnocchia, Chesley & Chamberlin 2017 §3: σ
    /// unchanged for a batch of N ≤ 4, then σ_eff = σ√(N/4)), the default,
    /// or the older σ_eff = σ√N.
    ///
    /// The layer **takes the place of** the VFCC2017 preset's own nightly
    /// layer, in gap and in [`nightly_scope`](Self::nightly_scope); the two
    /// never both apply.
    pub max_gap_days: f64,
    // ── Per-station noise model (ObservatoryRule only) ──────────
    /// `1` to read [`noise_model`](Self::noise_model) as this station's
    /// error law; `0` (zero-init) to inherit the global
    /// [`EmpyreanWeightingConfig::noise_model`]. A presence flag, not a
    /// spelling of Gaussian: a zero-initialized layer inherits rather than
    /// forcing Gaussian on its station. Read only for an ObservatoryRule
    /// layer; a NIGHTLY_DEWEIGHTING layer that sets it is rejected.
    pub has_noise_model: u8,
    /// This station's error law, honored only when
    /// [`has_noise_model`](Self::has_noise_model) is `1`. Resolved by first
    /// match on `obs_code` + time range on a pass that ignores `sigma`, so a
    /// rule may set the law while leaving `sigma` NaN to keep the preset σ.
    pub noise_model: EmpyreanNoiseModel,
    // ── NightlyDeweighting field (appended) ─────────────────────
    /// Which rows a `NIGHTLY_DEWEIGHTING` layer batches and deweights: one of
    /// `EMPYREAN_NIGHTLY_SCOPE_*`. Zero (zero-init) is
    /// [`EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW`], the engine's default; the
    /// VFCC2017 preset's own nightly layer is
    /// [`EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS`]. An unknown value is refused by
    /// name; a non-zero value on an `OBSERVATORY_RULE` layer is refused (the
    /// layer does not read it).
    pub nightly_scope: u8,
    // ── Appended: the scope of a station rule's sigma, the nightly scheme ──
    /// Which matched rows an `OBSERVATORY_RULE` layer's sigma applies to: one
    /// of `EMPYREAN_SIGMA_SCOPE_*`. Zero (zero-init) is
    /// [`EMPYREAN_SIGMA_SCOPE_EVERY_ROW`]. Read only for an
    /// `OBSERVATORY_RULE` layer: a non-zero value on a `NIGHTLY_DEWEIGHTING`
    /// layer is refused, and so is `STATED_ONLY` on a rule that carries no
    /// sigma (a NaN pair), which has no sigma to scope. An unknown value is
    /// refused by name.
    pub sigma_scope: u8,
    /// The law of a `NIGHTLY_DEWEIGHTING` layer: one of
    /// `EMPYREAN_NIGHTLY_SCHEME_*`. Zero (zero-init) is the paper's
    /// [`EMPYREAN_NIGHTLY_SCHEME_PAPER`]. A non-zero value on an
    /// `OBSERVATORY_RULE` layer is refused; an unknown value is refused by
    /// name.
    pub nightly_scheme: u8,
}

/// Weighting configuration. Mirrors
/// [`scott::weighting::WeightingConfig`] structurally; extends it
/// with an `enabled` toggle and a preset selector for the common
/// case of "use the production preset" without constructing layers
/// by hand.
///
/// `enabled = 0` runs OD with uniform 1″ weighting (the old
/// `use_weighting = 0` behavior). `enabled = 1` activates the
/// pipeline; the resulting layer chain is `additional_layers`
/// followed by the preset's layers. Sigma resolution is
/// first-match-wins, so a user rule overrides the preset for its
/// station and the preset serves as the fallback (allows e.g. VFCC2017
/// + per-survey override).
///
/// A **zero-initialized struct is NOT the production default**: it
/// has `enabled = 0`, i.e. weighting disabled (uniform 1″). The
/// production default (the empyrean weighting: the VFCC2017 scheme, nightly
/// law included, with empyrean's stated-sigma rule for station 274) must be
/// requested explicitly: `enabled = 1`, `preset = EMPYREAN`,
/// `sigma_policy = -1`, and no additional layer. The preset ends with the
/// paper's nightly law for CCD-class rows, so a caller adds no layer to
/// get it.
#[repr(C)]
pub struct EmpyreanWeightingConfig {
    /// 1 = run the weighting pipeline, 0 = one sigma
    /// ([`default_sigma_arcsec`](Self::default_sigma_arcsec), 1″ unset) on
    /// every row, a stated sigma replaced.
    /// Zero-init leaves weighting disabled.
    pub enabled: u8,
    /// Preset selector. One of `EMPYREAN_WEIGHTING_PRESET_*`.
    /// `0` (NONE) means no preset rules: `default_sigma_arcsec`
    /// applies uniformly and only `additional_layers` contribute
    /// rules. NONE is honored literally; there is no silent
    /// substitution of the production preset.
    pub preset: u8,
    /// Default 1σ used when no rule applies (arcsec). Exactly 0.0 is the
    /// zero-init sentinel and resolves to 1.0; negative or non-finite
    /// values are rejected with an error rather than silently read as
    /// 1.0. Ignored when preset != NONE.
    pub default_sigma_arcsec: f64,
    /// Sigma combination policy. -1 = use the preset's policy
    /// (the VFCC2017 preset uses Floor); otherwise one of
    /// `EMPYREAN_SIGMA_POLICY_*`. Note `0` is DEFAULT_ONLY, an
    /// **active override**, not "unset": a zero-initialized field
    /// replaces a preset's Floor policy with DefaultOnly. Callers
    /// who want the preset's own policy must set -1.
    pub sigma_policy: i32,
    /// Pointer to additional layers inserted AHEAD of the preset's
    /// chain (first-match-wins: they override preset rules for their
    /// stations; relative order within the array is preserved).
    /// The VFCC2017 preset ends with the paper's nightly law, so the
    /// production default needs no layer here. A `NIGHTLY_DEWEIGHTING`
    /// layer in this array **takes the place of** the preset's nightly layer,
    /// in gap and in scope; the two never both apply. A station rule alone
    /// leaves the preset's nightly law. At most one `NIGHTLY_DEWEIGHTING`
    /// layer is accepted per call (two would compound the de-weighting and
    /// are refused). Non-owning: caller keeps the array alive for the OD
    /// call.
    pub additional_layers: *const EmpyreanWeightingLayer,
    pub num_additional_layers: usize,
    /// The global observation-error **law** (the shape axis of the error
    /// model) for every row a per-station rule does not override.
    /// Zero-init = [`EMPYREAN_NOISE_MODEL_GAUSSIAN`], the default under
    /// which the fit is bit-identical to the pre-noise-model engine. A
    /// per-station override rides an
    /// [`EmpyreanWeightingLayer::noise_model`]. See [`EmpyreanNoiseModel`].
    pub noise_model: EmpyreanNoiseModel,
    /// Which information matrix the fit inverts for the posterior
    /// covariance under a non-Gaussian [`noise_model`](Self::noise_model),
    /// one of `EMPYREAN_COVARIANCE_INFORMATION_*`. Zero-init =
    /// [`EMPYREAN_COVARIANCE_INFORMATION_OBSERVED`]. Irrelevant under the
    /// Gaussian law, where both choices reduce to the Gauss-Newton normal
    /// matrix.
    pub covariance_information: u8,
    /// `1` removes the preset's own nightly layer, so no night is
    /// deweighted unless `additional_layers` carries a nightly layer of its
    /// own (which `1` refuses: the two contradict). Zero (zero-init) keeps
    /// the preset's nightly law, the default of every channel. Refused with
    /// `preset = NONE` (that preset has no nightly layer to remove) and for
    /// any value above `1`.
    pub preset_nightly_off: u8,
}

// ── Debiasing (mirrors scott::debiasing::DebiasingTable) ──────────

/// Debiasing-table identity tag. Currently EFCC2020 only.
pub const EMPYREAN_DEBIASING_TABLE_EFCC2020: i32 = 0;

/// Healpix resolution of a debiasing table.
pub const EMPYREAN_DEBIASING_RESOLUTION_STANDARD: i32 = 0;
pub const EMPYREAN_DEBIASING_RESOLUTION_HIRES: i32 = 1;

/// Catalog-bias-correction configuration. Mirrors scott's
/// `Option<Arc<DebiasingTable>>` field on `ODConfig`.
///
/// `enabled = 0` runs OD with no catalog debiasing (matches the old
/// `use_debiasing = 0` behavior). `enabled = 1` activates the
/// EFCC2020 pipeline; the table is loaded from `bias_dat_path` if
/// non-NULL, otherwise from the DataManager-default location at the
/// requested `resolution`.
#[repr(C)]
pub struct EmpyreanDebiasingConfig {
    /// 1 = on (default), 0 = no debiasing.
    pub enabled: u8,
    /// Table identity. Currently `EFCC2020` only.
    pub table_id: i32,
    /// `EMPYREAN_DEBIASING_RESOLUTION_*`: Standard (~35 MB) or Hires (~567 MB).
    pub resolution: i32,
    /// Optional path to the bias.dat file. NULL = DataManager default.
    /// Non-owning.
    pub bias_dat_path: *const c_char,
}

// ── SolveForParams codes ──────────────────────────────────────────
pub const EMPYREAN_SOLVE_FOR_STATE_ONLY: i32 = 0;
pub const EMPYREAN_SOLVE_FOR_STATE_AND_NONGRAV: i32 = 1;
pub const EMPYREAN_SOLVE_FOR_AUTO: i32 = 2;
/// An explicit multi-axis solve (any of DT / AMRAT / thrust, or a
/// combination) that the three coarse codes above cannot name. The
/// exact axes travel in the `EmpyreanSolveFor` flag struct.
pub const EMPYREAN_SOLVE_FOR_EXPLICIT: i32 = 3;

// ── Wide solved-covariance freeze (ABI-FROZEN; NEVER grows) ────────
/// Frozen storage width of the solved-parameter covariance matrix. Set
/// once at v0.9.0-rc.0 and never widened; there is no runtime
/// `abi_version` negotiation, so the inline `matrix[W][W]` is baked into
/// the struct size. `20` is scott's STRUCTURAL maximum (6 state + 3
/// Marsden + 1 DT + 1 AMRAT + 3 thrust segments × 3). scott v1.14.0 today
/// caps the actually-producible width at 17 (`MAX_SOLVE_WIDTH`; its solve
/// guard rejects anything wider), so columns 17..20 are RESERVE, held for
/// whatever axis combination scott may later admit past width 17, and zero
/// until then. (A 3-segment thrust solve already fits below 17; the reserve
/// is for the widest joint solves, not a specific axis.) A parameter beyond
/// this structural max (e.g. a drag axis) takes a fresh
/// `EMPYREAN_ABI_VERSION`-guarded break, not a silent widening.
pub const EMPYREAN_SOLVE_WIDTH: usize = 20;
/// `u32` sentinel for an absent slot tag (C has no `Option`). Consumers
/// MUST read the slot tags; a width alone is ambiguous (width 9 is
/// Marsden OR one-segment thrust).
pub const EMPYREAN_SLOT_NONE: u32 = 0xFFFF_FFFF;

// ── Per-axis parameter dispositions ───────────────────────────────
// The tri-state on `EmpyreanSolveFor` and the per-segment thrust
// disposition arrays. `0` and `1` are what the retired boolean flags
// meant, so `memset(0)` is unchanged; `2` is new.
/// The axis is marginalized out of the prior in covariance space. It
/// contributes nothing and changes no number. The zero-init default,
/// and what a boolean `false` always meant.
pub const EMPYREAN_PARAM_FIXED: u8 = 0;
/// The axis is estimated from the data: it occupies a solved slot and
/// comes back with a posterior variance. What a boolean `true` meant.
pub const EMPYREAN_PARAM_SOLVED: u8 = 1;
/// The axis is not estimated but is uncertain, and that uncertainty
/// reaches the state through its measurement partials, Schmidt-Kalman
/// consider analysis (Tapley, Byron D., Schutz, Bob E., and Born,
/// George H., *Statistical Orbit Determination*, Elsevier Academic
/// Press, 2004, ch. 6, "Consider Covariance Analysis").
pub const EMPYREAN_PARAM_CONSIDERED: u8 = 2;
/// The largest number of thrust Δv correction segments one fit can
/// declare, and the length of every per-segment thrust array on this
/// ABI, the dispositions, the Δv corrections, and their posterior
/// covariances.
///
/// A literal rather than an alias of the engine's own constant, because
/// cbindgen resolves array lengths textually and cannot see through a
/// crate it does not parse: an aliased value emits a header that names
/// a macro it never defines. A compile-time assertion in the library's
/// own source keeps the literal honest: it fails the build the day the
/// engine's maximum moves, which is exactly when this ABI needs a fresh
/// version bump rather than a silently truncated array.
pub const EMPYREAN_MAX_THRUST_SEGMENTS: usize = 3;
const _: () = assert!(
    EMPYREAN_MAX_THRUST_SEGMENTS == empyrean_core::determination::MAX_THRUST_SEGMENTS,
    "the engine's thrust-segment maximum moved: every per-segment array on \
     EmpyreanODResult and EmpyreanSolveFor is frozen at this width, so widening \
     it is an EMPYREAN_ABI_VERSION break, not a constant edit"
);
// The frozen width can never silently fall below scott's own maximum.
const _: () = assert!(EMPYREAN_SOLVE_WIDTH >= empyrean_core::determination::MAX_SOLVE_WIDTH);

// ── Photometry fit-model codes (config request + result report) ────
// In AUTO the post-OD fit climbs a model ladder, H-only → HG12 → HG1G2,
// admitting the richest model the arc's phase-angle coverage and
// magnitude count support, and reports the one it fit via
// `model_used` (never AUTO). An explicit code pins a specific model.
// HG12 / HG1G2 follow Muinonen et al. (2010); H-only holds the slope
// fixed at G = 0.15.
pub const EMPYREAN_PHOTOMETRY_MODEL_AUTO: i32 = 0;
pub const EMPYREAN_PHOTOMETRY_MODEL_HONLY: i32 = 1;
pub const EMPYREAN_PHOTOMETRY_MODEL_HG: i32 = 2;
pub const EMPYREAN_PHOTOMETRY_MODEL_HG12: i32 = 3;
pub const EMPYREAN_PHOTOMETRY_MODEL_HG1G2: i32 = 4;

/// Integer handshake on the frozen-ABI shape contract, distinct from the
/// per-crate semver strings in `EmpyreanVersions` (which are provenance).
/// A consumer checks it the moment it opens the library and requires
/// **equality**, never an ordering or a range: the value names the
/// distribution release that built the library (see *The version scheme*
/// at the end of this comment), so any difference at all means a
/// different release, and the remedy is to rebuild against that
/// release's header or to repoint at the matching engine. A difference
/// is therefore no longer evidence that a frozen struct moved, and an
/// equal value is what licenses the layouts below: `dlsym` resolves on
/// symbol name alone, and the names are stable across releases while the
/// shapes behind them are not, so a mismatch allowed to proceed reads
/// the caller's arguments through the wrong layout instead of failing.
///
/// # The covariance surface
///
/// An orbit's full uncertainty, the (6 + P) × (6 + P) joint over the state and
/// every solved parameter (the Marsden non-gravitational coefficients, the
/// non-grav time delay, the SRP area-to-mass ratio and each thrust Δv segment),
/// is carried by ONE self-describing `EmpyreanPackedJoint`: three axis
/// bitsets, a packed lower triangle, and the tagged side columns that name what
/// the joint describes. It is the single covariance home at this ABI, input and
/// output, at every width; on input it rides `EmpyreanOrbit.covariance`
/// (caller-owned, borrowed for the call), and every result carries the same
/// struct (library-owned, released with its parent result).
///
/// The joint on the orbit is the ONE authority. The flat
/// `CoordinateState.covariance` 6×6 is a derived read-only view of the joint's
/// leading state block, not a second home: a caller who supplies both a packed
/// joint and a flat state covariance that disagree on the state block beyond a
/// generous relative tolerance is refused by name, never reconciled toward one.
///
/// The packed triangle is in the coordinate's own element space and angular
/// unit, the angular state rows and columns in **degrees** for the angular
/// representations (unscaled for Cartesian), the same convention as the flat
/// 6×6, so the ABI carries one unit convention rather than two. Each boundary
/// converts between this degree basis and the engine's radian basis by the
/// diagonal congruence D Σ Dᵀ (the scale on an angular row and its matching
/// column, identity elsewhere): the input builder scales degrees → radians and
/// the output marshaler the inverse, so a round trip returns the supplied joint
/// within a scaling band.
///
/// **The tag families.** The joint's side columns are read on output against
/// four value sets, and a fifth tags a mixture component:
///
/// - `EMPYREAN_JOINT_QUALITY_*`: the covariance's definiteness
///   (positive-definite; positive-semidefinite, with the numerical rank and the
///   null-axis bitset; indefinite; or repaired to positive-semidefinite);
/// - `EMPYREAN_JOINT_FUNCTIONAL_*`: which second moment the axes describe
///   (state, reception-epoch sky, or delay / Doppler);
/// - `EMPYREAN_JOINT_PROVENANCE_*`: whether the engine derived the moment or it
///   was asserted by an external source at ingestion;
/// - `EMPYREAN_JOINT_ASSERTED_SOURCE_*`: which external source asserted it,
///   meaningful only for an asserted joint and otherwise the `_NONE` sentinel,
///   so an SBDB-sourced orbit re-fed to the engine keeps its provenance and
///   source instead of being silently re-tagged;
/// - `EMPYREAN_MIXTURE_COMPONENT_STATUS_*`: how one adaptive-Gaussian-mixture
///   component resolved at a close approach (resolved, curvature-refused,
///   unresolved, or failed).
///
/// **Refusals carry their reason by code.** Every boundary that turns a
/// caller-supplied packed joint into an engine covariance (a direct push,
/// every batch builder, the OD / ephemeris / impact inputs AND the orbit file
/// writers) refuses a malformed wire row with a per-variant code in the
/// reserved block −40 … −49, one per failure axis (the `EMPYREAN_PUSH_*`
/// codes), never a single code with the detail only in the message.
/// `empyrean_transform_orbits` transports the whole joint through the
/// transformation Jacobian; the bare-state `empyrean_transform_coordinates`
/// refuses a covariance-bearing input by name
/// (`EMPYREAN_TRANSFORM_COVARIANCE_UNSUPPORTED`, −50) and points at
/// `empyrean_transform_orbits` rather than dropping the covariance silently.
///
/// There are no separate per-parameter covariance fields on this ABI: a solved
/// parameter's non-grav, SRP or thrust prior and posterior variance ride the
/// joint's own axes, never a scalar beside it. The third-order covariance kind
/// is removed; its tag value (2) is left unassigned, and a caller passing it is
/// refused by name.
///
/// **The version scheme.** The C ABI carries the distribution's own
/// version, encoded \\(\text{major} \times 10000 + \text{minor} \times
/// 100 + \text{patch}\\). It advances with every distribution release
/// whether or not any boundary type changed: the ABI is versioned by the
/// release that ships it, not by an independent counter.
///
/// **The scheme begins with 0.10.0**, which reports `1000`, the
/// smallest value it can produce. Every release before it reported the
/// retired independent counter instead; its last published value is 2,
/// shipped by v0.9.0. That is why values below 1000 are counter-era and
/// are not release numbers.
///
/// **Only the base version is encoded.** The pre-release suffix is not:
/// `0.10.0-rc.1` and `0.10.0` both report `1000`. So this number
/// separates one version from another, and never a version from its own
/// pre-releases: if a boundary type moves inside a pre-release cycle,
/// the handshake will not catch the mismatch and both sides have to be
/// rebuilt together. Across the pre-releases of a single version, the
/// artifact or tag that was installed is the only thing that identifies
/// the exact build.
///
/// The distribution's own release string is not exported. A consumer
/// identifies the build it is running by the artifact or tag it
/// installed; `empyrean_version_string()` reports something else: the
/// build provenance of the closed-source engine crates behind this
/// boundary, not this distribution's version.
///
/// **A boundary change since this number was last set.**
/// [`EmpyreanEventConfig`](crate::propagate::EmpyreanEventConfig) grew
/// 40 → 56 bytes by value, shifting every field after `events` in
/// [`EmpyreanPropagationConfig`](crate::propagate::EmpyreanPropagationConfig)
/// (256 → 272) and
/// [`EmpyreanEphemerisConfig`](crate::ephemeris::EmpyreanEphemerisConfig)
/// (264 → 280); this is a layout break and `EMPYREAN_ABI_VERSION` must
/// move with the next version bump.
///
/// The shifted offsets, for a consumer re-deriving a hand-mirrored
/// struct: `diagnostics` 160→176, `num_threads` 200→216, `advanced`
/// 208→224, `ephemeris_overlap_policy` 288→304, and
/// `compute_diagnostics` 312→328. Re-derive the whole layout rather than
/// appending to it: writing `num_threads` at its old offset lands
/// inside `diagnostics` with no diagnostic of any kind. Recompiling
/// against the current header is the fix; a caller compiled against the
/// 0.10.0 header and this library refuse each other at load by the version
/// handshake.
///
/// The release's other boundary additions,
/// [`empyrean_error_location`](crate::empyrean_error_location),
/// [`empyrean_error_location_free`](crate::empyrean_error_location_free)
/// and [`EmpyreanErrorLocation`](crate::EmpyreanErrorLocation), which
/// take nothing away from any existing layout; they ship under this
/// cycle's number, 1100.
pub const EMPYREAN_ABI_VERSION: u32 = 1200;

/// The constant above is the crate's own version, encoded, and this
/// assertion is what keeps it that way. Under the retired counter the
/// value only had to move when a boundary type changed, which is a
/// reviewed event; it now has to move on every release, including the
/// release that changes nothing at the boundary and so gives nobody a
/// reason to open this file. A forgotten bump would leave
/// `empyrean_abi_version()` reporting a version the library is not,
/// which is undetectable from either side of the handshake: both sides
/// descend from this one literal.
///
/// `CARGO_PKG_VERSION_MAJOR` / `_MINOR` / `_PATCH` drop any pre-release
/// suffix, so a pre-release and its final release encode to the same
/// number and the assertion holds across a whole pre-release cycle
/// without either side moving. That is the mechanism behind the
/// base-version-only limitation stated on the constant above; it is a
/// property of this encoding, not an oversight in the check.
const fn encoded_crate_version() -> u32 {
    const fn parse_u32(s: &str) -> u32 {
        let bytes = s.as_bytes();
        let mut value = 0u32;
        let mut i = 0;
        while i < bytes.len() {
            assert!(
                bytes[i] >= b'0' && bytes[i] <= b'9',
                "a version component of this crate is not a plain integer"
            );
            value = value * 10 + (bytes[i] - b'0') as u32;
            i += 1;
        }
        value
    }
    parse_u32(env!("CARGO_PKG_VERSION_MAJOR")) * 10000
        + parse_u32(env!("CARGO_PKG_VERSION_MINOR")) * 100
        + parse_u32(env!("CARGO_PKG_VERSION_PATCH"))
}
const _: () = assert!(
    EMPYREAN_ABI_VERSION == encoded_crate_version(),
    "EMPYREAN_ABI_VERSION no longer encodes this crate's version: the ABI is \
     versioned by the distribution release that ships it, so a release bump \
     must carry the constant with it (major * 10000 + minor * 100 + patch)"
);

/// Runtime accessor for [`EMPYREAN_ABI_VERSION`]: lets a dynamically
/// linked consumer confirm the loaded library's frozen-shape contract
/// matches what it compiled against.
#[unsafe(no_mangle)]
pub extern "C" fn empyrean_abi_version() -> u32 {
    EMPYREAN_ABI_VERSION
}

// ── Origin-policy modes ───────────────────────────────────────────
/// Auto: selects the central body (heliocentric vs Earth-centric)
/// automatically. Default for `EmpyreanODConfig::origin`.
pub const EMPYREAN_ORIGIN_POLICY_AUTO: i32 = 0;
/// Pin IOD + DC to the central body identified by
/// `EmpyreanOriginPolicy::explicit_naif`. Skips the cascade.
/// Required for cataloged satellites where heliocentric Gauss is
/// unphysical; recommended for pipelines that already know the regime.
pub const EMPYREAN_ORIGIN_POLICY_EXPLICIT: i32 = 1;

// ── OutputEpoch modes ─────────────────────────────────────────────
pub const EMPYREAN_OUTPUT_EPOCH_MID_ARC: i32 = 0;
pub const EMPYREAN_OUTPUT_EPOCH_LAST_OBSERVATION: i32 = 1;
pub const EMPYREAN_OUTPUT_EPOCH_EXPLICIT: i32 = 2;
/// Anchor the fitted orbit at the IOD epoch (the epoch the initial-
/// orbit determination produced). Matches OrbFit's `epoch.eq0` and
/// find_orb's "anchor at most recent good fit" pattern. Useful for
/// multi-year arcs whose mid-arc target lies in a chaotic interval:
/// keeps the integrator anchor inside the IOD opposition window.
pub const EMPYREAN_OUTPUT_EPOCH_IOD_EPOCH: i32 = 3;

// ── CoordinateRepresentation codes (matches the global C-ABI mapping) ─
pub const EMPYREAN_REPRESENTATION_CARTESIAN: i32 = 0;
pub const EMPYREAN_REPRESENTATION_KEPLERIAN: i32 = 1;
pub const EMPYREAN_REPRESENTATION_COMETARY: i32 = 2;
pub const EMPYREAN_REPRESENTATION_SPHERICAL: i32 = 3;

/// Per-observation result from orbit determination or evaluation.
///
/// Mirrors scott's [`ObservationResult`](scott::results::ObservationResult):
/// every field upstream produces is carried across the C ABI. NaN /
/// `EMPYREAN_REJECTION_NOT_EVALUATED` mark fields that aren't populated
/// for the call type (e.g. evaluate doesn't compute rejection or
/// influence diagnostics).
///
/// `obs_id`, `object_id` and `ast_cat` are heap-allocated NUL-terminated
/// UTF-8 strings; the pointers are freed by
/// [`empyrean_determine_results_free`] / [`empyrean_od_result_free`] /
/// [`empyrean_evaluate_result_free`] when the parent array is freed.
/// Do NOT free them manually.
#[repr(C)]
pub struct EmpyreanObservationResult {
    /// ADES `obsID` (or scott auto-assigned). Owned by the parent array,
    /// freed by the matching `*_result_free` call.
    pub obs_id: *mut c_char,
    /// ADES object identifier (permID / provID / trkSub) of the object
    /// this row was fitted against. Populated by
    /// [`empyrean_determine`], which groups by object, so a caller may
    /// concatenate every object's rows into one flat table and still
    /// know which fit each row belongs to.
    ///
    /// Null on the single-object paths (`empyrean_evaluate`,
    /// `empyrean_refine`), where the caller supplied the one orbit and
    /// no grouping key exists. Owned by the parent array.
    pub object_id: *mut c_char,
    /// MPC observatory code: left-aligned and NUL-padded in a 4-byte
    /// field. A 4-character code fills all four bytes (no terminator); a
    /// shorter code is NUL-padded. Read up to the first NUL.
    pub obs_code: [u8; 4],
    /// Star catalog used for astrometric reduction (ADES `astCat`).
    /// Heap-allocated; null when ADES did not carry one. Freed with the array.
    pub ast_cat: *mut c_char,
    /// Observation epoch (MJD TDB).
    pub epoch_mjd_tdb: f64,
    /// RA·cosδ residual (observed - predicted), arcsec.
    pub ra_residual_arcsec: f64,
    /// Dec residual, arcsec.
    pub dec_residual_arcsec: f64,
    /// Mahalanobis χ² of this observation. NaN if covariance unavailable.
    pub chi2: f64,
    /// Degrees of freedom (number of non-NaN residual dimensions).
    pub dof: u32,
    /// χ² survival probability.
    pub probability: f64,
    /// Whether this observation was used in the fit (1 = yes, 0 = no).
    pub selected: u8,
    /// Effective measurement covariance Σ = W⁻¹ for RA·cos(Dec) (arcsec²): the
    /// Σ for which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact. NaN if absent.
    pub residual_cov_ra: f64,
    /// Effective measurement covariance Σ = W⁻¹ for Dec (arcsec²): the Σ for
    /// which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact. NaN if absent.
    pub residual_cov_dec: f64,
    /// Correlation coefficient of the effective measurement covariance Σ = W⁻¹
    /// (dimensionless, [-1, 1]). NaN if absent.
    pub residual_cov_corr: f64,
    /// Reason this observation was kept / rejected. One of the
    /// `EMPYREAN_REJECTION_*` codes; `EMPYREAN_REJECTION_NOT_EVALUATED`
    /// when the call did not run rejection (e.g. `empyrean_evaluate`).
    pub rejection_reason: i32,
    /// Criterion value (chi², Cook's D, …) tested against the threshold. NaN if not evaluated.
    pub rejection_criterion: f64,
    /// Static threshold the criterion was compared against. NaN if not evaluated.
    pub rejection_threshold: f64,
    /// Effective threshold for adaptive rejection (Layer 3). NaN otherwise.
    pub rejection_effective_threshold: f64,
    /// D-optimality information loss from removing this observation. NaN if not computed.
    pub rejection_information_loss: f64,
    /// Cook's distance. NaN if no influence pass was run.
    pub cooks_distance: f64,
    /// Scalar leverage h_ii ∈ [0, 2]. NaN if no influence pass.
    pub leverage: f64,
    /// D-optimality fractional information contribution
    /// `f_i = tr(N⁻¹ I_i)`. NaN if no influence pass.
    pub fractional_information: f64,
    /// Along-track residual (arcsec). NaN if no sky-motion rates.
    pub along_track_arcsec: f64,
    /// Cross-track residual (arcsec). NaN if no sky-motion rates.
    pub cross_track_arcsec: f64,
    /// Along-track 1σ (arcsec). NaN if unavailable.
    pub along_track_error_arcsec: f64,
    /// Cross-track 1σ (arcsec). NaN if unavailable.
    pub cross_track_error_arcsec: f64,
    /// Position angle of sky motion (degrees, East of North). NaN if unavailable.
    pub track_position_angle_deg: f64,
    /// D-optimality information loss on removal, from the influence
    /// pass: \\(\Delta_i = \log\det N - \log\det(N - I_i)\\). NaN
    /// if no influence pass was run; +∞ when removing this observation
    /// makes the normal matrix singular (the observation is
    /// indispensable).
    pub influence_information_loss: f64,
    /// Off-diagonal covariance of the (along-track, cross-track)
    /// residual pair (arcsec²). Symmetric 2×2: the diagonal is
    /// `along_track_error_arcsec`² / `cross_track_error_arcsec`².
    /// NaN when the AT/CT covariance is unavailable.
    pub along_cross_covariance_arcsec2: f64,
    /// Radar (delay/Doppler) residual: observed − predicted. Seconds
    /// for delay, hertz for Doppler (see `radar_kind`). NaN when
    /// `has_radar == 0`.
    pub radar_residual: f64,
    /// χ² of the radar residual. NaN when `has_radar == 0`.
    pub radar_chi2: f64,
    /// χ² survival probability of the radar residual. NaN when
    /// `has_radar == 0`.
    pub radar_probability: f64,
    /// Combined observed+predicted radar residual variance (s² for
    /// delay, Hz² for Doppler). NaN when unavailable or
    /// `has_radar == 0`.
    pub radar_variance: f64,
    /// Degrees of freedom of the radar residual (1 for radar). 0 when
    /// `has_radar == 0`.
    pub radar_dof: u32,
    /// 1 when this row is a radar observation and the `radar_*` fields
    /// are live. The optical RA/Dec residual fields are NaN on radar
    /// rows.
    pub has_radar: u8,
    /// `EMPYREAN_RADAR_KIND_DELAY` (0) or `EMPYREAN_RADAR_KIND_DOPPLER`
    /// (1). Only meaningful when `has_radar == 1`.
    pub radar_kind: u8,
    // ── Observation noise model (per-row law + provenance) ──────
    /// The error **law** this row was fitted under: one of the
    /// `EMPYREAN_NOISE_MODEL_*` constants, the global
    /// [`EmpyreanWeightingConfig::noise_model`] or the per-station override a
    /// rule set for it. [`EMPYREAN_NOISE_MODEL_GAUSSIAN`] on a default fit
    /// and on every radar row (radar is optical-law-exempt).
    pub noise_model: u8,
    /// Degrees of freedom \\(\nu\\) of [`noise_model`](Self::noise_model), or
    /// NaN for [`EMPYREAN_NOISE_MODEL_GAUSSIAN`] (no ν).
    pub noise_model_nu: f64,
    /// The law's per-row **robust weight** \\(w = \nu/(\nu+\delta^2) \in
    /// (0,1]\\): the down-weighting of this row, the law's contribution
    /// alone. Exactly `1.0` under the Gaussian law (every kept row fully
    /// trusted). Under a heavy-tailed law a large residual carries
    /// \\(w < 1\\); this is the quantity the summary `n_eff` is defined over.
    pub robust_weight: f64,
    /// The RA·cosδ **1σ the fit actually weighted this row with** (arcsec):
    /// \\(\sqrt{\Sigma_{00}}\\) of the effective covariance, every weighting
    /// layer folded in. NaN on skipped stubs and radar rows.
    pub sigma_ra_used_arcsec: f64,
    /// The Dec **1σ the fit actually weighted this row with** (arcsec);
    /// see [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec).
    pub sigma_dec_used_arcsec: f64,
    /// The RA·cosδ **effective 1σ** \\(\sigma_\text{eff} =
    /// \sigma_\text{used}/\sqrt{w}\\) (arcsec): the fitted σ inflated by the
    /// law's down-weighting `w` ([`robust_weight`](Self::robust_weight)).
    /// Equals [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec) under the
    /// Gaussian law (`w = 1`), and is `≥` it in general. Same NaN cases.
    pub sigma_eff_ra_arcsec: f64,
    /// The Dec effective 1σ (arcsec); see
    /// [`sigma_eff_ra_arcsec`](Self::sigma_eff_ra_arcsec).
    pub sigma_eff_dec_arcsec: f64,
    /// Which branch of the weighting pipeline supplied this row's **base**
    /// σ: one of the `EMPYREAN_SIGMA_SOURCE_*` constants. Not recoverable
    /// from the σ above: a floor destroys the value it replaced.
    pub sigma_source: u8,
    /// The single factor by which this row's base σ was multiplied to reach
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec): the product of
    /// the observatory rule's factor and the nightly-batch factor. A rule's
    /// `scale` multiplies the row's weight, so its σ factor is
    /// `1 / sqrt(scale)` (a rule `scale` of 4 reads 0.5). `1.0` when
    /// no layer scaled the row (including radar and skipped stubs). Excludes
    /// the floor, which sets the base σ rather than scaling it.
    pub sigma_scale_applied: f64,
    /// The reading this row's observation type rests on, beside its weight:
    /// one of the `EMPYREAN_TYPE_READING_*` constants.
    /// [`EMPYREAN_TYPE_READING_NONE`] when the row stated its own type or no
    /// VFCC2017 rule weighted it. Appended last.
    pub type_reading: u8,
    /// A radar row's minimal detectable bias: the bias the 1% gate catches with
    /// 80% power, \\(3.42\\,\\sigma/\\sqrt{1-h}\\), in seconds for a delay and in
    /// hertz for a Doppler shift; infinite when the row is untestable (its
    /// leverage leaves no redundancy). NaN on an optical row and on a radar
    /// row the engine formed none for. Appended after `type_reading`.
    pub radar_minimal_detectable_bias: f64,
    /// A removed radar row's set statistic (Baarda's \\(T_S\\) of the set the row
    /// left with). NaN in the fit, for a kept row, and on an optical row.
    pub radar_set_statistic: f64,
    /// Why a fitted optical row was not debiased: one of the
    /// `EMPYREAN_NOT_DEBIASED_*` codes. `EMPYREAN_NOT_DEBIASED_NONE` when the row
    /// was debiased, and on a radar row or a row the fit never weighted.
    pub not_debiased: u8,
    /// The reported random error of the row's time (ADES `rmsTime`), seconds,
    /// as the weight read it. NaN when the row states none, and on a radar
    /// row. The time fields are appended after `not_debiased`.
    pub rms_time_s: f64,
    /// The resolution \\(\Delta\\) of the row's stamp, seconds: the stated
    /// ADES `precTime` (millionths of a day) in seconds, or else the stamp's
    /// own digits. The weight carries \\(\Delta^2/12\\). NaN on a radar row.
    pub stamp_resolution_s: f64,
    /// The RA·cosδ 1σ of the layered weight **before** the timing terms
    /// (floor, scale, nightly batch), arcseconds. Equal to
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec) on a row with no
    /// timing term. NaN on radar rows and skipped stubs, as the σ-used
    /// columns are.
    pub sigma_ra_pre_timing_arcsec: f64,
    /// The Dec 1σ before the timing terms, arcseconds; see
    /// [`sigma_ra_pre_timing_arcsec`](Self::sigma_ra_pre_timing_arcsec).
    pub sigma_dec_pre_timing_arcsec: f64,
    /// A radar row's sigma before the Earth-orientation terms: the record's
    /// reported sigma, seconds for a delay and hertz for a Doppler shift.
    /// NaN on an optical row.
    pub sigma_radar_pre_timing: f64,
    /// The observation time as the record stated it, an MJD in
    /// [`time_scale`](Self::time_scale). `epoch_mjd_tdb` is the TDB instant it
    /// defines. NaN in a caller-built row that states none. Appended after
    /// `sigma_radar_pre_timing`.
    pub obs_time_mjd: f64,
    /// The scale of `obs_time_mjd`, an `EmpyreanTimeScale`: UTC (0) from
    /// 1960-01-01, UT (2) before it, where UTC is undefined. Read it only
    /// where `obs_time_mjd` is not NaN.
    pub time_scale: i32,
}

// ── Why an optical row was not debiased (mirrors scott's NotDebiased) ──
/// The row was debiased, or the fit never weighted it.
pub const EMPYREAN_NOT_DEBIASED_NONE: u8 = 0;
/// Debiasing was switched off in the configuration.
pub const EMPYREAN_NOT_DEBIASED_DEBIASING_OFF: u8 = 1;
/// The row states no star catalogue.
pub const EMPYREAN_NOT_DEBIASED_NO_CATALOGUE: u8 = 2;
/// The row states a catalogue the MPC's list does not name.
pub const EMPYREAN_NOT_DEBIASED_CATALOGUE_UNKNOWN: u8 = 3;
/// The catalogue is one JPL's table does not debias.
pub const EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_DEBIASED_BY_JPL: u8 = 4;
/// The catalogue is a reference catalogue: the frame itself, with no bias.
pub const EMPYREAN_NOT_DEBIASED_REFERENCE_CATALOGUE: u8 = 5;
/// The catalogue has no entry in the loaded table.
pub const EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_IN_TABLE: u8 = 6;
/// The table has no value for the row's sky cell.
pub const EMPYREAN_NOT_DEBIASED_NO_VALUE_FOR_SKY_CELL: u8 = 7;
/// A reason the engine names that this ABI has no code for. Never
/// [`EMPYREAN_NOT_DEBIASED_NONE`].
pub const EMPYREAN_NOT_DEBIASED_UNRECOGNIZED: u8 = 8;

/// How many fitted optical rows were not debiased for one reason.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanNotDebiasedCount {
    /// An `EMPYREAN_NOT_DEBIASED_*` code (never `NONE`).
    pub reason: u8,
    /// The rows not debiased for that reason.
    pub n_obs: usize,
}

fn not_debiased_counts_to_c(
    counts: &[empyrean_core::determination::NotDebiasedCount],
) -> (*mut EmpyreanNotDebiasedCount, usize) {
    crate::auto::boxed(
        counts
            .iter()
            .map(|c| EmpyreanNotDebiasedCount {
                reason: not_debiased_to_c(Some(&c.reason)),
                n_obs: c.n_obs,
            })
            .collect(),
    )
}

/// A reason as its `EMPYREAN_NOT_DEBIASED_*` code.
fn not_debiased_to_c(r: Option<&empyrean_core::determination::NotDebiased>) -> u8 {
    use empyrean_core::determination::NotDebiased as N;
    match r {
        None => EMPYREAN_NOT_DEBIASED_NONE,
        Some(N::DebiasingOff) => EMPYREAN_NOT_DEBIASED_DEBIASING_OFF,
        Some(N::NoCatalogue) => EMPYREAN_NOT_DEBIASED_NO_CATALOGUE,
        Some(N::CatalogueUnknown) => EMPYREAN_NOT_DEBIASED_CATALOGUE_UNKNOWN,
        Some(N::CatalogueNotDebiasedByJpl) => EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_DEBIASED_BY_JPL,
        Some(N::ReferenceCatalogue) => EMPYREAN_NOT_DEBIASED_REFERENCE_CATALOGUE,
        Some(N::CatalogueNotInTable) => EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_IN_TABLE,
        Some(N::NoValueForSkyCell) => EMPYREAN_NOT_DEBIASED_NO_VALUE_FOR_SKY_CELL,
        #[allow(unreachable_patterns)]
        Some(_) => EMPYREAN_NOT_DEBIASED_UNRECOGNIZED,
    }
}

/// Aggregate residual statistics.
///
/// All angular quantities in arcseconds. NaN entries indicate the stat
/// could not be computed (e.g. AT/CT RMS when no sky-motion rates were
/// available, or weighted RMS when no weighting layer was active).
#[repr(C)]
pub struct EmpyreanResidualSummary {
    pub num_obs: usize,
    pub num_selected: usize,
    pub num_rejected: usize,
    /// **Effective** number of selected observations
    /// \\(n_\text{eff} = (\sum_i w_i)^2 / \sum_i w_i^2\\), with \\(w_i\\) the
    /// per-row [`robust_weight`](EmpyreanObservationResult::robust_weight)
    /// the noise model gave row \\(i\\). Equals `num_selected` exactly under
    /// the Gaussian law (every kept row `w = 1`); under a heavy-tailed law
    /// down-weighted rows contribute less than one apiece and
    /// \\(n_\text{eff} < n\\). `0.0` when nothing was selected.
    pub n_eff: f64,
    /// Law-aware **calibration reference**: the median of the nominal 2-DOF
    /// Mahalanobis distance \\(d^2 = r^\top W r\\) the configured law
    /// predicts, to read the observed residual median against.
    /// \\(2\ln 2 \approx 1.386\\) under the Gaussian law.
    pub expected_median_d2: f64,
    /// Law-aware calibration reference: the fraction of rows the configured
    /// law predicts beyond the 3σ ellipse (\\(d^2 > 9\\)), the tail the
    /// weight-structure diagnostic watches. \\(e^{-4.5} \approx 0.011\\)
    /// under the Gaussian law; heavier under a Student-t.
    pub expected_tail: f64,
    /// Total χ² over selected observations.
    pub chi2: f64,
    /// Effective degrees of freedom (after subtracting solve-for params).
    pub dof: usize,
    /// Reduced χ² = chi2 / dof. NaN when dof ≤ 0.
    pub reduced_chi2: f64,
    pub rms_ra_arcsec: f64,
    pub rms_dec_arcsec: f64,
    /// Combined RA·cosδ + Dec residual RMS (arcsec) over the selected rows,
    /// `sqrt((rms_ra² + rms_dec²) / 2)`: smaller by `sqrt(2)` than the Python
    /// `ObservationResults.rms_combined_arcsec`, which has no division by two.
    /// The RMS acceptability gate reads the larger of `rms_ra_arcsec` and
    /// `rms_dec_arcsec`, not this field.
    pub rms_combined_arcsec: f64,
    /// RMS of the residuals each normalized by their own σ, dimensionless,
    /// not arcsec (matches scott's `weighted_rms`).
    pub weighted_rms_ra: f64,
    pub weighted_rms_dec: f64,
    /// Combined RA·cosδ + Dec σ-normalized residual RMS (dimensionless).
    pub weighted_rms_combined: f64,
    pub mean_ra_arcsec: f64,
    pub mean_dec_arcsec: f64,
    pub std_ra_arcsec: f64,
    pub std_dec_arcsec: f64,
    /// RMS along-track residual (arcsec). NaN if no AT/CT data.
    pub rms_along_track_arcsec: f64,
    /// RMS cross-track residual (arcsec). NaN if no AT/CT data.
    pub rms_cross_track_arcsec: f64,

    // ── The optical and radar parts of the statistics (appended) ────────
    //
    // `chi2`, `dof` and `reduced_chi2` above are JOINT when a radar row was
    // selected (the optical values otherwise); these are the two parts. NaN
    // where the engine formed none (no radar row selected, no covariance).
    /// χ² over the selected optical rows.
    pub optical_chi2: f64,
    /// Degrees of freedom of the selected optical rows.
    pub optical_dof: usize,
    /// Effective degrees of freedom of the optical rows (NaN when not formed).
    pub optical_effective_dof: f64,
    /// Reduced χ² of the optical rows.
    pub optical_reduced_chi2: f64,
    /// Noise degrees of freedom of the optical rows (NaN when not formed).
    pub optical_noise_dof: f64,
    /// Noise reduced χ² of the optical rows (NaN when not formed).
    pub optical_noise_reduced_chi2: f64,
    /// χ² over the selected radar rows (0 when none was selected).
    pub radar_chi2: f64,
    /// Radar rows the fit kept.
    pub num_radar_selected: usize,
    /// Radar rows the rejection removed.
    pub num_radar_rejected: usize,
    /// The redundancy of the kept radar rows, \\(\\sum (1-h)\\) (NaN when none).
    pub radar_effective_dof: f64,
}

/// Acceptability sub-checks computed post-DC.
///
/// Mirrors scott's [`AcceptabilityReport`](scott::od::AcceptabilityReport).
/// Boolean fields are encoded as `u8` (0/1). Always populated on
/// [`EmpyreanODResult`]; on [`EmpyreanEvaluateResult`] the report is
/// filled with NaN/0 because evaluate does not produce a fitted orbit.
///
/// # NaN convention
///
/// **Every `f64` here is NaN when the quantity could not be computed**
/// (AT/CT ratio with no sky-motion rates, selected-arc spans when the fit
/// selected nothing, …); NaN is the only "not computable" marker, never
/// `0.0`, because a threshold-comparison of `0.0` reads as a real
/// measurement that happens to be at the floor. The `_ok` booleans are
/// **always valid**: a gate whose value is NaN reports `0` (did not pass),
/// so a consumer can branch on the verdict without first testing the value
/// for NaN.
///
/// # Fit vs. extrapolation
///
/// `fit_acceptable` is the AND of the fit-quality gates (convergence,
/// positive-definite covariance, reduced χ², RMS, residual isotropy).
/// `extrapolation_acceptable` additionally requires the four selection /
/// coverage axes below: `selection_fraction_ok`,
/// `selected_arc_coverage_ok`, `trailing_gap_ok` and
/// `fractional_sigma_a_ok`. Those four are deliberately NOT part of
/// `fit_acceptable`: a heavily pruned fit can still describe its retained
/// subset well while being unsafe to propagate forward.
#[repr(C)]
pub struct EmpyreanAcceptabilityReport {
    pub fit_acceptable: u8,
    pub extrapolation_acceptable: u8,
    pub converged_ok: u8,
    pub reduced_chi2_ok: u8,
    pub reduced_chi2_value: f64,
    pub reduced_chi2_threshold: f64,
    pub rms_ok: u8,
    pub rms_value_arcsec: f64,
    pub rms_threshold_arcsec: f64,
    pub residual_isotropy_ok: u8,
    pub at_ct_ratio_value: f64,
    pub at_ct_ratio_threshold: f64,
    pub covariance_ok: u8,
    /// FULL observation span at or above `arc_days_threshold`. Kept for
    /// callers that want the full-arc meaning; `extrapolation_acceptable`
    /// judges coverage on `selected_arc_coverage_ok` instead.
    pub arc_coverage_ok: u8,
    pub arc_days_value: f64,
    pub arc_days_threshold: f64,
    pub fractional_sigma_a_ok: u8,
    pub fractional_sigma_a_value: f64,
    pub fractional_sigma_a_threshold: f64,
    /// Fraction of the SUBMITTED optical observations retained, at or above
    /// the configured floor. The denominator is the optical observations
    /// the caller submitted (after the mode partition), so a row dropped at
    /// observer construction, an unresolvable site, an unsupported mode)
    /// counts as NOT selected, the same as an outlier the fit pruned: a
    /// caller asked for a fit over the rows they sent, and the fraction
    /// reports how much of that survived. `false` means the residual bars
    /// above describe a heavily pruned subset. Reproduce the fraction from
    /// `selection_fraction_value`, NOT from [`EmpyreanResidualSummary`]:
    /// the summary counts merged radar / occultation stub rows that were
    /// never candidates for outlier pruning, so its ratio is a different
    /// (smaller) number.
    pub selection_fraction_ok: u8,
    pub selection_fraction_value: f64,
    pub selection_fraction_threshold: f64,
    /// The SELECTED observations cover enough of the arc to extrapolate
    /// across it: the selected span clears the absolute
    /// `arc_days_threshold` floor AND spans at least
    /// `selected_arc_fraction_threshold` of the full observed span.
    pub selected_arc_coverage_ok: u8,
    /// Arc span (days) over the selected observations only. NaN when
    /// nothing is selected.
    pub selected_arc_days_value: f64,
    /// Selected-span / full-span ratio.
    pub selected_arc_fraction_value: f64,
    pub selected_arc_fraction_threshold: f64,
    /// The most-recent observations were NOT rejected. The absolute,
    /// asymmetric backstop the span-ratio axis cannot provide: it catches
    /// a short recent tail rejected off a long arc, where the ratio still
    /// passes but the discarded rows are the ones nearest a forward
    /// extrapolation target.
    pub trailing_gap_ok: u8,
    /// Days between the last selected and the last full-arc observation.
    /// `0.0` when the last kept observation is the last observation; NaN
    /// when nothing is selected.
    pub trailing_gap_days_value: f64,
    pub trailing_gap_threshold: f64,
    /// Radar astrometry joint-fit acceptability, as a tri-state:
    /// `1` = pass, `0` = fail, `-1` = not applicable (no radar
    /// contribution to this fit). Currently always `-1`: upstream
    /// reserves this for when optical and radar both constrain a fit.
    /// `-1` is distinct from `0` on purpose: "no radar" must never read
    /// as "radar failed".
    pub radar_fit_ok: i8,
    /// The residual gates alone (convergence, covariance, reduced chi2,
    /// RMS, isotropy) passed. A fit can have good residuals and still not be
    /// acceptable: `fit_acceptable` is this AND `kept_coverage_ok`.
    pub residuals_acceptable: u8,
    /// The rows kept cover enough of the submitted arc.
    pub kept_coverage_ok: u8,
    /// The coverage the fit kept (0 to 1). NaN when not computable.
    pub kept_coverage_value: f64,
    /// The least coverage the gate required. NaN when not computable.
    pub kept_coverage_threshold: f64,
}

/// One per-station bias estimate from a Schur-eliminated nuisance fit.
///
/// Mirrors [`scott::results::StationBias`]. Populated rows in the
/// returned array correspond to stations that met the
/// `min_obs_per_station` threshold; under-observed stations are absent.
/// Timing fields are populated only when a `BiasKind::StationTiming`
/// nuisance was active (currently no surface to enable it from the C
/// ABI; reserved for a planned follow-up).
///
/// `obs_code` is heap-allocated and owned by the parent array, freed
/// by [`empyrean_od_result_free`] when the result is freed. Don't free
/// it manually.
#[repr(C)]
pub struct EmpyreanStationBias {
    pub obs_code: *mut c_char,
    /// Pre-rejection observation count from this station.
    pub n_obs: usize,
    pub bias_ra_arcsec: f64,
    pub sigma_ra_arcsec: f64,
    pub bias_dec_arcsec: f64,
    pub sigma_dec_arcsec: f64,
    /// 1 when the timing bias is populated; 0 otherwise. Reserved for
    /// the planned `BiasKind::StationTiming` follow-up.
    pub has_timing: u8,
    pub bias_timing_sec: f64,
    pub sigma_timing_sec: f64,
    /// Scalar significance: max of |bᵢ|/σᵢ across populated components.
    pub significance: f64,
}

/// A complete non-gravitational acceleration model, flattened for the C ABI.
///
/// Mirrors the fields the input [`EmpyreanOrbit`] carries, so a fitted orbit's
/// non-grav can be read back off [`EmpyreanODResult::non_grav`] and re-applied
/// to an `EmpyreanOrbit` with no loss: the radial/transverse/normal
/// coefficients (A1/A2/A3, au/day²), the Marsden-Sekanina g(r) exponents
/// (`ng_alpha`..`ng_k`; all-zero = inverse-square default), and the optional
/// thermal-lag delay `non_grav_dt` (days, valid only when `has_dt = 1`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EmpyreanNonGravParams {
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub ng_alpha: f64,
    pub ng_r0: f64,
    pub ng_m: f64,
    pub ng_n: f64,
    pub ng_k: f64,
    /// 1 when `non_grav_dt` carries a thermal-lag delay; 0 otherwise.
    pub has_dt: u8,
    /// g(r) evaluation time delay (days); only meaningful when `has_dt = 1`.
    pub non_grav_dt: f64,
    // The fitted non-grav 3×3 covariance and the DT posterior variance ride
    // the fitted orbit's packed joint (its Marsden / DT axes), the single
    // covariance home, not scalar fields here.
}

/// The fitted orbit's **absolute** solar-radiation-pressure slot, flattened
/// for the C ABI.
///
/// Mirrors the SRP force values the input [`EmpyreanOrbit`] carries
/// (`srp_amrat`, `srp_cr`) so a fitted orbit's SRP force can be read back off
/// [`EmpyreanODResult::srp`] and re-applied to an `EmpyreanOrbit`
/// (`has_srp = 1`) with no loss. The AMRAT prior/posterior variance rides the
/// fitted orbit's packed joint (its AMRAT axis), the single covariance home,
/// not a scalar field here.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EmpyreanSRPParams {
    /// Absolute area-to-mass ratio AMRAT (m²/kg): the input prior plus any
    /// fitted correction.
    pub amrat: f64,
    /// Radiation-pressure coefficient Cr, carried through unchanged (fixed,
    /// never fitted).
    pub cr: f64,
}

/// Result of orbit determination (determine or refine).
///
/// Per-axis parameter **dispositions** (mirrors scott's `SolveFor`).
/// Read only when [`EmpyreanODConfig::solve_for`] is
/// [`EMPYREAN_SOLVE_FOR_EXPLICIT`]; the three coarse
/// `EMPYREAN_SOLVE_FOR_*` codes cover the common shapes without it.
///
/// # A disposition, not a flag
///
/// Each axis says what the fit **does** with that parameter, and the
/// three answers are different operations with different mathematics:
///
/// - [`EMPYREAN_PARAM_FIXED`]: marginalized out of the prior in
///   covariance space. Contributes nothing; changes no number.
/// - [`EMPYREAN_PARAM_SOLVED`]: estimated from the data. Occupies a
///   solved slot and comes back with a posterior variance.
/// - [`EMPYREAN_PARAM_CONSIDERED`]: not estimated, but its prior
///   uncertainty reaches the posterior through its measurement partials
///   (Schmidt-Kalman consider analysis), so the reported σ accounts for
///   an error source the fit did not absorb.
///
/// A considered axis is **not** a safety margin. Under an uncorrelated
/// prior the correction strictly widens the posterior, but when the
/// orbit supplies cross terms between the considered axis and the solved
/// ones the cross-dependent terms are sign-indefinite and the posterior
/// can come back **tighter**.
///
/// Solving or considering an axis still requires its own precondition,
/// a declared prior on the orbit, enforced by scott.
///
/// # Zero-init and the version handshake
///
/// `0` is `FIXED` and `1` is `SOLVED`, which is exactly what the `0` /
/// `1` of the retired boolean flags meant, so a `memset(0)` config and
/// every value an older caller could have written are unchanged.
///
/// The widening is only safe in that direction. A caller writing `2`
/// for CONSIDERED against a pre-0.10.0 library would hit a bare
/// non-zero test and get the axis **silently solved**: a wider solved
/// set, a different fitted answer, and no error anywhere. Two things
/// prevent it: this boundary refuses any value outside `0 | 1 | 2` by
/// name and value, so a future fourth value fails loudly here rather
/// than degrading silently; and the tri-state rides the
/// [`EMPYREAN_ABI_VERSION`] break at 0.10.0, so
/// [`empyrean_abi_version`] is what makes the mismatch legible to a
/// caller compiled against 0.10.0's ABI and dynamically loaded
/// against an earlier library.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EmpyreanSolveFor {
    /// Disposition of each Marsden coefficient, in the order A1, A2, A3
    /// (one column each when solved). The engine dispositions the three
    /// coefficients independently, so a fit can solve A1 and A2 and hold
    /// A3 fixed. Solving or considering one requires the orbit to carry
    /// a non-grav covariance with a prior for it.
    pub marsden: [u8; 3],
    /// Disposition of the non-grav time delay DT (1 column when solved).
    /// Solving it requires `marsden` solved plus a DT value and prior
    /// variance on the orbit.
    pub dt: u8,
    /// Disposition of the SRP AMRAT (1 column when solved). Requires an
    /// SRP slot carrying an AMRAT prior variance.
    pub amrat: u8,
    /// Disposition of each declared thrust Δv segment, **positional with
    /// the orbit's declared segments (the joint's thrust axes)**: entry
    /// `i` governs declared segment `i`.
    ///
    /// Positional rather than a count, because a considered or fixed
    /// segment sits *between* solved ones as readily as after them: a
    /// three-segment orbit with only the middle burn solved is not
    /// expressible as a count. Entries beyond the orbit's declared
    /// segment count must be [`EMPYREAN_PARAM_FIXED`].
    ///
    /// The solved count is derivable from this array, which is why the
    /// former `thrust_segments` count is gone rather than kept beside
    /// it: two spellings of one fact are two facts that can disagree.
    pub thrust_dispositions: [u8; EMPYREAN_MAX_THRUST_SEGMENTS],
}

/// Full solved-parameter covariance at the ABI-frozen width
/// [`EMPYREAN_SOLVE_WIDTH`] (mirrors scott's `SolvedCovariance`
/// tag-for-tag). The leading `width × width` block is meaningful; rows and
/// columns beyond `width` are zero (RESERVED, not defaulted covariance).
/// Consumers MUST read the slot tags to locate a parameter; the width
/// alone is ambiguous (width 9 is Marsden OR a one-segment thrust). An
/// absent tag carries [`EMPYREAN_SLOT_NONE`].
#[repr(C)]
pub struct EmpyreanSolvedCovariance {
    /// Covariance at fixed storage width; leading `width×width` meaningful.
    pub matrix: [[f64; EMPYREAN_SOLVE_WIDTH]; EMPYREAN_SOLVE_WIDTH],
    /// Real solved width: 6..=17 under scott v1.14.0 (`MAX_SOLVE_WIDTH`);
    /// the struct reserves storage to 20. The leading `width × width`
    /// block is meaningful.
    pub width: u32,
    /// Slot of each Marsden coefficient (A1, A2, A3), each
    /// [`EMPYREAN_SLOT_NONE`] when that coefficient is not solved.
    pub marsden_slots: [u32; 3],
    /// Slot of the DT scalar, or [`EMPYREAN_SLOT_NONE`].
    pub dt_slot: u32,
    /// Slot of the AMRAT scalar, or [`EMPYREAN_SLOT_NONE`].
    pub amrat_slot: u32,
    /// Slots of each fitted thrust Δv segment (3 wide each); entries
    /// `0..thrust_count` meaningful. Δv axes are INTEGRATION-frame
    /// components (see [`EmpyreanODResult::dv_frame`]).
    pub thrust_slots: [[u32; 3]; 3],
    /// Number of fitted thrust segments (0..=3).
    pub thrust_count: u32,
}

/// One band-to-Johnson-V conversion row supplied on
/// [`EmpyreanPhotometryConfig::band_conversions`]: the reported band
/// `code`, its additive offset to V (\\( V = m_\text{band} +
/// \text{offset\_to\_v} \\)), and the systematic 1σ of that conversion
/// (the solar-colour assumption floor, not a statistical error).
///
/// A supplied row replaces the entry for an existing `code` or adds one
/// for a code the built-in MPC Magnitude Bands table does not carry
/// (the LSST `Lu Lg Lr Li Lz Ly`, Gaia `Gb`/`Gr`, the wide `VR`, …). The
/// comet magnitude flags `T`/`N` are refused by name regardless of any
/// supplied row; they are not bands. `code` is a borrowed NUL-terminated
/// string the caller must keep alive for the duration of the OD call.
#[repr(C)]
pub struct EmpyreanBandConversion {
    /// Reported band code (borrowed C string, e.g. `"Lu"`). Never null.
    pub code: *const c_char,
    /// Additive offset to Johnson V (mag): \\( V = m_\text{band} +
    /// \text{offset\_to\_v} \\).
    pub offset_to_v: f64,
    /// Systematic 1σ of the conversion (mag).
    pub sigma: f64,
}

/// Post-OD photometric-fit request (mirrors scott's `PhotometryConfig`).
/// Enabled by [`EmpyreanODConfig::has_photometry`]; the fit runs after the
/// orbit is solved and never touches the state (photometry has no
/// astrometric partials). Zero-init reproduces scott's defaults.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmpyreanPhotometryConfig {
    /// Model to fit (`EMPYREAN_PHOTOMETRY_MODEL_*`). Default = Auto (0).
    /// In Auto the fit climbs a ladder, H-only → HG12 → HG1G2,
    /// admitting the richest model the arc's phase-angle coverage and
    /// magnitude count support, and reports the one it fit via
    /// `model_used` (never Auto). An explicit code pins a model. HG12 /
    /// HG1G2 follow Muinonen et al. (2010); H-only holds the slope fixed.
    pub model: i32,
    /// 1σ lightcurve scatter floor (mag). 0.0 → upstream default (0.2).
    pub sigma_lightcurve: f64,
    /// Include astrometrically-rejected observations' magnitudes. 0 = off.
    pub include_rejected: u8,
    /// Max Huber-IRLS iterations. 0 → upstream default (30).
    pub max_irls_iterations: u32,
    /// Huber tuning constant. 0.0 → upstream default (1.5).
    pub huber_k: f64,
    /// Supplied band→V conversion rows. The fit starts from the built-in
    /// MPC Magnitude Bands table and applies each row on top (replacing a
    /// default or adding a code the default does not carry). Null / zero
    /// `band_conversions_len` leaves the fit on the MPC table. Non-owning:
    /// the caller keeps the array and its `code` strings alive for the OD
    /// call. Each converted band's offset is reported back on the result's
    /// per-band `offset_applied`, so a fit is auditable against the table
    /// it ran with.
    pub band_conversions: *const EmpyreanBandConversion,
    /// Number of rows in [`band_conversions`](Self::band_conversions); 0 =
    /// the MPC table unchanged.
    pub band_conversions_len: usize,
}

/// Per-band photometric statistics (mirrors scott's `BandStat`). Owned
/// heap entry, freed by [`empyrean_od_result_free`].
#[repr(C)]
pub struct EmpyreanBandStat {
    /// Photometric band tag (owned C string).
    pub band: *mut c_char,
    /// Number of observations in this band.
    pub n: usize,
    /// Band→V offset applied (mag).
    pub offset_applied: f64,
    /// Mean residual in V (mag).
    pub mean_residual: f64,
    /// RMS residual in V (mag).
    pub rms: f64,
}

/// One model-ladder gate decision (mirrors scott's `GateRecord`). Owned
/// heap entry, freed by [`empyrean_od_result_free`].
#[repr(C)]
pub struct EmpyreanGateRecord {
    /// Model the gate evaluated (`EMPYREAN_PHOTOMETRY_MODEL_*`, fitted).
    pub model: i32,
    /// 1 if the model was admitted.
    pub passed: u8,
    /// Human-readable gate reason (owned C string).
    pub reason: *mut c_char,
}

/// Post-OD photometric solution (mirrors scott's `PhotometryResult`).
/// Present only when photometry was requested and ran
/// ([`EmpyreanODResult::has_photometry`]). H carries honest σ via the
/// [`covariance`](EmpyreanODPhotometryResult::covariance) block.
#[repr(C)]
pub struct EmpyreanODPhotometryResult {
    /// Fitted absolute magnitude H (mag).
    pub h: f64,
    /// First slope parameter (G / G12 / G1 by model).
    pub slope1: f64,
    /// Second slope parameter (G2 for HG1G2; unused otherwise).
    pub slope2: f64,
    /// 1 when [`covariance`](EmpyreanODPhotometryResult::covariance) is populated.
    pub has_covariance: u8,
    /// Parameter covariance (H, slope1, slope2 order).
    pub covariance: [[f64; 3]; 3],
    /// Model actually fitted (`EMPYREAN_PHOTOMETRY_MODEL_*`; never Auto).
    pub model_used: i32,
    /// Reduced χ² of the photometric fit over its used magnitudes.
    pub reduced_chi2: f64,
    /// 1 when a simplex constraint was active on the fitted slopes.
    pub constraint_active: u8,
    /// Magnitudes used in the fit.
    pub n_mags_used: usize,
    /// Magnitudes rejected by the photometric outlier pass.
    pub n_mags_rejected_photometric: usize,
    /// Observations carrying no magnitude.
    pub n_obs_without_mags: usize,
    /// Magnitudes drawn from astrometrically-selected observations.
    pub n_mags_from_astrometric_selected: usize,
    /// Magnitudes drawn from astrometrically-rejected observations.
    pub n_mags_from_astrometric_rejected: usize,
    /// Phase-angle coverage of the fitted magnitudes (deg).
    pub alpha_min_deg: f64,
    pub alpha_max_deg: f64,
    pub alpha_span_deg: f64,
    /// Owned per-band statistics array; freed by [`empyrean_od_result_free`].
    pub per_band: *mut EmpyreanBandStat,
    pub num_per_band: usize,
    /// Owned model-ladder gate records; freed by [`empyrean_od_result_free`].
    pub gates: *mut EmpyreanGateRecord,
    pub num_gates: usize,
    /// Magnitudes excluded from the fit because their photometric band
    /// has no adopted V-band conversion (unknown/unspecified band
    /// codes, comet total/nuclear magnitudes). Never silent: each
    /// exclusion is counted here and the distinct offending band codes
    /// are listed in `dropped_bands`. The observations' astrometry is
    /// unaffected.
    pub n_mags_dropped_unconvertible: usize,
    /// Distinct band codes that were dropped (owned array of owned C
    /// strings, sorted). Freed by `empyrean_od_result_free`. Null when
    /// `num_dropped_bands == 0`.
    pub dropped_bands: *mut *mut c_char,
    /// Number of entries in `dropped_bands` (0 when null).
    pub num_dropped_bands: usize,
}

/// Mirrors scott's [`ODResult`](scott::od::ODResult). Carries the fitted
/// orbit, the 6×6 (or 9×9 when non-grav was solved) formal covariance,
/// the per-observation result array, the summary, the structured
/// acceptability report, and the per-station nuisance-bias array
/// when `fit_station_biases` was active.
///
/// The fitted **absolute** non-gravitational model (when one was solved
/// or carried) is exposed via [`has_non_grav`](EmpyreanODResult::has_non_grav)
/// / [`non_grav`](EmpyreanODResult::non_grav) so the orbit can be re-fed into
/// propagation / evaluate / refine without losing the force model. This is
/// distinct from [`non_grav_delta`](EmpyreanODResult::non_grav_delta), which
/// is the *cumulative correction* the fit applied and is kept for inspection.
#[repr(C)]
pub struct EmpyreanODResult {
    pub orbit: EmpyreanPropagatedState,
    pub observations: *mut EmpyreanObservationResult,
    pub num_observations: usize,
    pub summary: EmpyreanResidualSummary,
    pub iterations: u32,
    /// **NOT the quantity [`EmpyreanODConfig::convergence_tol`] bounds.**
    /// This is the μ-DAMPED last ACCEPTED step's \\(q\\)-norm
    /// (Δx^T N Δx), the size of the step the solver actually took,
    /// after Levenberg-Marquardt damping.
    ///
    /// The tolerance is tested on the *undamped* Gauss-Newton step,
    /// published as [`gn_step_qnorm`](Self::gn_step_qnorm). The two are
    /// incomparable in BOTH directions: a converged fit routinely
    /// reports an `update_norm` orders of magnitude ABOVE
    /// `convergence_tol` (damping is light near the optimum, so the step
    /// taken is large), while a solve thrashing to
    /// [`DAMPING_EXHAUSTED`](EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED)
    /// reports one orders of magnitude BELOW it (μ has crushed every
    /// step to nothing). Read [`termination`](Self::termination) and
    /// [`gn_step_qnorm`](Self::gn_step_qnorm) for convergence, or
    /// [`acceptability`](Self::acceptability) for the fit-quality
    /// verdict.
    ///
    /// Exactly `0.0` with [`accepted_steps`](Self::accepted_steps)` == 0`
    /// means the solver latched a criterion at its STARTING point and
    /// never accepted a step: the incoming iterate was already
    /// stationary. It does not mean "a step of size zero was taken".
    pub update_norm: f64,
    /// Solver reached its stopping criterion (1 = yes).
    /// Equivalent to `acceptability.converged_ok`; kept for backwards
    /// compatibility with the v0.7.0 surface that pre-dated the
    /// structured acceptability report.
    pub converged: u8,
    /// Fitted 6×6 state covariance in [`covariance_representation`].
    pub covariance: [[f64; 6]; 6],
    /// Coordinate basis the 6×6 / 9×9 covariance is reported in
    /// (`EMPYREAN_REPRESENTATION_*`).
    pub covariance_representation: i32,
    /// Representation the delivered orbit's elements are stated in
    /// (`EMPYREAN_REPRESENTATION_*`): the requested
    /// [`EmpyreanODConfig::output_representation`]. `-1` on a poisoned or
    /// absent result.
    pub orbit_representation: i32,
    /// The delivered orbit's elements in [`orbit_representation`], in the
    /// delivered `frame`, angles in degrees (this ABI's basis). For a
    /// Cartesian result they equal `orbit.x..vz`. `orbit.x..vz` always
    /// carries the Cartesian state in the same frame, whatever the
    /// representation, so a consumer that only reads Cartesian states is
    /// never handed elements in disguise. [`covariance`](Self::covariance),
    /// `covariance_9x9`, `solved_covariance` and `orbit.orbit_cov` are in
    /// the basis of [`orbit_representation`] and the delivered frame.
    pub orbit_elements: [f64; 6],
    /// 1 when [`covariance_9x9`] is populated (non-grav was solved).
    pub has_covariance_9x9: u8,
    /// Full 9×9 covariance over (state, A1, A2, A3) when solving for non-grav.
    pub covariance_9x9: [[f64; 9]; 9],
    /// 1 when [`non_grav_delta`] is populated.
    pub has_non_grav_delta: u8,
    /// Cumulative non-grav parameter corrections (ΔA1, ΔA2, ΔA3) when solving for non-grav.
    pub non_grav_delta: [f64; 3],
    /// 1 when [`non_grav`] carries a fitted/absolute non-gravitational model.
    pub has_non_grav: u8,
    /// The fitted orbit's **absolute** non-gravitational model (A1/A2/A3 +
    /// g(r) exponents + optional thermal-lag `dt`). Re-feed this onto the
    /// orbit for propagation / evaluate / refine. Zeroed when the orbit is
    /// gravity-only (`has_non_grav = 0`).
    pub non_grav: EmpyreanNonGravParams,
    /// Number of rejection/refit passes performed.
    pub rejection_passes: u32,
    /// The outlier-rejection gate this fit was configured with: one of the
    /// `EMPYREAN_REJECTION_KIND_*` constants. Names a gate whether or not it
    /// ran; read it beside [`rejection_enabled`](Self::rejection_enabled).
    pub rejection_kind: u8,
    /// Whether outlier rejection actually ran this fit (`1`) or not (`0`):
    /// the engine's resolution of the [`EmpyreanRejectionConfig::enabled`]
    /// tri-state. When `0`, [`rejection_kind`](Self::rejection_kind) names a
    /// gate that never ran.
    pub rejection_enabled: u8,
    /// Number of oppositions successfully fit.
    pub num_oppositions_fit: u32,
    /// Force model tier actually used (0=Approximate, 1=Basic, 2=Standard).
    pub force_model_used: i32,
    /// Solve-for parameter set requested on the driving config
    /// (`EMPYREAN_SOLVE_FOR_*`). Together with `has_covariance_9x9`
    /// disambiguates Auto outcomes.
    ///
    /// This is the coarse code, and it names a **solved** set: a fit
    /// that considers an axis reports `EXPLICIT` rather than the code
    /// its solved set alone would suggest, because a considered axis
    /// contributes to the delivered σ. Read
    /// [`dispositions`](Self::dispositions) for what the fit did with
    /// each axis.
    pub solve_for_used: i32,
    /// Structured fit-quality verdict. The `acceptable` flags can be
    /// checked directly; per-check values + thresholds are exposed for
    /// reporting and downstream sub-classification.
    pub acceptability: EmpyreanAcceptabilityReport,
    /// Per-station fitted nuisance biases when [`EmpyreanODConfig::fit_station_biases`]
    /// was set. Owned heap allocation; freed by [`empyrean_od_result_free`].
    /// Null + `num_station_biases = 0` when no bias fit was configured.
    pub station_biases: *mut EmpyreanStationBias,
    pub num_station_biases: usize,

    // ── Wide fitting surface (v0.9.0) ───────────────────────────────
    /// 1 when [`solved_covariance`](EmpyreanODResult::solved_covariance)
    /// is populated (any solved width > 6). 0 for a pure state-only fit.
    pub has_solved_covariance: u8,
    /// Full tagged solved-parameter covariance at the frozen width. The
    /// go-forward field for ALL solved widths (including 9); the legacy
    /// `covariance_9x9` remains for one deprecation window.
    pub solved_covariance: EmpyreanSolvedCovariance,
    /// 1 when [`dt_delta`](EmpyreanODResult::dt_delta) is populated (DT solved).
    pub has_dt_delta: u8,
    /// Cumulative non-grav time-delay correction ΔDT (days).
    pub dt_delta: f64,
    /// 1 when [`amrat_delta`](EmpyreanODResult::amrat_delta) is populated (AMRAT solved).
    pub has_amrat_delta: u8,
    /// Cumulative SRP AMRAT correction (m²/kg).
    pub amrat_delta: f64,
    /// Number of **declared** thrust Δv segments (0..=3); 0 = the orbit
    /// declared no thrust.
    ///
    /// **Deprecated, and identical to
    /// [`n_thrust_segments`](Self::n_thrust_segments)**: read that one.
    /// Kept populated for one deprecation window, exactly as
    /// `covariance_9x9` is, so a consumer that reads the array bound
    /// off the field beside the array still compiles and still reads
    /// the right bound.
    ///
    /// Two names for one number is the defect that removed
    /// `EmpyreanSolveFor::thrust_segments` in this same release; this
    /// one survives only because it is a *published* field whose
    /// meaning changed rather than a new one, and deleting it in the
    /// same bump that re-indexed its array would leave a consumer no
    /// compiling intermediate state.
    pub thrust_delta_count: u32,
    /// Per-segment fitted Δv in m/s, expressed in
    /// [`dv_frame`](EmpyreanODResult::dv_frame), **indexed by declared
    /// segment**. Entries `0..thrust_delta_count` meaningful.
    ///
    /// A segment this fit did not solve has no correction and its entry
    /// is **NaN-filled**, exactly as its posterior covariance is. Read
    /// `dispositions.thrust_dispositions[i]` before the value.
    ///
    /// The index space changed in the 0.10.0 ABI, from solved order to
    /// declared order, so that this array, `thrust_correction_covariances`
    /// and `dispositions.thrust_dispositions` share one index. Under the
    /// old pairing a fit with a considered burn between two solved ones
    /// returned a Δv attributed to the wrong burn's covariance.
    pub thrust_delta_m_per_s: [[f64; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
    /// The frame the Δv components are expressed in, as an
    /// `EMPYREAN_THRUST_FRAME_*` code: `ICRF` (1) or `ECLIPTIC_J2000` (2), the
    /// same codes the input record carries. `EMPYREAN_THRUST_FRAME_UNSET` (0)
    /// when the fit solved no burn: there is no frame to state, and none is
    /// defaulted. `-1` on a failed slot. (Earlier ABIs reported 0 for ICRF and
    /// 1 for the ecliptic.)
    pub dv_frame: i32,
    /// 1 when [`photometry`](EmpyreanODResult::photometry) carries a fitted H/G solution.
    pub has_photometry: u8,
    /// Post-OD photometric solution when photometry was requested + ran.
    /// Owns its per-band / gate arrays (freed by `empyrean_od_result_free`).
    pub photometry: EmpyreanODPhotometryResult,
    /// 1 when [`srp`] carries a fitted/carried absolute SRP slot.
    pub has_srp: u8,
    /// The fitted orbit's **absolute** SRP slot (AMRAT + Cr + optional AMRAT
    /// variance). Re-feed this onto the orbit (`has_srp = 1`) for propagation /
    /// evaluate / refine so a fitted orbit never silently drops its SRP force.
    /// Zeroed when the orbit carries no SRP (`has_srp = 0`).
    pub srp: EmpyreanSRPParams,
    /// Event-aware trust verdict on the delivered covariance
    /// (`EMPYREAN_COVARIANCE_TRUST_*`). `NOT_EVALUATED` (0) means the
    /// call path ran no gate; absence of a verdict is not trust.
    pub covariance_trust: i32,
    /// Intervening-event kind (`EMPYREAN_TRUST_EVENT_*`); `NONE` unless
    /// `covariance_trust == ENCOUNTER_INTERVENES`.
    pub trust_event_kind: i32,
    /// Event epoch (MJD TDB). NaN when no event.
    pub trust_event_epoch_mjd_tdb: f64,
    /// Close-approach distance (au). NaN unless
    /// `trust_event_kind == CLOSE_APPROACH`.
    pub trust_event_distance_au: f64,
    /// Nonlinearity ratio at the crossing. NaN unless
    /// `trust_event_kind == HIGH_NONLINEARITY`.
    pub trust_event_nonlinearity: f64,
    /// Threshold the nonlinearity exceeded. NaN unless
    /// `trust_event_kind == HIGH_NONLINEARITY`.
    pub trust_event_threshold: f64,
    /// Name of the approached body (owned C string; freed by
    /// `empyrean_od_result_free`). Null unless
    /// `trust_event_kind == CLOSE_APPROACH`.
    pub trust_event_body: *mut c_char,
    /// Solved-for width N of the fit the verdict refers to. 0 when the
    /// verdict carries no width (`TRUSTED` / `NOT_EVALUATED`).
    pub trust_solved_width: u32,
    /// 1 when a second-order (state-only) correction can recover the
    /// encounter (solved width 6); 0 otherwise. Meaningful only for
    /// `ENCOUNTER_INTERVENES`.
    pub trust_second_order_recoverable: u8,

    // ── Joint posterior + partition (0.10.0) ──────────────────────
    //
    // The fitted joint's CROSS terms live on `orbit.orbit_cov`, not
    // here. One home: a propagated state and a fitted orbit carry the
    // same `EmpyreanOrbitCovariance` under the same name, so leg
    // chaining reads the same field whatever produced the state, and
    // there is no second copy of the border that could disagree with
    // the first.
    /// What this fit did with each parameter axis the orbit declared:
    /// solved, considered or fixed, in the same encoding
    /// [`EmpyreanODConfig::solve_for_flags`] uses.
    ///
    /// Without it a covariance is ambiguous. An axis the fit
    /// **considered** already has its uncertainty inside the delivered
    /// 6×6, so re-attaching a prior to it double-counts; an axis the fit
    /// held **fixed** contributed nothing, so attaching a prior to it is
    /// conservative and correct. Same covariance, opposite conclusions.
    ///
    /// Reports the request as resolved against the orbit, so under
    /// [`EMPYREAN_SOLVE_FOR_AUTO`] it names the width the fit actually
    /// ran at rather than the width that was requested.
    pub dispositions: EmpyreanSolveFor,
    /// Number of **declared** thrust Δv segments: the length of the
    /// meaningful prefix of
    /// [`thrust_delta_m_per_s`](Self::thrust_delta_m_per_s),
    /// [`thrust_correction_covariances`](Self::thrust_correction_covariances)
    /// and `dispositions.thrust_dispositions`, which all share one index
    /// space.
    ///
    /// This is the count of thrust segments the orbit declares (the
    /// joint's thrust axes), **not** the number of segments solved; the two differ
    /// exactly when a segment is considered or fixed. Read
    /// `dispositions.thrust_dispositions[i]` to learn which.
    pub n_thrust_segments: u32,
    /// Per-segment fitted Δv correction covariances (au/day)²,
    /// row-major, **indexed by declared segment**. Entries
    /// `0..n_thrust_segments` meaningful.
    ///
    /// A segment this fit did not solve carries no posterior and its 3×3
    /// is **NaN-filled** rather than echoing the prior: republishing a
    /// prior block under a posterior's name is the two-provenance defect
    /// this whole surface exists to remove. Read the disposition before
    /// the block.
    ///
    /// Re-feed by writing the blocks onto the orbit's packed joint on its
    /// thrust axes; the joint is caller-owned and borrowed: copy, do not
    /// alias.
    pub thrust_correction_covariances: [[[f64; 3]; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
    /// Non-fatal conditions the fit reports about itself, chiefly
    /// supplied covariance it deliberately did not use.
    ///
    /// Heap array of `num_warnings` NUL-terminated UTF-8 strings; null
    /// when `num_warnings == 0`, which is the common case. One list per
    /// fit, not per observation. Display-serialized so the ABI stays
    /// stable as the engine's warning taxonomy grows.
    ///
    /// These are delivered scientific payload, not log lines: a supplied
    /// prior cross term that had to be dropped changes how the σ for
    /// that slot should be read. Owned by the result and freed with it.
    pub warnings: *mut *mut c_char,
    /// Number of warning strings. 0 when the fit used everything it was
    /// given.
    pub num_warnings: usize,
    /// The same warnings as typed records, in the same order and of the
    /// same length as [`warnings`](Self::warnings): each carries its
    /// `EMPYREAN_OD_WARNING_*` kind, its named payload fields and its
    /// message (the string at the same index of `warnings`). Null when
    /// `num_od_warnings == 0`. Owned by the result and freed with it.
    pub od_warnings: *mut EmpyreanODWarning,
    /// Number of typed warning records; equals `num_warnings`.
    pub num_od_warnings: usize,

    // ── Solver termination + stall delivery (0.10.0) ──────────────
    //
    // What the solve that produced the published state actually did:
    // which criterion stopped it, how far from stationary it was when
    // it stopped, and, when no criterion latched at all, the numbers
    // the stable-stall acceptance judged it on.
    //
    // Together these replace inference from `update_norm`, which is the
    // μ-DAMPED accepted step and is not comparable to
    // `convergence_tol` in either direction.
    //
    // # Layout
    //
    // The five integers are grouped ahead of the five doubles for
    // legibility of the two families; the block pads once (4 bytes
    // after the ints) and the struct grows by 64 bytes. The documented
    // reading order (`termination` first, then the step diagnostics,
    // then the `stall_*` family) would pack to the same 64 bytes;
    // only a strict int/double alternation would cost more (80).
    /// Which criterion ended the solve that produced the published
    /// state (`EMPYREAN_SOLVER_STOP_*`).
    ///
    /// [`NOT_REPORTED`](EMPYREAN_SOLVER_STOP_NOT_REPORTED) (0) means the
    /// result did not come from a solver run; every fit this library
    /// delivers names its stop. A code the engine could not name is
    /// [`UNRECOGNIZED`](EMPYREAN_SOLVER_STOP_UNRECOGNIZED) (9), never
    /// folded into 0 or into a specific criterion.
    pub termination: i32,
    /// Steps the solve actually ACCEPTED: trials that passed the
    /// gain-ratio test and moved the iterate.
    ///
    /// `0` says the solver latched a criterion at its starting point and
    /// never moved: the incoming orbit was already stationary for this
    /// observation set. That is the ordinary outcome of re-fitting an
    /// already-converged orbit, and it is what disambiguates
    /// [`update_norm`](Self::update_norm)'s `0.0` sentinel.
    ///
    /// Counted per SOLVE, not per fit: it describes the same solve as
    /// [`final_solve_iterations`](Self::final_solve_iterations), never a
    /// total across the rejection-refit passes.
    pub accepted_steps: u32,
    /// Iterations spent by the solve that produced the published state,
    /// the one [`update_norm`](Self::update_norm),
    /// [`termination`](Self::termination),
    /// [`gn_step_qnorm`](Self::gn_step_qnorm) and
    /// [`accepted_steps`](Self::accepted_steps) all describe.
    ///
    /// Additive disambiguator for [`iterations`](Self::iterations),
    /// whose composition varies by entry point (it totals the solves the
    /// delivered path ran); this one never does.
    ///
    /// `-1` when absent; the result did not come from a solver run.
    /// Negative rather than `0`, because `0` iterations is a reachable
    /// count.
    pub final_solve_iterations: i32,
    /// 1 when this fit was delivered by the stable-stall acceptance:
    /// its final solve latched no solver convergence criterion and was
    /// accepted as converged-in-practice instead, being stationary to a
    /// small fraction of the fit's own formal σ with χ² clearing the
    /// fit-quality bars. 0 is the ordinary case.
    ///
    /// When 1, [`termination`](Self::termination) reads
    /// [`STALLED_DELIVERED`](EMPYREAN_SOLVER_STOP_STALLED_DELIVERED) and
    /// the four `stall_*` fields below carry the numbers that earned the
    /// delivery. When 0 they are absent (0 / NaN). A consumer that wants
    /// the strict convergence contract rejects `stall_delivered == 1`.
    pub stall_delivered: i32,
    /// What the SOLVER reported before the stall acceptance overrode the
    /// verdict (`EMPYREAN_SOLVER_STOP_*`), always
    /// [`DAMPING_EXHAUSTED`](EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED) or
    /// [`INNER_TRIALS_EXHAUSTED`](EMPYREAN_SOLVER_STOP_INNER_TRIALS_EXHAUSTED),
    /// the only two stops the acceptance considers.
    ///
    /// [`NOT_REPORTED`](EMPYREAN_SOLVER_STOP_NOT_REPORTED) (0) when
    /// `stall_delivered == 0`. Kept beside
    /// [`termination`](Self::termination) so the delivery's verdict and
    /// the solver's own are both readable and neither is inferred from
    /// the other.
    pub stall_underlying_stop: i32,
    /// Quadratic form of the **undamped** Gauss-Newton step: the ONLY
    /// number on this struct comparable to
    /// [`EmpyreanODConfig::convergence_tol`], and the one the solver's
    /// step test is decided on.
    ///
    /// \\(q = \mathbf{h}_{\text{GN}}^\top A\,\mathbf{h}_{\text{GN}}\\)
    /// with \\(A = \Sigma^{-1}\\), so \\(\sqrt{q}\\) is the remaining
    /// step measured in the fit's own formal σ.
    ///
    /// `q <= convergence_tol` is guaranteed only under
    /// [`STEP_TOLERANCE`](EMPYREAN_SOLVER_STOP_STEP_TOLERANCE).
    /// Under the gradient, cost and stall verdicts the fit is delivered
    /// as converged with `q` legitimately above the tolerance: those
    /// criteria measure other things, and a long dense arc has a `q`
    /// floor set by the residual model's accuracy rather than by the
    /// parameters.
    ///
    /// **NaN when absent**, which is not a failure: the undamped system
    /// was singular at the returned point, or the result did not come
    /// from a solver run.
    pub gn_step_qnorm: f64,
    /// Levenberg-Marquardt damping at termination. Large μ beside a
    /// small [`update_norm`](Self::update_norm) is the signature of a
    /// stalled solve rather than a converged one.
    ///
    /// **NaN when absent**: non-solve results have none.
    pub mu_final: f64,
    /// Stall delivery: \\(q\\) of the undamped Gauss-Newton step at the
    /// delivered iterate, the quantity `convergence_tol` bounds and did
    /// not bound here. \\(\sqrt{q}\\) is the remaining step in the fit's
    /// own formal σ.
    ///
    /// **NaN when `stall_delivered == 0`.**
    pub stall_gn_qnorm: f64,
    /// Stall delivery: the **resolved** convergence tolerance the stall
    /// was judged against.
    ///
    /// Delivered rather than left to the caller because
    /// [`EmpyreanODConfig::convergence_tol`] carries a `0.0` sentinel
    /// meaning "engine default", so the value actually enforced is not
    /// recoverable from the config a caller passed in. Pair it with
    /// [`stall_gn_qnorm`](Self::stall_gn_qnorm) to see by how much the
    /// bar was missed.
    ///
    /// **NaN when `stall_delivered == 0`.**
    pub stall_convergence_tol: f64,
    /// Stall delivery: reduced χ² of the OPTICAL family alone at the
    /// delivered iterate.
    ///
    /// The full objective's reduced χ² and the bar both were held to are
    /// already on [`acceptability`](Self::acceptability)
    /// (`reduced_chi2_value` / `reduced_chi2_threshold`), and the
    /// delivery's μ and iteration count are already
    /// [`mu_final`](Self::mu_final) and
    /// [`final_solve_iterations`](Self::final_solve_iterations), a
    /// stall-delivered fit's final solve IS the stalled solve. Only the
    /// optical-only χ², which has no other home, is republished here.
    ///
    /// **NaN when `stall_delivered == 0`.**
    pub stall_optical_reduced_chi2: f64,

    // ── Resolved covariance kind (0.11.0) ─────────────────────────
    /// The kind of covariance this fit actually delivered, an
    /// `EMPYREAN_COVARIANCE_KIND_*` value. **Always
    /// [`EMPYREAN_COVARIANCE_KIND_LINEAR`](crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR)**
    /// on a delivered OD result: the differential-correction fit is
    /// first-order by construction (its posterior is the Gauss-Newton
    /// normal-matrix inverse), so the only kind it resolves to is linear.
    /// A request for
    /// [`EMPYREAN_UNCERTAINTY_AUTO`](crate::propagate::EMPYREAN_UNCERTAINTY_AUTO)
    /// on the config's [`uncertainty_method`](EmpyreanODConfig::uncertainty_method)
    /// resolves to the linear kind too, and that resolution is also
    /// reported by name on [`warnings`](Self::warnings) (the engine's
    /// `AutoUncertaintyResolvedToFirstOrder`). Every richer method
    /// (`SECOND`/`SIGMA_POINT`/`MONTE_CARLO`/`MIXTURE`) is refused by name
    /// before a result is produced (`EMPYREAN_OD_FAILURE_OD` with the
    /// method and entry point in the message), never silently downgraded,
    /// so this value never reads anything but linear on a fit the OD seam
    /// delivers. This is the OD analogue of the plan result's
    /// `resolved_method`: one vocabulary, the covariance-kind vocabulary,
    /// for what kind of covariance a result carries, the same every other
    /// covariance-bearing output is tagged in, while the requested method
    /// stays visible on the config's `uncertainty_method` knob.
    pub resolved_method: u8,

    // ── The fit's own record of how it was decided (0.12) ───────────
    //
    // Appended after every earlier field, so no earlier offset moves.
    // A value the engine did not give is null, NaN or a count equal to
    // `EMPYREAN_COUNT_NOT_APPLICABLE`, never zero; a failed object's slot
    // carries `-1` in each code.
    /// The test that decided whether an automatic fit was delivered with
    /// its non-gravitational coefficients solved. Null when no wider fit
    /// was judged (the solve stayed gravity only without trying one, the
    /// request fixed its width, or a starting orbit's coefficients made the
    /// wider fit the request). Owned by the result and freed with it.
    pub non_grav_significance: *mut EmpyreanNonGravSignificance,
    /// Trials on which the geodesic-acceleration correction was declined,
    /// every reason counted. A real zero: the correction never declined.
    pub geodesic_decline_count: u64,
    /// The most recent decline and its reason. Null when there was none
    /// (`geodesic_decline_count == 0`). Owned by the result.
    pub geodesic_decline_last: *mut EmpyreanGeodesicDecline,
    /// Which removal schedule the rejection ran
    /// (`EMPYREAN_REJECTION_SCHEDULE_*`); `-1` on a failed slot.
    pub rejection_schedule: i32,
    /// What the delivered fit did with the prior the caller supplied
    /// (`EMPYREAN_PRIOR_OUTCOME_*`); `-1` on a failed slot.
    pub prior_outcome: i32,
    /// For `EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS`: the pass the
    /// simultaneous removal started from;
    /// [`EMPYREAN_COUNT_NOT_APPLICABLE`] otherwise.
    pub rejection_schedule_from_pass: u64,
    /// For a simultaneous schedule the engine chose: the rows over the gate
    /// before the removal that set it; [`EMPYREAN_COUNT_NOT_APPLICABLE`]
    /// when the caller set the schedule or it is another schedule.
    pub rejection_schedule_violators_before: u64,
    /// As `rejection_schedule_violators_before`, after the removal.
    pub rejection_schedule_violators_after: u64,
    /// The posterior covariance of every nuisance parameter of the fit and
    /// its cross with the solved parameters. Null iff the fit has no
    /// nuisance parameter. Owned by the result.
    pub nuisance_covariance: *mut EmpyreanNuisanceCovariance,
    /// The fitted TT minus UT1 offset of each correlation window the arc
    /// touches, in window order. Null with `num_tt_minus_ut1_offsets == 0`
    /// iff no row read the TT minus UT1 model. Owned by the result.
    pub tt_minus_ut1_offsets: *mut EmpyreanTTMinusUT1Offset,
    pub num_tt_minus_ut1_offsets: usize,
    /// The captured-object model under `Auto`: the capture check, every
    /// candidate tried beyond gravity and what came of it, the radial test
    /// and the model delivered. Null when the fit ran no selection. Owned
    /// by the result.
    pub non_grav_selection: *mut EmpyreanNonGravSelection,
    /// The radiation-pressure coefficient times area over mass the
    /// delivered A1 implies (m^2/kg); NaN when the fit has none.
    pub cr_area_to_mass: f64,
    /// Its one-sigma uncertainty; NaN when the fit has none.
    pub cr_area_to_mass_sigma: f64,
    // ── What weighting the fit used (appended) ─────────────────────────
    /// The published table the weights came from: one of
    /// `EMPYREAN_WEIGHTING_TABLE_*`; `-1` on a failed slot.
    pub weighting_table: i32,
    /// The revision of the empyrean station rules when
    /// `weighting_table == EMPYREAN_WEIGHTING_TABLE_EMPYREAN`; `-1`
    /// otherwise.
    pub weighting_table_revision: i32,
    /// How a rule's sigma combined with a stated one: one of
    /// `EMPYREAN_SIGMA_POLICY_*`; `-1` on a failed slot.
    pub weighting_sigma_policy: i32,
    /// The nightly law the fit applied: one of `EMPYREAN_NIGHTLY_SCHEME_*`;
    /// `-1` when the weighting chain carried no nightly layer (and on a
    /// failed slot).
    pub weighting_nightly_scheme: i32,
    /// The rows the nightly law covered: one of `EMPYREAN_NIGHTLY_SCOPE_*`;
    /// `-1` when there was no nightly layer.
    pub weighting_nightly_scope: i32,
    /// The gap (days) that separates two nights; NaN when there was no
    /// nightly layer.
    pub weighting_nightly_gap_days: f64,

    // ── How the orbit was delivered (appended, 0.12) ────────────────────
    //
    // `orbit`, `covariance`, `covariance_9x9`, `solved_covariance` and
    // `orbit.orbit_cov` are the DELIVERED row. A fit asked for a date
    // outside its data is solved at the epoch it resolves to without a date
    // (`fit_epoch_mjd_tdb`, the `posterior`) and the engine flies that
    // posterior to the date: `delivery` says which happened. Every product of
    // the solve (observations, summary, acceptability, station biases,
    // nuisance covariance, offsets, photometry, the selection) belongs to the
    // posterior and is stated at `fit_epoch_mjd_tdb`.
    /// The epoch the fit was solved at (MJD TDB); the epoch of `posterior`.
    /// NaN on a failed slot. Equal to `orbit.epoch_mjd_tdb` when solved.
    pub fit_epoch_mjd_tdb: f64,
    /// `EMPYREAN_DELIVERY_SOLVED` or `EMPYREAN_DELIVERY_TRANSPORTED`; `-1` on
    /// a failed slot.
    pub delivery: i32,
    /// The covariance kind of a transported row (`EMPYREAN_COVARIANCE_KIND_*`);
    /// `-1` when the fit was solved at the date and on a failed slot.
    pub transport_kind: i32,
    /// Why an `Auto` transported row carries the rung it does; `present == 0`
    /// under an explicit method, when the fit was solved, and on a failed slot.
    pub transport_auto_basis: crate::auto::EmpyreanAutoRowBasis,
    /// The destruction probability of the posterior at each encounter between the fit epoch
    /// and the date, as the engine published it. Null with `num_possible_destructions == 0`
    /// when it published none (no encounter, or below its tolerance). Owned by the result.
    pub possible_destructions: *mut EmpyreanPossibleDestruction,
    pub num_possible_destructions: usize,
    /// `1` when the delivered row carries a first moment beside its flat
    /// covariance (a sampled or second-order row of a transported delivery
    /// under `Auto`): its covariance is then central about the nominal plus
    /// `covariance_mean_offset`. `0` otherwise (the offset is NaN).
    pub has_covariance_mean_offset: u8,
    /// Mean of the delivered distribution minus the nominal state, position
    /// au then velocity au/day, in the delivered frame; NaN when absent.
    pub covariance_mean_offset: [f64; 6],
    /// The posterior's elements in `orbit_representation`, angles in degrees:
    /// the posterior as `orbit_elements` is the delivered orbit. NaN on a
    /// failed slot.
    pub posterior_elements: [f64; 6],
    /// The fit itself at `fit_epoch_mjd_tdb`, on the delivered basis, with its
    /// full joint in `posterior.orbit_cov`. This is the orbit a refit, a
    /// refine or a plan takes as its prior, never a transported `orbit`. The
    /// joint is owned by the result. On a failed slot every field is NaN or
    /// empty.
    pub posterior: EmpyreanPropagatedState,

    // ── The path the fit took (appended, 0.12) ──────────────────────────
    //
    // One block, appended after every earlier field, so no earlier offset
    // moves and a later engine's further path fields go beside these. A
    // value the engine did not give is null, `-1` (codes) or
    // [`EMPYREAN_COUNT_NOT_APPLICABLE`], never zero; a failed object's slot
    // carries the absent form of each. Every pointer is owned by the result
    // and freed with it.
    /// Where the delivered non-gravitational law came from
    /// (`EMPYREAN_NON_GRAV_MODEL_SOURCE_*`); `-1` when the delivered fit
    /// carries no \\( A_1, A_2, A_3 \\) and on a failed slot.
    pub non_grav_model_source: i32,
    /// Undamped Gauss-Newton restarts the delivered fit took across its
    /// solves to step out of damping-exhausted stops, summed over every solve
    /// of the delivered path. A real zero: the rescue never fired.
    /// [`EMPYREAN_COUNT_NOT_APPLICABLE`] on a failed slot.
    pub gn_rescues: u64,
    /// The merges the outward ladder made before its first fit, in order.
    /// Null with `num_ladder_merges == 0` when the first set stood alone and
    /// on every path that is not the outward ladder.
    pub ladder_merges: *mut EmpyreanLadderMerge,
    pub num_ladder_merges: usize,
    /// The two-law comparison an Auto fit ran. Null when none ran.
    pub non_grav_model_comparison: *mut EmpyreanNonGravModelComparison,
    /// What the arc-truncation policy read, tried and delivered. Null when
    /// the policy never looked, which is not "the fit abandoned nothing".
    pub truncation_escalation: *mut EmpyreanTruncationEscalation,
    /// The other law's converged fit, retained when the two-law comparison
    /// ran and both laws converged. A whole result, itself without an
    /// alternate. Null when no comparison ran, when it was refused, and when
    /// the second fit failed.
    pub alternate_law_fit: *mut EmpyreanODResult,

    // ── Why rows were not debiased (appended) ───────────────────────────
    /// One entry per reason at least one fitted optical row was not debiased
    /// for, with its row count. Owned by the result; null with
    /// `num_not_debiased_counts == 0` when every fitted optical row was debiased.
    pub not_debiased_counts: *mut EmpyreanNotDebiasedCount,
    pub num_not_debiased_counts: usize,

    // ── The burns the returned orbit carries (appended) ─────────────────
    /// Number of Δv corrections on the thrust record of the orbit this fit
    /// returns (`0..=EMPYREAN_MAX_THRUST_SEGMENTS`); 0 when the orbit carries
    /// no thrust record. The arcs themselves are the caller's and are not
    /// repeated: they are not changed by a fit.
    pub n_orbit_dv_corrections: usize,
    /// The returned record's Δv corrections in au/day, one row per segment in
    /// the orbit's declared order, stated in `dv_frame`. A segment the fit
    /// solved holds the solved correction; any other holds the correction as
    /// the caller gave it. Rows past `n_orbit_dv_corrections` are NaN.
    pub orbit_dv_corrections: [[f64; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
}

/// [`EmpyreanODResult::delivery`]: the fit was solved at the date asked.
pub const EMPYREAN_DELIVERY_SOLVED: i32 = 0;
/// [`EmpyreanODResult::delivery`]: the date asked lay outside the data; the
/// orbit is the engine's flight of the posterior to it.
pub const EMPYREAN_DELIVERY_TRANSPORTED: i32 = 1;

/// The destruction probability of a posterior at one encounter on the way
/// to a transported delivery, the probability that the object has already
/// hit a body, or entered that body's modelled atmosphere, before the
/// date: the engine's `PossibleDestruction`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanPossibleDestruction {
    /// NAIF id of the body encountered.
    pub body: i32,
    /// The encounter's epoch (periapsis), MJD TDB.
    pub encounter_epoch_mjd_tdb: f64,
    /// The best estimate of the probability that the object was destroyed at
    /// this encounter on its leg, \\( 1 - \\prod_j (1 - p_j) \\), in \\([0,
    /// 1]\\). NaN where it was not measured, which is not zero.
    pub destruction_probability: f64,
    /// A bound on that probability, equal to `destruction_probability` unless the
    /// object is captured, or an encounter's target-plane covariance is stretched so
    /// far that its determinant is rounding error and the bound also covers the
    /// minor axis the rounding hides; what a decision reads. NaN wherever
    /// `destruction_probability` is.
    pub destruction_probability_upper: f64,
}

/// [`EmpyreanODResult::weighting_table`]: a chain the caller assembled.
pub const EMPYREAN_WEIGHTING_TABLE_CUSTOM: i32 = 1;
/// [`EmpyreanODResult::weighting_table`]: the VFCC2017 rules as the paper
/// states them.
pub const EMPYREAN_WEIGHTING_TABLE_VFCC2017: i32 = 2;
/// [`EmpyreanODResult::weighting_table`]: the VFCC2017 rules with empyrean's
/// stated-sigma rule for station 274 ahead of them.
pub const EMPYREAN_WEIGHTING_TABLE_EMPYREAN: i32 = 3;

// ── The captured-object record ──────────────────────────────

/// A capture check this build has no code for.
pub const EMPYREAN_CAPTURE_CHECK_UNRECOGNIZED: i32 = 0;
/// The fitted orbit is bound to a planet: `capture_body_naif_id`,
/// `capture_epoch_mjd_tdb` and `capture_found` are set.
pub const EMPYREAN_CAPTURE_CHECK_BOUND: i32 = 1;
/// The fitted orbit is bound to no planet over the span of its rows.
pub const EMPYREAN_CAPTURE_CHECK_NOT_BOUND: i32 = 2;
/// The check could not be made: `capture_failure_kind` and
/// `capture_failure_detail` say why; the gravity-only fit is delivered.
pub const EMPYREAN_CAPTURE_CHECK_FAILED: i32 = 3;
/// Where the bound state was found: a value this build has no code for.
pub const EMPYREAN_CAPTURE_FOUND_UNRECOGNIZED: i32 = 0;
/// At the fit's epoch.
pub const EMPYREAN_CAPTURE_FOUND_FIT_EPOCH: i32 = 1;
/// At a capture event of the propagation over the arc.
pub const EMPYREAN_CAPTURE_FOUND_CAPTURE_EVENT: i32 = 2;
/// At the end of the arc.
pub const EMPYREAN_CAPTURE_FOUND_ARC_END: i32 = 3;
/// A model this build has no code for.
pub const EMPYREAN_NON_GRAV_CANDIDATE_MODEL_UNRECOGNIZED: i32 = 0;
/// Gravity only.
pub const EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY: i32 = 1;
/// A1 alone under a radial law (`law_*`).
pub const EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL: i32 = 2;
/// An outcome this build has no code for.
pub const EMPYREAN_CANDIDATE_OUTCOME_UNRECOGNIZED: i32 = 0;
/// The candidate was delivered.
pub const EMPYREAN_CANDIDATE_OUTCOME_KEPT: i32 = 1;
/// The data did not call for it.
pub const EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT: i32 = 2;
/// Refused by name: see `refusal`.
pub const EMPYREAN_CANDIDATE_OUTCOME_REFUSED: i32 = 3;
/// Its fit did not converge: see `non_convergence`.
pub const EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE: i32 = 4;
/// A refusal this build has no code for.
pub const EMPYREAN_CANDIDATE_REFUSAL_UNRECOGNIZED: i32 = 0;
/// The likelihood ratio and the Wald statistic disagreed on significance:
/// `likelihood_ratio`, `wald`.
pub const EMPYREAN_CANDIDATE_REFUSAL_STATISTICS_DISAGREE: i32 = 1;
/// A1 larger than any compact body of the fitted brightness could feel:
/// `magnitude`.
pub const EMPYREAN_CANDIDATE_REFUSAL_IMPLAUSIBLE_MAGNITUDE: i32 = 2;
/// The brightness was unknown: `reason`, `detail`.
pub const EMPYREAN_CANDIDATE_REFUSAL_BRIGHTNESS_UNKNOWN: i32 = 3;
/// The two fits could not be scored on one row set: `reason`, `detail`.
pub const EMPYREAN_CANDIDATE_REFUSAL_UNSCORED: i32 = 4;
/// The over-dispersion could not be formed.
pub const EMPYREAN_CANDIDATE_REFUSAL_CORRELATION_SCALE_UNAVAILABLE: i32 = 5;
/// A non-convergence this build has no code for.
pub const EMPYREAN_CANDIDATE_NON_CONVERGENCE_UNRECOGNIZED: i32 = 0;
/// A fit of the candidate failed: `reason` (the stage), `detail`.
pub const EMPYREAN_CANDIDATE_NON_CONVERGENCE_FIT: i32 = 1;
/// The alternation did not settle in `refits` refits.
pub const EMPYREAN_CANDIDATE_NON_CONVERGENCE_NOT_SETTLED: i32 = 2;
/// A field of the captured record that does not apply to its kind.
pub const EMPYREAN_CAPTURED_NOT_APPLICABLE: i32 = -1;

/// The brightness check that bounds A1. Reals NaN when not computed.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmpyreanMagnitudeCheck {
    pub h: f64,
    pub sigma_h: f64,
    pub min_diameter_m: f64,
    pub max_a1: f64,
    pub cr_area_to_mass: f64,
}

/// One candidate the selection tried beyond gravity and what came of it.
/// Every field that does not apply to its kind is -1 (codes), the count
/// not-applicable value, NaN (reals) or null (strings).
#[repr(C)]
pub struct EmpyreanNonGravCandidate {
    /// `EMPYREAN_NON_GRAV_CANDIDATE_MODEL_*`.
    pub model: i32,
    /// `EMPYREAN_CANDIDATE_OUTCOME_*`.
    pub outcome: i32,
    /// `EMPYREAN_CANDIDATE_REFUSAL_*` for a refused candidate, else -1.
    pub refusal: i32,
    /// `EMPYREAN_CANDIDATE_NON_CONVERGENCE_*` for one that did not
    /// converge, else -1.
    pub non_convergence: i32,
    /// The fits of this model the selection scored.
    pub fits: u64,
    /// For `NOT_SETTLED`: the refits tried; not-applicable otherwise.
    pub refits: u64,
    /// For `STATISTICS_DISAGREE`: the capped likelihood ratio.
    pub likelihood_ratio: f64,
    /// For `STATISTICS_DISAGREE`: the Wald statistic.
    pub wald: f64,
    /// For `IMPLAUSIBLE_MAGNITUDE`.
    pub magnitude: EmpyreanMagnitudeCheck,
    /// A radial candidate's law: the Marsden-Sekanina `alpha`, `r0`, `m`,
    /// `n`, `k`. NaN for gravity only.
    pub law_alpha: f64,
    pub law_r0: f64,
    pub law_m: f64,
    pub law_n: f64,
    pub law_k: f64,
    /// The brightness or stage name; null when not applicable.
    pub reason: *mut c_char,
    /// The engine's detail; null when not applicable.
    pub detail: *mut c_char,
}

/// The radial test of the selection. Reals NaN when absent.
#[repr(C)]
pub struct EmpyreanRadialTest {
    pub likelihood_ratio: f64,
    pub one_sided: f64,
    pub c_hat_night: f64,
    pub c_hat_month: f64,
    pub c_hat: f64,
    pub statistic: f64,
    pub wald: f64,
    pub critical: f64,
    pub level: f64,
    pub a1: f64,
    pub sigma_a1: f64,
    pub scale: f64,
    /// NaN when the fit had no radar rows.
    pub radar_scale: f64,
    /// NaN when rejection did not run.
    pub cap: f64,
    pub rows: u64,
    pub gravity_only_score: f64,
    pub radial_score: f64,
    /// 1 when `magnitude` was checked.
    pub has_magnitude: u8,
    pub magnitude: EmpyreanMagnitudeCheck,
}

/// The model of a captured object under `Auto`: the capture check, every
/// candidate with its outcome, the radial test and the model delivered.
/// Mirrors scott's `NonGravSelection`. Owned by the result.
#[repr(C)]
pub struct EmpyreanNonGravSelection {
    /// `EMPYREAN_CAPTURE_CHECK_*`.
    pub capture: i32,
    /// For `BOUND`: the NAIF id of the body; -1 otherwise.
    pub capture_body_naif_id: i32,
    /// For `BOUND`: `EMPYREAN_CAPTURE_FOUND_*`; -1 otherwise.
    pub capture_found: i32,
    /// `EMPYREAN_NON_GRAV_CANDIDATE_MODEL_*` of the delivered fit.
    pub delivered_model: i32,
    /// For `BOUND`: the epoch of the state found; NaN otherwise.
    pub capture_epoch_mjd_tdb: f64,
    /// For `FAILED`: the failure's variant name; null otherwise.
    pub capture_failure_kind: *mut c_char,
    /// For `FAILED`: the failure's text; null otherwise.
    pub capture_failure_detail: *mut c_char,
    /// The delivered radial law (see the candidate); NaN for gravity only.
    pub delivered_law_alpha: f64,
    pub delivered_law_r0: f64,
    pub delivered_law_m: f64,
    pub delivered_law_n: f64,
    pub delivered_law_k: f64,
    pub gravity_only_fits: u64,
    pub solves: u64,
    /// 1 when the gravity-only refit improved on the first fit.
    pub gravity_only_refit_improved: u8,
    /// 1 when `test` is set.
    pub has_test: u8,
    pub test: EmpyreanRadialTest,
    pub candidates: *mut EmpyreanNonGravCandidate,
    pub num_candidates: usize,
}

fn magnitude_to_c(m: Option<&captured::MagnitudeCheck>) -> EmpyreanMagnitudeCheck {
    match m {
        Some(m) => EmpyreanMagnitudeCheck {
            h: m.h,
            sigma_h: m.sigma_h,
            min_diameter_m: m.min_diameter_m,
            max_a1: m.max_a1,
            cr_area_to_mass: m.cr_area_to_mass,
        },
        None => EmpyreanMagnitudeCheck {
            h: f64::NAN,
            sigma_h: f64::NAN,
            min_diameter_m: f64::NAN,
            max_a1: f64::NAN,
            cr_area_to_mass: f64::NAN,
        },
    }
}

/// The law of a candidate model as (model code, alpha, r0, m, n, k).
fn candidate_model_to_c(m: &captured::NonGravCandidateModel) -> (i32, [f64; 5]) {
    match m {
        captured::NonGravCandidateModel::GravityOnly => (
            EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY,
            [f64::NAN; 5],
        ),
        captured::NonGravCandidateModel::Radial {
            law: NonGravModel::MarsdenSekanina(g),
        } => (
            EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL,
            [g.alpha, g.r0, g.m, g.n, g.k],
        ),
        _ => (
            EMPYREAN_NON_GRAV_CANDIDATE_MODEL_UNRECOGNIZED,
            [f64::NAN; 5],
        ),
    }
}

/// The variant name of a capture-check failure.
pub(crate) fn capture_failure_kind(f: &captured::CaptureCheckFailure) -> &'static str {
    use captured::CaptureCheckFailure as F;
    match f {
        F::NotInternal { .. } => "not_internal",
        F::BodyState { .. } => "body_state",
        F::Undetermined { .. } => "undetermined",
        F::System { .. } => "system",
        F::Propagation { .. } => "propagation",
        F::Transform { .. } => "transform",
        _ => "unrecognized",
    }
}

fn candidate_to_c(c: &captured::NonGravCandidate) -> EmpyreanNonGravCandidate {
    use captured::{CandidateNonConvergence as N, CandidateOutcome as O, CandidateRefusal as R};
    let (model, law) = candidate_model_to_c(&c.model);
    let mut r = EmpyreanNonGravCandidate {
        model,
        outcome: EMPYREAN_CANDIDATE_OUTCOME_UNRECOGNIZED,
        refusal: EMPYREAN_CAPTURED_NOT_APPLICABLE,
        non_convergence: EMPYREAN_CAPTURED_NOT_APPLICABLE,
        fits: c.fits as u64,
        refits: EMPYREAN_COUNT_NOT_APPLICABLE,
        likelihood_ratio: f64::NAN,
        wald: f64::NAN,
        magnitude: magnitude_to_c(None),
        law_alpha: law[0],
        law_r0: law[1],
        law_m: law[2],
        law_n: law[3],
        law_k: law[4],
        reason: std::ptr::null_mut(),
        detail: std::ptr::null_mut(),
    };
    match &c.outcome {
        O::Kept => r.outcome = EMPYREAN_CANDIDATE_OUTCOME_KEPT,
        O::NotSignificant => r.outcome = EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT,
        O::Refused(refusal) => {
            r.outcome = EMPYREAN_CANDIDATE_OUTCOME_REFUSED;
            r.refusal = match refusal {
                R::StatisticsDisagree {
                    likelihood_ratio,
                    wald,
                } => {
                    r.likelihood_ratio = *likelihood_ratio;
                    r.wald = *wald;
                    EMPYREAN_CANDIDATE_REFUSAL_STATISTICS_DISAGREE
                }
                R::ImplausibleMagnitude(m) => {
                    r.magnitude = magnitude_to_c(Some(m));
                    EMPYREAN_CANDIDATE_REFUSAL_IMPLAUSIBLE_MAGNITUDE
                }
                R::BrightnessUnknown { reason, detail } => {
                    r.reason = alloc_cstring(reason);
                    r.detail = alloc_cstring(detail);
                    EMPYREAN_CANDIDATE_REFUSAL_BRIGHTNESS_UNKNOWN
                }
                R::Unscored(u) => {
                    r.detail = alloc_cstring(&u.to_string());
                    EMPYREAN_CANDIDATE_REFUSAL_UNSCORED
                }
                R::CorrelationScaleUnavailable => {
                    EMPYREAN_CANDIDATE_REFUSAL_CORRELATION_SCALE_UNAVAILABLE
                }
                _ => EMPYREAN_CANDIDATE_REFUSAL_UNRECOGNIZED,
            };
        }
        O::DidNotConverge(n) => {
            r.outcome = EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE;
            r.non_convergence = match n {
                N::Fit { stage, detail } => {
                    r.reason = alloc_cstring(stage);
                    r.detail = alloc_cstring(detail);
                    EMPYREAN_CANDIDATE_NON_CONVERGENCE_FIT
                }
                N::NotSettled { refits } => {
                    r.refits = *refits as u64;
                    EMPYREAN_CANDIDATE_NON_CONVERGENCE_NOT_SETTLED
                }
                _ => EMPYREAN_CANDIDATE_NON_CONVERGENCE_UNRECOGNIZED,
            };
        }
        _ => {}
    }
    r
}

fn non_grav_selection_to_c(
    s: &Option<captured::NonGravSelection>,
) -> *mut EmpyreanNonGravSelection {
    let Some(s) = s else {
        return std::ptr::null_mut();
    };
    let nan = f64::NAN;
    let mut capture_body = EMPYREAN_CAPTURED_NOT_APPLICABLE;
    let mut capture_found = EMPYREAN_CAPTURED_NOT_APPLICABLE;
    let mut capture_epoch = nan;
    let mut failure_kind = std::ptr::null_mut();
    let mut failure_detail = std::ptr::null_mut();
    let capture = match &s.capture {
        captured::CaptureCheck::Bound(e) => {
            capture_body = e.body.naif_id();
            capture_epoch = e.epoch.mjd_tdb();
            capture_found = match e.found {
                captured::CaptureFound::FitEpoch => EMPYREAN_CAPTURE_FOUND_FIT_EPOCH,
                captured::CaptureFound::CaptureEvent => EMPYREAN_CAPTURE_FOUND_CAPTURE_EVENT,
                captured::CaptureFound::ArcEnd => EMPYREAN_CAPTURE_FOUND_ARC_END,
                _ => EMPYREAN_CAPTURE_FOUND_UNRECOGNIZED,
            };
            EMPYREAN_CAPTURE_CHECK_BOUND
        }
        captured::CaptureCheck::NotBound => EMPYREAN_CAPTURE_CHECK_NOT_BOUND,
        captured::CaptureCheck::Failed(f) => {
            failure_kind = alloc_cstring(capture_failure_kind(f));
            failure_detail = alloc_cstring(&f.to_string());
            EMPYREAN_CAPTURE_CHECK_FAILED
        }
        _ => EMPYREAN_CAPTURE_CHECK_UNRECOGNIZED,
    };
    let (delivered_model, law) = candidate_model_to_c(&s.delivered);
    let test = match &s.test {
        Some(t) => EmpyreanRadialTest {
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
            radar_scale: t.radar_scale.unwrap_or(nan),
            cap: t.cap.unwrap_or(nan),
            rows: t.rows as u64,
            gravity_only_score: t.gravity_only_score,
            radial_score: t.radial_score,
            has_magnitude: u8::from(t.magnitude.is_some()),
            magnitude: magnitude_to_c(t.magnitude.as_ref()),
        },
        None => EmpyreanRadialTest {
            likelihood_ratio: nan,
            one_sided: nan,
            c_hat_night: nan,
            c_hat_month: nan,
            c_hat: nan,
            statistic: nan,
            wald: nan,
            critical: nan,
            level: nan,
            a1: nan,
            sigma_a1: nan,
            scale: nan,
            radar_scale: nan,
            cap: nan,
            rows: 0,
            gravity_only_score: nan,
            radial_score: nan,
            has_magnitude: 0,
            magnitude: magnitude_to_c(None),
        },
    };
    let candidates: Vec<EmpyreanNonGravCandidate> =
        s.candidates.iter().map(candidate_to_c).collect();
    let num_candidates = candidates.len();
    let candidates_ptr = if num_candidates == 0 {
        std::ptr::null_mut()
    } else {
        Box::into_raw(candidates.into_boxed_slice()) as *mut EmpyreanNonGravCandidate
    };
    Box::into_raw(Box::new(EmpyreanNonGravSelection {
        capture,
        capture_body_naif_id: capture_body,
        capture_found,
        delivered_model,
        capture_epoch_mjd_tdb: capture_epoch,
        capture_failure_kind: failure_kind,
        capture_failure_detail: failure_detail,
        delivered_law_alpha: law[0],
        delivered_law_r0: law[1],
        delivered_law_m: law[2],
        delivered_law_n: law[3],
        delivered_law_k: law[4],
        gravity_only_fits: s.gravity_only_fits as u64,
        solves: s.solves as u64,
        gravity_only_refit_improved: u8::from(s.gravity_only_refit_improved),
        has_test: u8::from(s.test.is_some()),
        test,
        candidates: candidates_ptr,
        num_candidates,
    }))
}

unsafe fn free_non_grav_selection(p: *mut EmpyreanNonGravSelection) {
    if p.is_null() {
        return;
    }
    let rec = unsafe { Box::from_raw(p) };
    unsafe {
        free_cstring(rec.capture_failure_kind);
        free_cstring(rec.capture_failure_detail);
    }
    if !rec.candidates.is_null() && rec.num_candidates > 0 {
        let cands = unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                rec.candidates,
                rec.num_candidates,
            ))
        };
        for c in cands.iter() {
            unsafe {
                free_cstring(c.reason);
                free_cstring(c.detail);
            }
        }
    }
}

// ── The fit's own record of how it was decided ──────────────────────

/// A test this build has no code for (an engine variant added after this
/// release). Never a valid specific test.
pub const EMPYREAN_NON_GRAV_TEST_UNRECOGNIZED: i32 = 0;
/// The capped likelihood ratio of the gravity-only fit and the wider fit
/// on one row set.
pub const EMPYREAN_NON_GRAV_TEST_CAPPED_LIKELIHOOD_RATIO: i32 = 1;
/// The Wald test of the solved coefficients against zero, when the
/// gravity-only fit stalled.
pub const EMPYREAN_NON_GRAV_TEST_WALD: i32 = 2;

/// The judgement was formed: no unscored cause.
pub const EMPYREAN_NON_GRAV_UNSCORED_NOT_APPLICABLE: i32 = -1;
/// An unscored cause this build has no code for.
pub const EMPYREAN_NON_GRAV_UNSCORED_UNRECOGNIZED: i32 = 0;
/// The two fits returned different numbers of optical rows.
pub const EMPYREAN_NON_GRAV_UNSCORED_ROW_COUNT: i32 = 1;
/// The two fits' optical rows at one position carry different ids.
pub const EMPYREAN_NON_GRAV_UNSCORED_ROW_ID: i32 = 2;
/// An optical row admitted by one fit and not the other.
pub const EMPYREAN_NON_GRAV_UNSCORED_ADMISSION: i32 = 3;
/// An optical row whose chi-square is not finite while rejection did not run.
pub const EMPYREAN_NON_GRAV_UNSCORED_NON_FINITE_ROW: i32 = 4;
/// The two fits returned different numbers of radar rows.
pub const EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_COUNT: i32 = 5;
/// The two fits' radar rows at one position disagree.
pub const EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_ID: i32 = 6;
/// A radar row's chi-square is not finite under one of the fits.
pub const EMPYREAN_NON_GRAV_UNSCORED_RADAR_CHI2: i32 = 7;
/// The radar rows could not be built.
pub const EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROWS: i32 = 8;
/// No optical row was admitted.
pub const EMPYREAN_NON_GRAV_UNSCORED_NO_ADMITTED_ROWS: i32 = 9;
/// The wider fit solved a number of Marsden coefficients the test is not
/// defined for.
pub const EMPYREAN_NON_GRAV_UNSCORED_COEFFICIENTS: i32 = 10;
/// The wider fit carries no solved covariance.
pub const EMPYREAN_NON_GRAV_UNSCORED_NO_COVARIANCE: i32 = 11;
/// The solved coefficients' covariance is not positive definite.
pub const EMPYREAN_NON_GRAV_UNSCORED_COVARIANCE: i32 = 12;

/// The test that decided whether an automatic fit was delivered with its
/// non-gravitational coefficients solved. Mirrors
/// [`NonGravSignificance`].
///
/// A real that the judgement could not form (or that does not apply to
/// the test) is NaN, never zero.
#[repr(C)]
pub struct EmpyreanNonGravSignificance {
    /// `EMPYREAN_NON_GRAV_TEST_*`.
    pub test: i32,
    /// `EMPYREAN_NON_GRAV_UNSCORED_*`; `NOT_APPLICABLE` (-1) when the
    /// judgement was formed.
    pub unscored_kind: i32,
    /// The capped likelihood ratio or the Wald statistic; NaN when the
    /// judgement could not be formed.
    pub statistic: f64,
    /// The critical value the statistic must reach for the wider fit to be
    /// delivered; NaN outside one to three solved coefficients.
    pub critical: f64,
    /// The significance level.
    pub level: f64,
    /// The robust scale of the wider fit's optical residuals; NaN when not
    /// formed.
    pub scale: f64,
    /// The robust scale of the wider fit's radar residuals; NaN when the
    /// fits hold no radar row.
    pub radar_scale: f64,
    /// The cap of the capped likelihood ratio; NaN for the Wald test and
    /// when rejection did not run.
    pub cap: f64,
    /// The gravity-only fit's score; NaN for the Wald test.
    pub narrow_score: f64,
    /// The wider fit's score; NaN for the Wald test.
    pub wide_score: f64,
    /// Each Marsden coefficient over its own standard deviation; NaN for a
    /// coefficient the wider fit did not solve.
    pub coefficient_snr: [f64; 3],
    /// The Marsden coefficients the wider fit solved.
    pub coefficients: u64,
    /// The optical rows the scale was taken over; 0 when the judgement
    /// could not be formed (see `unscored_kind`).
    pub rows: u64,
    /// The engine's text for the unscored cause. Null when the judgement
    /// was formed.
    pub unscored_message: *mut c_char,
    /// 1 when the wider fit was delivered.
    pub delivered: u8,
}

/// The correction was not attempted because the trust region had not
/// stalled. Fields: `count` (consecutive propagated rejections), `other_count`
/// (the threshold).
pub const EMPYREAN_GEODESIC_DECLINE_NOT_STALLED: i32 = 1;
/// The fit solves parameters beyond the six state components. Field:
/// `count` (the solved width).
pub const EMPYREAN_GEODESIC_DECLINE_FORCE_MODEL_PARAMETERS_SOLVED: i32 = 2;
/// The trial's step does not change the state it would evaluate.
pub const EMPYREAN_GEODESIC_DECLINE_STEP_BELOW_STATE_RESOLUTION: i32 = 3;
/// The solve carries no frozen force-model handle to fly the curvature on.
pub const EMPYREAN_GEODESIC_DECLINE_SYSTEM_UNAVAILABLE: i32 = 4;
/// No committed evaluation has supplied the geometry the flight needs.
pub const EMPYREAN_GEODESIC_DECLINE_NO_COMMITTED_GEOMETRY: i32 = 5;
/// The curvature flight struck a body before an observation. Fields:
/// `epoch_mjd_tdb` (the observation), `event_epoch_mjd_tdb` (the impact),
/// `body_naif_id`.
pub const EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PAST_IMPACT: i32 = 6;
/// As 6, with no orientation kernel for the struck body. Adds `bpc_loaded`.
pub const EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_WITHOUT_BPC: i32 = 7;
/// An observation lies before the flight's own backward-leg surface egress.
/// Fields: `epoch_mjd_tdb`, `event_epoch_mjd_tdb` (the egress), `body_naif_id`.
pub const EMPYREAN_GEODESIC_DECLINE_OBSERVATION_BEFORE_EGRESS: i32 = 8;
/// As 8, with no orientation kernel for the body. Adds `bpc_loaded`.
pub const EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC: i32 = 9;

/// A body id field that does not apply to the decline's kind.
pub const EMPYREAN_NAIF_ID_NOT_APPLICABLE: i32 = i32::MIN;

/// The reason of the most recent geodesic-acceleration decline. Mirrors
/// [`GeodesicDecline`]. A field that does not apply to the kind is NaN
/// (reals), `EMPYREAN_COUNT_NOT_APPLICABLE` (counts),
/// `EMPYREAN_NAIF_ID_NOT_APPLICABLE` (body) or -1 (`bpc_loaded`).
#[repr(C)]
pub struct EmpyreanGeodesicDecline {
    /// `EMPYREAN_GEODESIC_DECLINE_*`.
    pub kind: i32,
    /// The NAIF id of the body struck or left; `NOT_APPLICABLE` otherwise.
    pub body_naif_id: i32,
    /// First count (see the kind).
    pub count: u64,
    /// Second count (see the kind).
    pub other_count: u64,
    /// The observation epoch the engine named (MJD TDB).
    pub epoch_mjd_tdb: f64,
    /// The flight's impact or egress epoch (MJD TDB).
    pub event_epoch_mjd_tdb: f64,
    /// 1 or 0: whether an orientation kernel for the body is loaded; -1
    /// when the kind does not carry it.
    pub bpc_loaded: i8,
}

/// A TT minus UT1 correlation-window offset.
pub const EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW: i32 = 1;
/// A station's right-ascension bias.
pub const EMPYREAN_NUISANCE_COLUMN_STATION_RA: i32 = 2;
/// A station's declination bias.
pub const EMPYREAN_NUISANCE_COLUMN_STATION_DEC: i32 = 3;
/// A station's timing bias.
pub const EMPYREAN_NUISANCE_COLUMN_STATION_TIMING: i32 = 4;

/// Seconds.
pub const EMPYREAN_NUISANCE_UNIT_SECONDS: i32 = 1;
/// Arcseconds.
pub const EMPYREAN_NUISANCE_UNIT_ARCSEC: i32 = 2;

/// One nuisance parameter of a fit. Mirrors `scott::results::NuisanceColumn`.
#[repr(C)]
pub struct EmpyreanNuisanceColumn {
    /// `EMPYREAN_NUISANCE_COLUMN_*`.
    pub kind: i32,
    /// `EMPYREAN_NUISANCE_UNIT_*`: the unit the column is published in.
    pub unit: i32,
    /// The correlation window, for a TT minus UT1 window column; -1
    /// otherwise.
    pub window_index: i64,
    /// The MPC observatory code, for a station column; null otherwise.
    pub obs_code: *mut c_char,
}

/// The posterior covariance of every nuisance parameter of a fit and its
/// cross with the solved parameters. Mirrors [`NuisanceCovariance`].
///
/// `packed` is the lower triangle of the covariance over the columns,
/// row-major (`[0][0], [1][0], [1][1], [2][0], ...`), in the columns' units
/// and their products; `num_packed == n(n+1)/2` for `n = num_columns`.
/// `solved_cross` holds one row of `solved_width` entries per column, in the
/// basis of the published solved covariance; it is empty (null, 0) on an
/// evaluation, where the orbit is held fixed.
#[repr(C)]
pub struct EmpyreanNuisanceCovariance {
    pub columns: *mut EmpyreanNuisanceColumn,
    pub num_columns: usize,
    pub packed: *mut f64,
    pub num_packed: usize,
    pub solved_cross: *mut f64,
    pub num_solved_cross: usize,
    /// The solved width the cross rows span; 0 when the cross is empty.
    pub solved_width: usize,
}

/// The orbit was marginalized over when the offset was reported.
pub const EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED: i32 = 1;
/// The orbit was held fixed when the offset was reported.
pub const EMPYREAN_OFFSET_CONDITIONING_FIXED: i32 = 2;

/// The fitted TT minus UT1 offset of one correlation window. Mirrors
/// `scott::results::TTMinusUT1Offset`: the object's timing-equivalent
/// along-track offset in the window, confounded with the window's other
/// along-track systematics, not a correction to the Earth-rotation record.
#[repr(C)]
pub struct EmpyreanTTMinusUT1Offset {
    pub window_index: u32,
    /// `EMPYREAN_OFFSET_CONDITIONING_*`.
    pub orbit_conditioning: i32,
    /// The nuisance column the offset is.
    pub nuisance_column: u32,
    pub window_start_mjd_ut: f64,
    pub window_end_mjd_ut: f64,
    pub offset_s: f64,
    pub sigma_s: f64,
    pub prior_sigma_s: f64,
    pub model_sigma_s: f64,
    pub common_fraction: f64,
    pub correlation_resolution_days: f64,
    /// NaN when the offset has no significance.
    pub significance: f64,
    pub n_rows: u64,
    pub n_rows_fit: u64,
    pub correlation_series: *mut c_char,
    pub method: *mut c_char,
}

fn non_grav_test_to_c(t: &NonGravSignificanceTest) -> i32 {
    match t {
        NonGravSignificanceTest::CappedLikelihoodRatio => {
            EMPYREAN_NON_GRAV_TEST_CAPPED_LIKELIHOOD_RATIO
        }
        NonGravSignificanceTest::Wald => EMPYREAN_NON_GRAV_TEST_WALD,
        // `#[non_exhaustive]` upstream: a test added after this build is
        // named as unrecognized, never as an existing one.
        _ => EMPYREAN_NON_GRAV_TEST_UNRECOGNIZED,
    }
}

fn non_grav_unscored_to_c(u: &NonGravSignificanceUnscored) -> i32 {
    match u {
        NonGravSignificanceUnscored::RowCount { .. } => EMPYREAN_NON_GRAV_UNSCORED_ROW_COUNT,
        NonGravSignificanceUnscored::RowId { .. } => EMPYREAN_NON_GRAV_UNSCORED_ROW_ID,
        NonGravSignificanceUnscored::Admission { .. } => EMPYREAN_NON_GRAV_UNSCORED_ADMISSION,
        NonGravSignificanceUnscored::NonFiniteRow { .. } => {
            EMPYREAN_NON_GRAV_UNSCORED_NON_FINITE_ROW
        }
        NonGravSignificanceUnscored::RadarRowCount { .. } => {
            EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_COUNT
        }
        NonGravSignificanceUnscored::RadarRowId { .. } => EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_ID,
        NonGravSignificanceUnscored::RadarChi2 { .. } => EMPYREAN_NON_GRAV_UNSCORED_RADAR_CHI2,
        NonGravSignificanceUnscored::RadarRows(_) => EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROWS,
        NonGravSignificanceUnscored::NoAdmittedRows => EMPYREAN_NON_GRAV_UNSCORED_NO_ADMITTED_ROWS,
        NonGravSignificanceUnscored::Coefficients(_) => EMPYREAN_NON_GRAV_UNSCORED_COEFFICIENTS,
        NonGravSignificanceUnscored::NoCovariance => EMPYREAN_NON_GRAV_UNSCORED_NO_COVARIANCE,
        NonGravSignificanceUnscored::Covariance => EMPYREAN_NON_GRAV_UNSCORED_COVARIANCE,
        // `#[non_exhaustive]` upstream: a cause added after this build is
        // named as unrecognized; its message still arrives.
        _ => EMPYREAN_NON_GRAV_UNSCORED_UNRECOGNIZED,
    }
}

fn non_grav_significance_to_c(s: &Option<NonGravSignificance>) -> *mut EmpyreanNonGravSignificance {
    let Some(s) = s else {
        return std::ptr::null_mut();
    };
    let nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
    let rec = EmpyreanNonGravSignificance {
        test: non_grav_test_to_c(&s.test),
        unscored_kind: s.unscored.as_ref().map_or(
            EMPYREAN_NON_GRAV_UNSCORED_NOT_APPLICABLE,
            non_grav_unscored_to_c,
        ),
        statistic: nan(s.statistic),
        critical: nan(s.critical),
        level: s.level,
        scale: nan(s.scale),
        radar_scale: nan(s.radar_scale),
        cap: nan(s.cap),
        narrow_score: nan(s.narrow_score),
        wide_score: nan(s.wide_score),
        coefficient_snr: [
            nan(s.coefficient_snr[0]),
            nan(s.coefficient_snr[1]),
            nan(s.coefficient_snr[2]),
        ],
        coefficients: s.coefficients as u64,
        rows: s.rows as u64,
        unscored_message: s
            .unscored
            .as_ref()
            .map_or(std::ptr::null_mut(), |u| alloc_cstring(&u.to_string())),
        delivered: u8::from(s.delivered),
    };
    Box::into_raw(Box::new(rec))
}

unsafe fn free_non_grav_significance(p: *mut EmpyreanNonGravSignificance) {
    if p.is_null() {
        return;
    }
    let rec = unsafe { Box::from_raw(p) };
    unsafe { free_cstring(rec.unscored_message) };
}

fn geodesic_decline_to_c(d: &GeodesicDecline) -> EmpyreanGeodesicDecline {
    let mut r = EmpyreanGeodesicDecline {
        kind: 0,
        body_naif_id: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        count: EMPYREAN_COUNT_NOT_APPLICABLE,
        other_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        epoch_mjd_tdb: f64::NAN,
        event_epoch_mjd_tdb: f64::NAN,
        bpc_loaded: -1,
    };
    match d {
        GeodesicDecline::NotStalled {
            stall_trials,
            threshold,
        } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_NOT_STALLED;
            r.count = *stall_trials as u64;
            r.other_count = *threshold as u64;
        }
        GeodesicDecline::ForceModelParametersSolved { width } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_FORCE_MODEL_PARAMETERS_SOLVED;
            r.count = *width as u64;
        }
        GeodesicDecline::StepBelowStateResolution => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_STEP_BELOW_STATE_RESOLUTION;
        }
        GeodesicDecline::SystemUnavailable => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_SYSTEM_UNAVAILABLE;
        }
        GeodesicDecline::NoCommittedGeometry => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_NO_COMMITTED_GEOMETRY;
        }
        GeodesicDecline::ObservationPastImpact {
            epoch,
            impact_epoch,
            body_origin,
        } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PAST_IMPACT;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.event_epoch_mjd_tdb = impact_epoch.mjd_tdb();
            r.body_naif_id = body_origin.naif_id();
        }
        GeodesicDecline::ObservationPinnedStateWithoutBPC {
            epoch,
            impact_epoch,
            body_origin,
            bpc_loaded,
        } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_WITHOUT_BPC;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.event_epoch_mjd_tdb = impact_epoch.mjd_tdb();
            r.body_naif_id = body_origin.naif_id();
            r.bpc_loaded = i8::from(*bpc_loaded);
        }
        GeodesicDecline::ObservationBeforeEgress {
            epoch,
            egress_epoch,
            body_origin,
        } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_OBSERVATION_BEFORE_EGRESS;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.event_epoch_mjd_tdb = egress_epoch.mjd_tdb();
            r.body_naif_id = body_origin.naif_id();
        }
        GeodesicDecline::ObservationPinnedStateBeforeEgressWithoutBPC {
            epoch,
            egress_epoch,
            body_origin,
            bpc_loaded,
        } => {
            r.kind = EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.event_epoch_mjd_tdb = egress_epoch.mjd_tdb();
            r.body_naif_id = body_origin.naif_id();
            r.bpc_loaded = i8::from(*bpc_loaded);
        }
    }
    r
}

/// The count and the most recent decline of a fit (null when none).
fn geodesic_declines_to_c(d: &GeodesicDeclines) -> (u64, *mut EmpyreanGeodesicDecline) {
    let last = d.last.as_ref().map_or(std::ptr::null_mut(), |l| {
        Box::into_raw(Box::new(geodesic_decline_to_c(l)))
    });
    (d.count as u64, last)
}

unsafe fn free_geodesic_decline(p: *mut EmpyreanGeodesicDecline) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

/// The wire form of the weighting identity a delivered fit reports.
#[derive(Debug, Clone, Copy, PartialEq)]
struct WeightingUsedC {
    table: i32,
    table_revision: i32,
    sigma_policy: i32,
    nightly_scheme: i32,
    nightly_scope: i32,
    nightly_gap_days: f64,
}

/// Name the weighting a delivered fit was weighted by: the engine's own
/// record of it, in the codes of the request that selects each part.
fn weighting_identity_to_c(
    id: &empyrean_core::determination::WeightingConfigIdentity,
) -> WeightingUsedC {
    use empyrean_core::determination::{
        FloorsTable, NightlyDeweighting, NightlyScope, SigmaPolicy,
    };
    let (table, table_revision) = match &id.floors_table {
        FloorsTable::Custom => (EMPYREAN_WEIGHTING_TABLE_CUSTOM, -1),
        FloorsTable::VFCC2017 => (EMPYREAN_WEIGHTING_TABLE_VFCC2017, -1),
        FloorsTable::Empyrean { revision } => (EMPYREAN_WEIGHTING_TABLE_EMPYREAN, *revision as i32),
    };
    let sigma_policy = match id.sigma_policy {
        SigmaPolicy::DefaultOnly => EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY,
        SigmaPolicy::Floor => EMPYREAN_SIGMA_POLICY_FLOOR,
        SigmaPolicy::Replace => EMPYREAN_SIGMA_POLICY_REPLACE,
    };
    match &id.nightly {
        None => WeightingUsedC {
            table,
            table_revision,
            sigma_policy,
            nightly_scheme: -1,
            nightly_scope: -1,
            nightly_gap_days: f64::NAN,
        },
        Some(n) => WeightingUsedC {
            table,
            table_revision,
            sigma_policy,
            nightly_scheme: match n.scheme {
                NightlyDeweighting::VFCC2017 => EMPYREAN_NIGHTLY_SCHEME_PAPER as i32,
                NightlyDeweighting::FullBatch => EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH as i32,
            },
            nightly_scope: match n.scope {
                NightlyScope::EveryRow => EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW as i32,
                NightlyScope::CcdRows => EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS as i32,
            },
            nightly_gap_days: n.max_gap_days,
        },
    }
}

fn rejection_schedule_to_c(r: &RejectionScheduleRun) -> (i32, u64, u64, u64) {
    let na = EMPYREAN_COUNT_NOT_APPLICABLE;
    match r {
        RejectionScheduleRun::NotRun => (EMPYREAN_REJECTION_SCHEDULE_NOT_RUN, na, na, na),
        RejectionScheduleRun::WorstFirst => (EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST, na, na, na),
        RejectionScheduleRun::Simultaneous {
            from_pass,
            violators_before,
            violators_after,
        } => (
            EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS,
            *from_pass as u64,
            violators_before.map_or(na, |v| v as u64),
            violators_after.map_or(na, |v| v as u64),
        ),
    }
}

/// Rejection did not run.
pub const EMPYREAN_REJECTION_SCHEDULE_NOT_RUN: i32 = 1;
/// Every pass removed at most its worst row.
pub const EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST: i32 = 2;
/// Passes removed every row over the gate; see
/// `EmpyreanODResult::rejection_schedule_from_pass`.
pub const EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS: i32 = 3;

/// No prior entered the delivered fit.
pub const EMPYREAN_PRIOR_OUTCOME_UNUSED: i32 = 1;
/// The delivered fit was solved with the supplied prior.
pub const EMPYREAN_PRIOR_OUTCOME_APPLIED: i32 = 2;
/// The prior failed the consistency check and the delivered fit was solved
/// without it.
pub const EMPYREAN_PRIOR_OUTCOME_DROPPED_AS_INCONSISTENT: i32 = 3;

fn prior_outcome_to_c(p: &PriorOutcome) -> i32 {
    match p {
        PriorOutcome::Unused => EMPYREAN_PRIOR_OUTCOME_UNUSED,
        PriorOutcome::Applied => EMPYREAN_PRIOR_OUTCOME_APPLIED,
        PriorOutcome::DroppedAsInconsistent => EMPYREAN_PRIOR_OUTCOME_DROPPED_AS_INCONSISTENT,
    }
}

fn nuisance_kind_to_c(k: &NuisanceColumnKind) -> i32 {
    match k {
        NuisanceColumnKind::TTMinusUT1Window => EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW,
        NuisanceColumnKind::StationRA => EMPYREAN_NUISANCE_COLUMN_STATION_RA,
        NuisanceColumnKind::StationDec => EMPYREAN_NUISANCE_COLUMN_STATION_DEC,
        NuisanceColumnKind::StationTiming => EMPYREAN_NUISANCE_COLUMN_STATION_TIMING,
    }
}

fn nuisance_unit_to_c(u: &NuisanceUnit) -> i32 {
    match u {
        NuisanceUnit::S => EMPYREAN_NUISANCE_UNIT_SECONDS,
        NuisanceUnit::Arcsec => EMPYREAN_NUISANCE_UNIT_ARCSEC,
    }
}

fn offset_conditioning_to_c(c: &OffsetConditioning) -> i32 {
    match c {
        OffsetConditioning::Marginalized => EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED,
        OffsetConditioning::Fixed => EMPYREAN_OFFSET_CONDITIONING_FIXED,
    }
}

/// Move a vector into an owned heap array (null for an empty one).
fn boxed_array<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let n = v.len();
    (Box::into_raw(v.into_boxed_slice()) as *mut T, n)
}

unsafe fn free_boxed_array<T>(p: *mut T, n: usize) {
    if !p.is_null() && n > 0 {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
    }
}

fn nuisance_covariance_to_c(c: &Option<NuisanceCovariance>) -> *mut EmpyreanNuisanceCovariance {
    let Some(c) = c else {
        return std::ptr::null_mut();
    };
    let columns: Vec<EmpyreanNuisanceColumn> = c
        .columns
        .iter()
        .map(|col| EmpyreanNuisanceColumn {
            kind: nuisance_kind_to_c(&col.kind),
            unit: nuisance_unit_to_c(&col.unit),
            window_index: col.window_index.map_or(-1, i64::from),
            obs_code: col
                .obs_code
                .as_deref()
                .map_or(std::ptr::null_mut(), alloc_cstring),
        })
        .collect();
    let (columns, num_columns) = boxed_array(columns);
    let (packed, num_packed) = boxed_array(c.packed.clone());
    let (solved_cross, num_solved_cross) = boxed_array(c.solved_cross.clone());
    Box::into_raw(Box::new(EmpyreanNuisanceCovariance {
        columns,
        num_columns,
        packed,
        num_packed,
        solved_cross,
        num_solved_cross,
        solved_width: c.solved_width,
    }))
}

unsafe fn free_nuisance_covariance(p: *mut EmpyreanNuisanceCovariance) {
    if p.is_null() {
        return;
    }
    let c = unsafe { Box::from_raw(p) };
    if !c.columns.is_null() {
        let cols =
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(c.columns, c.num_columns)) };
        for col in cols.iter() {
            unsafe { free_cstring(col.obs_code) };
        }
    }
    unsafe {
        free_boxed_array(c.packed, c.num_packed);
        free_boxed_array(c.solved_cross, c.num_solved_cross);
    }
}

fn tt_minus_ut1_offset_to_c(o: &TTMinusUT1Offset) -> EmpyreanTTMinusUT1Offset {
    EmpyreanTTMinusUT1Offset {
        window_index: o.window_index,
        orbit_conditioning: offset_conditioning_to_c(&o.orbit_conditioning),
        nuisance_column: o.nuisance_column,
        window_start_mjd_ut: o.window_start_mjd_ut,
        window_end_mjd_ut: o.window_end_mjd_ut,
        offset_s: o.offset_s,
        sigma_s: o.sigma_s,
        prior_sigma_s: o.prior_sigma_s,
        model_sigma_s: o.model_sigma_s,
        common_fraction: o.common_fraction,
        correlation_resolution_days: o.correlation_resolution_days,
        significance: o.significance.unwrap_or(f64::NAN),
        n_rows: o.n_rows as u64,
        n_rows_fit: o.n_rows_fit as u64,
        correlation_series: alloc_cstring(&o.correlation_series),
        method: alloc_cstring(&o.method),
    }
}

fn tt_minus_ut1_offsets_to_c(
    offsets: &[TTMinusUT1Offset],
) -> (*mut EmpyreanTTMinusUT1Offset, usize) {
    boxed_array(offsets.iter().map(tt_minus_ut1_offset_to_c).collect())
}

unsafe fn free_tt_minus_ut1_offsets(p: *mut EmpyreanTTMinusUT1Offset, n: usize) {
    if p.is_null() || n == 0 {
        return;
    }
    let recs = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) };
    for r in recs.iter() {
        unsafe {
            free_cstring(r.correlation_series);
            free_cstring(r.method);
        }
    }
}

// ── Per-object failure codes (EmpyreanODObjectResult::error_code) ──
/// The object delivered a fit; `error` is null.
pub const EMPYREAN_OD_FAILURE_NONE: i32 = 0;
/// Observation conversion failed (UTC → TDB, malformed record, …).
pub const EMPYREAN_OD_FAILURE_OBSERVATION_CONVERSION: i32 = 1;
/// Observer position could not be constructed (unknown observatory
/// code, epoch outside the loaded kernels, unsupported spacecraft).
pub const EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION: i32 = 2;
/// A roving-observer record used a coordinate system the engine does
/// not support.
pub const EMPYREAN_OD_FAILURE_UNSUPPORTED_COORDINATE_SYSTEM: i32 = 3;
/// The loaded Earth-orientation (BPC) coverage does not span the
/// observations. An **engine-configuration** failure, not a property of
/// the data: the three-Earth-kernel set must be present.
pub const EMPYREAN_OD_FAILURE_EARTH_ORIENTATION_COVERAGE: i32 = 4;
/// Initial orbit determination failed to produce a seed.
pub const EMPYREAN_OD_FAILURE_IOD: i32 = 5;
/// The N-body differential correction failed.
pub const EMPYREAN_OD_FAILURE_OD: i32 = 6;
/// Two observations of this object carried the same observation ID.
pub const EMPYREAN_OD_FAILURE_DUPLICATE_OBS_IDS: i32 = 7;
/// Radar observations were supplied with no optical astrometry. Radar
/// leaves the two plane-of-sky angular degrees of freedom
/// unconstrained, so the fit is under-determined.
pub const EMPYREAN_OD_FAILURE_RADAR_ONLY: i32 = 8;
/// An explicit non-gravitational solve could not recover A1/A2/A3.
/// Surfaced rather than silently degrading to a state-only fit.
pub const EMPYREAN_OD_FAILURE_NON_GRAV_NOT_RECOVERED: i32 = 9;
/// The fit's thread-budget request could not be honoured (an invalid or
/// unavailable worker-thread count). Its own code rather than a generic
/// failure so the caller can distinguish a resource-configuration error
/// from a dynamical or data failure.
pub const EMPYREAN_OD_FAILURE_THREAD_BUDGET: i32 = 10;

/// An input row carries no object identifier (`permID` / `provID` /
/// `trkSub` all absent). This is a whole-batch grouping refusal
/// (scott #126), so it surfaces at the CALL level (the
/// [`EMPYREAN_DETERMINE_BATCH_ABORT`] return naming the offending rows),
/// not per object; the code is defined here only to keep
/// [`determine_error_code`] exhaustive, so a stray per-object occurrence
/// would be named rather than misreported.
pub const EMPYREAN_OD_FAILURE_MISSING_OBJECT_IDENTIFIER: i32 = 11;

/// An observation names an observatory code that is in no loaded registry
/// and matches no station table. A **hard refusal**, never a deselect: an
/// unresolvable code is never silently skipped and never placed at a
/// code-independent fallback site, so a relabelled observation cannot fit
/// against a default geometry while reporting success. The message names
/// the offending code and its observation index. Split from the generic
/// [`EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION`] catch-all so the one
/// failure a caller fixes by registering a code, rather than by loading a
/// kernel or supplying per-observation coordinates, is named on its own
/// axis. Mirrors
/// `scott::determine::DetermineError::UnknownObservatoryCode`.
pub const EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE: i32 = 12;
/// The influence pass refused a self-consistency law the published
/// per-observation diagnostics must satisfy, so the fit is not delivered.
/// The message names the law. Mirrors
/// `scott::determine::DetermineError::Influence`.
pub const EMPYREAN_OD_FAILURE_INFLUENCE: i32 = 13;

// ── Orbit-determination error codes (mirror scott::od::ODError) ────
//
// The specific differential-correction error behind an
// [`EMPYREAN_OD_FAILURE_OD`] failure, delivered on
// [`EmpyreanODObjectResult::od_error_code`] beside the failure KIND. One
// stable integer per `ODError` variant, in the engine's declaration
// order, so the message string stays the human detail while a caller can
// branch on the cause. `0` is "no OD error / not applicable" (a delivered
// fit, or a failure whose kind is not `EMPYREAN_OD_FAILURE_OD`). Variants
// that carry a payload upstream (a count, a threshold, an observatory
// code) cross as the code only; read the message for the payload.

/// No specific OD error: a delivered fit, or a failure classified under a
/// non-OD [`EMPYREAN_OD_FAILURE_*`] kind (or a distribution-side delivery
/// failure with no engine `ODError`).
pub const EMPYREAN_OD_ERROR_NONE: i32 = 0;
/// Initial orbit is not in Cartesian representation.
pub const EMPYREAN_OD_ERROR_NOT_CARTESIAN: i32 = 1;
/// Initial orbit carries no covariance, required for Jet propagation.
pub const EMPYREAN_OD_ERROR_NO_COVARIANCE_ON_ORBIT: i32 = 2;
/// The requested uncertainty method has no honest implementation on this
/// entry point (the fit is first-order by construction); refused, not
/// silently downgraded.
pub const EMPYREAN_OD_ERROR_UNSUPPORTED_UNCERTAINTY_METHOD: i32 = 3;
/// The orbit collection did not contain exactly one orbit.
pub const EMPYREAN_OD_ERROR_NOT_SINGLE_ORBIT: i32 = 4;
/// Ephemeris generation failed during the fit.
pub const EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION: i32 = 5;
// Code 6 was `EMPYREAN_OD_ERROR_SINGULAR_NORMAL_MATRIX`. The engine now
// distinguishes a rank-deficient normal matrix
// ([`EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX`]); 6 is retired and
// is never reissued.
/// No observations carried valid Jacobians / STMs to fit against.
pub const EMPYREAN_OD_ERROR_NO_VALID_OBSERVATIONS: i32 = 7;
/// A batch orbit's map key matched no observation group (a keying miss,
/// not a fit pathology).
pub const EMPYREAN_OD_ERROR_NO_OBSERVATIONS_FOR_ORBIT: i32 = 8;
/// The solve did not reach a deliverable iterate (read the message for the
/// solver stop; the iteration budget is usually not the cause).
pub const EMPYREAN_OD_ERROR_NOT_CONVERGED: i32 = 9;
/// Every rung of a retry ladder failed; each rung's own error is in the
/// message.
pub const EMPYREAN_OD_ERROR_RETRY_LADDER_EXHAUSTED: i32 = 10;
/// Consecutive non-finite trial costs with no underlying domain error.
pub const EMPYREAN_OD_ERROR_NON_FINITE_TRIAL_COSTS: i32 = 11;
/// A full evaluation at the initial point was non-finite or negative:
/// no valid reference state to retreat to.
pub const EMPYREAN_OD_ERROR_NON_FINITE_EVALUATION: i32 = 12;
/// Nearest-perihelion output epoch requested for a non-heliocentric fit,
/// where periapsis about the Sun is meaningless.
pub const EMPYREAN_OD_ERROR_PERIHELION_EPOCH_REQUIRES_HELIOCENTRIC: i32 = 13;
/// Nearest-perihelion resolution produced a non-finite time; the orbit
/// is too near parabolic for the two-body \\(t_p = t - M/n\\).
pub const EMPYREAN_OD_ERROR_PERIHELION_EPOCH_NON_FINITE: i32 = 14;
/// The solver reported a contract violation (a bug in the problem
/// mapping); never expected in production.
pub const EMPYREAN_OD_ERROR_SOLVER_CONTRACT_VIOLATION: i32 = 15;
/// A user-settable solver knob holds an invalid value.
pub const EMPYREAN_OD_ERROR_INVALID_SOLVER_CONFIG: i32 = 16;
/// A solver knob was set that names a code path this engine no longer has:
/// the request, not the value, is the problem.
pub const EMPYREAN_OD_ERROR_RETIRED_SOLVER_KNOB: i32 = 17;
/// The Bayesian prior could not be built from the orbit's covariance
/// (singular or non-finite precision).
pub const EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION: i32 = 18;
/// A thrust Δv solve was requested but the orbit declares no burn arcs.
pub const EMPYREAN_OD_ERROR_THRUST_PARAMS_MISSING: i32 = 19;
/// A thrust request reaches past the orbit's declared correction
/// covariances (the request is too wide).
pub const EMPYREAN_OD_ERROR_THRUST_PRIOR_MISMATCH: i32 = 20;
/// An axis is considered but the fit runs without an orbit prior, so
/// there is no prior block for its uncertainty to enter through.
pub const EMPYREAN_OD_ERROR_CONSIDER_PRIOR_UNAVAILABLE: i32 = 21;
/// A solved thrust segment's burn window lies off the propagation path,
/// so no residual depends on its Δv (rank-deficient without the prior).
pub const EMPYREAN_OD_ERROR_MANEUVER_NOT_BRACKETED: i32 = 22;
/// A DT (thermal-lag) solve was requested but the orbit carries no DT
/// value.
pub const EMPYREAN_OD_ERROR_NON_GRAV_DT_MISSING: i32 = 23;
/// A DT solve was requested but its variance is absent; the column is
/// unconstrained and unobservable without it.
pub const EMPYREAN_OD_ERROR_DT_PRIOR_MISSING: i32 = 24;
/// A solved covariance carried a width the representation transform does
/// not support (a version skew between solve and transform).
pub const EMPYREAN_OD_ERROR_UNSUPPORTED_SOLVED_WIDTH: i32 = 25;
/// An AMRAT solve was requested but the orbit carries no SRP force, so
/// there is nothing to fit.
pub const EMPYREAN_OD_ERROR_SRP_PARAMS_MISSING: i32 = 26;
/// An AMRAT solve was requested but its variance is absent; the column
/// is unconstrained and unobservable without it.
pub const EMPYREAN_OD_ERROR_AMRAT_PRIOR_MISSING: i32 = 27;
/// A converged AMRAT solve delivered a non-physical (non-finite or
/// \\(\le 0\\)) area-to-mass ratio; refused post-convergence, never
/// clamped.
pub const EMPYREAN_OD_ERROR_AMRAT_NOT_PHYSICAL: i32 = 28;
/// Multi-opposition arc truncation was needed but disabled, so the
/// unreconcilable sub-arc's own failure is surfaced.
pub const EMPYREAN_OD_ERROR_ARC_TRUNCATION_DISABLED: i32 = 29;
/// An observation's reported uncertainty (ADES `rmsRA` / `rmsDec`, or the
/// time's `rmsTime` / `precTime`) is non-finite or non-positive. The
/// message names the row, its `obsID` and the value.
pub const EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY: i32 = 30;
/// Observation conversion failed (time parsing, malformed record).
pub const EMPYREAN_OD_ERROR_OBSERVATION_CONVERSION: i32 = 31;
/// Observer construction failed (unknown obs code, epoch out of range).
pub const EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION: i32 = 32;
/// The loaded Earth-orientation (BPC) coverage does not span the
/// observations: an engine-configuration failure, not a data property.
pub const EMPYREAN_OD_ERROR_EARTH_ORIENTATION_COVERAGE_INCOMPLETE: i32 = 33;
/// IOD returned a physically pathological orbit unfit for downstream DC
/// or propagation.
pub const EMPYREAN_OD_ERROR_PATHOLOGICAL_IOD: i32 = 34;
/// Propagation asked for a body position outside the loaded SPK coverage
/// window (usually a runaway from a bad IOD orbit).
pub const EMPYREAN_OD_ERROR_PROPAGATION_OUT_OF_COVERAGE: i32 = 35;
/// The requested output representation is unsupported for a fitted orbit
/// (e.g. Spherical).
pub const EMPYREAN_OD_ERROR_UNSUPPORTED_OUTPUT_REPRESENTATION: i32 = 36;
/// Transforming the Cartesian fit into the requested representation
/// failed; the orbit is degenerate for it (e.g. Keplerian with
/// \\(e \ge 1\\)).
pub const EMPYREAN_OD_ERROR_DEGENERATE_REPRESENTATION: i32 = 37;
/// The explicitly requested post-OD photometric fit failed.
pub const EMPYREAN_OD_ERROR_PHOTOMETRIC_FIT: i32 = 38;
/// A non-Gaussian noise model was configured with outlier rejection left
/// at the engine default (a trimmed-t fit by accident), refused rather
/// than chosen silently.
pub const EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET: i32 = 39;
/// A fit was configured with the night-scale law, refused by name in v1
/// pending its calibration.
pub const EMPYREAN_OD_ERROR_NIGHT_SCALE_NOT_YET_VALIDATED: i32 = 40;
/// A non-Gaussian noise model was combined with a fit feature its v1 IRLS
/// engine does not yet wire; refused rather than fitting Gaussian
/// silently.
pub const EMPYREAN_OD_ERROR_NOISE_MODEL_COMPOSITION_UNSUPPORTED: i32 = 41;
/// The Student-t observed information (the negative Hessian of the robust
/// log-likelihood at the solution) is not positive definite, so it has no
/// honest covariance; switch to expected information to fit the arc.
pub const EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE: i32 = 42;
/// The IRLS outer loop reached its cap without the per-row weights and
/// the step both settling, so no fit is delivered.
pub const EMPYREAN_OD_ERROR_NOISE_MODEL_IRLS_NOT_CONVERGED: i32 = 43;
/// A single orbit's propagation failed inside a batch fit: the engine's
/// per-orbit error channel surfaced the named orbit's typed propagation
/// cause rather than reading an empty result as success. Distinct from the
/// call-level [`EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION`] catch-all.
pub const EMPYREAN_OD_ERROR_ORBIT_PROPAGATION_FAILED: i32 = 44;
/// A single orbit's optical-ephemeris generation was recorded as failed by
/// the engine's per-orbit error channel; the named orbit's typed cause is
/// surfaced rather than read as an empty ephemeris. Distinct from the
/// call-level [`EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION`] catch-all.
pub const EMPYREAN_OD_ERROR_ORBIT_EPHEMERIS_FAILED: i32 = 45;
/// The posterior uncertainty joint the fit publishes was refused or failed
/// to pack (an orphan DT column, a Marsden cross without its block, or an
/// over-wide layout). A defect in the joint scott is publishing, distinct
/// from [`EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION`] (an input covariance).
pub const EMPYREAN_OD_ERROR_POSTERIOR_JOINT_CONSTRUCTION: i32 = 46;
/// A parallel worker-budget request was refused by the engine (an
/// over-machine budget, a pool-build failure or a poisoned registry).
/// Never clamped: an over-wide `num_threads` is a loud refusal, not a
/// silently reduced one.
pub const EMPYREAN_OD_ERROR_THREAD_BUDGET: i32 = 47;
/// The fitted trajectory was served by a substituted SPK for an overlapped
/// perturber, which carries no state sensitivity, so the solve has no
/// differentiable observable; refused by name here rather than failing
/// downstream. The remedy names `excluded_perturbers` / `ExcludeAndIntegrate`.
pub const EMPYREAN_OD_ERROR_SPK_SUBSTITUTED_BODY: i32 = 48;
/// An observation names an observatory code that cannot be resolved to an
/// observer: the single-fit (`evaluate` / `refine`) surfacing of the same
/// refusal a batch `determine` reports as
/// [`EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE`]. A hard refusal, never
/// a deselect; the message names the offending code and its observation
/// index. Mirrors `scott::od::ODError::UnknownObservatoryCode`.
pub const EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE: i32 = 49;
/// A weighting configuration was refused by name at construction: a σ or a
/// scale is non-finite, zero or negative, which would re-scale a residual
/// silently (σ enters the weights squared). The message names the
/// offending layer, field and value. Mirrors
/// `scott::od::ODError::InvalidWeightingConfig`, whose
/// `WeightingConfigError` payload rides the message.
pub const EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG: i32 = 50;
/// An observation's assembled 2×2 weight matrix is non-finite: the last
/// guard before the solve's Cholesky factorization, so a poisoned weight
/// is refused by name here rather than crashed on. The message names the
/// offending observation. Mirrors
/// `scott::od::ODError::NonFiniteWeightMatrix`.
pub const EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX: i32 = 51;
/// An observation's assembled 2×2 weight matrix is finite but not
/// positive-definite, so it has no Cholesky factor and cannot weight a
/// residual. A separate axis from
/// [`EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX`]; refused by name rather
/// than silently replaced by an identity. Mirrors
/// `scott::od::ODError::WeightMatrixNotPositiveDefinite`.
pub const EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE: i32 = 52;
/// A solved parameter axis the observations carry no information on: a
/// converged fit that would otherwise publish the prior back as a
/// posterior, or a non-finite solved estimate. Refused by name rather
/// than returning a prior echo under a posterior's name. The message
/// names the axis (e.g. `Marsden A2`, `DT`, `AMRAT`) and states that its
/// posterior σ did not fall below the prior σ, reporting both. Mirrors
/// `scott::od::ODError::SolvedAxisUnconstrained`.
pub const EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED: i32 = 53;
/// A caller orbit is stated in a frame the entry conversion cannot rotate to
/// ICRF, so it is refused before any fit work. Mirrors
/// `scott::od::ODError::SeedFrameNotRotatableToICRF`.
pub const EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF: i32 = 54;
/// A caller orbit is stated about an origin that cannot be resolved against
/// the solar-system barycentre at its epoch, so it is refused before any fit
/// work. Mirrors `scott::od::ODError::SeedOriginNotResolvableToSSB`.
pub const EMPYREAN_OD_ERROR_SEED_ORIGIN_NOT_RESOLVABLE_TO_SSB: i32 = 55;
/// A caller orbit stated in elements cannot be converted to Cartesian, so it
/// is refused before any fit work. Mirrors
/// `scott::od::ODError::SeedRepresentationNotConvertible`.
pub const EMPYREAN_OD_ERROR_SEED_REPRESENTATION_NOT_CONVERTIBLE: i32 = 56;
/// A caller orbit's covariance cannot be re-expressed in Cartesian ICRF about
/// the barycentre, so it is refused before any fit work. Mirrors
/// `scott::od::ODError::SeedJointNotTransportable`.
pub const EMPYREAN_OD_ERROR_SEED_JOINT_NOT_TRANSPORTABLE: i32 = 57;
/// The loaded data hold no gravitational parameter for a body an element
/// conversion needs one for. Mirrors
/// `scott::od::ODError::MissingGravitationalParameter`.
pub const EMPYREAN_OD_ERROR_MISSING_GRAVITATIONAL_PARAMETER: i32 = 58;
/// An origin a fitted state must be stated about cannot be resolved against
/// the barycentre at that state's epoch. Mirrors
/// `scott::od::ODError::OriginNotResolvable`.
pub const EMPYREAN_OD_ERROR_ORIGIN_NOT_RESOLVABLE: i32 = 59;
/// The engine refused the geodesic-acceleration curvature flight for a
/// configuration-class reason. Mirrors
/// `scott::od::ODError::CurvatureFlightRefused`.
pub const EMPYREAN_OD_ERROR_CURVATURE_FLIGHT_REFUSED: i32 = 60;
/// The matrix the solve inverts is not determined by the data and the prior
/// (it is rank deficient); no state correction can be solved. Replaces the
/// retired singular-normal-matrix code 6. Mirrors
/// `scott::od::ODError::RankDeficientNormalMatrix`.
pub const EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX: i32 = 61;
/// The fit has no positive residual degrees of freedom, so it has no honest
/// reduced chi-square to scale its influence diagnostics against. Mirrors
/// `scott::od::ODError::NonPositiveDegreesOfFreedom`.
pub const EMPYREAN_OD_ERROR_NON_POSITIVE_DEGREES_OF_FREEDOM: i32 = 62;
/// A rejection removal would leave too few rows to carry the fit, so it is
/// refused rather than made. Mirrors
/// `scott::od::ODError::RejectionFloorReached`.
pub const EMPYREAN_OD_ERROR_REJECTION_FLOOR_REACHED: i32 = 63;
/// A rejection run's selection was still changing after the engine's pass
/// cap. Mirrors `scott::od::ODError::RejectionDidNotSettle`.
pub const EMPYREAN_OD_ERROR_REJECTION_DID_NOT_SETTLE: i32 = 64;
/// The requested non-gravitational model is not a usable law. Mirrors
/// `scott::od::ODError::InvalidNonGravModel`.
pub const EMPYREAN_OD_ERROR_INVALID_NON_GRAV_MODEL: i32 = 65;
/// An explicit non-gravitational model was given with a solve-for set that
/// solves no non-gravitational coefficient. Mirrors
/// `scott::od::ODError::NonGravModelWithoutNonGravFit`.
pub const EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITHOUT_NON_GRAV_FIT: i32 = 66;
/// An explicit non-gravitational model differs from the law the starting
/// orbit declares while the solve holds a declared coefficient fixed. Mirrors
/// `scott::od::ODError::NonGravModelWithUnsolvedCoefficient`.
pub const EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITH_UNSOLVED_COEFFICIENT: i32 = 67;
/// A starting orbit declares a covariance on a non-gravitational block that
/// the solve neither solves nor considers. Mirrors
/// `scott::od::ODError::DeclaredCovarianceNeedsConsider`.
pub const EMPYREAN_OD_ERROR_DECLARED_COVARIANCE_NEEDS_CONSIDER: i32 = 68;
/// A thrust segment is solved or considered but the orbit carries no prior
/// for it. Mirrors `scott::od::ODError::ThrustSegmentPriorMissing`.
pub const EMPYREAN_OD_ERROR_THRUST_SEGMENT_PRIOR_MISSING: i32 = 69;
/// A Marsden coefficient is solved or considered but the orbit's uncertainty
/// carries no prior for it. Mirrors
/// `scott::od::ODError::MarsdenPriorMissing`.
pub const EMPYREAN_OD_ERROR_MARSDEN_PRIOR_MISSING: i32 = 70;
/// The rows inside the seed window that the seed did not use could not be
/// fitted together with the rows it used. Mirrors
/// `scott::od::ODError::SeedWindowRowsNotAbsorbed`.
pub const EMPYREAN_OD_ERROR_SEED_WINDOW_ROWS_NOT_ABSORBED: i32 = 71;
/// The fit could not be carried to the requested output epoch: the transfer
/// or the confirmation solve there failed. Mirrors
/// `scott::od::ODError::OutputEpochConfirmation`.
pub const EMPYREAN_OD_ERROR_OUTPUT_EPOCH_CONFIRMATION: i32 = 72;
/// The output-epoch confirmation converged to a posterior that disagrees with
/// the fit it confirms. Mirrors
/// `scott::od::ODError::ConfirmationPosteriorDisagrees`.
pub const EMPYREAN_OD_ERROR_CONFIRMATION_POSTERIOR_DISAGREES: i32 = 73;
/// The fit converged but the evaluation of the supplied rows against the
/// delivered orbit failed. Mirrors `scott::od::ODError::PostFitEvaluation`.
pub const EMPYREAN_OD_ERROR_POST_FIT_EVALUATION: i32 = 74;
/// An optical row states an observer position in a system whose origin the
/// engine cannot resolve. Mirrors
/// `scott::od::ODError::ObserverPositionWithoutCentre`.
pub const EMPYREAN_OD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE: i32 = 75;
/// The default configuration asked for the catalog debiasing and its table is
/// not on disk or does not parse. Mirrors
/// `scott::od::ODError::DebiasingTableMissing`.
pub const EMPYREAN_OD_ERROR_DEBIASING_TABLE_MISSING: i32 = 76;
/// The trajectory of the evaluated state passes through a body before an
/// observation the fit needs. Mirrors
/// `scott::od::ODError::TrajectoryImpactsBody`.
pub const EMPYREAN_OD_ERROR_TRAJECTORY_IMPACTS_BODY: i32 = 77;
/// The orbit's declared covariance carries a solved-parameter axis that has
/// no force record to attach to. Mirrors
/// `scott::od::ODError::ParameterAxisWithoutForceRecord`.
pub const EMPYREAN_OD_ERROR_PARAMETER_AXIS_WITHOUT_FORCE_RECORD: i32 = 78;
/// A thrust arc names a central body the force model cannot resolve as its
/// steering centre. Mirrors
/// `scott::od::ODError::ThrustCentralBodyUnresolved`.
pub const EMPYREAN_OD_ERROR_THRUST_CENTRAL_BODY_UNRESOLVED: i32 = 79;
/// A thrust segment carries a correction covariance at an index the canonical
/// axis table holds no columns for. Mirrors
/// `scott::od::ODError::ThrustSegmentOutsideAxisTable`.
pub const EMPYREAN_OD_ERROR_THRUST_SEGMENT_OUTSIDE_AXIS_TABLE: i32 = 80;
/// The engine transferred the fit's state to the output epoch but withheld
/// its covariance, for a named reason. Mirrors
/// `scott::od::ODError::TransferredCovarianceWithheld`.
pub const EMPYREAN_OD_ERROR_TRANSFERRED_COVARIANCE_WITHHELD: i32 = 81;
/// The influence pass refused a self-consistency law the published
/// diagnostics must satisfy, so the fit is not delivered. Mirrors
/// `scott::od::ODError::Influence`.
pub const EMPYREAN_OD_ERROR_INFLUENCE: i32 = 82;
/// The nuisance (Schur) layer refused: a prior it cannot use, or a component
/// of the nuisance information it cannot invert. Mirrors
/// `scott::od::ODError::Nuisance`.
pub const EMPYREAN_OD_ERROR_NUISANCE: i32 = 83;
/// A fitted row lacks the sky-motion rates its station-timing nuisance block
/// needs. Mirrors `scott::od::ODError::TimingRatesMissing`.
pub const EMPYREAN_OD_ERROR_TIMING_RATES_MISSING: i32 = 84;
/// The outer fixed point over the timing terms of the observation weight did
/// not settle. Mirrors `scott::od::ODError::TimingInflationNotConverged`.
pub const EMPYREAN_OD_ERROR_TIMING_INFLATION_NOT_CONVERGED: i32 = 85;
/// A ground row lies outside the Earth-orientation sigma table, so its UT1
/// and pole sigma cannot be read. Mirrors
/// `scott::od::ODError::EOPSigmaNotCovered`.
pub const EMPYREAN_OD_ERROR_EOP_SIGMA_NOT_COVERED: i32 = 86;
/// A ground row needs the Earth-orientation sigma table and no such table is
/// loaded. Mirrors `scott::od::ODError::EOPSigmaTableMissing`.
pub const EMPYREAN_OD_ERROR_EOP_SIGMA_TABLE_MISSING: i32 = 87;
/// The engine refused a light-time solve for an observation. Mirrors
/// `scott::od::ODError::ObservationLightTime`.
pub const EMPYREAN_OD_ERROR_OBSERVATION_LIGHT_TIME: i32 = 88;
/// A row of the wrong observable kind was handed to an entry that reads one
/// kind only. Mirrors `scott::od::ODError::ObservableKindMismatch`.
pub const EMPYREAN_OD_ERROR_OBSERVABLE_KIND_MISMATCH: i32 = 89;
/// A fit asked for a date outside its data was solved, but the engine's flight
/// of the posterior to the date failed; the fit stood. The slot's category is
/// the cause's own (convergence for a refused flight, a withheld covariance or
/// a row past a nominal impact; unrecognised for a refusal this build has no
/// name for) and its detail names the date and the cause. Mirrors
/// `scott::od::ODError::OutputEpochTransport`.
pub const EMPYREAN_OD_ERROR_OUTPUT_EPOCH_TRANSPORT: i32 = 93;
/// An orbit handed to a fit or a refine as its prior carries an uncertainty
/// that is not a first-order row (a Monte Carlo, sigma-point, second-order or
/// mixture row): refused by name. Refit from the previous fit's `posterior`.
/// Category invalid argument (-1). Mirrors
/// `scott::od::ODError::SampledCovarianceAsPrior`.
pub const EMPYREAN_OD_ERROR_SAMPLED_COVARIANCE_AS_PRIOR: i32 = 94;
/// Radar rows were handed to the differential correction with no optical row.
/// Mirrors `scott::od::ODError::RadarOnly`.
pub const EMPYREAN_OD_ERROR_RADAR_ONLY: i32 = 90;
/// An optical row states no observation type, or one the VFCC2017 weighting
/// does not weight, and the weighting is the paper's. Mirrors
/// `scott::od::ODError::ObservationTypeRefused`. The typed fields (row index,
/// observation id, station, mode) ride the failed slot's
/// [`EmpyreanOdErrorDetail`].
pub const EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED: i32 = 91;
/// `scott::od::ODError::FlightRowRefused`: a flight the fit reads a map or a
/// covariance from has none at the epoch it was flown to. The typed fields
/// (the orbit, the stage, the epochs, the body, and for a struck component its
/// index and periapsis altitude) are in [`EmpyreanOdErrorDetail`], whose
/// `code` names the refusal (`EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT` to
/// `EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED`).
pub const EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED: i32 = 92;
/// A rejection pass would refit a row selection an earlier pass of the same
/// schedule already fitted, in the same radar-test state; the schedule would
/// cycle. The rows are named by observation id in the message. Mirrors
/// `scott::od::ODError::RejectionCycled`.
pub const EMPYREAN_OD_ERROR_REJECTION_CYCLED: i32 = 95;
/// A fit asked to read its priors from the seed's parameters
/// (`seed_prior` = parameters) was given no seed orbit. Mirrors
/// `scott::od::ODError::SeedPriorWithoutSeed`.
pub const EMPYREAN_OD_ERROR_SEED_PRIOR_WITHOUT_SEED: i32 = 96;
/// A fit asked to read its priors from the seed's parameters declares no
/// variance on any solved or considered non-state axis of its seed, so there is
/// nothing to read. Mirrors `scott::od::ODError::SeedPriorDeclaresNoParameter`.
pub const EMPYREAN_OD_ERROR_SEED_PRIOR_DECLARES_NO_PARAMETER: i32 = 97;
/// `seed_prior` = parameters was given to a refine or a differential
/// correction, which already read their prior from the orbit they are handed.
/// Mirrors `scott::od::ODError::SeedPriorOnRefine`.
pub const EMPYREAN_OD_ERROR_SEED_PRIOR_ON_REFINE: i32 = 98;
/// An engine error this release does not name: `ODError` is
/// `#[non_exhaustive]`, so a variant added after this build maps here with its
/// message intact. Never a named cause: add the variant to the table when it
/// appears.
pub const EMPYREAN_OD_ERROR_UNRECOGNIZED: i32 = 255;

// ── Typed fit warnings ──────────────────────────────────────

/// A warning kind this build has no code for (an engine variant added
/// after this release). Never a valid specific kind.
pub const EMPYREAN_OD_WARNING_UNRECOGNIZED: i32 = 0;
/// A declared-unidentifiable slot carried prior cross terms that were
/// dropped. Fields: `orbit_id`, `index` (the slot), `count` (terms).
pub const EMPYREAN_OD_WARNING_MASKED_SLOT_CROSS_DROPPED: i32 = 1;
/// `Auto` uncertainty resolved to the first-order fit. No payload.
pub const EMPYREAN_OD_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER: i32 = 2;
/// A propagation warning relayed from a stage of the fit. Fields:
/// `stage`, `kind`, `orbit_id` (null when none), `detail`.
pub const EMPYREAN_OD_WARNING_ENGINE_WARNING: i32 = 3;
/// The post-fit photometric fit failed; the orbit is delivered without
/// photometry. Fields: `kind` (the failure's variant name), `detail`.
pub const EMPYREAN_OD_WARNING_PHOTOMETRIC_FIT_FAILED: i32 = 4;
/// The supplied prior was inconsistent with the data and was dropped.
/// Fields: `orbit_id`, `index` (the group), `detail` (the statistic).
pub const EMPYREAN_OD_WARNING_PRIOR_DROPPED_AS_INCONSISTENT: i32 = 5;
/// The cap on rows removed stopped rejection with rows still over their
/// gate. Fields: `count` (removed), `other_count` (still over the gate).
pub const EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED: i32 = 6;
/// The Earth-capture check could not classify a fitted state. Fields:
/// `orbit_id`, `detail` (the epoch, MJD TDB).
pub const EMPYREAN_OD_WARNING_EARTH_CAPTURE_UNDETERMINED: i32 = 7;
/// A station's stated-sigma weighting rule skipped rows that state no
/// sigma. Fields: `obs_code`, `count` (rows).
pub const EMPYREAN_OD_WARNING_STATED_SIGMA_RULE_SKIPPED: i32 = 8;
/// The initial orbit's window held more than one indistinguishable
/// solution. Field: `count` (the other distinct solutions).
pub const EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS: i32 = 9;
/// The initial orbit's seed was refused on its window and the refusal was
/// softened. Fields: `seed_gate_quantity`, `fractional_sigma` (NaN when
/// the gate read none), `threshold`, `count` (window rows),
/// `other_count` (arc rows).
pub const EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED: i32 = 10;
/// A stretch of the arc the fit discarded on at least two nights, so the
/// fit's covariance is wrong inside the arc. Fields: `from_mjd_tdb`,
/// `to_mjd_tdb`, `count` (rows removed), `other_count` (nights), `reasons`
/// (each rejection reason with its row count, most rows first).
pub const EMPYREAN_OD_WARNING_ARC_BLOCK_DISCARDED: i32 = 11;
/// The captured-object model could not tell whether the orbit is bound to
/// a planet; no radial candidate was tried. Fields: `kind` (the failure's
/// variant name), `detail` (its text).
pub const EMPYREAN_OD_WARNING_CAPTURE_CHECK_FAILED: i32 = 12;
/// The `Auto` output epoch could not read the arc from the fitted orbit
/// (the force model could not be assembled, the flight over the arc
/// failed, or the arc had no observation epochs), so it resolved as the
/// middle of the arc, as the lower-level paths do. The epoch is still
/// inside the data. Fields: `orbit_id`, `detail` (why the rule could not
/// read the arc).
pub const EMPYREAN_OD_WARNING_OUTPUT_EPOCH_AUTO_RESOLVED_AS_MID_ARC: i32 = 13;
/// The covariance trust gate could not run (no observations to span, the
/// force model could not be assembled, or the flight over the arc
/// failed): the fit's `covariance_trust` is absent and the covariance is
/// neither trusted nor flagged. Not a statement that it is good. Fields:
/// `orbit_id`, `detail`.
pub const EMPYREAN_OD_WARNING_COVARIANCE_TRUST_NOT_JUDGED: i32 = 14;
/// A radar row the fit cannot test: its leverage leaves no redundancy to read
/// a residual from. Fields: `detail` (the row's observation id), `statistic`
/// (its leverage), `bound` (its minimal detectable bias, s for a delay and Hz
/// for a Doppler shift; infinite when untestable).
pub const EMPYREAN_OD_WARNING_RADAR_ROW_UNTESTABLE: i32 = 15;
/// Radar rows over their gates read as a misfit of the model and were kept and
/// flagged, not removed. Fields: `row_ids` (the rows), `statistic` (the
/// largest in-fit statistic among them), `count` (the independent tracks),
/// `other_count` (the strikes counted).
pub const EMPYREAN_OD_WARNING_RADAR_MISFIT_NOT_REMOVED: i32 = 16;
/// Radar rows a single blunder cannot tell apart left the fit together.
/// Fields: `row_ids` (the rows, the worst first), `values` (each row's
/// correlation with the worst, aligned with `row_ids`), `count` (the tracks).
pub const EMPYREAN_OD_WARNING_RADAR_ROWS_INSEPARABLE: i32 = 17;
/// Every radar row was removed. Fields: `row_ids`.
pub const EMPYREAN_OD_WARNING_EVERY_RADAR_ROW_REMOVED: i32 = 18;
/// The rejection removed radar rows another selection explains the data about
/// as well as. Fields: `row_ids` (the removed rows), `other_row_ids` (the rows
/// the data may as well take out), `count` (the tracks).
pub const EMPYREAN_OD_WARNING_RADAR_BLUNDERS_AMBIGUOUS: i32 = 19;
/// Radar removals that could be a missing force, beside a radar family that
/// passes. Fields: `row_ids` (the removed rows), `count` (the tracks),
/// `statistic` (the family chi-square with every radar row in), `bound` (the
/// bar it is held to), `other_count` (1 when a refine raised it, which never
/// escalates to a wider model, and 0 when a determination did).
pub const EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE: i32 = 20;
/// A determination's delivered fit was solved with the supplied prior and the
/// prior's consistency check could not be formed: the data constrain no state
/// direction with the solved parameters profiled. Fields: `orbit_id`, `index`
/// (the observation group), `row_ids` (the axes the prior leaves without a
/// prior, by name).
pub const EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED: i32 = 21;
/// A discarded row that carries no rejection decision (see
/// [`EmpyreanDiscardReason::rejection`]).
pub const EMPYREAN_DISCARD_REASON_NO_DECISION: i32 = -2;

/// One cause of a discarded stretch: a rejection reason
/// (`EMPYREAN_REJECTION_*`, or `EMPYREAN_DISCARD_REASON_NO_DECISION`) and
/// the rows it removed.
#[repr(C)]
pub struct EmpyreanDiscardReason {
    pub rejection: i32,
    pub count: u64,
}

/// The seed gate read no quantity (a seed the window does not determine).
pub const EMPYREAN_SEED_GATE_QUANTITY_NONE: i32 = 0;
/// The gate read the semi-major axis.
pub const EMPYREAN_SEED_GATE_QUANTITY_SEMI_MAJOR_AXIS: i32 = 1;
/// The gate read the perihelion distance.
pub const EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE: i32 = 2;
/// A quantity this build has no code for.
pub const EMPYREAN_SEED_GATE_QUANTITY_UNRECOGNIZED: i32 = 3;
/// A seed-gate field that does not apply to the warning's kind (the
/// quantity of any other kind) reads
/// [`EMPYREAN_SEED_GATE_QUANTITY_NOT_APPLICABLE`].
pub const EMPYREAN_SEED_GATE_QUANTITY_NOT_APPLICABLE: i32 = -1;

/// A count field that does not apply to the warning's kind. A real count
/// is never this value.
pub const EMPYREAN_COUNT_NOT_APPLICABLE: u64 = u64::MAX;

/// One non-fatal condition a fit reports about itself, typed.
///
/// `code` selects the kind (`EMPYREAN_OD_WARNING_*`) and with it the
/// payload fields that apply, listed on each code. A field that does not
/// apply is null (strings), NaN (reals) or
/// [`EMPYREAN_COUNT_NOT_APPLICABLE`] (counts), never zero. `message` is
/// the engine's own text for the whole warning, always set.
#[repr(C)]
pub struct EmpyreanODWarning {
    /// `EMPYREAN_OD_WARNING_*`.
    pub code: i32,
    /// `EMPYREAN_SEED_GATE_QUANTITY_*`; `NOT_APPLICABLE` for any kind but
    /// the seed-gate warning.
    pub seed_gate_quantity: i32,
    /// The orbit the warning names; null when it names none.
    pub orbit_id: *mut c_char,
    /// A station's MPC code; null when not applicable.
    pub obs_code: *mut c_char,
    /// The fit stage that raised a relayed warning; null otherwise.
    pub stage: *mut c_char,
    /// The relayed warning's variant name, or the photometric failure's
    /// variant name; null otherwise.
    pub kind: *mut c_char,
    /// Free-text detail the kind carries; null otherwise.
    pub detail: *mut c_char,
    /// The engine's message for the whole warning.
    pub message: *mut c_char,
    /// A slot or group index (see the code); `COUNT_NOT_APPLICABLE` otherwise.
    pub index: u64,
    /// The first count (see the code).
    pub count: u64,
    /// The second count (see the code).
    pub other_count: u64,
    /// The seed gate's fractional sigma; NaN when it read none.
    pub fractional_sigma: f64,
    /// The seed gate's threshold; NaN when not applicable.
    pub threshold: f64,
    /// For an arc block: where it begins (MJD TDB); NaN otherwise.
    pub from_mjd_tdb: f64,
    /// For an arc block: where it ends (MJD TDB); NaN otherwise.
    pub to_mjd_tdb: f64,
    /// For an arc block: the causes of its removed rows; null otherwise.
    pub reasons: *mut EmpyreanDiscardReason,
    /// The length of `reasons`.
    pub num_reasons: usize,
    /// The engine's own name of the warning (`od_warning_name`), for every
    /// code including `EMPYREAN_OD_WARNING_UNRECOGNIZED`: a variant this build
    /// has no code for is still named. Always set.
    pub name: *mut c_char,
    /// For the radar warnings: the observation ids of the rows the warning
    /// names, in the engine's order; null otherwise.
    pub row_ids: *mut *mut c_char,
    /// The length of `row_ids`.
    pub num_row_ids: usize,
    /// For the radar warning that names a second set of rows: the rows the data
    /// may as well take out; null otherwise.
    pub other_row_ids: *mut *mut c_char,
    /// The length of `other_row_ids`.
    pub num_other_row_ids: usize,
    /// For the radar warning that carries one number per row: those numbers;
    /// null otherwise.
    pub values: *mut f64,
    /// The length of `values`.
    pub num_values: usize,
    /// A radar warning's first statistic (see the code); NaN otherwise.
    pub statistic: f64,
    /// A radar warning's second number (see the code); NaN otherwise.
    pub bound: f64,
}

fn seed_gate_quantity_to_c(q: &SeedGateQuantity) -> i32 {
    match q {
        SeedGateQuantity::SemiMajorAxis => EMPYREAN_SEED_GATE_QUANTITY_SEMI_MAJOR_AXIS,
        SeedGateQuantity::PerihelionDistance => EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE,
        // `#[non_exhaustive]` upstream: a quantity added after this build
        // is named as unrecognized, never as an existing one.
        _ => EMPYREAN_SEED_GATE_QUANTITY_UNRECOGNIZED,
    }
}

// ── Typed initial-orbit failures (EmpyreanODObjectResult::iod_error) ──
//
// A failed object whose cause is an initial-orbit failure
// (`error_code == EMPYREAN_OD_FAILURE_IOD`) carries the cause here, typed:
// one code per scott `IODError` variant and its fields in generic slots,
// documented per code below, the way the warning records are. The message
// in `error` stays the engine's own text. An object that did not fail in
// initial-orbit determination carries `EMPYREAN_IOD_ERROR_NONE` and every
// other slot at its not-applicable value (NaN reals, `u64::MAX` counts,
// `EMPYREAN_NAIF_ID_NOT_APPLICABLE` origins, null texts, -1 enums).
//
// Not carried, and why: the vectors inside a few variants (the Herget
// attempts, the rejected candidates, the generator failures) ride as counts
// only, and the refused seed of the two seed-gate variants is not exposed;
// no channel exposes `IODResult` or the candidate type that holds them.

/// No initial-orbit failure.
pub const EMPYREAN_IOD_ERROR_NONE: i32 = 0;
/// The lines of sight are nearly coplanar. No fields.
pub const EMPYREAN_IOD_ERROR_DEGENERATE_GEOMETRY: i32 = 1;
/// The Lambert arc between the trial ranges has no solution. No fields.
pub const EMPYREAN_IOD_ERROR_NO_SOLUTION: i32 = 2;
/// The object came out behind the observer. No fields.
pub const EMPYREAN_IOD_ERROR_NEGATIVE_SLANT_RANGE: i32 = 3;
/// The f and g refinement did not converge. `count_a` = iterations.
pub const EMPYREAN_IOD_ERROR_NO_CONVERGENCE: i32 = 4;
/// The universal anomaly solve failed. `text` = the solver's message.
pub const EMPYREAN_IOD_ERROR_CHI_SOLVE_FAILED: i32 = 5;
/// Fewer than three observations. `count_a` = observations held.
pub const EMPYREAN_IOD_ERROR_INSUFFICIENT_OBSERVATIONS: i32 = 6;
/// No apparition holds three observations. `count_a` = nights of the
/// best-ranked apparition, `real_a` = its span in days.
pub const EMPYREAN_IOD_ERROR_INSUFFICIENT_NIGHTS: i32 = 7;
/// The seed was refused by the gate. `quantity` = `EMPYREAN_SEED_GATE_QUANTITY_*`
/// (NONE when the gate read none), `real_a` = fractional sigma of the
/// semi-major axis, `real_b` = its sigma in au, `real_c` = |a| in au,
/// `real_d` = the threshold, `real_e` = the read fractional sigma of the
/// gated quantity (NaN when it read no finite value).
pub const EMPYREAN_IOD_ERROR_POORLY_CONSTRAINED_ORBIT: i32 = 8;
/// The two-body refinement failed. `text` = its message.
pub const EMPYREAN_IOD_ERROR_REFINEMENT_FAILED: i32 = 9;
/// The Gauss and Herget configurations name different origins.
/// `origin_a` = expected, `origin_b` = the Gauss origin, `origin_c` = the
/// Herget origin (NAIF ids; `EMPYREAN_NAIF_ID_NOT_APPLICABLE` for an origin
/// with none).
pub const EMPYREAN_IOD_ERROR_ORIGIN_CONFIG_MISMATCH: i32 = 10;
/// A reported observation uncertainty (ADES `rmsRA` / `rmsDec`, or the
/// time's `rmsTime` / `precTime`) is non-finite or non-positive. `text` =
/// the engine's description of it, naming the row, its `obsID` and the
/// value.
pub const EMPYREAN_IOD_ERROR_INVALID_OBSERVATION_UNCERTAINTY: i32 = 11;
/// A row is of a kind initial-orbit determination does not read.
/// `count_a` = the row, `family_expected` and `family_found` =
/// `EMPYREAN_IOD_FAMILY_*`.
pub const EMPYREAN_IOD_ERROR_OBSERVABLE_KIND_MISMATCH: i32 = 12;
/// An observer position was given without a centre. `count_a` = the row,
/// `text` = the system, `text_b` = the observation id (null when none).
pub const EMPYREAN_IOD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE: i32 = 13;
/// The window does not determine the two-body state. `count_a` = rank,
/// `count_b` = width, `real_a` = smallest eigenvalue, `real_b` = eta,
/// `real_c` = the cut.
pub const EMPYREAN_IOD_ERROR_UNDETERMINED_SEED: i32 = 14;
/// No Herget basin converged. `count_a` = attempts.
pub const EMPYREAN_IOD_ERROR_HERGET_NOT_CONVERGED: i32 = 15;
/// The Herget grid held no range. No fields.
pub const EMPYREAN_IOD_ERROR_HERGET_GRID_HAS_NO_RANGE: i32 = 16;
/// A normal matrix was singular. `solver` = `EMPYREAN_IOD_SOLVER_*`,
/// `count_a` = the iteration.
pub const EMPYREAN_IOD_ERROR_SINGULAR_NORMAL_MATRIX: i32 = 17;
/// No candidate fits the window. `count_a` = candidates, `real_a` = the
/// limit, `real_b` = the curvature signal to noise.
pub const EMPYREAN_IOD_ERROR_NO_CANDIDATE_FITS_WINDOW: i32 = 18;
/// No candidate was generated. `count_a` = candidates, `count_b` = generator
/// failures, `real_b` = the curvature signal to noise.
pub const EMPYREAN_IOD_ERROR_NO_CANDIDATE_GENERATED: i32 = 19;
/// The request was refused. `nested_od_error_code` = `EMPYREAN_OD_ERROR_*`.
pub const EMPYREAN_IOD_ERROR_REQUEST_REFUSED: i32 = 20;
/// Systematic ranging gave no sample. `origin_a` = the origin, `real_a` =
/// the smallest range, `real_b` = the largest (au), `count_a` = grid points,
/// `count_b` = admissible, `count_c` = converged.
pub const EMPYREAN_IOD_ERROR_NO_RANGING_SAMPLE: i32 = 21;
/// The observations are of a perturber. `origin_a` = the body, `real_a` =
/// the reduced chi-square.
pub const EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER: i32 = 22;
/// A variant this build has no code for; `error` carries its message and
/// `text` repeats it.
pub const EMPYREAN_IOD_ERROR_UNRECOGNIZED: i32 = 255;

/// The observation family of an `OBSERVABLE_KIND_MISMATCH`.
pub const EMPYREAN_IOD_FAMILY_OPTICAL: i32 = 0;
/// Radar.
pub const EMPYREAN_IOD_FAMILY_RADAR: i32 = 1;
/// A family this build has no code for.
pub const EMPYREAN_IOD_FAMILY_UNRECOGNIZED: i32 = 2;
/// The solver of a `SINGULAR_NORMAL_MATRIX`: the two-body refinement.
pub const EMPYREAN_IOD_SOLVER_TWO_BODY_REFINEMENT: i32 = 0;
/// A solver this build has no code for.
pub const EMPYREAN_IOD_SOLVER_UNRECOGNIZED: i32 = 1;

/// The typed cause of an initial-orbit failure. See the
/// `EMPYREAN_IOD_ERROR_*` codes for which slots each code fills; every
/// slot a code does not fill reads not-applicable. `text` and `text_b` are
/// owned by the parent table and freed by [`empyrean_determine_results_free`].
#[repr(C)]
pub struct EmpyreanIodError {
    /// `EMPYREAN_IOD_ERROR_*`.
    pub code: i32,
    /// `EMPYREAN_SEED_GATE_QUANTITY_*`; -1 when not applicable.
    pub quantity: i32,
    /// `EMPYREAN_IOD_FAMILY_*` expected; -1 when not applicable.
    pub family_expected: i32,
    /// `EMPYREAN_IOD_FAMILY_*` found; -1 when not applicable.
    pub family_found: i32,
    /// `EMPYREAN_IOD_SOLVER_*`; -1 when not applicable.
    pub solver: i32,
    /// `EMPYREAN_OD_ERROR_*` of a refused request; `EMPYREAN_OD_ERROR_NONE`
    /// otherwise.
    pub nested_od_error_code: i32,
    /// An origin as a NAIF id.
    pub origin_a: i32,
    /// An origin as a NAIF id.
    pub origin_b: i32,
    /// An origin as a NAIF id.
    pub origin_c: i32,
    /// A count; `EMPYREAN_COUNT_NOT_APPLICABLE` when not applicable.
    pub count_a: u64,
    /// A count; `EMPYREAN_COUNT_NOT_APPLICABLE` when not applicable.
    pub count_b: u64,
    /// A count; `EMPYREAN_COUNT_NOT_APPLICABLE` when not applicable.
    pub count_c: u64,
    /// A real; NaN when not applicable.
    pub real_a: f64,
    /// A real; NaN when not applicable.
    pub real_b: f64,
    /// A real; NaN when not applicable.
    pub real_c: f64,
    /// A real; NaN when not applicable.
    pub real_d: f64,
    /// A real; NaN when not applicable.
    pub real_e: f64,
    /// A text; null when not applicable.
    pub text: *mut c_char,
    /// A second text; null when not applicable.
    pub text_b: *mut c_char,
}

/// The not-applicable record: no initial-orbit failure.
pub(crate) fn iod_error_none() -> EmpyreanIodError {
    EmpyreanIodError {
        code: EMPYREAN_IOD_ERROR_NONE,
        quantity: -1,
        family_expected: -1,
        family_found: -1,
        solver: -1,
        nested_od_error_code: EMPYREAN_OD_ERROR_NONE,
        origin_a: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        origin_b: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        origin_c: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        count_a: EMPYREAN_COUNT_NOT_APPLICABLE,
        count_b: EMPYREAN_COUNT_NOT_APPLICABLE,
        count_c: EMPYREAN_COUNT_NOT_APPLICABLE,
        real_a: f64::NAN,
        real_b: f64::NAN,
        real_c: f64::NAN,
        real_d: f64::NAN,
        real_e: f64::NAN,
        text: std::ptr::null_mut(),
        text_b: std::ptr::null_mut(),
    }
}

fn iod_origin_naif(o: &Origin) -> i32 {
    o.try_naif_id().unwrap_or(EMPYREAN_NAIF_ID_NOT_APPLICABLE)
}

fn iod_family_to_c(f: &empyrean_core::determination::ObservationFamily) -> i32 {
    match f {
        empyrean_core::determination::ObservationFamily::Optical => EMPYREAN_IOD_FAMILY_OPTICAL,
        empyrean_core::determination::ObservationFamily::Radar => EMPYREAN_IOD_FAMILY_RADAR,
        // `#[non_exhaustive]` upstream: named, never mapped to a neighbour.
        #[allow(unreachable_patterns)]
        _ => EMPYREAN_IOD_FAMILY_UNRECOGNIZED,
    }
}

/// The typed record of one engine initial-orbit failure.
pub(crate) fn iod_error_to_c(e: &empyrean_core::determination::IODError) -> EmpyreanIodError {
    use empyrean_core::determination::IODError as E;
    let mut r = iod_error_none();
    match e {
        E::DegenerateGeometry => r.code = EMPYREAN_IOD_ERROR_DEGENERATE_GEOMETRY,
        E::NoSolution => r.code = EMPYREAN_IOD_ERROR_NO_SOLUTION,
        E::NegativeSlantRange => r.code = EMPYREAN_IOD_ERROR_NEGATIVE_SLANT_RANGE,
        E::NoConvergence { iterations } => {
            r.code = EMPYREAN_IOD_ERROR_NO_CONVERGENCE;
            r.count_a = *iterations as u64;
        }
        E::ChiSolveFailed(msg) => {
            r.code = EMPYREAN_IOD_ERROR_CHI_SOLVE_FAILED;
            r.text = alloc_cstring(msg);
        }
        E::InsufficientObservations { n_obs } => {
            r.code = EMPYREAN_IOD_ERROR_INSUFFICIENT_OBSERVATIONS;
            r.count_a = *n_obs as u64;
        }
        E::InsufficientNights { nights, span_days } => {
            r.code = EMPYREAN_IOD_ERROR_INSUFFICIENT_NIGHTS;
            r.count_a = *nights as u64;
            r.real_a = *span_days;
        }
        E::PoorlyConstrainedOrbit {
            fractional_sigma_a,
            sigma_a_au,
            a_au,
            threshold,
            quantity,
            fractional_sigma,
            ..
        } => {
            r.code = EMPYREAN_IOD_ERROR_POORLY_CONSTRAINED_ORBIT;
            r.quantity = quantity
                .as_ref()
                .map_or(EMPYREAN_SEED_GATE_QUANTITY_NONE, seed_gate_quantity_to_c);
            r.real_a = *fractional_sigma_a;
            r.real_b = *sigma_a_au;
            r.real_c = *a_au;
            r.real_d = *threshold;
            r.real_e = fractional_sigma.unwrap_or(f64::NAN);
        }
        E::RefinementFailed(msg) => {
            r.code = EMPYREAN_IOD_ERROR_REFINEMENT_FAILED;
            r.text = alloc_cstring(msg);
        }
        E::OriginConfigMismatch {
            expected,
            gauss_origin,
            herget_origin,
        } => {
            r.code = EMPYREAN_IOD_ERROR_ORIGIN_CONFIG_MISMATCH;
            r.origin_a = iod_origin_naif(expected);
            r.origin_b = iod_origin_naif(gauss_origin);
            r.origin_c = iod_origin_naif(herget_origin);
        }
        E::InvalidObservationUncertainty(inner) => {
            r.code = EMPYREAN_IOD_ERROR_INVALID_OBSERVATION_UNCERTAINTY;
            r.text = alloc_cstring(&inner.to_string());
        }
        E::ObservableKindMismatch {
            row,
            expected,
            found,
        } => {
            r.code = EMPYREAN_IOD_ERROR_OBSERVABLE_KIND_MISMATCH;
            r.count_a = *row as u64;
            r.family_expected = iod_family_to_c(expected);
            r.family_found = iod_family_to_c(found);
        }
        E::ObserverPositionWithoutCentre { row, obs_id, sys } => {
            r.code = EMPYREAN_IOD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE;
            r.count_a = *row as u64;
            r.text = alloc_cstring(sys);
            if let Some(id) = obs_id {
                r.text_b = alloc_cstring(id);
            }
        }
        E::UndeterminedSeed { determinacy, .. } => {
            r.code = EMPYREAN_IOD_ERROR_UNDETERMINED_SEED;
            r.count_a = determinacy.rank as u64;
            r.count_b = determinacy.width as u64;
            r.real_a = determinacy.smallest_eigenvalue;
            r.real_b = determinacy.eta;
            r.real_c = determinacy.cut;
        }
        E::HergetNotConverged { attempts } => {
            r.code = EMPYREAN_IOD_ERROR_HERGET_NOT_CONVERGED;
            r.count_a = attempts.len() as u64;
        }
        E::HergetGridHasNoRange => r.code = EMPYREAN_IOD_ERROR_HERGET_GRID_HAS_NO_RANGE,
        E::SingularNormalMatrix { solver, iteration } => {
            r.code = EMPYREAN_IOD_ERROR_SINGULAR_NORMAL_MATRIX;
            r.solver = match solver {
                empyrean_core::determination::IODSolver::TwoBodyRefinement => {
                    EMPYREAN_IOD_SOLVER_TWO_BODY_REFINEMENT
                }
                #[allow(unreachable_patterns)]
                _ => EMPYREAN_IOD_SOLVER_UNRECOGNIZED,
            };
            r.count_a = *iteration as u64;
        }
        E::NoCandidateFitsWindow {
            candidates,
            limit,
            curvature_snr,
        } => {
            r.code = EMPYREAN_IOD_ERROR_NO_CANDIDATE_FITS_WINDOW;
            r.count_a = candidates.len() as u64;
            r.real_a = *limit;
            r.real_b = *curvature_snr;
        }
        E::NoCandidateGenerated {
            candidates,
            generators,
            curvature_snr,
        } => {
            r.code = EMPYREAN_IOD_ERROR_NO_CANDIDATE_GENERATED;
            r.count_a = candidates.len() as u64;
            r.count_b = generators.len() as u64;
            r.real_b = *curvature_snr;
        }
        E::RequestRefused { error } => {
            r.code = EMPYREAN_IOD_ERROR_REQUEST_REFUSED;
            r.nested_od_error_code = od_error_to_c(error);
        }
        E::NoRangingSample {
            origin,
            rho_min,
            rho_max,
            grid_points,
            admissible,
            converged,
        } => {
            r.code = EMPYREAN_IOD_ERROR_NO_RANGING_SAMPLE;
            r.origin_a = iod_origin_naif(origin);
            r.real_a = *rho_min;
            r.real_b = *rho_max;
            r.count_a = *grid_points as u64;
            r.count_b = *admissible as u64;
            r.count_c = *converged as u64;
        }
        E::ObservationsOfPerturber { body, reduced_chi2 } => {
            r.code = EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER;
            r.origin_a = iod_origin_naif(body);
            r.real_a = *reduced_chi2;
        }
        // `#[non_exhaustive]` upstream: a variant added after this build is
        // named as unrecognized with its message, never mapped to another.
        #[allow(unreachable_patterns)]
        other => {
            r.code = EMPYREAN_IOD_ERROR_UNRECOGNIZED;
            r.text = alloc_cstring(&other.to_string());
        }
    }
    r
}

// ── Typed cause of a failed object (beside the IOD record) ──────────

/// No typed fields beyond the category. Every other `EMPYREAN_OD_DETAIL_*`
/// names the failure whose fields the record carries.
pub const EMPYREAN_OD_DETAIL_NONE: i32 = 0;
/// An optical row states no observation type (no ADES `mode`, or a blank
/// one) under the VFCC2017 weighting. Fields: `row`, `obs_id` (null when the
/// row has none), `obs_code`, `mode` (null: the row states none).
pub const EMPYREAN_OD_DETAIL_NO_OBSERVATION_TYPE: i32 = 1;
/// An optical row states a type the paper does not weight. Fields: `row`,
/// `obs_id` (null when the row has none), `obs_code`, `mode`.
pub const EMPYREAN_OD_DETAIL_TYPE_NOT_IN_PAPER: i32 = 2;
/// A flight asked for a row past the flown orbit's own surface impact.
/// Fields: `orbit_id`, `stage`, `epoch_mjd_tdb` (the epoch asked),
/// `event_epoch_mjd_tdb` (the impact), `body_origin`.
pub const EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT: i32 = 3;
/// A flight asked for a row before the flown orbit's own backward-leg surface
/// egress. Fields: as [`EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT`], with
/// `event_epoch_mjd_tdb` the egress.
pub const EMPYREAN_OD_DETAIL_ROW_BEFORE_NOMINAL_EGRESS: i32 = 4;
/// A flight asked for a row of a Gaussian mixture past a split one of whose
/// components struck the body. Fields: as above, with `event_epoch_mjd_tdb`
/// the split, plus `component` (the struck component's position in the split)
/// and `periapsis_altitude_km` (its own periapsis altitude above the solid
/// surface, negative below it).
pub const EMPYREAN_OD_DETAIL_ROW_PAST_STRUCK_COMPONENT: i32 = 5;
/// The engine refused the row for a reason this build does not recognise.
/// Fields: `orbit_id`, `stage`, `epoch_mjd_tdb`, and the engine's own text in
/// `message`.
pub const EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED: i32 = 6;
/// The engine's flight of a fit's posterior to the date asked failed; the fit
/// stood. Fields: `target_epoch_mjd_tdb` (the date asked), `message` (the
/// cause's text), `source_code` (the `EMPYREAN_OD_DETAIL_*` code of the cause,
/// [`EMPYREAN_OD_DETAIL_NONE`] when it carries no fields of its own) and the
/// cause's own fields (`orbit_id`, `stage`, `epoch_mjd_tdb`, ...), exactly as
/// that code states them.
pub const EMPYREAN_OD_DETAIL_OUTPUT_EPOCH_TRANSPORT: i32 = 7;
/// A prior that is not a first-order row. Fields: `orbit_id`, `kind` (the
/// `EMPYREAN_COVARIANCE_KIND_*` of its uncertainty) and `epoch_mjd_tdb` (the
/// epoch its row is stated at).
pub const EMPYREAN_OD_DETAIL_SAMPLED_COVARIANCE_AS_PRIOR: i32 = 8;

/// No engine category: the slot was delivered, or its failure is
/// distribution-side (result marshaling) and carries no engine cause, the
/// message holding the detail.
pub const EMPYREAN_ERROR_CATEGORY_NONE: i32 = 0;
/// A failure this build has no category for (an engine variant newer than
/// this build): never one of the known axes `-1` to `-5`, always with its
/// message in [`EmpyreanOdErrorDetail::message`].
pub const EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED: i32 = -6;

/// The typed cause of a failed determination beyond its message. Every failed
/// slot carries its core category in `category` (`-1` invalid argument, `-2`
/// missing data, `-3` transform, `-4` convergence, `-5` I/O,
/// [`EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED`]); `code` names the failures that
/// carry fields of their own. Every slot a code does not fill reads
/// not-applicable. The texts are owned by the parent table and freed by
/// [`empyrean_determine_results_free`].
#[repr(C)]
pub struct EmpyreanOdErrorDetail {
    /// `EMPYREAN_OD_DETAIL_*`.
    pub code: i32,
    /// The failure's category: [`EMPYREAN_ERROR_CATEGORY_NONE`] when the slot
    /// was delivered, else `-1` to `-5` or
    /// [`EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED`].
    pub category: i32,
    /// A row index in the caller's rows; `EMPYREAN_COUNT_NOT_APPLICABLE` when
    /// not applicable.
    pub row: u64,
    /// A row's observation id; null when not applicable or the row has none.
    pub obs_id: *mut c_char,
    /// A row's MPC station code; null when not applicable.
    pub obs_code: *mut c_char,
    /// A row's stated ADES `mode`; null when not applicable or the row states
    /// none.
    pub mode: *mut c_char,
    /// The failure's own message, set when the category is unrecognised (and
    /// for [`EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED`]); null otherwise.
    pub message: *mut c_char,
    /// The orbit a flight refusal names; null when not applicable.
    pub orbit_id: *mut c_char,
    /// The flight a refusal names, e.g. `output epoch propagation`; null when
    /// not applicable.
    pub stage: *mut c_char,
    /// The epoch the flight was asked for (MJD TDB); NaN when not applicable.
    pub epoch_mjd_tdb: f64,
    /// The epoch of the event that refuses the row (the impact, the egress or
    /// the split; MJD TDB); NaN when not applicable.
    pub event_epoch_mjd_tdb: f64,
    /// The body struck or left, as its name; null when not applicable.
    pub body_origin: *mut c_char,
    /// A struck component's position in its split;
    /// `EMPYREAN_COUNT_NOT_APPLICABLE` when not applicable.
    pub component: u64,
    /// A struck component's periapsis altitude above the solid surface (km);
    /// NaN when not applicable.
    pub periapsis_altitude_km: f64,
    /// For [`EMPYREAN_OD_DETAIL_OUTPUT_EPOCH_TRANSPORT`]: the `EMPYREAN_OD_DETAIL_*`
    /// code of the cause; `EMPYREAN_OD_DETAIL_NONE` otherwise.
    pub source_code: i32,
    /// For [`EMPYREAN_OD_DETAIL_SAMPLED_COVARIANCE_AS_PRIOR`]: the covariance
    /// kind of the refused prior (`EMPYREAN_COVARIANCE_KIND_*`); `-1` otherwise.
    pub kind: i32,
    /// For [`EMPYREAN_OD_DETAIL_OUTPUT_EPOCH_TRANSPORT`]: the date asked (MJD
    /// TDB); NaN otherwise.
    pub target_epoch_mjd_tdb: f64,
}

/// The not-applicable record of a delivered slot.
pub(crate) fn od_detail_none() -> EmpyreanOdErrorDetail {
    EmpyreanOdErrorDetail {
        code: EMPYREAN_OD_DETAIL_NONE,
        category: EMPYREAN_ERROR_CATEGORY_NONE,
        row: EMPYREAN_COUNT_NOT_APPLICABLE,
        obs_id: std::ptr::null_mut(),
        obs_code: std::ptr::null_mut(),
        mode: std::ptr::null_mut(),
        message: std::ptr::null_mut(),
        orbit_id: std::ptr::null_mut(),
        stage: std::ptr::null_mut(),
        epoch_mjd_tdb: f64::NAN,
        event_epoch_mjd_tdb: f64::NAN,
        body_origin: std::ptr::null_mut(),
        component: EMPYREAN_COUNT_NOT_APPLICABLE,
        periapsis_altitude_km: f64::NAN,
        source_code: EMPYREAN_OD_DETAIL_NONE,
        kind: -1,
        target_epoch_mjd_tdb: f64::NAN,
    }
}

/// The typed record of one failed determination: its core category, and the
/// fields of the failure when the engine names them.
pub(crate) fn od_detail_to_c(e: &DetermineError) -> EmpyreanOdErrorDetail {
    use empyrean_core::determination::{DeterminationErrorCategory, Vfcc2017TypeError};
    let mut r = od_detail_none();
    match empyrean_core::determination::determine_error_category(e) {
        DeterminationErrorCategory::Known(c) => r.category = c.error_code(),
        DeterminationErrorCategory::Unrecognised { message } => {
            r.category = EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED;
            r.message = alloc_cstring(&message);
        }
        // `#[non_exhaustive]`: an arm core adds later is named, never read as
        // a known axis.
        #[allow(unreachable_patterns)]
        other => {
            r.category = EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED;
            r.message = alloc_cstring(&format!("{other:?}"));
        }
    }
    let od: Option<&ODError> = match e {
        DetermineError::OD(o) => Some(o),
        DetermineError::NonGravNotRecovered { source, .. } => Some(source),
        _ => None,
    };
    // A failed flight of the posterior to the date: the fit stood. The cause
    // fills the record's own fields as it would on its own; the transport
    // names the date and the cause's code beside them.
    let mut transport_target: Option<f64> = None;
    let od = match od {
        Some(ODError::OutputEpochTransport {
            target_epoch,
            source,
        }) => {
            transport_target = Some(target_epoch.mjd_tdb());
            r.message = alloc_cstring(&source.to_string());
            Some(&**source)
        }
        other => other,
    };
    if let Some(ODError::SampledCovarianceAsPrior {
        orbit_id,
        kind,
        row_epoch,
    }) = od
    {
        r.code = EMPYREAN_OD_DETAIL_SAMPLED_COVARIANCE_AS_PRIOR;
        r.orbit_id = alloc_cstring(orbit_id);
        r.kind = i32::from(covariance_kind_to_u8(*kind));
        r.epoch_mjd_tdb = row_epoch.mjd_tdb();
    }
    if let Some(ODError::ObservationTypeRefused(t)) = od {
        let (code, row, obs_id, obs_code, mode) = match t {
            Vfcc2017TypeError::NoObservationType {
                row,
                obs_id,
                obs_code,
                mode,
            } => (
                EMPYREAN_OD_DETAIL_NO_OBSERVATION_TYPE,
                *row,
                obs_id,
                obs_code,
                mode.as_deref(),
            ),
            Vfcc2017TypeError::TypeNotInPaper {
                row,
                obs_id,
                obs_code,
                mode,
            } => (
                EMPYREAN_OD_DETAIL_TYPE_NOT_IN_PAPER,
                *row,
                obs_id,
                obs_code,
                Some(mode.as_str()),
            ),
        };
        r.code = code;
        r.row = row as u64;
        if let Some(id) = obs_id {
            r.obs_id = alloc_cstring(id);
        }
        r.obs_code = alloc_cstring(obs_code);
        if let Some(m) = mode {
            r.mode = alloc_cstring(m);
        }
    }
    if let Some(ODError::FlightRowRefused {
        orbit_id,
        stage,
        epoch,
        reason,
    }) = od
    {
        use empyrean_core::determination::FlightRowRefusal;
        r.orbit_id = alloc_cstring(orbit_id);
        r.stage = alloc_cstring(stage);
        r.epoch_mjd_tdb = epoch.mjd_tdb();
        match reason {
            FlightRowRefusal::RowPastNominalImpact {
                impact_epoch,
                body_origin,
            } => {
                r.code = EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT;
                r.event_epoch_mjd_tdb = impact_epoch.mjd_tdb();
                r.body_origin = alloc_cstring(&body_origin.to_string());
            }
            FlightRowRefusal::RowBeforeNominalEgress {
                egress_epoch,
                body_origin,
            } => {
                r.code = EMPYREAN_OD_DETAIL_ROW_BEFORE_NOMINAL_EGRESS;
                r.event_epoch_mjd_tdb = egress_epoch.mjd_tdb();
                r.body_origin = alloc_cstring(&body_origin.to_string());
            }
            FlightRowRefusal::RowPastStruckComponent {
                split_epoch,
                body_origin,
                component,
                periapsis_altitude_km,
            } => {
                r.code = EMPYREAN_OD_DETAIL_ROW_PAST_STRUCK_COMPONENT;
                r.event_epoch_mjd_tdb = split_epoch.mjd_tdb();
                r.body_origin = alloc_cstring(&body_origin.to_string());
                r.component = *component as u64;
                r.periapsis_altitude_km = *periapsis_altitude_km;
            }
            // The refusal scott does not name: its own text, never read as
            // one of the three.
            other => {
                r.code = EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED;
                if r.message.is_null() {
                    r.message = alloc_cstring(&format!("{other:?}"));
                }
            }
        }
    }
    if let Some(target) = transport_target {
        r.source_code = r.code;
        r.code = EMPYREAN_OD_DETAIL_OUTPUT_EPOCH_TRANSPORT;
        r.target_epoch_mjd_tdb = target;
    }
    r
}

/// Free the texts of an [`EmpyreanOdErrorDetail`].
unsafe fn free_od_detail(r: &mut EmpyreanOdErrorDetail) {
    unsafe {
        free_cstring(r.obs_id);
        free_cstring(r.obs_code);
        free_cstring(r.mode);
        free_cstring(r.message);
        free_cstring(r.orbit_id);
        free_cstring(r.stage);
        free_cstring(r.body_origin);
    }
    r.orbit_id = std::ptr::null_mut();
    r.stage = std::ptr::null_mut();
    r.body_origin = std::ptr::null_mut();
    r.obs_id = std::ptr::null_mut();
    r.obs_code = std::ptr::null_mut();
    r.mode = std::ptr::null_mut();
    r.message = std::ptr::null_mut();
}

/// Free the texts of an [`EmpyreanIodError`].
unsafe fn free_iod_error(r: &mut EmpyreanIodError) {
    unsafe {
        free_cstring(r.text);
        free_cstring(r.text_b);
    }
    r.text = std::ptr::null_mut();
    r.text_b = std::ptr::null_mut();
}

/// The typed initial-orbit cause of a failed determination, when it is one.
fn determine_iod_error(e: &DetermineError) -> EmpyreanIodError {
    match e {
        DetermineError::IOD(i) => iod_error_to_c(i),
        _ => iod_error_none(),
    }
}

/// One typed record for a warning. `ODWarning` is `#[non_exhaustive]`, so
/// the match ends in the explicit [`EMPYREAN_OD_WARNING_UNRECOGNIZED`] arm:
/// a variant added after this build still arrives, with its message.
fn od_warning_to_c(w: &ODWarning) -> EmpyreanODWarning {
    let mut r = EmpyreanODWarning {
        code: EMPYREAN_OD_WARNING_UNRECOGNIZED,
        seed_gate_quantity: EMPYREAN_SEED_GATE_QUANTITY_NOT_APPLICABLE,
        orbit_id: std::ptr::null_mut(),
        obs_code: std::ptr::null_mut(),
        stage: std::ptr::null_mut(),
        kind: std::ptr::null_mut(),
        detail: std::ptr::null_mut(),
        message: alloc_cstring(&w.to_string()),
        index: EMPYREAN_COUNT_NOT_APPLICABLE,
        count: EMPYREAN_COUNT_NOT_APPLICABLE,
        other_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        fractional_sigma: f64::NAN,
        threshold: f64::NAN,
        from_mjd_tdb: f64::NAN,
        to_mjd_tdb: f64::NAN,
        reasons: std::ptr::null_mut(),
        num_reasons: 0,
        name: alloc_cstring(od_warning_name(w)),
        row_ids: std::ptr::null_mut(),
        num_row_ids: 0,
        other_row_ids: std::ptr::null_mut(),
        num_other_row_ids: 0,
        values: std::ptr::null_mut(),
        num_values: 0,
        statistic: f64::NAN,
        bound: f64::NAN,
    };
    match w {
        ODWarning::MaskedSlotCrossDropped {
            orbit_id,
            slot,
            n_terms,
        } => {
            r.code = EMPYREAN_OD_WARNING_MASKED_SLOT_CROSS_DROPPED;
            r.orbit_id = alloc_cstring(orbit_id);
            r.index = *slot as u64;
            r.count = *n_terms as u64;
        }
        ODWarning::AutoUncertaintyResolvedToFirstOrder => {
            r.code = EMPYREAN_OD_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER;
        }
        ODWarning::EngineWarning {
            stage,
            kind,
            orbit_id,
            detail,
        } => {
            r.code = EMPYREAN_OD_WARNING_ENGINE_WARNING;
            r.stage = alloc_cstring(stage);
            r.kind = alloc_cstring(kind);
            if let Some(id) = orbit_id {
                r.orbit_id = alloc_cstring(id);
            }
            r.detail = alloc_cstring(detail);
        }
        ODWarning::PhotometricFitFailed { reason, detail } => {
            r.code = EMPYREAN_OD_WARNING_PHOTOMETRIC_FIT_FAILED;
            r.kind = alloc_cstring(reason);
            r.detail = alloc_cstring(detail);
        }
        ODWarning::PriorDroppedAsInconsistent {
            orbit_id,
            group_index,
            detail,
        } => {
            r.code = EMPYREAN_OD_WARNING_PRIOR_DROPPED_AS_INCONSISTENT;
            r.orbit_id = alloc_cstring(orbit_id);
            r.index = *group_index as u64;
            r.detail = alloc_cstring(detail);
        }
        ODWarning::RejectionCapReached {
            removed,
            still_over_gate,
        } => {
            r.code = EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED;
            r.count = *removed as u64;
            r.other_count = *still_over_gate as u64;
        }
        ODWarning::EarthCaptureUndetermined { orbit_id, detail } => {
            r.code = EMPYREAN_OD_WARNING_EARTH_CAPTURE_UNDETERMINED;
            r.orbit_id = alloc_cstring(orbit_id);
            r.detail = alloc_cstring(detail);
        }
        ODWarning::StatedSigmaRuleSkipped { obs_code, n_rows } => {
            r.code = EMPYREAN_OD_WARNING_STATED_SIGMA_RULE_SKIPPED;
            r.obs_code = alloc_cstring(obs_code);
            r.count = *n_rows as u64;
        }
        ODWarning::MultipleSolutions { count } => {
            r.code = EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS;
            r.count = *count as u64;
        }
        ODWarning::SeedGateSoftened {
            quantity,
            fractional_sigma,
            threshold,
            window_rows,
            arc_rows,
        } => {
            r.code = EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED;
            r.seed_gate_quantity = match quantity {
                None => EMPYREAN_SEED_GATE_QUANTITY_NONE,
                Some(q) => seed_gate_quantity_to_c(q),
            };
            r.fractional_sigma = fractional_sigma.unwrap_or(f64::NAN);
            r.threshold = *threshold;
            r.count = *window_rows as u64;
            r.other_count = *arc_rows as u64;
        }
        ODWarning::ArcBlockDiscarded {
            from,
            to,
            rows,
            nights,
            reason,
        } => {
            r.code = EMPYREAN_OD_WARNING_ARC_BLOCK_DISCARDED;
            r.from_mjd_tdb = from.mjd_tdb();
            r.to_mjd_tdb = to.mjd_tdb();
            r.count = *rows as u64;
            r.other_count = *nights as u64;
            if !reason.is_empty() {
                let reasons: Vec<EmpyreanDiscardReason> = reason
                    .iter()
                    .map(|(why, n)| EmpyreanDiscardReason {
                        rejection: match why {
                            Some(why) => rejection_reason_to_c(why),
                            None => EMPYREAN_DISCARD_REASON_NO_DECISION,
                        },
                        count: *n as u64,
                    })
                    .collect();
                r.num_reasons = reasons.len();
                r.reasons = Box::into_raw(reasons.into_boxed_slice()) as *mut EmpyreanDiscardReason;
            }
        }
        ODWarning::CaptureCheckFailed { failure } => {
            r.code = EMPYREAN_OD_WARNING_CAPTURE_CHECK_FAILED;
            r.kind = alloc_cstring(capture_failure_kind(failure));
            r.detail = alloc_cstring(&failure.to_string());
        }
        ODWarning::OutputEpochAutoResolvedAsMidArc { orbit_id, detail } => {
            r.code = EMPYREAN_OD_WARNING_OUTPUT_EPOCH_AUTO_RESOLVED_AS_MID_ARC;
            r.orbit_id = alloc_cstring(orbit_id);
            r.detail = alloc_cstring(detail);
        }
        ODWarning::CovarianceTrustNotJudged { orbit_id, detail } => {
            r.code = EMPYREAN_OD_WARNING_COVARIANCE_TRUST_NOT_JUDGED;
            r.orbit_id = alloc_cstring(orbit_id);
            r.detail = alloc_cstring(detail);
        }
        ODWarning::RadarRowUntestable {
            row,
            leverage,
            minimal_detectable_bias,
        } => {
            r.code = EMPYREAN_OD_WARNING_RADAR_ROW_UNTESTABLE;
            r.detail = alloc_cstring(row);
            r.statistic = *leverage;
            r.bound = *minimal_detectable_bias;
        }
        ODWarning::RadarMisfitNotRemoved {
            rows,
            worst_q,
            strikes,
            tracks,
        } => {
            r.code = EMPYREAN_OD_WARNING_RADAR_MISFIT_NOT_REMOVED;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(rows);
            r.statistic = *worst_q;
            r.count = *tracks as u64;
            r.other_count = *strikes as u64;
        }
        ODWarning::RadarRowsInseparable { rows, rho, tracks } => {
            r.code = EMPYREAN_OD_WARNING_RADAR_ROWS_INSEPARABLE;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(rows);
            if !rho.is_empty() {
                r.num_values = rho.len();
                r.values = Box::into_raw(rho.clone().into_boxed_slice()) as *mut f64;
            }
            r.count = *tracks as u64;
        }
        ODWarning::EveryRadarRowRemoved { rows } => {
            r.code = EMPYREAN_OD_WARNING_EVERY_RADAR_ROW_REMOVED;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(rows);
        }
        ODWarning::RadarBlundersAmbiguous {
            removed,
            coupled,
            tracks,
        } => {
            r.code = EMPYREAN_OD_WARNING_RADAR_BLUNDERS_AMBIGUOUS;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(removed);
            (r.other_row_ids, r.num_other_row_ids) = string_vec_to_c(coupled);
            r.count = *tracks as u64;
        }
        ODWarning::RadarRemovalsCouldBeMissingForce {
            rows,
            tracks,
            chi2_every_row_in,
            bar_every_row_in,
            refine,
        } => {
            r.code = EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(rows);
            r.count = *tracks as u64;
            r.other_count = u64::from(*refine);
            r.statistic = *chi2_every_row_in;
            r.bound = *bar_every_row_in;
        }
        ODWarning::PriorUsedUntested {
            orbit_id,
            group_index,
            axes_without_prior,
        } => {
            r.code = EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED;
            r.orbit_id = alloc_cstring(orbit_id);
            r.index = *group_index as u64;
            (r.row_ids, r.num_row_ids) = string_vec_to_c(axes_without_prior);
        }
        // `#[non_exhaustive]` upstream: a variant added after this build
        // keeps its message and its name and is coded as unrecognized.
        _ => {}
    }
    r
}

fn od_warning_records_to_c(warnings: &[ODWarning]) -> (*mut EmpyreanODWarning, usize) {
    if warnings.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let records: Vec<EmpyreanODWarning> = warnings.iter().map(od_warning_to_c).collect();
    let n = records.len();
    let ptr = Box::into_raw(records.into_boxed_slice()) as *mut EmpyreanODWarning;
    (ptr, n)
}

unsafe fn free_od_warning_records(ptr: *mut EmpyreanODWarning, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    let records = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    for r in records.iter() {
        for p in [
            r.orbit_id, r.obs_code, r.stage, r.kind, r.detail, r.message, r.name,
        ] {
            unsafe { free_cstring(p) };
        }
        unsafe {
            free_string_array(r.row_ids, r.num_row_ids);
            free_string_array(r.other_row_ids, r.num_other_row_ids);
        }
        if !r.values.is_null() && r.num_values > 0 {
            drop(unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(r.values, r.num_values))
            });
        }
        if !r.reasons.is_null() && r.num_reasons > 0 {
            drop(unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(r.reasons, r.num_reasons))
            });
        }
    }
}

// ── Alternate solutions ─────────────────────────────────────

/// An outcome this build has no code for. Never a valid specific outcome.
pub const EMPYREAN_ALTERNATE_OUTCOME_UNRECOGNIZED: i32 = 0;
/// The candidate's cold-start fit was delivered and is a distinct
/// solution: `result` is populated, `delta_chi2` is set.
pub const EMPYREAN_ALTERNATE_OUTCOME_DELIVERED: i32 = 1;
/// The candidate's fit is the same orbit as one flown before it:
/// `distance2` is set, no fit is carried.
pub const EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION: i32 = 2;
/// The candidate's cold start was refused: `error` and `od_error_code`.
pub const EMPYREAN_ALTERNATE_OUTCOME_REFUSED: i32 = 3;

/// One other solution the initial orbit's window held, flown through the
/// whole arc ([`EmpyreanODObjectResult::alternate_solutions`]).
///
/// Which fields are live depends on `outcome`; the others are poisoned
/// (NaN reals, null pointers, `result` NaN-poisoned as on a failed
/// object), never a plausible zero.
#[repr(C)]
pub struct EmpyreanAlternateSolution {
    /// The candidate's index in the initial-orbit candidate list.
    pub candidate: u64,
    /// `EMPYREAN_ALTERNATE_OUTCOME_*`.
    pub outcome: i32,
    /// Delivered only: this fit's chi-square minus the delivered fit's
    /// (may be +infinity); NaN otherwise.
    pub delta_chi2: f64,
    /// Same-solution only: squared distance to the matched fit in weighted
    /// observation space; NaN otherwise.
    pub distance2: f64,
    /// Delivered only: the candidate's own fit; NaN-poisoned otherwise.
    pub result: EmpyreanODResult,
    /// Refused only: the cold start's error message; null otherwise.
    pub error: *mut c_char,
    /// Refused only: the `EMPYREAN_OD_ERROR_*` code of the refusal;
    /// `EMPYREAN_OD_ERROR_NONE` otherwise.
    pub od_error_code: i32,
}

/// One object's slot in a batch [`empyrean_determine`] result.
///
/// Exactly one of the two payloads is live, selected by `delivered`:
///
/// - `delivered == 1`: `result` is a fully populated
///   [`EmpyreanODResult`], `error` is null and `error_code` is
///   [`EMPYREAN_OD_FAILURE_NONE`].
/// - `delivered == 0`: this object's fit failed. `error` carries the
///   engine's message and `error_code` classifies it
///   (`EMPYREAN_OD_FAILURE_*`). **`result` is NaN-poisoned**: every
///   `f64` is NaN, every pointer null, every count 0, and every
///   enumerated `i32` is `-1` (never a valid code), so a caller that
///   forgets to check `delivered` gets an obviously invalid record
///   rather than a plausible all-zero fit.
///
/// A failed object never aborts the batch; the other objects are still
/// fitted and delivered.
///
/// `object_id` and `error` are owned by the parent table and freed by
/// [`empyrean_determine_results_free`]. Do NOT free them manually.
#[repr(C)]
pub struct EmpyreanODObjectResult {
    /// ADES object identifier (permID / provID / trkSub) this slot's
    /// observations were grouped under. `"unknown"` when the group's
    /// records carried no identifier at all. Never null.
    pub object_id: *mut c_char,
    /// 1 when `result` carries a delivered fit; 0 when the fit failed.
    pub delivered: u8,
    /// The fit. Meaningful only when `delivered == 1`; NaN-poisoned
    /// otherwise (see the type-level note).
    pub result: EmpyreanODResult,
    /// Failure message. Null when `delivered == 1`.
    pub error: *mut c_char,
    /// `EMPYREAN_OD_FAILURE_*` classification of `error`.
    /// [`EMPYREAN_OD_FAILURE_NONE`] when `delivered == 1`.
    pub error_code: i32,
    /// The specific differential-correction error behind an
    /// [`EMPYREAN_OD_FAILURE_OD`] failure (one of the
    /// `EMPYREAN_OD_ERROR_*` codes) delivered beside the failure KIND in
    /// [`error_code`](Self::error_code). [`EMPYREAN_OD_ERROR_NONE`] (0)
    /// when `delivered == 1`, when the failure kind is not
    /// [`EMPYREAN_OD_FAILURE_OD`], or when the OD-bucket failure is a
    /// distribution-side delivery error with no engine `ODError` (the
    /// message still carries the detail).
    pub od_error_code: i32,
    /// The other solutions the initial orbit's window held, flown through
    /// the whole arc: delivered, the same orbit as another, or refused.
    /// Meaningful only when `delivered == 1`. Null with
    /// `num_alternate_solutions == 0` when the window held one solution.
    pub alternate_solutions: *mut EmpyreanAlternateSolution,
    pub num_alternate_solutions: usize,
    /// The typed cause of an initial-orbit failure: meaningful when
    /// `error_code == EMPYREAN_OD_FAILURE_IOD`; `EMPYREAN_IOD_ERROR_NONE`
    /// (and every other slot not-applicable) otherwise. Appended last, so no
    /// earlier field moves.
    pub iod_error: EmpyreanIodError,
    /// The failure's core category and, for the failures that carry fields of
    /// their own, the typed fields. Meaningful when `delivered == 0`; the
    /// not-applicable record otherwise. Appended last.
    pub od_detail: EmpyreanOdErrorDetail,
}

/// Result table of a batch [`empyrean_determine`], one
/// [`EmpyreanODObjectResult`] per ADES object found in the
/// observations, in ascending `object_id` order.
///
/// Ordering is by identifier rather than by input row order so the same
/// observation set produces the same table regardless of how the rows
/// were interleaved, and so a caller can bisect for an object.
///
/// Release with [`empyrean_determine_results_free`], including when
/// `empyrean_determine` returned
/// [`EMPYREAN_DETERMINE_NONE_DELIVERED`], which still populates the
/// table.
#[repr(C)]
pub struct EmpyreanDetermineResults {
    /// Owned array of per-object slots. Null only when
    /// `num_objects == 0`.
    pub objects: *mut EmpyreanODObjectResult,
    pub num_objects: usize,
    /// Initial-orbit keys that matched no observation group. A seed the
    /// caller supplied and the engine could not attach to any object is
    /// reported here rather than dropped: it means the seed's identity
    /// does not match any ADES identifier in the observations. Owned
    /// array of owned C strings.
    pub unmatched_orbit_ids: *mut *mut c_char,
    pub num_unmatched_orbit_ids: usize,
}

/// Result of orbit evaluation (residuals without fitting).
///
/// Same per-observation surface as [`EmpyreanODResult`] (rejection +
/// influence fields are NaN / `NOT_EVALUATED` because evaluate does
/// not run rejection or influence passes), but no fitted orbit or
/// acceptability report.
#[repr(C)]
pub struct EmpyreanEvaluateResult {
    pub observations: *mut EmpyreanObservationResult,
    pub num_observations: usize,
    pub summary: EmpyreanResidualSummary,
    /// What the evaluation warns about, typed: the entry conversion of the
    /// orbit and the check of its thrust record, which an evaluation used to
    /// drop. Owned by the result; null with `num_od_warnings == 0` when none.
    pub od_warnings: *mut EmpyreanODWarning,
    pub num_od_warnings: usize,
    /// One entry per reason a fitted optical row was not debiased, with its
    /// row count. Owned by the result; null with
    /// `num_not_debiased_counts == 0` when every row was debiased.
    pub not_debiased_counts: *mut EmpyreanNotDebiasedCount,
    pub num_not_debiased_counts: usize,
}

/// Output epoch specification (mirrors [`OutputEpoch`]).
///
/// The `mode` field determines which variant is active:
/// `EMPYREAN_OUTPUT_EPOCH_MID_ARC` / `_LAST_OBSERVATION` / `_IOD_EPOCH`
/// ignore `explicit_mjd_tdb`; `_EXPLICIT` reads the field as MJD TDB.
#[repr(C)]
pub struct EmpyreanOutputEpoch {
    pub mode: i32,
    pub explicit_mjd_tdb: f64,
}

/// Origin-policy selector for the OD pipeline (mirrors
/// [`OriginPolicy`]).
///
/// `policy = EMPYREAN_ORIGIN_POLICY_AUTO` ignores `explicit_naif`;
/// `_EXPLICIT` interprets the field as the NAIF body ID of the central
/// body to pin to (e.g. 10 = Sun, 399 = Earth, 4 = Mars-barycenter).
#[repr(C)]
pub struct EmpyreanOriginPolicy {
    pub policy: i32,
    pub explicit_naif: i32,
}

/// IOD ranging tuning (mirrors the IOD section of [`scott::od::ODConfig`]).
///
/// Nested rather than flattened so callers can pass the bundle around
/// as a single value and zero-init pulls the upstream defaults
/// uniformly. Sentinel rule: `0` / `0.0` requests the upstream default;
/// `opposition_gap_days < 0` disables opposition splitting.
#[repr(C)]
pub struct EmpyreanIODConfig {
    pub max_triplet_attempts: u32,
    pub max_triplet_span_days: f64,
    /// `-1.0` disables opposition splitting; `0.0` uses upstream default (90).
    pub opposition_gap_days: f64,
    pub max_iod_arc_days: f64,
    pub curvature_snr_threshold: f64,
    pub max_iod_fractional_sigma_a: f64,
}

/// Auto-escalation policy for [`SolveForParams::Auto`]
/// (mirrors [`scott::od::AutoEscalationPolicy`]). Sentinel: `0` /
/// `0.0` → upstream default.
#[repr(C)]
pub struct EmpyreanAutoEscalationPolicy {
    pub reduced_chi2: f64,
    pub at_ct_ratio: f64,
    pub min_arc_days: f64,
    pub min_n_obs: u32,
}

/// Acceptability thresholds for the post-DC fit-quality checks
/// (mirrors [`scott::od::AcceptabilityThresholds`]). Sentinel: `0.0` →
/// upstream default.
#[repr(C)]
pub struct EmpyreanAcceptabilityThresholds {
    pub reduced_chi2: f64,
    pub rms_arcsec: f64,
    pub at_ct_ratio: f64,
    pub min_arc_days: f64,
    pub fractional_sigma_a: f64,
}

/// Per-station RA/Dec bias-fit configuration (mirrors
/// [`scott::nuisance::BiasKind::StationRADec`]).
///
/// Activated by [`EmpyreanODConfig::fit_station_biases`]. Per-station
/// sigma overrides and `BiasScope` filtering aren't carried across the
/// C ABI yet: every active station uses `sigma_prior_arcsec` and the
/// scope is always [`BiasScope::AllStations`]. Reach for the
/// empyrean-core Rust API when you need finer control.
#[repr(C)]
pub struct EmpyreanStationRADecConfig {
    /// Default 1-sigma prior on the RA / Dec offset (arcsec). Default = 0.3.
    pub sigma_prior_arcsec: f64,
    /// Minimum observations per station for a bias parameter to be
    /// allocated. Stations below this threshold contribute observations
    /// at face value. 0 → upstream default (5).
    pub min_obs_per_station: usize,
}

/// Outlier rejection configuration. Selects among three gates via the
/// [`kind`](Self::kind) discriminator:
///
/// - `kind = EMPYREAN_REJECTION_KIND_ADAPTIVE` (default): mirrors
///   [`scott::rejection::AdaptiveRejectionConfig`]. Reads
///   `chi2_base` / `lambda` / `max_threshold`. Sentinels:
///   `chi2_base = 0.0` → 9.21, `lambda = -1.0` → 1.0,
///   `max_threshold = 0.0` → 100.0. A NaN or negative threshold, and a
///   `lambda` that is NaN or negative other than exactly `-1.0`, is
///   refused by name.
/// - `kind = EMPYREAN_REJECTION_KIND_CMC2003`: mirrors
///   [`scott::rejection::CMC2003Config`]. Reads `chi2_rej` / `chi2_rec`
///   (the upper / lower hysteresis thresholds). Sentinels:
///   `chi2_rej = 0.0` → 8.0, `chi2_rec = 0.0` → 7.0.
/// - `kind = EMPYREAN_REJECTION_KIND_BLUNDER`: the CMC2003 mechanics at
///   blunder scale, carrying no thresholds; the `chi2_*` fields are
///   ignored. The recommended pairing for a heavy-tailed
///   [`EmpyreanNoiseModel`].
///
/// # The `enabled` tri-state
///
/// [`enabled`](Self::enabled) has three states, and the third is not a
/// spelling of either boolean: [`EMPYREAN_REJECTION_ENABLED_DEFAULT`] (0,
/// the zero-initialized value) = **engine default** (no opinion, the
/// engine decides, today running [`kind`](Self::kind));
/// [`EMPYREAN_REJECTION_ENABLED_ON`] (1) = rejection **on**, declared;
/// [`EMPYREAN_REJECTION_ENABLED_OFF`] (2) = rejection **off** (a single
/// fit, no outlier removal). The distinction bites for a non-Gaussian
/// [`EmpyreanNoiseModel`]: such a law with `enabled` left at the engine
/// default is refused; the engine will not silently choose whether to
/// reject for a law whose covariance and calibration reference are derived
/// assuming one answer.
#[repr(C)]
pub struct EmpyreanRejectionConfig {
    /// Tri-state: one of the `EMPYREAN_REJECTION_ENABLED_*` constants.
    /// Zero-init = [`EMPYREAN_REJECTION_ENABLED_DEFAULT`] (engine default).
    /// See the type-level note. A non-Gaussian noise model with this left
    /// at the engine default is refused rather than silently chosen for.
    /// Any other value is refused by name.
    pub enabled: u8,
    /// Gate selector: one of the `EMPYREAN_REJECTION_KIND_*`
    /// constants. Default `0` (Adaptive) keeps existing C callers
    /// working without code changes.
    pub kind: u8,
    pub chi2_base: f64,
    /// `-1.0` selects the upstream default (1.0); `0.0` disables
    /// adaptation; any other negative value, and NaN, is refused by name.
    pub lambda: f64,
    pub max_threshold: f64,
    /// CMC2003 upper threshold (reject when χ² > chi2_rej). 0.0 →
    /// upstream default (8.0). Ignored unless `kind ==
    /// EMPYREAN_REJECTION_KIND_CMC2003`.
    pub chi2_rej: f64,
    /// CMC2003 lower threshold (recover when χ² < chi2_rec). 0.0 →
    /// upstream default (7.0). Must be strictly less than `chi2_rej`
    /// for hysteresis to break cycles. Ignored unless `kind ==
    /// EMPYREAN_REJECTION_KIND_CMC2003`.
    pub chi2_rec: f64,
    /// The removal schedule: one of `EMPYREAN_REJECTION_REQUEST_SCHEDULE_*`.
    /// Zero (zero-init) is the engine's own choice. A schedule other than the
    /// engine's with `enabled = EMPYREAN_REJECTION_ENABLED_OFF` is refused
    /// by name (no rejection runs, so no schedule applies); an unknown value
    /// is refused by name.
    pub schedule: u8,
    /// `1` to read [`max_rejected_rows`](Self::max_rejected_rows) as the cap
    /// on the rows one rejection run may remove; `0` (zero-init) for no cap.
    /// A presence flag, because a cap of zero rows is a value. A cap with
    /// rejection off is refused by name.
    pub has_max_rejected_rows: u8,
    /// The most rows one rejection run may remove, counted row by row. A cap
    /// that stops removal while rows are still over their gate delivers the
    /// fit with the `RejectionCapReached` warning. Read only when
    /// [`has_max_rejected_rows`](Self::has_max_rejected_rows) is `1`.
    pub max_rejected_rows: u64,
}

/// Orbit-determination configuration.
///
/// Drives `empyrean_determine`, `empyrean_evaluate`, and `empyrean_refine`.
/// Mirrors [`scott::od::ODConfig`](scott::od::ODConfig) **structurally**:
/// where scott has a nested config (e.g. `auto_escalation`,
/// `acceptability`), this surface keeps the same nesting via
/// [`EmpyreanAutoEscalationPolicy`], [`EmpyreanAcceptabilityThresholds`],
/// etc., so the C-side caller's mental model matches the upstream Rust
/// type. Sentinel rule for primitive fields: `0` / `0.0` requests the
/// upstream default; only the few fields documented inline (e.g.
/// `opposition_gap_days < 0`, `lambda < 0`) carry their own special
/// values.
///
/// IOD strategy configs (Gauss / Herget / SystematicRanging /
/// Refinement) are not exposed here; those are tens of internal
/// tuning fields that don't translate cleanly. They always run with
/// their upstream defaults; reach for the empyrean-core Rust API when
/// you need to override them.
#[repr(C)]
pub struct EmpyreanODConfig {
    // ── Shared (all OD entry points) ────────────────────────────────
    /// Force-model tier: 0=Approximate, 1=Basic, 2=Standard.
    pub force_model: i32,
    /// Integrator truncation-error tolerance (interpreted by the
    /// active integrator backend; for the default GR15 this is the
    /// relative b₆ truncation tolerance). 0.0 → the distribution GR15
    /// default `EMPYREAN_DEFAULT_GR15_EPSILON` (1e-7).
    pub epsilon: f64,
    /// Threads for batch operations. 0 → all available cores.
    pub num_threads: usize,
    /// Output reference frame: 0=ICRF, 1=EclipticJ2000.
    pub frame: i32,
    /// Observation weighting pipeline configuration. Zero-init =
    /// `enabled = 0` = weighting DISABLED (uniform 1″); the
    /// production default (VFCC2017 + nightly de-weighting at floor-σ
    /// policy) must be requested explicitly. See
    /// [`EmpyreanWeightingConfig`].
    pub weighting: EmpyreanWeightingConfig,
    /// Catalog-bias-correction configuration. Zero-init =
    /// `enabled = 0` = debiasing DISABLED; the production default
    /// (EFCC2020 standard resolution, loaded from the DataManager
    /// default path) must be requested explicitly. See
    /// [`EmpyreanDebiasingConfig`].
    pub debiasing: EmpyreanDebiasingConfig,
    /// Number of `excluded_perturbers` in [`excluded_perturbers_naif`]; 0 = none.
    pub num_excluded_perturbers: usize,
    /// Pointer to `num_excluded_perturbers` NAIF body IDs to exclude
    /// from the perturber set (for self-determination of SB441-N16
    /// bodies). Non-owning: caller must keep the array alive for the
    /// duration of the OD call.
    pub excluded_perturbers_naif: *const i32,
    /// Origin-policy selector. Zero-init = `Auto` (heliocentric → geo-
    /// centric Earth cascade). See [`EmpyreanOriginPolicy`].
    pub origin: EmpyreanOriginPolicy,

    // ── IOD (determine only) ────────────────────────────────────────
    pub iod: EmpyreanIODConfig,

    // ── Differential correction ─────────────────────────────────────
    pub output_epoch: EmpyreanOutputEpoch,
    /// Maximum DC iterations. 0 → upstream default (100).
    pub max_iterations: u32,
    /// DC convergence tolerance on the quadratic form Δx^T N Δx of the
    /// **undamped Gauss-Newton step**, under the prior-augmented normal
    /// matrix. `0.0` → the engine's default (1e-10, the statistical 1e-5 of
    /// a fit's own σ polished to the noise floor, so that where a fit ends
    /// does not depend on where it started).
    ///
    /// The test is deliberately on the undamped step: a μ-shrunken step
    /// says nothing about stationarity. So this bounds
    /// [`EmpyreanODResult::gn_step_qnorm`], **not**
    /// [`EmpyreanODResult::update_norm`], which is the damped accepted
    /// step and is not comparable to this value in either direction.
    ///
    /// Since N = Σ⁻¹, √(Δx^T N Δx) is the remaining step measured in the
    /// fit's own formal σ; the 1e-10 default asks for 1e-5 σ.
    pub convergence_tol: f64,
    /// Allow the outward-expansion pipeline to truncate a sub-arc it
    /// cannot fit as one piece. Tri-state: `-1` (or any negative) =
    /// engine default (allowed), `1` = allowed, `0` = **forbidden**.
    ///
    /// Forbidding truncation makes an arc that spans a dynamical
    /// discontinuity FAIL loudly instead of delivering a fit of the
    /// reconcilable sub-arc with the rest tagged
    /// `EMPYREAN_REJECTION_OUTSIDE_ARC`. Two interactions matter before
    /// relying on `0`: per-observation rejection is orthogonal and still
    /// runs (set `rejection.enabled = 0` as well to fit the whole arc or
    /// fail), and under `EMPYREAN_ORIGIN_POLICY_AUTO` the refusal is a
    /// cascade trigger rather than a final answer: pin the origin with
    /// `EMPYREAN_ORIGIN_POLICY_EXPLICIT` to get a pure loud failure.
    pub allow_arc_truncation: i8,
    /// Master switch for the co-orbital IOD lane. Tri-state: `-1` (or any
    /// negative) = engine default (enabled), `1` = enabled, `0` = forced
    /// off (the historical cascade).
    ///
    /// Enabling it does not route ordinary objects through the lane: it
    /// still fires only when every co-orbitality gate passes. The lane's
    /// detection parameters are not exposed here; reach for the
    /// empyrean-core Rust API to tune them.
    pub coorbital_enabled: i8,
    /// Solve-for parameter set (`EMPYREAN_SOLVE_FOR_*`). Default = Auto.
    pub solve_for: i32,
    pub auto_escalation: EmpyreanAutoEscalationPolicy,
    pub acceptability: EmpyreanAcceptabilityThresholds,
    /// Schur-eliminate per-station RA/Dec biases. 1 = enable, 0 = off (default).
    pub fit_station_biases: u8,
    /// Per-station RA/Dec bias config. Honored only when
    /// [`fit_station_biases`] is non-zero.
    pub station_radec: EmpyreanStationRADecConfig,
    /// Retired: span-grouped Jacobian reuse no longer exists. Must be 0
    /// (the default); a nonzero value is refused by the fit.
    pub use_span_grouping: u8,

    // ── Rejection ──────────────────────────────────────────────────
    pub rejection: EmpyreanRejectionConfig,
    /// Auto-select force-model tier from IOD elements. 0 = off (default).
    pub auto_force_model: u8,
    /// Output coordinate representation for the fitted orbit + covariance
    /// (`EMPYREAN_REPRESENTATION_*`). Default = Cartesian.
    pub output_representation: i32,

    // ── Wide fitting surface (v0.9.0) ───────────────────────────────
    /// Per-axis solve-for flags, read ONLY when
    /// [`solve_for`](EmpyreanODConfig::solve_for) is
    /// [`EMPYREAN_SOLVE_FOR_EXPLICIT`]. The three coarse `solve_for` codes
    /// ignore this field.
    pub solve_for_flags: EmpyreanSolveFor,
    /// Permit solving a thrust Δv segment whose burn window is not
    /// bracketed by observations (degenerate with the state; the Gates
    /// prior then carries it). 0 = refuse loudly (default).
    pub allow_unbracketed_maneuvers: u8,
    /// 1 to run the post-OD photometric fit; 0 = off (default). When 0,
    /// [`photometry`](EmpyreanODConfig::photometry) is ignored.
    pub has_photometry: u8,
    /// Post-OD photometric-fit configuration. Honored only when
    /// [`has_photometry`](EmpyreanODConfig::has_photometry) is non-zero.
    pub photometry: EmpyreanPhotometryConfig,

    // ── Uncertainty method (0.11.0) ───────────────────────────────
    /// Uncertainty method for the fitted covariance: the same flat tag +
    /// per-variant parameter carrier the propagation config uses
    /// ([`EmpyreanUncertaintyMethod`](crate::propagate::EmpyreanUncertaintyMethod)).
    /// A zero-initialized struct selects
    /// [`EMPYREAN_UNCERTAINTY_FIRST`](crate::propagate::EMPYREAN_UNCERTAINTY_FIRST),
    /// the historical behaviour, so
    /// `memset(0)` is byte-identical to a pre-0.11.0 caller. The OD fit is
    /// first-order by construction: `FIRST` is delivered and `AUTO`
    /// resolves to first order (reported on
    /// [`EmpyreanODResult::resolved_method`] and, for `AUTO`, on
    /// [`warnings`](EmpyreanODResult::warnings)). Every other method is
    /// refused by name (`EMPYREAN_OD_FAILURE_OD`, the message naming the
    /// method and entry point) rather than silently downgraded.
    pub uncertainty_method: EmpyreanUncertaintyMethod,

    /// The three acceptability gates on how much of the arc a fit kept
    /// (see [`EmpyreanSelectionGates`]). Appended after the other fields so
    /// no earlier offset moves; all zero reads the engine's own gates.
    pub selection_gates: EmpyreanSelectionGates,

    /// Form the expansion index of the row a fit delivers at a date outside its
    /// data hull. 0 (the default) forms it only under `Auto`; 1 forms it
    /// whenever the fit flies that row, at the cost of one extra second-order
    /// propagation of the orbit. A date inside the hull is solved there and
    /// flies nothing, so the switch does nothing there. Off, the row reads
    /// `EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED`. The switch never
    /// changes a delivered value. Appended last so no earlier offset moves.
    pub assess_expansion_validity: u8,

    /// What the variances a seed orbit declares mean to a determination:
    /// `EMPYREAN_SEED_PRIOR_STARTING_POINT` (0, the default) reads nothing the
    /// seed declares as a prior; `EMPYREAN_SEED_PRIOR_PARAMETERS` (1) reads
    /// every variance the seed's joint declares on a solved or considered
    /// non-state axis as that axis's prior. A determination setting: with no
    /// seed, when no solved or considered axis declares a variance, and on a
    /// refine, it is refused by name (`EMPYREAN_OD_ERROR_SEED_PRIOR_*`). Any
    /// other value is refused by name. Appended last so no earlier offset
    /// moves.
    pub seed_prior: u8,
}

/// `seed_prior`: nothing the seed declares is read as a prior (the default).
pub const EMPYREAN_SEED_PRIOR_STARTING_POINT: u8 = 0;
/// `seed_prior`: the variances the seed declares on a solved or considered
/// non-state axis are that axis's prior.
pub const EMPYREAN_SEED_PRIOR_PARAMETERS: u8 = 1;

/// The acceptability gates on how much of the arc a fit kept. Each field is
/// read only when positive; `0.0` keeps the engine's value (a gate cannot be
/// set to exactly zero, which is a gate that never fires).
#[repr(C)]
pub struct EmpyreanSelectionGates {
    /// The smallest fraction of the observations a fit may keep and still
    /// be acceptable. The engine's value is 0.5.
    pub min_selected_fraction: f64,
    /// The smallest fraction of the arc's span the kept observations must
    /// cover. The engine's value is 0.8.
    pub min_selected_arc_fraction: f64,
    /// The longest stretch (days) between the last kept observation and the
    /// end of the arc that an acceptable fit may leave. The engine's value
    /// is 30.
    pub max_trailing_gap_days: f64,
}

// ── Helpers ─────────────────────────────────────────────────

fn cstr_optional(p: *mut c_char, field: &str) -> Result<Option<String>, String> {
    if p.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in {field}: {e}"))?;
    Ok((!s.is_empty()).then(|| s.to_string()))
}

/// Convert C `EmpyreanObservation` array to scott's `OpticalObservation`s.
///
/// Populates the full ADES surface: perm_id / prov_id / trk_sub /
/// mode / sys / ctr / pos1-3 / rms_corr / rms_time / prec_time / mag /
/// rms_mag / band / ast_cat round-trip on top of the core astrometry.
pub(crate) fn c_observations_to_optical(
    obs_slice: &[EmpyreanObservation],
) -> Result<Vec<ADESObservations>, String> {
    let mut out = Vec::with_capacity(obs_slice.len());
    for obs in obs_slice {
        if obs.obs_time.is_null() {
            return Err("null obs_time pointer in observation".to_string());
        }
        let obs_time = unsafe { CStr::from_ptr(obs.obs_time) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in obs_time: {e}"))?
            .to_string();

        // Decode the full 4-byte field up to the first NUL (a 4-character
        // code fills all four bytes and carries no terminator). Reading a
        // fixed 3-byte prefix would clip a 4-character MPC code to a
        // different observatory.
        let nul = obs.obs_code.iter().position(|&b| b == 0).unwrap_or(4);
        let stn = std::str::from_utf8(&obs.obs_code[..nul])
            .unwrap_or("")
            .trim_end()
            .to_string();

        let mut o = ADESObservations::default();
        o.perm_id = cstr_optional(obs.perm_id, "perm_id")?;
        o.prov_id = cstr_optional(obs.prov_id, "prov_id")?;
        o.trk_sub = cstr_optional(obs.trk_sub, "trk_sub")?;
        o.obs_id = cstr_optional(obs.obs_id, "obs_id")?;
        o.obs_sub_id = cstr_optional(obs.obs_sub_id, "obs_sub_id")?;
        o.trk_id = cstr_optional(obs.trk_id, "trk_id")?;
        o.mode = cstr_optional(obs.mode, "mode")?;
        o.stn = stn;
        o.prog = cstr_optional(obs.prog, "prog")?;
        o.sys = cstr_optional(obs.sys, "sys")?;
        o.ctr = (!obs.ctr.is_nan()).then_some(obs.ctr);
        o.pos1 = (!obs.pos1.is_nan()).then_some(obs.pos1);
        o.pos2 = (!obs.pos2.is_nan()).then_some(obs.pos2);
        o.pos3 = (!obs.pos3.is_nan()).then_some(obs.pos3);
        o.obs_time = obs_time;
        o.ra = obs.ra_deg;
        o.dec = obs.dec_deg;
        o.rms_ra = (!obs.rms_ra_arcsec.is_nan()).then_some(obs.rms_ra_arcsec);
        o.rms_dec = (!obs.rms_dec_arcsec.is_nan()).then_some(obs.rms_dec_arcsec);
        o.rms_corr = (!obs.rms_corr.is_nan()).then_some(obs.rms_corr);
        o.rms_time = (!obs.rms_time_s.is_nan()).then_some(obs.rms_time_s);
        o.prec_time = (!obs.prec_time_microday.is_nan()).then_some(obs.prec_time_microday);
        o.ast_cat = cstr_optional(obs.ast_cat, "ast_cat")?;
        o.mag = (!obs.mag.is_nan()).then_some(obs.mag);
        o.rms_mag = (!obs.rms_mag.is_nan()).then_some(obs.rms_mag);
        o.band = cstr_optional(obs.band, "band")?;
        o.phot_cat = cstr_optional(obs.phot_cat, "phot_cat")?;
        o.phot_ap = (!obs.phot_ap.is_nan()).then_some(obs.phot_ap);
        o.log_snr = (!obs.log_snr.is_nan()).then_some(obs.log_snr);
        o.seeing = (!obs.seeing.is_nan()).then_some(obs.seeing);
        o.exp = (!obs.exp.is_nan()).then_some(obs.exp);
        o.rms_fit = (!obs.rms_fit.is_nan()).then_some(obs.rms_fit);
        o.n_stars = if obs.n_stars >= 0 {
            Some(obs.n_stars as u32)
        } else {
            None
        };
        o.notes = cstr_optional(obs.notes, "notes")?;
        o.remarks = cstr_optional(obs.remarks, "remarks")?;
        o.trk_mpc = cstr_optional(obs.trk_mpc, "trk_mpc")?;
        o.prec_ra = (!obs.prec_ra.is_nan()).then_some(obs.prec_ra);
        o.prec_dec = (!obs.prec_dec.is_nan()).then_some(obs.prec_dec);
        o.unc_time = (!obs.unc_time.is_nan()).then_some(obs.unc_time);
        o.reference = cstr_optional(obs.reference, "reference")?;
        o.disc = cstr_optional(obs.disc, "disc")?;
        o.sub_frm = cstr_optional(obs.sub_frm, "sub_frm")?;
        o.sub_fmt = cstr_optional(obs.sub_fmt, "sub_fmt")?;
        o.deprecated = cstr_optional(obs.deprecated, "deprecated")?;
        out.push(o);
    }
    Ok(out)
}

/// Convert a C `EmpyreanRadarObservation` array to scott's
/// `RadarObservation`s.
///
/// Carries the radar surface through ADES-native, with no unit conversion:
/// the delay value stays in seconds, `rms_delay_microseconds` in
/// microseconds, Doppler in Hz, `frq_mhz` in MHz. The single SI
/// normalisation happens downstream in scott's `Observation::from_radar`.
/// The `com` tri-state `i8` maps back to `Option<bool>` (`1` → `Some(true)`,
/// `0` → `Some(false)`, `-1` → `None`, any other value refused by name),
/// preserving the ADES "absent means apply the center-of-mass default
/// downstream" contract.
/// The radar rows of a C call as engine rows: `null` with 0 is none, `null`
/// with a count is refused by name, and each row is decoded as `determine`
/// decodes it.
pub(crate) fn radar_rows_from_c(
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
) -> Result<Vec<RadarObservation>, String> {
    if num_radar == 0 {
        return Ok(Vec::new());
    }
    if radar.is_null() {
        return Err("radar pointer is null but num_radar > 0".to_string());
    }
    c_radar_to_scott(unsafe { std::slice::from_raw_parts(radar, num_radar) })
}

/// Radar fixes range and range rate, not the plane of the sky, so radar rows
/// with no optical row cannot start a fit: refused by name.
pub(crate) fn refuse_radar_without_optical(n_optical: usize, n_radar: usize) -> Result<(), String> {
    if n_optical == 0 && n_radar > 0 {
        return Err(format!(
            "{n_radar} radar row(s) and no optical row is refused: radar fixes range and range \
             rate, not the plane of the sky, so it cannot stand without optical rows"
        ));
    }
    Ok(())
}

/// Refuse a radar row whose object is not the orbit's. A single-orbit call
/// takes every row it is given, so a row of another object would be fitted to
/// this orbit without a word; the orbit and the row each name their object, and
/// when both do, they must agree. An orbit that names none takes the rows as given.
pub(crate) fn refuse_foreign_radar(
    orbit: &EmpyreanOrbit,
    radar: &[RadarObservation],
) -> Result<(), String> {
    if orbit.object_id.is_null() {
        return Ok(());
    }
    let own = unsafe { CStr::from_ptr(orbit.object_id) }.to_string_lossy();
    if own.is_empty() {
        return Ok(());
    }
    for (i, r) in radar.iter().enumerate() {
        if let Some(theirs) = r.object_id()
            && theirs != own
        {
            return Err(format!(
                "radar row {i} is of object {theirs:?}, and the orbit is {own:?}: a refine or an \
                 evaluate takes the radar rows of the orbit's own object only"
            ));
        }
    }
    Ok(())
}

fn c_radar_to_scott(slice: &[EmpyreanRadarObservation]) -> Result<Vec<RadarObservation>, String> {
    let mut out = Vec::with_capacity(slice.len());
    for (i, r) in slice.iter().enumerate() {
        if r.obs_time.is_null() {
            return Err("null obs_time pointer in radar observation".to_string());
        }
        let obs_time = unsafe { CStr::from_ptr(r.obs_time) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in radar obs_time: {e}"))?
            .to_string();

        // Decode the full 4-byte station fields up to the first NUL (a
        // 4-character code fills all four bytes and carries no terminator);
        // a fixed 3-byte prefix would clip to a different station.
        let trx_nul = r.trx.iter().position(|&b| b == 0).unwrap_or(4);
        let trx = std::str::from_utf8(&r.trx[..trx_nul])
            .unwrap_or("")
            .trim_end()
            .to_string();
        let rcv_nul = r.rcv.iter().position(|&b| b == 0).unwrap_or(4);
        let rcv = std::str::from_utf8(&r.rcv[..rcv_nul])
            .unwrap_or("")
            .trim_end()
            .to_string();

        let measurement = match r.kind {
            EMPYREAN_RADAR_KIND_DELAY => RadarMeasurement::Delay {
                delay_seconds: r.delay_seconds,
                rms_delay_microseconds: r.rms_delay_microseconds,
            },
            EMPYREAN_RADAR_KIND_DOPPLER => RadarMeasurement::Doppler {
                doppler_hz: r.doppler_hz,
                rms_doppler_hz: r.rms_doppler_hz,
            },
            other => {
                return Err(format!(
                    "unsupported radar kind = {other} (expected EMPYREAN_RADAR_KIND_DELAY = {EMPYREAN_RADAR_KIND_DELAY} or EMPYREAN_RADAR_KIND_DOPPLER = {EMPYREAN_RADAR_KIND_DOPPLER})"
                ));
            }
        };

        // Tri-state: -1 absent, 0 false, 1 true. Any other value is a
        // caller mistake, refused by name rather than read as "absent".
        let com = match r.com {
            1 => Some(true),
            0 => Some(false),
            -1 => None,
            other => {
                return Err(format!(
                    "radar observation {i}: com = {other} (expected -1 absent, 0 false or 1 true)"
                ));
            }
        };

        out.push(RadarObservation {
            perm_id: cstr_optional(r.perm_id, "radar perm_id")?,
            prov_id: cstr_optional(r.prov_id, "radar prov_id")?,
            trk_sub: cstr_optional(r.trk_sub, "radar trk_sub")?,
            trx,
            rcv,
            obs_time,
            measurement,
            frq_mhz: r.frq_mhz,
            com,
            log_snr: (!r.log_snr.is_nan()).then_some(r.log_snr),
            remarks: cstr_optional(r.remarks, "radar remarks")?,
        });
    }
    Ok(out)
}

/// Marshal a scott `RadarObservation` into the C-ABI
/// [`EmpyreanRadarObservation`], the inverse of [`c_radar_to_scott`].
///
/// Packs the record ADES-native, performing **NO** unit conversion: the
/// delay value stays in seconds, its σ in microseconds, Doppler in Hz, and
/// frequency in MHz; SI normalisation happens downstream in scott's
/// `Observation::from_radar`. The ADES `RadarValue` choice is honoured by
/// emitting the live value pair and NaN-ing the inactive one, with `kind`
/// carrying the discriminator. `com` is emitted as the tri-state i8
/// (`None` → `-1`, never `0`). String fields are heap-allocated C strings
/// (null when absent); the returned struct owns them and must be released
/// with [`empyrean_radar_observations_free`]. No field is dropped or zeroed.
///
/// Shared by [`empyrean_read_ades`] (ADES-file radar) and
/// [`empyrean_query_radar`](crate::query::empyrean_query_radar) (JPL
/// `sb_radar` live radar) so both emit byte-identical layouts.
pub(crate) fn scott_radar_to_c(r: &RadarObservation) -> EmpyreanRadarObservation {
    // Fill the full 4-byte station fields, NUL-padded (the engine's station
    // codes are 3 bytes today, but the field admits four).
    let mut trx = [0u8; 4];
    for (j, b) in r.trx.as_bytes().iter().take(4).enumerate() {
        trx[j] = *b;
    }
    let mut rcv = [0u8; 4];
    for (j, b) in r.rcv.as_bytes().iter().take(4).enumerate() {
        rcv[j] = *b;
    }

    // The ADES RadarValue choice: emit the live pair, NaN the other.
    let (kind, delay_seconds, rms_delay_microseconds, doppler_hz, rms_doppler_hz) =
        match r.measurement {
            RadarMeasurement::Delay {
                delay_seconds,
                rms_delay_microseconds,
            } => (
                EMPYREAN_RADAR_KIND_DELAY,
                delay_seconds,
                rms_delay_microseconds,
                f64::NAN,
                f64::NAN,
            ),
            RadarMeasurement::Doppler {
                doppler_hz,
                rms_doppler_hz,
            } => (
                EMPYREAN_RADAR_KIND_DOPPLER,
                f64::NAN,
                f64::NAN,
                doppler_hz,
                rms_doppler_hz,
            ),
        };

    fn opt_cstr(s: Option<&String>) -> *mut c_char {
        match s {
            Some(v) if !v.is_empty() => CString::new(v.as_str())
                .unwrap_or_else(|_| CString::new("").unwrap())
                .into_raw(),
            _ => std::ptr::null_mut(),
        }
    }

    EmpyreanRadarObservation {
        perm_id: opt_cstr(r.perm_id.as_ref()),
        prov_id: opt_cstr(r.prov_id.as_ref()),
        trk_sub: opt_cstr(r.trk_sub.as_ref()),
        trx,
        rcv,
        obs_time: CString::new(r.obs_time.as_str())
            .unwrap_or_else(|_| CString::new("").unwrap())
            .into_raw(),
        kind,
        delay_seconds,
        rms_delay_microseconds,
        doppler_hz,
        rms_doppler_hz,
        frq_mhz: r.frq_mhz,
        com: match r.com {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        },
        log_snr: r.log_snr.unwrap_or(f64::NAN),
        remarks: opt_cstr(r.remarks.as_ref()),
    }
}

/// Heap-allocate a NUL-terminated C string. Empty input returns null.
/// Test-only alias so sibling modules can build owned C strings for
/// fixture rows without duplicating the allocator.
#[cfg(test)]
pub(crate) fn alloc_cstring_for_test(s: &str) -> *mut c_char {
    alloc_cstring(s)
}

fn alloc_cstring(s: &str) -> *mut c_char {
    if s.is_empty() {
        return std::ptr::null_mut();
    }
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free a `*mut c_char` previously returned by [`alloc_cstring`].
unsafe fn free_cstring(p: *mut c_char) {
    if !p.is_null() {
        unsafe {
            drop(CString::from_raw(p));
        }
    }
}

/// Map a per-observation rejection reason onto its stable C code.
///
/// Takes a reference: [`RejectionReason::ObserverConstructionFailed`]
/// carries a `String`, so the enum is no longer `Copy`.
fn rejection_reason_to_c(reason: &RejectionReason) -> i32 {
    match reason {
        RejectionReason::Accepted => EMPYREAN_REJECTION_ACCEPTED,
        RejectionReason::ChiSquared => EMPYREAN_REJECTION_CHI_SQUARED,
        RejectionReason::SigmaClip => EMPYREAN_REJECTION_SIGMA_CLIP,
        RejectionReason::AdaptiveInformationAware => EMPYREAN_REJECTION_ADAPTIVE,
        RejectionReason::UnsupportedObservatory => EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY,
        RejectionReason::CMC2003 => EMPYREAN_REJECTION_CMC2003,
        RejectionReason::Blunder => EMPYREAN_REJECTION_BLUNDER,
        RejectionReason::DeprecatedObservation => EMPYREAN_REJECTION_DEPRECATED_OBSERVATION,
        RejectionReason::RadarObservationsUnsupported => EMPYREAN_REJECTION_RADAR_UNSUPPORTED,
        RejectionReason::OccultationObservationsUnsupported => {
            EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED
        }
        RejectionReason::OutsideArc => EMPYREAN_REJECTION_OUTSIDE_ARC,
        RejectionReason::SpacecraftKernelMissing => EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING,
        RejectionReason::PerObservationSiteRequired => {
            EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED
        }
        RejectionReason::ObserverConstructionFailed(_) => {
            EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED
        }
        RejectionReason::NeverAbsorbed => EMPYREAN_REJECTION_NEVER_ABSORBED,
        RejectionReason::RejectionNotRun => EMPYREAN_REJECTION_NOT_EVALUATED,
        // Forward references: these two variants ship with the scott
        // observation-guard branch. The codes are already reserved and
        // published, so the mapping is written now and compiles the
        // moment the engine grows them; deleting it would silently
        // re-open the "48 of 48 used" hole they exist to close.
        RejectionReason::NonFiniteChi2 => EMPYREAN_REJECTION_NON_FINITE_CHI2,
        RejectionReason::MissingJacobian => EMPYREAN_REJECTION_MISSING_JACOBIAN,
    }
}

/// Map scott's per-obs result vector into a heap-allocated C array.
///
/// Each entry's `obs_id` and `ast_cat` strings are heap-allocated and
/// owned by the array. The caller frees them with the matching
/// [`empyrean_od_result_free`] / [`empyrean_evaluate_result_free`].
/// Marshal scott's per-observation records into the owned C array.
///
/// `object_id` is the ADES grouping key every row belongs to: `Some` on
/// the batch determine path (so a flattened multi-object residual table
/// stays attributable), `None` on the single-object evaluate / refine
/// paths, where it is written as a null pointer.
pub(crate) fn observation_results_to_c(
    observations: &[ObservationResult],
    object_id: Option<&str>,
) -> (*mut EmpyreanObservationResult, usize) {
    let n = observations.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<EmpyreanObservationResult>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanObservationResult>());
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservationResult;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, obs) in observations.iter().enumerate() {
        // Full 4-byte obs code, NUL-padded (engine codes are 3 bytes today,
        // but the field admits four; never clip to a 3-byte prefix).
        let mut code = [0u8; 4];
        let bytes = obs.obs_code.as_bytes();
        let take = bytes.len().min(4);
        code[..take].copy_from_slice(&bytes[..take]);

        // residual.values is arcseconds: [Δα·cosδ, Δδ].
        let res_vals = obs.residual.values;
        let res_cov = obs.residual.covariance;
        let (cov_ra, cov_dec, cov_corr) = match res_cov {
            Some(m) => {
                let s_ra = m[0][0];
                let s_dec = m[1][1];
                let off = m[0][1];
                let denom = (s_ra * s_dec).sqrt();
                let corr = if denom > 0.0 && denom.is_finite() {
                    off / denom
                } else {
                    f64::NAN
                };
                (s_ra, s_dec, corr)
            }
            None => (f64::NAN, f64::NAN, f64::NAN),
        };

        let (obs_time_mjd, time_scale) = match obs.obs_time {
            ObservationEpoch::UTC(e) => (e.mjd_utc(), EmpyreanTimeScale::UTC),
            ObservationEpoch::UT(e) => (e.mjd_ut(), EmpyreanTimeScale::UT),
        };

        // Rejection decision (None on the evaluate path).
        let (rej_reason, rej_crit, rej_thr, rej_eff, rej_loss) = match &obs.rejection {
            Some(d) => (
                rejection_reason_to_c(&d.reason),
                d.criterion_value,
                d.threshold,
                d.effective_threshold.unwrap_or(f64::NAN),
                d.information_loss.unwrap_or(f64::NAN),
            ),
            None => (
                EMPYREAN_REJECTION_NOT_EVALUATED,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ),
        };

        // Influence diagnostics (None on evaluate path).
        let (cooks, lev, frac_info, info_loss) = match &obs.influence {
            Some(inf) => (
                inf.cooks_distance.unwrap_or(f64::NAN),
                inf.leverage,
                inf.fractional_information,
                inf.information_loss,
            ),
            None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        };

        // Along/cross-track decomposition (None when no sky-motion rates).
        let (at, ct, at_err, ct_err, pa, at_ct_cov) = match &obs.along_cross_track {
            Some(act) => (
                act.along_track,
                act.cross_track,
                act.along_track_error,
                act.cross_track_error,
                act.position_angle,
                act.covariance.map(|c| c[0][1]).unwrap_or(f64::NAN),
            ),
            None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        };

        // Radar residual (delay/Doppler): None for optical rows.
        let (has_radar, radar_kind, radar_residual, radar_chi2, radar_dof, radar_prob, radar_var) =
            match &obs.radar {
                Some(r) => (
                    1u8,
                    match r {
                        RadarResidual::Delay(_) => EMPYREAN_RADAR_KIND_DELAY,
                        RadarResidual::Doppler(_) => EMPYREAN_RADAR_KIND_DOPPLER,
                    },
                    r.value(),
                    r.chi2(),
                    r.dof() as u32,
                    r.probability(),
                    r.variance().unwrap_or(f64::NAN),
                ),
                None => (0u8, 0u8, f64::NAN, f64::NAN, 0u32, f64::NAN, f64::NAN),
            };

        // Observation noise model: the law this row was fitted under.
        let (nm_tag, nm_nu) = noise_model_to_c(&obs.noise_model);

        let entry = EmpyreanObservationResult {
            obs_id: alloc_cstring(&obs.obs_id),
            object_id: match object_id {
                Some(id) => alloc_cstring(id),
                None => std::ptr::null_mut(),
            },
            obs_code: code,
            ast_cat: alloc_cstring(obs.ast_cat.as_deref().unwrap_or("")),
            epoch_mjd_tdb: obs.epoch.mjd_tdb(),
            ra_residual_arcsec: res_vals[0],
            dec_residual_arcsec: res_vals[1],
            chi2: obs.residual.chi2,
            dof: obs.residual.dof as u32,
            probability: obs.residual.probability,
            selected: if obs.selected { 1 } else { 0 },
            residual_cov_ra: cov_ra,
            residual_cov_dec: cov_dec,
            residual_cov_corr: cov_corr,
            rejection_reason: rej_reason,
            rejection_criterion: rej_crit,
            rejection_threshold: rej_thr,
            rejection_effective_threshold: rej_eff,
            rejection_information_loss: rej_loss,
            cooks_distance: cooks,
            leverage: lev,
            fractional_information: frac_info,
            along_track_arcsec: at,
            cross_track_arcsec: ct,
            along_track_error_arcsec: at_err,
            cross_track_error_arcsec: ct_err,
            track_position_angle_deg: pa,
            influence_information_loss: info_loss,
            along_cross_covariance_arcsec2: at_ct_cov,
            radar_residual,
            radar_chi2,
            radar_probability: radar_prob,
            radar_variance: radar_var,
            radar_dof,
            has_radar,
            radar_kind,
            noise_model: nm_tag,
            noise_model_nu: nm_nu,
            robust_weight: obs.robust_weight,
            sigma_ra_used_arcsec: obs.sigma_ra_used_arcsec,
            sigma_dec_used_arcsec: obs.sigma_dec_used_arcsec,
            sigma_eff_ra_arcsec: obs.sigma_eff_ra_arcsec,
            sigma_eff_dec_arcsec: obs.sigma_eff_dec_arcsec,
            sigma_source: sigma_source_to_c(&obs.sigma_source),
            sigma_scale_applied: obs.sigma_scale_applied,
            type_reading: type_reading_to_c(obs.modifications.type_reading.as_ref()),
            radar_minimal_detectable_bias: obs.radar_minimal_detectable_bias.unwrap_or(f64::NAN),
            radar_set_statistic: obs.radar_set_statistic.unwrap_or(f64::NAN),
            not_debiased: not_debiased_to_c(obs.modifications.not_debiased.as_ref()),
            rms_time_s: obs
                .timing
                .as_ref()
                .and_then(|t| t.rms_time_s)
                .unwrap_or(f64::NAN),
            stamp_resolution_s: obs
                .timing
                .as_ref()
                .and_then(|t| t.stamp_resolution_s)
                .unwrap_or(f64::NAN),
            sigma_ra_pre_timing_arcsec: obs.sigma_ra_pre_timing_arcsec,
            sigma_dec_pre_timing_arcsec: obs.sigma_dec_pre_timing_arcsec,
            sigma_radar_pre_timing: obs.sigma_radar_pre_timing.unwrap_or(f64::NAN),
            obs_time_mjd,
            time_scale: time_scale as i32,
        };
        unsafe {
            ptr.add(i).write(entry);
        }
    }
    (ptr, n)
}

/// Free per-entry heap allocations and the array backing.
///
/// Used by both [`empyrean_od_result_free`] and
/// [`empyrean_evaluate_result_free`].
unsafe fn free_observation_results(ptr: *mut EmpyreanObservationResult, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    for i in 0..n {
        let entry = unsafe { &mut *ptr.add(i) };
        unsafe {
            free_cstring(entry.obs_id);
            free_cstring(entry.object_id);
            free_cstring(entry.ast_cat);
        }
        entry.obs_id = std::ptr::null_mut();
        entry.object_id = std::ptr::null_mut();
        entry.ast_cat = std::ptr::null_mut();
    }
    let layout = std::alloc::Layout::array::<EmpyreanObservationResult>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanObservationResult>());
    unsafe {
        std::alloc::dealloc(ptr as *mut u8, layout);
    }
}

pub(crate) fn summary_to_c(summary: &ObservationResidualSummary) -> EmpyreanResidualSummary {
    EmpyreanResidualSummary {
        num_obs: summary.num_obs,
        num_selected: summary.num_selected,
        num_rejected: summary.num_rejected,
        n_eff: summary.n_eff,
        expected_median_d2: summary.expected_median_d2,
        expected_tail: summary.expected_tail,
        chi2: summary.chi2,
        dof: summary.dof,
        reduced_chi2: summary.reduced_chi2,
        rms_ra_arcsec: summary.rms_ra,
        rms_dec_arcsec: summary.rms_dec,
        rms_combined_arcsec: summary.rms_combined,
        weighted_rms_ra: summary.weighted_rms_ra,
        weighted_rms_dec: summary.weighted_rms_dec,
        weighted_rms_combined: summary.weighted_rms_combined,
        mean_ra_arcsec: summary.mean_ra,
        mean_dec_arcsec: summary.mean_dec,
        std_ra_arcsec: summary.std_ra,
        std_dec_arcsec: summary.std_dec,
        rms_along_track_arcsec: summary.rms_along_track,
        rms_cross_track_arcsec: summary.rms_cross_track,
        optical_chi2: summary.optical_chi2,
        optical_dof: summary.optical_dof,
        optical_effective_dof: summary.optical_effective_dof.unwrap_or(f64::NAN),
        optical_reduced_chi2: summary.optical_reduced_chi2,
        optical_noise_dof: summary.optical_noise_dof.unwrap_or(f64::NAN),
        optical_noise_reduced_chi2: summary.optical_noise_reduced_chi2.unwrap_or(f64::NAN),
        radar_chi2: summary.radar_chi2,
        num_radar_selected: summary.num_radar_selected,
        num_radar_rejected: summary.num_radar_rejected,
        radar_effective_dof: summary.radar_effective_dof.unwrap_or(f64::NAN),
    }
}

/// Map scott's `Vec<StationBias>` into a heap-allocated C array.
///
/// Returns `(null, 0)` when `biases` is None or empty. The caller frees
/// the array (and the per-row `obs_code` strings) via
/// [`free_station_biases`].
pub(crate) fn station_biases_to_c(
    biases: &Option<Vec<empyrean_core::determination::StationBias>>,
) -> (*mut EmpyreanStationBias, usize) {
    let Some(list) = biases else {
        return (std::ptr::null_mut(), 0);
    };
    let n = list.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<EmpyreanStationBias>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanStationBias>());
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanStationBias;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, b) in list.iter().enumerate() {
        let (has_timing, bias_t, sigma_t) = match (b.bias_timing_sec, b.sigma_timing_sec) {
            (Some(bt), Some(st)) => (1u8, bt, st),
            _ => (0u8, f64::NAN, f64::NAN),
        };
        let entry = EmpyreanStationBias {
            obs_code: alloc_cstring(&b.obs_code),
            n_obs: b.n_obs,
            bias_ra_arcsec: b.bias_ra_arcsec,
            sigma_ra_arcsec: b.sigma_ra_arcsec,
            bias_dec_arcsec: b.bias_dec_arcsec,
            sigma_dec_arcsec: b.sigma_dec_arcsec,
            has_timing,
            bias_timing_sec: bias_t,
            sigma_timing_sec: sigma_t,
            significance: b.significance,
        };
        unsafe {
            ptr.add(i).write(entry);
        }
    }
    (ptr, n)
}

unsafe fn free_station_biases(ptr: *mut EmpyreanStationBias, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    for i in 0..n {
        let entry = unsafe { &mut *ptr.add(i) };
        unsafe {
            free_cstring(entry.obs_code);
        }
        entry.obs_code = std::ptr::null_mut();
    }
    let layout = std::alloc::Layout::array::<EmpyreanStationBias>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanStationBias>());
    unsafe {
        std::alloc::dealloc(ptr as *mut u8, layout);
    }
}

// ── Wide-fitting marshaling (v0.9.0) ────────────────────────────────

/// `FittedPhotometryModel` → an `EMPYREAN_PHOTOMETRY_MODEL_*` code
/// (never Auto; Auto is a request, not a result).
fn fitted_photometry_model_to_int(m: &FittedPhotometryModel) -> i32 {
    match m {
        FittedPhotometryModel::HOnly => EMPYREAN_PHOTOMETRY_MODEL_HONLY,
        FittedPhotometryModel::HG => EMPYREAN_PHOTOMETRY_MODEL_HG,
        FittedPhotometryModel::HG12 => EMPYREAN_PHOTOMETRY_MODEL_HG12,
        FittedPhotometryModel::HG1G2 => EMPYREAN_PHOTOMETRY_MODEL_HG1G2,
    }
}

/// `Option<usize>` slot tag → `u32` with the [`EMPYREAN_SLOT_NONE`] sentinel.
fn slot_to_c(s: Option<usize>) -> u32 {
    s.map(|v| v as u32).unwrap_or(EMPYREAN_SLOT_NONE)
}

/// Copy scott's `SolvedCovariance` into the ABI-frozen struct: the leading
/// scott-width block into the frozen `W×W` matrix (scott's `MAX_SOLVE_WIDTH`
/// ≤ `EMPYREAN_SOLVE_WIDTH`, so the whole scott block fits and rows beyond
/// the solved width are already zero), slot tags with sentinels.
fn solved_covariance_to_c(sc: &SolvedCovariance) -> EmpyreanSolvedCovariance {
    let mut matrix = [[0.0_f64; EMPYREAN_SOLVE_WIDTH]; EMPYREAN_SOLVE_WIDTH];
    // scott's MAX_SOLVE_WIDTH (17) ≤ EMPYREAN_SOLVE_WIDTH (20): zip copies
    // the whole scott block into the leading frozen block; rows / cols
    // beyond scott's stored width are already zero.
    for (dst_row, src_row) in matrix.iter_mut().zip(sc.matrix.iter()) {
        for (dst, src) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst = *src;
        }
    }
    // Unused thrust rows (i >= thrust_count) carry the SLOT_NONE sentinel
    // rather than scott's raw [0, 0, 0]: slot 0 is a valid STATE slot, so a
    // consumer that forgets to gate on thrust_count must not be able to
    // misread an unused row as "thrust at state slots 0,1,2".
    let mut thrust_slots = [[EMPYREAN_SLOT_NONE; 3]; 3];
    for (i, seg) in sc.thrust_slots.iter().enumerate().take(sc.thrust_count) {
        for (j, &slot) in seg.iter().enumerate() {
            thrust_slots[i][j] = slot as u32;
        }
    }
    EmpyreanSolvedCovariance {
        matrix,
        width: sc.width as u32,
        marsden_slots: sc.marsden_slots.map(slot_to_c),
        dt_slot: slot_to_c(sc.dt_slot),
        amrat_slot: slot_to_c(sc.amrat_slot),
        thrust_slots,
        thrust_count: sc.thrust_count as u32,
    }
}

/// The poisoned state record of a failed slot (and of its posterior).
fn failed_slot_state() -> EmpyreanPropagatedState {
    EmpyreanPropagatedState {
        epoch_mjd_tdb: f64::NAN,
        x: f64::NAN,
        y: f64::NAN,
        z: f64::NAN,
        vx: f64::NAN,
        vy: f64::NAN,
        vz: f64::NAN,
        origin: -1,
        frame: -1,
        covariance: [[f64::NAN; 6]; 6],
        has_covariance: 0,
        stm: [[f64::NAN; 6]; 6],
        has_stm: 0,
        stt: [[[f64::NAN; 6]; 6]; 6],
        has_stt: 0,
        resolved_kind: 0,
        // Filled by `write_orbit_covariance` on the delivered
        // path; absent here so a poisoned slot frees nothing.
        orbit_cov: crate::joint::empty_packed_joint(),
        // Absent: a poisoned slot carries no mixture accounting, and an
        // OD fit's covariance is linear in any case.
        has_mixture_tally: 0,
        mixture_tally: crate::joint::absent_mixture_tally(),
        covariance_refusal: crate::propagate::EmpyreanRowRefusal::none(),
    }
}

/// The `EmpyreanODResult` written into a failed object's slot.
///
/// Not a zeroed struct: an all-zero fit is a *plausible* fit (converged
/// at the origin with a singular covariance), and a caller who forgot to
/// test `delivered` would carry it forward silently. Every `f64` is NaN,
/// every enumerated `i32` is `-1` (outside every code's value set), every
/// count and flag is 0, and every owned pointer is null so the free path
/// is a no-op for this slot.
fn poisoned_od_result() -> EmpyreanODResult {
    EmpyreanODResult {
        orbit: failed_slot_state(),
        observations: std::ptr::null_mut(),
        num_observations: 0,
        summary: EmpyreanResidualSummary {
            num_obs: 0,
            num_selected: 0,
            num_rejected: 0,
            n_eff: f64::NAN,
            expected_median_d2: f64::NAN,
            expected_tail: f64::NAN,
            chi2: f64::NAN,
            dof: 0,
            reduced_chi2: f64::NAN,
            rms_ra_arcsec: f64::NAN,
            rms_dec_arcsec: f64::NAN,
            rms_combined_arcsec: f64::NAN,
            weighted_rms_ra: f64::NAN,
            weighted_rms_dec: f64::NAN,
            weighted_rms_combined: f64::NAN,
            mean_ra_arcsec: f64::NAN,
            mean_dec_arcsec: f64::NAN,
            std_ra_arcsec: f64::NAN,
            std_dec_arcsec: f64::NAN,
            rms_along_track_arcsec: f64::NAN,
            rms_cross_track_arcsec: f64::NAN,
            optical_chi2: f64::NAN,
            optical_dof: 0,
            optical_effective_dof: f64::NAN,
            optical_reduced_chi2: f64::NAN,
            optical_noise_dof: f64::NAN,
            optical_noise_reduced_chi2: f64::NAN,
            radar_chi2: f64::NAN,
            num_radar_selected: 0,
            num_radar_rejected: 0,
            radar_effective_dof: f64::NAN,
        },
        iterations: 0,
        update_norm: f64::NAN,
        converged: 0,
        covariance: [[f64::NAN; 6]; 6],
        covariance_representation: -1,
        orbit_representation: -1,
        orbit_elements: [f64::NAN; 6],
        has_covariance_9x9: 0,
        covariance_9x9: [[f64::NAN; 9]; 9],
        has_non_grav_delta: 0,
        non_grav_delta: [f64::NAN; 3],
        has_non_grav: 0,
        non_grav: EmpyreanNonGravParams {
            a1: f64::NAN,
            a2: f64::NAN,
            a3: f64::NAN,
            ng_alpha: f64::NAN,
            ng_r0: f64::NAN,
            ng_m: f64::NAN,
            ng_n: f64::NAN,
            ng_k: f64::NAN,
            has_dt: 0,
            non_grav_dt: f64::NAN,
        },
        rejection_passes: 0,
        rejection_kind: EMPYREAN_REJECTION_KIND_ADAPTIVE,
        rejection_enabled: 0,
        num_oppositions_fit: 0,
        force_model_used: -1,
        solve_for_used: -1,
        acceptability: poisoned_acceptability_report(),
        station_biases: std::ptr::null_mut(),
        num_station_biases: 0,
        has_solved_covariance: 0,
        solved_covariance: EmpyreanSolvedCovariance {
            matrix: [[f64::NAN; EMPYREAN_SOLVE_WIDTH]; EMPYREAN_SOLVE_WIDTH],
            width: 0,
            marsden_slots: [EMPYREAN_SLOT_NONE; 3],
            dt_slot: EMPYREAN_SLOT_NONE,
            amrat_slot: EMPYREAN_SLOT_NONE,
            thrust_slots: [[EMPYREAN_SLOT_NONE; 3]; 3],
            thrust_count: 0,
        },
        has_dt_delta: 0,
        dt_delta: f64::NAN,
        has_amrat_delta: 0,
        amrat_delta: f64::NAN,
        thrust_delta_count: 0,
        thrust_delta_m_per_s: [[f64::NAN; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
        dv_frame: -1,
        has_photometry: 0,
        // Zeroed (not NaN-filled) because the free path walks its owned
        // arrays: the pointers must be null and the counts 0.
        photometry: zeroed_photometry_result(),
        has_srp: 0,
        srp: EmpyreanSRPParams {
            amrat: f64::NAN,
            cr: f64::NAN,
        },
        covariance_trust: -1,
        trust_event_kind: -1,
        trust_event_epoch_mjd_tdb: f64::NAN,
        trust_event_distance_au: f64::NAN,
        trust_event_nonlinearity: f64::NAN,
        trust_event_threshold: f64::NAN,
        trust_event_body: std::ptr::null_mut(),
        trust_solved_width: 0,
        trust_second_order_recoverable: 0,
        // Pointers null and counts 0 (not NaN-filled) because the free
        // path walks the owned carrier arrays, exactly as for
        // `photometry` above. The border and the thrust blocks ARE
        // NaN-filled: they are inline values, and a zeroed cross block
        // is a plausible "no correlation" claim a caller who skipped
        // the `delivered` test would carry forward.
        // Every axis FIXED: the always-valid reading, matching how the
        // acceptability block reports "no gate passed" rather than an
        // invented verdict.
        dispositions: EmpyreanSolveFor {
            marsden: [EMPYREAN_PARAM_FIXED; 3],
            dt: EMPYREAN_PARAM_FIXED,
            amrat: EMPYREAN_PARAM_FIXED,
            thrust_dispositions: [EMPYREAN_PARAM_FIXED; EMPYREAN_MAX_THRUST_SEGMENTS],
        },
        n_thrust_segments: 0,
        thrust_correction_covariances: [[[f64::NAN; 3]; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
        warnings: std::ptr::null_mut(),
        num_warnings: 0,
        od_warnings: std::ptr::null_mut(),
        num_od_warnings: 0,
        // The three enumerated codes take -1, outside every
        // EMPYREAN_SOLVER_STOP_* value set, deliberately NOT
        // NOT_REPORTED (0), which is a real delivered reading ("this
        // result did not come from a solver run") and would let a
        // poisoned slot pass for a rebuild.
        termination: -1,
        // Counts and iteration budgets are 0 / -1 exactly as on a
        // delivered result: `accepted_steps` has no out-of-set value
        // (every u32 is a plausible count), so the flag to test remains
        // `delivered`.
        accepted_steps: 0,
        final_solve_iterations: -1,
        stall_delivered: -1,
        stall_underlying_stop: -1,
        gn_step_qnorm: f64::NAN,
        mu_final: f64::NAN,
        stall_gn_qnorm: f64::NAN,
        stall_convergence_tol: f64::NAN,
        stall_optical_reduced_chi2: f64::NAN,
        // A failed slot resolved no fit; the OD seam's only resolvable
        // kind is linear, so the linear kind (the zero tag) is the honest
        // placeholder, read only once the `error` field says a fit was
        // delivered.
        resolved_method: covariance_kind_to_u8(CovarianceKind::Linear),
        // A failed slot resolved no fit: every code is -1 (outside every
        // value set), never a plausible reading of a real fit.
        non_grav_significance: std::ptr::null_mut(),
        geodesic_decline_count: EMPYREAN_COUNT_NOT_APPLICABLE,
        geodesic_decline_last: std::ptr::null_mut(),
        rejection_schedule: -1,
        prior_outcome: -1,
        rejection_schedule_from_pass: EMPYREAN_COUNT_NOT_APPLICABLE,
        rejection_schedule_violators_before: EMPYREAN_COUNT_NOT_APPLICABLE,
        rejection_schedule_violators_after: EMPYREAN_COUNT_NOT_APPLICABLE,
        nuisance_covariance: std::ptr::null_mut(),
        tt_minus_ut1_offsets: std::ptr::null_mut(),
        num_tt_minus_ut1_offsets: 0,
        non_grav_selection: std::ptr::null_mut(),
        cr_area_to_mass: f64::NAN,
        cr_area_to_mass_sigma: f64::NAN,
        weighting_table: -1,
        weighting_table_revision: -1,
        weighting_sigma_policy: -1,
        weighting_nightly_scheme: -1,
        weighting_nightly_scope: -1,
        weighting_nightly_gap_days: f64::NAN,
        fit_epoch_mjd_tdb: f64::NAN,
        delivery: -1,
        transport_kind: -1,
        transport_auto_basis: crate::auto::EmpyreanAutoRowBasis::absent(),
        possible_destructions: std::ptr::null_mut(),
        num_possible_destructions: 0,
        has_covariance_mean_offset: 0,
        covariance_mean_offset: [f64::NAN; 6],
        posterior_elements: [f64::NAN; 6],
        posterior: failed_slot_state(),
        // The path the fit took: absent on a failed slot.
        non_grav_model_source: EMPYREAN_FIT_PATH_CODE_ABSENT,
        gn_rescues: EMPYREAN_COUNT_NOT_APPLICABLE,
        ladder_merges: std::ptr::null_mut(),
        num_ladder_merges: 0,
        non_grav_model_comparison: std::ptr::null_mut(),
        truncation_escalation: std::ptr::null_mut(),
        alternate_law_fit: std::ptr::null_mut(),
        not_debiased_counts: std::ptr::null_mut(),
        num_not_debiased_counts: 0,
        n_orbit_dv_corrections: 0,
        orbit_dv_corrections: [[f64::NAN; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
    }
}

/// The acceptability block of a failed object's slot: no gate passed
/// (every `_ok` is 0, which is the always-valid reading) and no
/// measurement exists (every value is NaN).
fn poisoned_acceptability_report() -> EmpyreanAcceptabilityReport {
    EmpyreanAcceptabilityReport {
        fit_acceptable: 0,
        extrapolation_acceptable: 0,
        converged_ok: 0,
        reduced_chi2_ok: 0,
        reduced_chi2_value: f64::NAN,
        reduced_chi2_threshold: f64::NAN,
        rms_ok: 0,
        rms_value_arcsec: f64::NAN,
        rms_threshold_arcsec: f64::NAN,
        residual_isotropy_ok: 0,
        at_ct_ratio_value: f64::NAN,
        at_ct_ratio_threshold: f64::NAN,
        covariance_ok: 0,
        arc_coverage_ok: 0,
        arc_days_value: f64::NAN,
        arc_days_threshold: f64::NAN,
        fractional_sigma_a_ok: 0,
        fractional_sigma_a_value: f64::NAN,
        fractional_sigma_a_threshold: f64::NAN,
        selection_fraction_ok: 0,
        selection_fraction_value: f64::NAN,
        selection_fraction_threshold: f64::NAN,
        selected_arc_coverage_ok: 0,
        selected_arc_days_value: f64::NAN,
        selected_arc_fraction_value: f64::NAN,
        selected_arc_fraction_threshold: f64::NAN,
        trailing_gap_ok: 0,
        trailing_gap_days_value: f64::NAN,
        trailing_gap_threshold: f64::NAN,
        radar_fit_ok: -1,
        residuals_acceptable: 0,
        kept_coverage_ok: 0,
        kept_coverage_value: f64::NAN,
        kept_coverage_threshold: f64::NAN,
    }
}

/// Classify a per-object [`DetermineError`] into its stable
/// `EMPYREAN_OD_FAILURE_*` code.
///
/// Exhaustive on purpose: a new upstream variant must fail this match at
/// compile time rather than fall into a catch-all that reports the wrong
/// cause.
fn determine_error_code(e: &DetermineError) -> i32 {
    match e {
        DetermineError::ObservationConversion(_) => EMPYREAN_OD_FAILURE_OBSERVATION_CONVERSION,
        DetermineError::ObserverConstruction { .. } => EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION,
        // Split from the generic ObserverConstruction catch-all above: an
        // unresolvable observatory code is the one observer failure a caller
        // fixes by registering the code, so it carries its own axis. A hard
        // refusal, never a deselect.
        DetermineError::UnknownObservatoryCode { .. } => {
            EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE
        }
        DetermineError::UnsupportedCoordinateSystem { .. } => {
            EMPYREAN_OD_FAILURE_UNSUPPORTED_COORDINATE_SYSTEM
        }
        DetermineError::EarthOrientationCoverageIncomplete { .. } => {
            EMPYREAN_OD_FAILURE_EARTH_ORIENTATION_COVERAGE
        }
        DetermineError::IOD(_) => EMPYREAN_OD_FAILURE_IOD,
        DetermineError::OD(_) => EMPYREAN_OD_FAILURE_OD,
        DetermineError::DuplicateObsIds(_) => EMPYREAN_OD_FAILURE_DUPLICATE_OBS_IDS,
        DetermineError::RadarOnly { .. } => EMPYREAN_OD_FAILURE_RADAR_ONLY,
        DetermineError::NonGravNotRecovered { .. } => EMPYREAN_OD_FAILURE_NON_GRAV_NOT_RECOVERED,
        DetermineError::ThreadBudget(_) => EMPYREAN_OD_FAILURE_THREAD_BUDGET,
        // A whole-batch grouping refusal (scott #126): it aborts the call
        // before any object is fitted, so it is surfaced at the call level
        // (`EMPYREAN_DETERMINE_BATCH_ABORT`), never as a per-object slot.
        // Mapped here only to keep this match exhaustive; a new upstream
        // variant must break compilation rather than fall into a catch-all.
        DetermineError::MissingObjectIdentifier { .. } => {
            EMPYREAN_OD_FAILURE_MISSING_OBJECT_IDENTIFIER
        }
        DetermineError::Influence(_) => EMPYREAN_OD_FAILURE_INFLUENCE,
    }
}

/// Map an [`ODError`] variant to its stable `EMPYREAN_OD_ERROR_*` code.
///
/// Every variant the engine has at this release is named. `ODError` is
/// `#[non_exhaustive]`, so the match ends in the explicit
/// [`EMPYREAN_OD_ERROR_UNRECOGNIZED`] arm: a variant added after this build is
/// never reported as an existing cause. Codes only: variant
/// payloads cross via the message string, not this integer.
fn od_error_to_c(e: &ODError) -> i32 {
    match e {
        ODError::NotCartesian => EMPYREAN_OD_ERROR_NOT_CARTESIAN,
        ODError::NoCovarianceOnOrbit => EMPYREAN_OD_ERROR_NO_COVARIANCE_ON_ORBIT,
        ODError::UnsupportedUncertaintyMethod { .. } => {
            EMPYREAN_OD_ERROR_UNSUPPORTED_UNCERTAINTY_METHOD
        }
        ODError::NotSingleOrbit => EMPYREAN_OD_ERROR_NOT_SINGLE_ORBIT,
        ODError::EphemerisGeneration(_) => EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION,
        ODError::NoValidObservations => EMPYREAN_OD_ERROR_NO_VALID_OBSERVATIONS,
        ODError::NoObservationsForOrbit { .. } => EMPYREAN_OD_ERROR_NO_OBSERVATIONS_FOR_ORBIT,
        ODError::NotConverged { .. } => EMPYREAN_OD_ERROR_NOT_CONVERGED,
        ODError::RetryLadderExhausted { .. } => EMPYREAN_OD_ERROR_RETRY_LADDER_EXHAUSTED,
        ODError::NonFiniteTrialCosts { .. } => EMPYREAN_OD_ERROR_NON_FINITE_TRIAL_COSTS,
        ODError::NonFiniteEvaluation { .. } => EMPYREAN_OD_ERROR_NON_FINITE_EVALUATION,
        ODError::PerihelionEpochRequiresHeliocentric { .. } => {
            EMPYREAN_OD_ERROR_PERIHELION_EPOCH_REQUIRES_HELIOCENTRIC
        }
        ODError::PerihelionEpochNonFinite { .. } => EMPYREAN_OD_ERROR_PERIHELION_EPOCH_NON_FINITE,
        ODError::SolverContractViolation { .. } => EMPYREAN_OD_ERROR_SOLVER_CONTRACT_VIOLATION,
        ODError::InvalidSolverConfig { .. } => EMPYREAN_OD_ERROR_INVALID_SOLVER_CONFIG,
        ODError::RetiredSolverKnob { .. } => EMPYREAN_OD_ERROR_RETIRED_SOLVER_KNOB,
        ODError::PriorConstruction { .. } => EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION,
        ODError::ThrustParamsMissing => EMPYREAN_OD_ERROR_THRUST_PARAMS_MISSING,
        ODError::ThrustPriorMismatch { .. } => EMPYREAN_OD_ERROR_THRUST_PRIOR_MISMATCH,
        ODError::ConsiderPriorUnavailable { .. } => EMPYREAN_OD_ERROR_CONSIDER_PRIOR_UNAVAILABLE,
        ODError::ManeuverNotBracketed { .. } => EMPYREAN_OD_ERROR_MANEUVER_NOT_BRACKETED,
        ODError::NonGravDTMissing => EMPYREAN_OD_ERROR_NON_GRAV_DT_MISSING,
        ODError::DTPriorMissing => EMPYREAN_OD_ERROR_DT_PRIOR_MISSING,
        ODError::UnsupportedSolvedWidth { .. } => EMPYREAN_OD_ERROR_UNSUPPORTED_SOLVED_WIDTH,
        ODError::SRPParamsMissing => EMPYREAN_OD_ERROR_SRP_PARAMS_MISSING,
        ODError::AMRATPriorMissing => EMPYREAN_OD_ERROR_AMRAT_PRIOR_MISSING,
        ODError::AMRATNotPhysical { .. } => EMPYREAN_OD_ERROR_AMRAT_NOT_PHYSICAL,
        ODError::ArcTruncationDisabled { .. } => EMPYREAN_OD_ERROR_ARC_TRUNCATION_DISABLED,
        ODError::InvalidObservationUncertainty(_) => {
            EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY
        }
        ODError::ObservationConversion(_) => EMPYREAN_OD_ERROR_OBSERVATION_CONVERSION,
        ODError::ObserverConstruction(_) => EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION,
        ODError::EarthOrientationCoverageIncomplete { .. } => {
            EMPYREAN_OD_ERROR_EARTH_ORIENTATION_COVERAGE_INCOMPLETE
        }
        ODError::PathologicalIOD { .. } => EMPYREAN_OD_ERROR_PATHOLOGICAL_IOD,
        ODError::PropagationOutOfCoverage { .. } => EMPYREAN_OD_ERROR_PROPAGATION_OUT_OF_COVERAGE,
        ODError::UnsupportedOutputRepresentation(_) => {
            EMPYREAN_OD_ERROR_UNSUPPORTED_OUTPUT_REPRESENTATION
        }
        ODError::DegenerateRepresentation { .. } => EMPYREAN_OD_ERROR_DEGENERATE_REPRESENTATION,
        ODError::PhotometricFit(_) => EMPYREAN_OD_ERROR_PHOTOMETRIC_FIT,
        ODError::NoiseModelRejectionUnset { .. } => EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET,
        ODError::NightScaleNotYetValidated => EMPYREAN_OD_ERROR_NIGHT_SCALE_NOT_YET_VALIDATED,
        ODError::NoiseModelCompositionUnsupported { .. } => {
            EMPYREAN_OD_ERROR_NOISE_MODEL_COMPOSITION_UNSUPPORTED
        }
        ODError::ObservedInformationNotPositiveDefinite => {
            EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE
        }
        ODError::NoiseModelIrlsNotConverged { .. } => {
            EMPYREAN_OD_ERROR_NOISE_MODEL_IRLS_NOT_CONVERGED
        }
        ODError::OrbitPropagationFailed { .. } => EMPYREAN_OD_ERROR_ORBIT_PROPAGATION_FAILED,
        ODError::OrbitEphemerisFailed { .. } => EMPYREAN_OD_ERROR_ORBIT_EPHEMERIS_FAILED,
        ODError::PosteriorJointConstruction { .. } => {
            EMPYREAN_OD_ERROR_POSTERIOR_JOINT_CONSTRUCTION
        }
        ODError::ThreadBudget(_) => EMPYREAN_OD_ERROR_THREAD_BUDGET,
        ODError::SPKSubstitutedBody { .. } => EMPYREAN_OD_ERROR_SPK_SUBSTITUTED_BODY,
        ODError::UnknownObservatoryCode { .. } => EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE,
        ODError::InvalidWeightingConfig(_) => EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG,
        ODError::NonFiniteWeightMatrix { .. } => EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX,
        ODError::WeightMatrixNotPositiveDefinite { .. } => {
            EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE
        }
        ODError::SolvedAxisUnconstrained { .. } => EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED,
        ODError::SeedFrameNotRotatableToICRF { .. } => {
            EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF
        }
        ODError::SeedOriginNotResolvableToSSB { .. } => {
            EMPYREAN_OD_ERROR_SEED_ORIGIN_NOT_RESOLVABLE_TO_SSB
        }
        ODError::SeedRepresentationNotConvertible { .. } => {
            EMPYREAN_OD_ERROR_SEED_REPRESENTATION_NOT_CONVERTIBLE
        }
        ODError::SeedJointNotTransportable { .. } => EMPYREAN_OD_ERROR_SEED_JOINT_NOT_TRANSPORTABLE,
        ODError::MissingGravitationalParameter { .. } => {
            EMPYREAN_OD_ERROR_MISSING_GRAVITATIONAL_PARAMETER
        }
        ODError::OriginNotResolvable { .. } => EMPYREAN_OD_ERROR_ORIGIN_NOT_RESOLVABLE,
        ODError::CurvatureFlightRefused { .. } => EMPYREAN_OD_ERROR_CURVATURE_FLIGHT_REFUSED,
        ODError::RankDeficientNormalMatrix { .. } => EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX,
        ODError::NonPositiveDegreesOfFreedom { .. } => {
            EMPYREAN_OD_ERROR_NON_POSITIVE_DEGREES_OF_FREEDOM
        }
        ODError::RejectionFloorReached { .. } => EMPYREAN_OD_ERROR_REJECTION_FLOOR_REACHED,
        ODError::RejectionDidNotSettle { .. } => EMPYREAN_OD_ERROR_REJECTION_DID_NOT_SETTLE,
        ODError::InvalidNonGravModel { .. } => EMPYREAN_OD_ERROR_INVALID_NON_GRAV_MODEL,
        ODError::NonGravModelWithoutNonGravFit => {
            EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITHOUT_NON_GRAV_FIT
        }
        ODError::NonGravModelWithUnsolvedCoefficient { .. } => {
            EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITH_UNSOLVED_COEFFICIENT
        }
        ODError::DeclaredCovarianceNeedsConsider { .. } => {
            EMPYREAN_OD_ERROR_DECLARED_COVARIANCE_NEEDS_CONSIDER
        }
        ODError::ThrustSegmentPriorMissing { .. } => EMPYREAN_OD_ERROR_THRUST_SEGMENT_PRIOR_MISSING,
        ODError::MarsdenPriorMissing { .. } => EMPYREAN_OD_ERROR_MARSDEN_PRIOR_MISSING,
        ODError::SeedWindowRowsNotAbsorbed { .. } => {
            EMPYREAN_OD_ERROR_SEED_WINDOW_ROWS_NOT_ABSORBED
        }
        ODError::OutputEpochTransport { .. } => EMPYREAN_OD_ERROR_OUTPUT_EPOCH_TRANSPORT,
        ODError::SampledCovarianceAsPrior { .. } => EMPYREAN_OD_ERROR_SAMPLED_COVARIANCE_AS_PRIOR,
        ODError::OutputEpochConfirmation { .. } => EMPYREAN_OD_ERROR_OUTPUT_EPOCH_CONFIRMATION,
        ODError::ConfirmationPosteriorDisagrees { .. } => {
            EMPYREAN_OD_ERROR_CONFIRMATION_POSTERIOR_DISAGREES
        }
        ODError::PostFitEvaluation { .. } => EMPYREAN_OD_ERROR_POST_FIT_EVALUATION,
        ODError::ObserverPositionWithoutCentre { .. } => {
            EMPYREAN_OD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE
        }
        ODError::DebiasingTableMissing { .. } => EMPYREAN_OD_ERROR_DEBIASING_TABLE_MISSING,
        ODError::TrajectoryImpactsBody { .. } => EMPYREAN_OD_ERROR_TRAJECTORY_IMPACTS_BODY,
        ODError::ParameterAxisWithoutForceRecord { .. } => {
            EMPYREAN_OD_ERROR_PARAMETER_AXIS_WITHOUT_FORCE_RECORD
        }
        ODError::ThrustCentralBodyUnresolved { .. } => {
            EMPYREAN_OD_ERROR_THRUST_CENTRAL_BODY_UNRESOLVED
        }
        ODError::ThrustSegmentOutsideAxisTable { .. } => {
            EMPYREAN_OD_ERROR_THRUST_SEGMENT_OUTSIDE_AXIS_TABLE
        }
        ODError::TransferredCovarianceWithheld { .. } => {
            EMPYREAN_OD_ERROR_TRANSFERRED_COVARIANCE_WITHHELD
        }
        ODError::Influence { .. } => EMPYREAN_OD_ERROR_INFLUENCE,
        ODError::Nuisance { .. } => EMPYREAN_OD_ERROR_NUISANCE,
        ODError::TimingRatesMissing { .. } => EMPYREAN_OD_ERROR_TIMING_RATES_MISSING,
        ODError::TimingInflationNotConverged { .. } => {
            EMPYREAN_OD_ERROR_TIMING_INFLATION_NOT_CONVERGED
        }
        ODError::EOPSigmaNotCovered { .. } => EMPYREAN_OD_ERROR_EOP_SIGMA_NOT_COVERED,
        ODError::EOPSigmaTableMissing { .. } => EMPYREAN_OD_ERROR_EOP_SIGMA_TABLE_MISSING,
        ODError::ObservationLightTime { .. } => EMPYREAN_OD_ERROR_OBSERVATION_LIGHT_TIME,
        ODError::ObservableKindMismatch { .. } => EMPYREAN_OD_ERROR_OBSERVABLE_KIND_MISMATCH,
        ODError::RadarOnly { .. } => EMPYREAN_OD_ERROR_RADAR_ONLY,
        ODError::ObservationTypeRefused(_) => EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED,
        ODError::FlightRowRefused { .. } => EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED,
        ODError::RejectionCycled { .. } => EMPYREAN_OD_ERROR_REJECTION_CYCLED,
        ODError::SeedPriorWithoutSeed => EMPYREAN_OD_ERROR_SEED_PRIOR_WITHOUT_SEED,
        ODError::SeedPriorDeclaresNoParameter { .. } => {
            EMPYREAN_OD_ERROR_SEED_PRIOR_DECLARES_NO_PARAMETER
        }
        ODError::SeedPriorOnRefine { .. } => EMPYREAN_OD_ERROR_SEED_PRIOR_ON_REFINE,
        // `ODError` is `#[non_exhaustive]`: a variant added after this build
        // maps to the explicit unrecognized code and keeps its message.
        _ => EMPYREAN_OD_ERROR_UNRECOGNIZED,
    }
}

/// The specific `EMPYREAN_OD_ERROR_*` code behind a [`DetermineError`], or
/// [`EMPYREAN_OD_ERROR_NONE`] when the failure is not a differential-
/// correction [`ODError`] (its kind carries the classification instead).
fn determine_od_error_code(e: &DetermineError) -> i32 {
    match e {
        DetermineError::OD(ode) => od_error_to_c(ode),
        // Exhaustive, no catch-all: `DetermineError` is a closed
        // scott enum, so a variant added upstream must break compilation
        // here rather than vanish into `NONE`. Every non-`OD` variant
        // carries its classification in its own `EMPYREAN_OD_FAILURE_*`
        // code (see `determine_error_code`), so it has no differential-
        // correction `EMPYREAN_OD_ERROR_*` code of its own:
        // `EMPYREAN_OD_ERROR_NONE` is the honest reading, named per variant
        // so a future one is forced to declare whether it is an OD error.
        DetermineError::ObservationConversion(_)
        | DetermineError::ThreadBudget(_)
        | DetermineError::ObserverConstruction { .. }
        | DetermineError::UnknownObservatoryCode { .. }
        | DetermineError::UnsupportedCoordinateSystem { .. }
        | DetermineError::EarthOrientationCoverageIncomplete { .. }
        | DetermineError::IOD(_)
        | DetermineError::DuplicateObsIds(_)
        | DetermineError::RadarOnly { .. }
        | DetermineError::NonGravNotRecovered { .. }
        | DetermineError::Influence(_)
        | DetermineError::MissingObjectIdentifier { .. } => EMPYREAN_OD_ERROR_NONE,
    }
}

fn zeroed_solved_covariance() -> EmpyreanSolvedCovariance {
    EmpyreanSolvedCovariance {
        matrix: [[0.0; EMPYREAN_SOLVE_WIDTH]; EMPYREAN_SOLVE_WIDTH],
        width: 0,
        marsden_slots: [EMPYREAN_SLOT_NONE; 3],
        dt_slot: EMPYREAN_SLOT_NONE,
        amrat_slot: EMPYREAN_SLOT_NONE,
        thrust_slots: [[EMPYREAN_SLOT_NONE; 3]; 3],
        thrust_count: 0,
    }
}

fn band_stats_to_c(list: &[empyrean_core::photometry::BandStat]) -> (*mut EmpyreanBandStat, usize) {
    let n = list.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<EmpyreanBandStat>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanBandStat>());
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanBandStat;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, b) in list.iter().enumerate() {
        let entry = EmpyreanBandStat {
            band: alloc_cstring(&b.band),
            n: b.n,
            offset_applied: b.offset_applied,
            mean_residual: b.mean_residual,
            rms: b.rms,
        };
        unsafe {
            ptr.add(i).write(entry);
        }
    }
    (ptr, n)
}

unsafe fn free_band_stats(ptr: *mut EmpyreanBandStat, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    for i in 0..n {
        let entry = unsafe { &mut *ptr.add(i) };
        unsafe {
            free_cstring(entry.band);
        }
        entry.band = std::ptr::null_mut();
    }
    let layout = std::alloc::Layout::array::<EmpyreanBandStat>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanBandStat>());
    unsafe {
        std::alloc::dealloc(ptr as *mut u8, layout);
    }
}

/// The scalar the trust gate compared against its threshold: the larger of
/// the position and velocity blocks of the whitened state-expansion index
/// (the only kind the gate emits). Any other kind is not the gate's index
/// and reads NaN here rather than being passed off as one.
fn nonlinearity_index_scalar(index: &empyrean_core::propagation::Nonlinearity) -> f64 {
    use empyrean_core::propagation::Nonlinearity as N;
    match index {
        N::StateExpansionWhitened { position, velocity } => position.max(*velocity),
        N::TargetPlaneCurvature { .. }
        | N::SkyCurvature { .. }
        | N::DelayDopplerCurvature { .. }
        | N::PeriapsisDistanceCurvature { .. }
        | N::TargetPlaneEntropyGain { .. }
        | N::TargetPlaneCurvatureSummed { .. }
        | N::PositionTraceGrowth { .. }
        | N::EventTimeExpansion { .. } => f64::NAN,
    }
}

fn gate_records_to_c(
    list: &[empyrean_core::photometry::GateRecord],
) -> (*mut EmpyreanGateRecord, usize) {
    let n = list.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<EmpyreanGateRecord>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanGateRecord>());
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanGateRecord;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, g) in list.iter().enumerate() {
        let entry = EmpyreanGateRecord {
            model: fitted_photometry_model_to_int(&g.model),
            passed: g.passed as u8,
            reason: alloc_cstring(&g.reason),
        };
        unsafe {
            ptr.add(i).write(entry);
        }
    }
    (ptr, n)
}

unsafe fn free_gate_records(ptr: *mut EmpyreanGateRecord, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    for i in 0..n {
        let entry = unsafe { &mut *ptr.add(i) };
        unsafe {
            free_cstring(entry.reason);
        }
        entry.reason = std::ptr::null_mut();
    }
    let layout = std::alloc::Layout::array::<EmpyreanGateRecord>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanGateRecord>());
    unsafe {
        std::alloc::dealloc(ptr as *mut u8, layout);
    }
}

/// Marshal a string slice into an owned C array of owned C strings.
/// Returns `(null, 0)` for an empty slice. Free with
/// [`free_string_array`].
fn string_vec_to_c(strings: &[String]) -> (*mut *mut c_char, usize) {
    if strings.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let n = strings.len();
    let layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut *mut c_char;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, s) in strings.iter().enumerate() {
        unsafe { ptr.add(i).write(alloc_cstring(s)) };
    }
    (ptr, n)
}

/// Free a string array previously produced by [`string_vec_to_c`].
unsafe fn free_string_array(ptr: *mut *mut c_char, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    for i in 0..n {
        unsafe { free_cstring(*ptr.add(i)) };
    }
    let layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
    unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
}

fn photometry_result_to_c(p: &PhotometryResult) -> EmpyreanODPhotometryResult {
    let (has_covariance, covariance) = match p.params.covariance {
        Some(c) => (1u8, c),
        None => (0u8, [[0.0; 3]; 3]),
    };
    let (per_band, num_per_band) = band_stats_to_c(&p.per_band);
    let (gates, num_gates) = gate_records_to_c(&p.gates);
    let (dropped_bands, num_dropped_bands) = string_vec_to_c(&p.dropped_bands);
    EmpyreanODPhotometryResult {
        h: p.params.p1,
        slope1: p.params.p2,
        slope2: p.params.p3,
        has_covariance,
        covariance,
        model_used: fitted_photometry_model_to_int(&p.model_used),
        reduced_chi2: p.reduced_chi2,
        constraint_active: p.constraint_active as u8,
        n_mags_used: p.n_mags_used,
        n_mags_rejected_photometric: p.n_mags_rejected_photometric,
        n_obs_without_mags: p.n_obs_without_mags,
        n_mags_from_astrometric_selected: p.n_mags_from_astrometric_selected,
        n_mags_from_astrometric_rejected: p.n_mags_from_astrometric_rejected,
        alpha_min_deg: p.phase_coverage.alpha_min_deg,
        alpha_max_deg: p.phase_coverage.alpha_max_deg,
        alpha_span_deg: p.phase_coverage.span_deg,
        per_band,
        num_per_band,
        gates,
        num_gates,
        n_mags_dropped_unconvertible: p.n_mags_dropped_unconvertible,
        dropped_bands,
        num_dropped_bands,
    }
}

pub(crate) fn zeroed_photometry_result() -> EmpyreanODPhotometryResult {
    EmpyreanODPhotometryResult {
        h: 0.0,
        slope1: 0.0,
        slope2: 0.0,
        has_covariance: 0,
        covariance: [[0.0; 3]; 3],
        model_used: EMPYREAN_PHOTOMETRY_MODEL_AUTO,
        reduced_chi2: 0.0,
        constraint_active: 0,
        n_mags_used: 0,
        n_mags_rejected_photometric: 0,
        n_obs_without_mags: 0,
        n_mags_from_astrometric_selected: 0,
        n_mags_from_astrometric_rejected: 0,
        alpha_min_deg: 0.0,
        alpha_max_deg: 0.0,
        alpha_span_deg: 0.0,
        per_band: std::ptr::null_mut(),
        num_per_band: 0,
        gates: std::ptr::null_mut(),
        num_gates: 0,
        n_mags_dropped_unconvertible: 0,
        dropped_bands: std::ptr::null_mut(),
        num_dropped_bands: 0,
    }
}

/// Write the covariance-trust verdict fields on a result out-pointer.
/// `None` maps to `NOT_EVALUATED`, produced by call paths that run no
/// trust gate; absence of a verdict is not trust.
pub(crate) unsafe fn write_covariance_trust(
    result_out: *mut EmpyreanODResult,
    trust: &Option<CovarianceTrust>,
) {
    let (verdict, kind, epoch, dist, nonlin, thr, body, width, recoverable) = match trust {
        None => (
            EMPYREAN_COVARIANCE_TRUST_NOT_EVALUATED,
            EMPYREAN_TRUST_EVENT_NONE,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            std::ptr::null_mut(),
            0u32,
            0u8,
        ),
        Some(CovarianceTrust::Trusted) => (
            EMPYREAN_COVARIANCE_TRUST_TRUSTED,
            EMPYREAN_TRUST_EVENT_NONE,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            std::ptr::null_mut(),
            0u32,
            0u8,
        ),
        Some(CovarianceTrust::EncounterIntervenes {
            event,
            solved_width,
            second_order_recoverable,
        }) => {
            let (kind, epoch, dist, nonlin, thr, body) = match event {
                TrustGateEvent::CloseApproach {
                    body,
                    epoch,
                    distance_au,
                } => (
                    EMPYREAN_TRUST_EVENT_CLOSE_APPROACH,
                    epoch.mjd_tdb(),
                    *distance_au,
                    f64::NAN,
                    f64::NAN,
                    alloc_cstring(body),
                ),
                TrustGateEvent::HighNonlinearity {
                    epoch,
                    index,
                    threshold,
                } => (
                    EMPYREAN_TRUST_EVENT_HIGH_NONLINEARITY,
                    epoch.mjd_tdb(),
                    f64::NAN,
                    nonlinearity_index_scalar(index),
                    *threshold,
                    std::ptr::null_mut(),
                ),
            };
            (
                EMPYREAN_COVARIANCE_TRUST_ENCOUNTER_INTERVENES,
                kind,
                epoch,
                dist,
                nonlin,
                thr,
                body,
                *solved_width as u32,
                u8::from(*second_order_recoverable),
            )
        }
        Some(CovarianceTrust::WeaklyDeterminedHighN { solved_width }) => (
            EMPYREAN_COVARIANCE_TRUST_WEAKLY_DETERMINED_HIGH_N,
            EMPYREAN_TRUST_EVENT_NONE,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            std::ptr::null_mut(),
            *solved_width as u32,
            0u8,
        ),
    };
    unsafe {
        (*result_out).covariance_trust = verdict;
        (*result_out).trust_event_kind = kind;
        (*result_out).trust_event_epoch_mjd_tdb = epoch;
        (*result_out).trust_event_distance_au = dist;
        (*result_out).trust_event_nonlinearity = nonlin;
        (*result_out).trust_event_threshold = thr;
        (*result_out).trust_event_body = body;
        (*result_out).trust_solved_width = width;
        (*result_out).trust_second_order_recoverable = recoverable;
    }
}

/// Write every field of an [`ODResult`] into the C out-struct **except**
/// `orbit`, which the caller supplies because the entry paths build the
/// propagated state differently.
///
/// This is the single source of truth for the OD output surface. Both the
/// one-shot entry points and the session path route through it, so a field
/// added to [`ODResult`] can never again reach one surface while defaulting
/// to zero on the other, the failure mode that had the session path
/// returning an all-zero covariance, `NaN` non-gravitational parameters and
/// a `solve_for_used` that disagreed with the fit that actually ran.
pub(crate) unsafe fn write_od_result_fields(
    result_out: *mut EmpyreanODResult,
    od: &ODResult,
    basis: &DeliveredBasis,
    object_id: Option<&str>,
) -> Result<(), String> {
    let (obs_ptr, obs_n) = observation_results_to_c(&od.observations, object_id);
    let summary = summary_to_c(&od.summary);
    let acceptability = acceptability_to_c(&od.acceptability);

    let (has_cov_9x9, covariance_9x9) = match &basis.covariance_9x9 {
        Some(m) => (1u8, *m),
        None => (0u8, [[0.0f64; 9]; 9]),
    };
    let (has_ng_delta, non_grav_delta) = match &od.non_grav_delta {
        Some(d) => (1u8, *d),
        None => (0u8, [f64::NAN; 3]),
    };
    let (has_non_grav, non_grav) = od_result_non_grav_to_c(od);

    let (sb_ptr, sb_n) = station_biases_to_c(&od.station_biases);

    unsafe {
        (*result_out).observations = obs_ptr;
        (*result_out).num_observations = obs_n;
        (*result_out).summary = summary;
        (*result_out).iterations = od.iterations as u32;
        (*result_out).update_norm = od.update_norm;
        (*result_out).converged = u8::from(od.acceptability.converged_ok);
        (*result_out).orbit = basis.state(od)?;
        (*result_out).orbit_representation = coord_rep_to_int(basis.representation);
        (*result_out).orbit_elements = basis.elements;
        (*result_out).covariance = basis.covariance;
        (*result_out).covariance_representation = coord_rep_to_int(basis.representation);
        (*result_out).has_covariance_9x9 = has_cov_9x9;
        (*result_out).covariance_9x9 = covariance_9x9;
        (*result_out).has_non_grav_delta = has_ng_delta;
        (*result_out).non_grav_delta = non_grav_delta;
        (*result_out).has_non_grav = has_non_grav;
        (*result_out).non_grav = non_grav;
        (*result_out).rejection_passes = od.rejection_passes as u32;
        (*result_out).rejection_kind = rejection_kind_to_c(&od.rejection_kind);
        (*result_out).rejection_enabled = u8::from(od.rejection_enabled);
        (*result_out).num_oppositions_fit = od.num_oppositions_fit as u32;
        (*result_out).force_model_used = v_force_model_tier_to_int(od.force_model_used);
        (*result_out).solve_for_used = solve_for_to_int(&od.solve_for);
        (*result_out).acceptability = acceptability;
        (*result_out).station_biases = sb_ptr;
        (*result_out).num_station_biases = sb_n;
        populate_wide_fitting_fields(result_out, od, basis)?;
        write_solver_termination_fields(result_out, od);
        write_fit_path_fields(result_out, od, basis, object_id)?;
    }
    Ok(())
}

/// Populate the solver-termination + stall-delivery block. ALWAYS writes
/// every field: the absent value (0 for the codes, `-1` for
/// `final_solve_iterations`, NaN for the doubles) rather than leaving a
/// slot at whatever the caller's struct held, per the full-population
/// contract.
///
/// The two verdicts are kept independent on purpose: `termination` is
/// the DELIVERY's stop (`STALLED_DELIVERED` for a stall-delivered fit)
/// and `stall_underlying_stop` is what the solver itself reported before
/// the acceptance overrode it. Neither is inferred from the other.
unsafe fn write_solver_termination_fields(result_out: *mut EmpyreanODResult, od: &ODResult) {
    let termination = od
        .termination
        .as_ref()
        .map_or(EMPYREAN_SOLVER_STOP_NOT_REPORTED, solver_stop_to_int);
    let (stall_delivered, stall_stop, stall_q, stall_tol, stall_optical_chi2) =
        match &od.stall_delivery {
            Some(s) => (
                1,
                solver_stop_to_int(&s.solver_stop),
                s.gn_qnorm,
                s.convergence_tol,
                s.optical_reduced_chi2,
            ),
            None => (
                0,
                EMPYREAN_SOLVER_STOP_NOT_REPORTED,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ),
        };
    unsafe {
        (*result_out).termination = termination;
        (*result_out).accepted_steps = od.accepted_steps as u32;
        (*result_out).final_solve_iterations = od.final_solve_iterations.map_or(-1, |n| n as i32);
        (*result_out).stall_delivered = stall_delivered;
        (*result_out).stall_underlying_stop = stall_stop;
        (*result_out).gn_step_qnorm = od.gn_step_qnorm.unwrap_or(f64::NAN);
        (*result_out).mu_final = od.mu_final.unwrap_or(f64::NAN);
        (*result_out).stall_gn_qnorm = stall_q;
        (*result_out).stall_convergence_tol = stall_tol;
        (*result_out).stall_optical_reduced_chi2 = stall_optical_chi2;
    }
}

/// Populate the v0.9.0 wide-fitting fields on a result out-pointer from
/// scott's `ODResult`. ALWAYS writes every field (zeros / sentinels when
/// an axis was not solved); no defaulted covariance presented as real,
/// per the full-population contract.
unsafe fn populate_wide_fitting_fields(
    result_out: *mut EmpyreanODResult,
    od: &ODResult,
    basis: &DeliveredBasis,
) -> Result<(), String> {
    unsafe {
        write_covariance_trust(result_out, &od.covariance_trust);
        match &basis.solved_covariance {
            Some(sc) => {
                (*result_out).has_solved_covariance = 1;
                (*result_out).solved_covariance = solved_covariance_to_c(sc);
            }
            None => {
                (*result_out).has_solved_covariance = 0;
                (*result_out).solved_covariance = zeroed_solved_covariance();
            }
        }
        match od.dt_delta {
            Some(d) => {
                (*result_out).has_dt_delta = 1;
                (*result_out).dt_delta = d;
            }
            None => {
                (*result_out).has_dt_delta = 0;
                (*result_out).dt_delta = 0.0;
            }
        }
        match od.amrat_delta {
            Some(a) => {
                (*result_out).has_amrat_delta = 1;
                (*result_out).amrat_delta = a;
            }
            None => {
                (*result_out).has_amrat_delta = 0;
                (*result_out).amrat_delta = 0.0;
            }
        }
        // Absolute fitted/carried SRP slot for lossless re-feed (parity with
        // `non_grav` above; the SRP force must survive a fitted-orbit round
        // trip, not just its correction `amrat_delta`).
        let (has_srp, srp) = od_result_srp_to_c(od);
        (*result_out).has_srp = has_srp;
        (*result_out).srp = srp;
        write_thrust_posterior_fields(result_out, od);
        (*result_out).dv_frame = od
            .dv_frame
            .and_then(crate::propagate::thrust_frame_to_c)
            .unwrap_or(crate::propagate::EMPYREAN_THRUST_FRAME_UNSET);
        (*result_out).dispositions = solve_for_to_c(&od.dispositions);
        write_orbit_covariance(result_out, basis.orbit(od))?;
        let (warn_ptr, num_warnings) = od_warnings_to_c(&od.warnings);
        (*result_out).warnings = warn_ptr;
        (*result_out).num_warnings = num_warnings;
        let (typed_ptr, num_typed) = od_warning_records_to_c(&od.warnings);
        (*result_out).od_warnings = typed_ptr;
        (*result_out).num_od_warnings = num_typed;
        // The OD fit is first-order by construction (its posterior is the
        // Gauss-Newton normal-matrix inverse), and `Auto` resolves to it,
        // reported both here and, for `Auto`, on `warnings` above. Every
        // richer method was already refused by name before this point, so
        // a delivered result always resolves to the linear covariance kind.
        (*result_out).resolved_method = covariance_kind_to_u8(CovarianceKind::Linear);
        (*result_out).non_grav_significance = non_grav_significance_to_c(&od.non_grav_significance);
        let (decline_count, decline_last) = geodesic_declines_to_c(&od.geodesic_declines);
        (*result_out).geodesic_decline_count = decline_count;
        (*result_out).geodesic_decline_last = decline_last;
        let (schedule, from_pass, before, after) = rejection_schedule_to_c(&od.rejection_schedule);
        (*result_out).rejection_schedule = schedule;
        (*result_out).rejection_schedule_from_pass = from_pass;
        (*result_out).rejection_schedule_violators_before = before;
        (*result_out).rejection_schedule_violators_after = after;
        (*result_out).prior_outcome = prior_outcome_to_c(&od.prior_outcome);
        (*result_out).nuisance_covariance = nuisance_covariance_to_c(&od.nuisance_covariance);
        let (offsets, num_offsets) = tt_minus_ut1_offsets_to_c(&od.tt_minus_ut1_offsets);
        (*result_out).tt_minus_ut1_offsets = offsets;
        (*result_out).num_tt_minus_ut1_offsets = num_offsets;
        (*result_out).non_grav_selection = non_grav_selection_to_c(&od.non_grav_selection);
        (*result_out).cr_area_to_mass = od.cr_area_to_mass.map_or(f64::NAN, |c| c.value);
        (*result_out).cr_area_to_mass_sigma = od.cr_area_to_mass.map_or(f64::NAN, |c| c.sigma);
        write_delivery_fields(result_out, od, basis)?;
        let used = weighting_identity_to_c(&od.weighting.config);
        (*result_out).weighting_table = used.table;
        (*result_out).weighting_table_revision = used.table_revision;
        (*result_out).weighting_sigma_policy = used.sigma_policy;
        (*result_out).weighting_nightly_scheme = used.nightly_scheme;
        (*result_out).weighting_nightly_scope = used.nightly_scope;
        (*result_out).weighting_nightly_gap_days = used.nightly_gap_days;
        let (nd_ptr, nd_n) = not_debiased_counts_to_c(&od.weighting.not_debiased);
        (*result_out).not_debiased_counts = nd_ptr;
        (*result_out).num_not_debiased_counts = nd_n;
        match &od.photometry {
            Some(p) => {
                (*result_out).has_photometry = 1;
                (*result_out).photometry = photometry_result_to_c(p);
            }
            None => {
                (*result_out).has_photometry = 0;
                (*result_out).photometry = zeroed_photometry_result();
            }
        }
    }
    Ok(())
}

/// Write the per-segment thrust surface: the Δv corrections, their
/// posterior covariances, and the declared count they share.
///
/// # One index space, deliberately
///
/// All three per-segment arrays on the result (Δv, covariance,
/// disposition) are indexed by **declared** segment. Before 0.10.0 the Δv
/// array was indexed by *solved* segment while nothing else was, which
/// was invisible while declared ≡ solved was an enforced invariant. It
/// no longer is: a considered or fixed burn is declared-but-unsolved,
/// and the two orders diverge the moment one appears. A consumer writing
/// the obvious `thrust_delta_m_per_s[i]` beside
/// `thrust_correction_covariances[i]` would then pair a Δv with another
/// burn's covariance, silently, having followed the header.
///
/// So the Δv array is re-indexed here and an unsolved segment's Δv is
/// NaN-filled exactly as its covariance is. That is a semantic change to
/// a shipped field, which is acceptable only because it rides an ABI
/// major bump and because the alternative is freezing two incompatible
/// index spaces into one struct forever.
unsafe fn write_thrust_posterior_fields(result_out: *mut EmpyreanODResult, od: &ODResult) {
    let (declared, dv, cov) = thrust_posterior_arrays(
        od.thrust_delta_declared().as_deref(),
        od.thrust_correction_covariances.as_deref(),
    );
    unsafe {
        let record = od
            .orbit
            .thrust_params(0)
            .map(|t| t.dv_corrections.as_slice())
            .unwrap_or(&[]);
        (*result_out).n_orbit_dv_corrections = record.len().min(EMPYREAN_MAX_THRUST_SEGMENTS);
        for (slot, dv) in (*result_out)
            .orbit_dv_corrections
            .iter_mut()
            .zip(record.iter())
        {
            *slot = *dv;
        }
        (*result_out).n_thrust_segments = declared;
        (*result_out).thrust_delta_count = declared;
        (*result_out).thrust_delta_m_per_s = dv;
        (*result_out).thrust_correction_covariances = cov;
    }
}

/// The declared-indexed thrust arrays, as pure data.
///
/// Both inputs are already in **declared** segment order, so this
/// scatters nothing; it converts the Δv to m/s, NaN-fills every
/// unsolved slot in both arrays, and reports the declared count they
/// share. Split out of the writer so the index space and the NaN-fill
/// are testable without assembling a whole [`ODResult`].
#[allow(clippy::type_complexity)]
fn thrust_posterior_arrays(
    dv_declared: Option<&[Option<[f64; 3]>]>,
    cov_declared: Option<&[Option<[[f64; 3]; 3]>]>,
) -> (
    u32,
    [[f64; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
    [[[f64; 3]; 3]; EMPYREAN_MAX_THRUST_SEGMENTS],
) {
    use empyrean_core::constants::{M_PER_AU, S_PER_DAY};
    const AU_PER_DAY_TO_M_PER_S: f64 = M_PER_AU / S_PER_DAY;

    let mut dv = [[f64::NAN; 3]; EMPYREAN_MAX_THRUST_SEGMENTS];
    let mut cov = [[[f64::NAN; 3]; 3]; EMPYREAN_MAX_THRUST_SEGMENTS];

    // The declared count comes from the covariance array, whose length
    // IS the orbit's declared segment count, the space `wide_layout`
    // derives its thrust block in. Not `SolvedCovariance::thrust_count`,
    // which counts only the solved segments and diverges the moment one
    // is considered or fixed.
    let declared = cov_declared
        .map_or(0, |c| c.len())
        .min(EMPYREAN_MAX_THRUST_SEGMENTS);

    if let Some(dvs) = dv_declared {
        for (i, entry) in dvs.iter().take(EMPYREAN_MAX_THRUST_SEGMENTS).enumerate() {
            if let Some(v) = entry {
                dv[i] = [
                    v[0] * AU_PER_DAY_TO_M_PER_S,
                    v[1] * AU_PER_DAY_TO_M_PER_S,
                    v[2] * AU_PER_DAY_TO_M_PER_S,
                ];
            }
        }
    }
    if let Some(blocks) = cov_declared {
        for (i, entry) in blocks.iter().take(EMPYREAN_MAX_THRUST_SEGMENTS).enumerate() {
            // `None` stays NaN-filled: a considered or fixed segment has
            // no posterior, and echoing its prior here would republish a
            // prior under a posterior's name.
            if let Some(block) = entry {
                cov[i] = *block;
            }
        }
    }
    (declared as u32, dv, cov)
}

/// Read the fitted orbit's border and wide carrier out onto the result.
///
/// Both are sourced from the same `ODResult::orbit` every other
/// posterior block comes from, in that orbit's own output
/// representation, so the crosses and the diagonals they are
/// conditioned on describe one matrix rather than two provenances.
///
/// Fails on a failed allocation rather than publishing an absent
/// carrier: "this fit produced no cross terms" and "we could not
/// allocate them" are different claims, and a caller who read the first
/// when the second was true would re-feed a block-diagonal joint, the
/// exact error this surface exists to prevent.
unsafe fn write_orbit_covariance(
    result_out: *mut EmpyreanODResult,
    orbit: &Orbits<AU>,
) -> Result<(), String> {
    // The fitted covariance is the single packed joint STORED on the
    // delivered orbit (the full \\((6+P)\\)-wide fit, border and carrier
    // included) read back and marshaled by the one output marshaler, which
    // puts the angular state rows on this ABI's degree basis for a
    // Keplerian / Cometary / Spherical result and is a no-op for Cartesian.
    //
    // No stored uncertainty means the orbit carried no solved covariance:
    // leave `orbit_cov` the empty joint it was initialized to rather than
    // fabricating one. Absent is the truth here, not a fallback.
    let Some(ou) = orbit.uncertainty(0) else {
        return Ok(());
    };
    let joint = crate::joint::orbit_uncertainty_to_c(ou);
    unsafe {
        (*result_out).orbit.orbit_cov = joint;
    }
    Ok(())
}

/// The record of how a fit was delivered, on the ABI: the code, the kind of a
/// transported row (`-1` when solved), the `Auto` basis (absent when none) and
/// each encounter's destruction probability.
pub(crate) fn delivery_record_to_c(
    d: &empyrean_core::determination::Delivery,
) -> (
    i32,
    i32,
    crate::auto::EmpyreanAutoRowBasis,
    Vec<EmpyreanPossibleDestruction>,
) {
    use empyrean_core::determination::Delivery;
    match d {
        Delivery::Solved => (
            EMPYREAN_DELIVERY_SOLVED,
            -1,
            crate::auto::EmpyreanAutoRowBasis::absent(),
            Vec::new(),
        ),
        Delivery::Transported {
            kind,
            auto_basis,
            possible_destructions,
        } => (
            EMPYREAN_DELIVERY_TRANSPORTED,
            i32::from(covariance_kind_to_u8(*kind)),
            auto_basis
                .as_ref()
                .map_or_else(crate::auto::EmpyreanAutoRowBasis::absent, |b| {
                    crate::auto::auto_row_basis_to_c(b)
                }),
            possible_destructions
                .iter()
                .map(|d| EmpyreanPossibleDestruction {
                    body: crate::auto::body_to_c(&d.body_origin),
                    encounter_epoch_mjd_tdb: d.encounter_epoch.mjd_tdb(),
                    destruction_probability: d.destruction_probability,
                    destruction_probability_upper: d.destruction_probability_upper,
                })
                .collect::<Vec<_>>(),
        ),
    }
}

/// Write how the orbit was delivered: the epoch the fit was solved at, solved
/// or transported (by which kind, why `Auto` chose it, each encounter's
/// destruction probability), the first moment of the delivered row and the
/// posterior itself.
unsafe fn write_delivery_fields(
    result_out: *mut EmpyreanODResult,
    od: &ODResult,
    basis: &DeliveredBasis,
) -> Result<(), String> {
    let (delivery, kind, auto_basis, possible_destructions) = delivery_record_to_c(&od.delivery);
    let mut posterior = basis.posterior_state(od)?;
    posterior.orbit_cov = crate::joint::empty_packed_joint();
    let ou = basis
        .posterior_orbit(od)
        .uncertainty(0)
        .ok_or_else(|| "the fit's posterior carries no covariance".to_string())?;
    posterior.orbit_cov = crate::joint::orbit_uncertainty_to_c(ou);
    let (destruction_ptr, num_possible_destructions) = crate::auto::boxed(possible_destructions);
    unsafe {
        (*result_out).fit_epoch_mjd_tdb = od.fit_epoch.mjd_tdb();
        (*result_out).delivery = delivery;
        (*result_out).transport_kind = kind;
        (*result_out).transport_auto_basis = auto_basis;
        (*result_out).possible_destructions = destruction_ptr;
        (*result_out).num_possible_destructions = num_possible_destructions;
        match &od.covariance_mean_offset {
            Some(m) => {
                (*result_out).has_covariance_mean_offset = 1;
                (*result_out).covariance_mean_offset = *m;
            }
            None => {
                (*result_out).has_covariance_mean_offset = 0;
                (*result_out).covariance_mean_offset = [f64::NAN; 6];
            }
        }
        (*result_out).posterior_elements = basis.posterior_elements();
        (*result_out).posterior = posterior;
        // A transported row is the engine's own kind (a sampled row, say),
        // never always the fit's linear one.
        if delivery == EMPYREAN_DELIVERY_TRANSPORTED {
            (*result_out).resolved_method = kind as u8;
        }
    }
    Ok(())
}

/// Marshal the fit's warning list into the C string-array channel.
///
/// Display-serialized rather than mirrored as an enum, because the
/// engine's warning taxonomy is explicitly open-ended: mirroring it
/// would freeze a set that is meant to grow, and every consumer would
/// break on the next variant.
fn od_warnings_to_c(warnings: &[ODWarning]) -> (*mut *mut c_char, usize) {
    if warnings.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let n = warnings.len();
    let Ok(layout) = std::alloc::Layout::array::<*mut c_char>(n) else {
        set_last_error("allocation failed for the OD warnings array");
        return (std::ptr::null_mut(), 0);
    };
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut *mut c_char;
    if ptr.is_null() {
        set_last_error("allocation failed for the OD warnings array");
        return (std::ptr::null_mut(), 0);
    }
    for (i, w) in warnings.iter().enumerate() {
        unsafe { ptr.add(i).write(alloc_cstring(&w.to_string())) };
    }
    (ptr, n)
}

pub(crate) fn acceptability_to_c(r: &AcceptabilityReport) -> EmpyreanAcceptabilityReport {
    EmpyreanAcceptabilityReport {
        fit_acceptable: u8::from(r.fit_acceptable),
        extrapolation_acceptable: u8::from(r.extrapolation_acceptable),
        converged_ok: u8::from(r.converged_ok),
        reduced_chi2_ok: u8::from(r.reduced_chi2_ok),
        reduced_chi2_value: r.reduced_chi2_value,
        reduced_chi2_threshold: r.reduced_chi2_threshold,
        rms_ok: u8::from(r.rms_ok),
        rms_value_arcsec: r.rms_value_arcsec,
        rms_threshold_arcsec: r.rms_threshold_arcsec,
        residual_isotropy_ok: u8::from(r.residual_isotropy_ok),
        at_ct_ratio_value: r.at_ct_ratio_value,
        at_ct_ratio_threshold: r.at_ct_ratio_threshold,
        covariance_ok: u8::from(r.covariance_ok),
        arc_coverage_ok: u8::from(r.arc_coverage_ok),
        arc_days_value: r.arc_days_value,
        arc_days_threshold: r.arc_days_threshold,
        fractional_sigma_a_ok: u8::from(r.fractional_sigma_a_ok),
        fractional_sigma_a_value: r.fractional_sigma_a_value,
        fractional_sigma_a_threshold: r.fractional_sigma_a_threshold,
        selection_fraction_ok: u8::from(r.selection_fraction_ok),
        selection_fraction_value: r.selection_fraction_value,
        selection_fraction_threshold: r.selection_fraction_threshold,
        selected_arc_coverage_ok: u8::from(r.selected_arc_coverage_ok),
        selected_arc_days_value: r.selected_arc_days_value,
        selected_arc_fraction_value: r.selected_arc_fraction_value,
        selected_arc_fraction_threshold: r.selected_arc_fraction_threshold,
        trailing_gap_ok: u8::from(r.trailing_gap_ok),
        trailing_gap_days_value: r.trailing_gap_days_value,
        trailing_gap_threshold: r.trailing_gap_threshold,
        // Tri-state: -1 = no radar contribution, so "no radar" never
        // reads as "radar failed".
        radar_fit_ok: match r.radar_fit_ok {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        },
        residuals_acceptable: u8::from(r.residuals_acceptable),
        kept_coverage_ok: u8::from(r.kept_coverage_ok),
        kept_coverage_value: r.kept_coverage_value,
        kept_coverage_threshold: r.kept_coverage_threshold,
    }
}

/// `force_model_used` for a tier the engine reports and this release has no
/// code for. Refused by every decoder above this layer.
pub const EMPYREAN_FORCE_MODEL_TIER_UNRECOGNIZED: i32 = -1;

fn force_model_tier_to_int(tier: ForceModelTier) -> i32 {
    match tier {
        ForceModelTier::Approximate => 0,
        ForceModelTier::Basic => 1,
        ForceModelTier::Standard => 2,
        // empyrean-core's enum is `#[non_exhaustive]`: a tier this release
        // has no code for is reported as -1 (refused by every decoder
        // above this layer), never as another tier.
        _ => EMPYREAN_FORCE_MODEL_TIER_UNRECOGNIZED,
    }
}

/// scott's [`ODResult::force_model_used`] carries villeneuve's tier
/// directly (not the empyrean-core wrapper). Convert via the upstream
/// 1-to-1 mapping defined in `empyrean-core/src/data.rs`.
fn v_force_model_tier_to_int(t: UpstreamForceModelTier) -> i32 {
    match ForceModelTier::try_from(t) {
        Ok(tier) => force_model_tier_to_int(tier),
        // An unknown villeneuve tier is reported as unrecognised, never as
        // Standard.
        Err(_) => EMPYREAN_FORCE_MODEL_TIER_UNRECOGNIZED,
    }
}

/// Map scott's `SolverStop` to its `EMPYREAN_SOLVER_STOP_*` code.
///
/// The upstream enum is `#[non_exhaustive]`, so the wildcard arm is
/// mandatory. It maps to
/// [`UNRECOGNIZED`](EMPYREAN_SOLVER_STOP_UNRECOGNIZED) and NOT to
/// [`NOT_REPORTED`](EMPYREAN_SOLVER_STOP_NOT_REPORTED): a stop that
/// fired but cannot be named here is not the same as no stop at all,
/// and reporting an unrecognized stop as some specific criterion would
/// be a diagnostic that lies, the same reasoning that put
/// `SolverStop::Unrecognized` upstream.
fn solver_stop_to_int(s: &SolverStop) -> i32 {
    match s {
        SolverStop::GradientTolerance => EMPYREAN_SOLVER_STOP_GRADIENT_TOLERANCE,
        SolverStop::StepTolerance => EMPYREAN_SOLVER_STOP_STEP_TOLERANCE,
        SolverStop::CostTolerance => EMPYREAN_SOLVER_STOP_COST_TOLERANCE,
        SolverStop::MaxIterations => EMPYREAN_SOLVER_STOP_MAX_ITERATIONS,
        SolverStop::DampingExhausted { .. } => EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED,
        SolverStop::InnerTrialsExhausted { .. } => EMPYREAN_SOLVER_STOP_INNER_TRIALS_EXHAUSTED,
        SolverStop::StalledDelivered => EMPYREAN_SOLVER_STOP_STALLED_DELIVERED,
        SolverStop::NoiseFloor => EMPYREAN_SOLVER_STOP_NOISE_FLOOR,
        SolverStop::Unrecognized => EMPYREAN_SOLVER_STOP_UNRECOGNIZED,
        // `#[non_exhaustive]` upstream: an arm added after this build
        // deliberately lands on the same honest code.
        _ => EMPYREAN_SOLVER_STOP_UNRECOGNIZED,
    }
}

fn solve_for_to_int(s: &SolveForParams) -> i32 {
    match s {
        SolveForParams::Auto => EMPYREAN_SOLVE_FOR_AUTO,
        SolveForParams::Explicit(sf) => {
            // The two coarse codes name a SOLVED set, so a considered
            // axis disqualifies them: a fit that considers AMRAT is not
            // the state-only fit `STATE_ONLY` names, and reporting it as
            // one would hide a σ contribution the caller asked for. Such
            // a fit reports EXPLICIT, and the disposition echo carries
            // the detail.
            let quiet = |d: ParamDisposition| d == ParamDisposition::Fixed;
            let thrust_quiet = sf.thrust.iter().copied().all(quiet);
            let marsden_quiet = sf.marsden.iter().copied().all(quiet);
            let state_only = marsden_quiet && quiet(sf.dt) && quiet(sf.amrat) && thrust_quiet;
            let non_grav_only = sf.marsden.iter().all(|d| *d == ParamDisposition::Solved)
                && quiet(sf.dt)
                && quiet(sf.amrat)
                && thrust_quiet;
            if state_only {
                EMPYREAN_SOLVE_FOR_STATE_ONLY
            } else if non_grav_only {
                EMPYREAN_SOLVE_FOR_STATE_AND_NONGRAV
            } else {
                // DT / AMRAT / thrust (or a combination), not nameable
                // by the coarse codes; the EmpyreanSolveFor flag struct
                // carries the exact axes.
                EMPYREAN_SOLVE_FOR_EXPLICIT
            }
        }
    }
}

fn coord_rep_to_int(r: CoordinateRepresentation) -> i32 {
    match r {
        CoordinateRepresentation::Cartesian => EMPYREAN_REPRESENTATION_CARTESIAN,
        CoordinateRepresentation::Keplerian => EMPYREAN_REPRESENTATION_KEPLERIAN,
        CoordinateRepresentation::Cometary => EMPYREAN_REPRESENTATION_COMETARY,
        CoordinateRepresentation::Spherical => EMPYREAN_REPRESENTATION_SPHERICAL,
    }
}

/// Pull the (single-row) Cartesian state out of an `Orbits<AU>` and
/// pack it into the C ABI's `EmpyreanPropagatedState`.
/// Read the fitted orbit's **absolute** non-gravitational model off an
/// [`ODResult`] and flatten it for the C ABI. Returns `(0, default)` for a
/// gravity-only orbit. The g(r) exponents are pulled straight off the
/// `GFunction` (its fields are public). `NonGravModel` is Marsden-only in
/// v1.20.0; SRP is a separate first-class slot (`SRPForceParams`), no
/// longer a non-grav model variant.
fn od_result_non_grav_to_c(od: &ODResult) -> (u8, EmpyreanNonGravParams) {
    non_grav_block_to_c(&od.orbit)
}

/// Read an orbit's non-grav block into the flat C shape.
fn non_grav_block_to_c(orbit: &Orbits<AU>) -> (u8, EmpyreanNonGravParams) {
    match orbit.non_grav_params(0) {
        Some(ng) => {
            let (ng_alpha, ng_r0, ng_m, ng_n, ng_k) = match &ng.model {
                // Normalize the inverse-square default (α=1, r0=1, m=2, n=0,
                // k=0) back to all-zeros so it matches the C-ABI **input**
                // convention (all-zero g(r) = inverse-square). Keeps the
                // round-trip lossless and the model label honest.
                NonGravModel::MarsdenSekanina(g)
                    if g.alpha == 1.0 && g.r0 == 1.0 && g.m == 2.0 && g.n == 0.0 && g.k == 0.0 =>
                {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                }
                NonGravModel::MarsdenSekanina(g) => (g.alpha, g.r0, g.m, g.n, g.k),
            };
            let (has_dt, non_grav_dt) = match ng.dt {
                Some(d) => (1u8, d),
                None => (0u8, f64::NAN),
            };
            // The fitted non-grav 3×3 covariance and the DT posterior
            // variance ride the fitted orbit's packed joint (its Marsden /
            // DT axes) now, the single covariance home, not scalar
            // fields on this block.
            (
                1,
                EmpyreanNonGravParams {
                    a1: ng.a1,
                    a2: ng.a2,
                    a3: ng.a3,
                    ng_alpha,
                    ng_r0,
                    ng_m,
                    ng_n,
                    ng_k,
                    has_dt,
                    non_grav_dt,
                },
            )
        }
        None => (0, EmpyreanNonGravParams::default()),
    }
}

/// Read the fitted orbit's **absolute** SRP slot off an [`ODResult`] and
/// flatten it for the C ABI. Returns `(0, default)` when the orbit carries no
/// SRP. The AMRAT prior/posterior variance rides the fitted orbit's packed
/// joint (its AMRAT axis), the single covariance home, not a scalar field
/// here, so this reads the force values only.
fn od_result_srp_to_c(od: &ODResult) -> (u8, EmpyreanSRPParams) {
    match od.orbit.srp_params(0) {
        Some(srp) => (
            1,
            EmpyreanSRPParams {
                amrat: srp.amrat,
                cr: srp.cr,
            },
        ),
        None => (0, EmpyreanSRPParams::default()),
    }
}

/// What the fit delivers, in the basis the caller asked for.
///
/// The engine's fit is stated in ICRF (the integration frame) and, when
/// [`EmpyreanODConfig::output_representation`] asks for one, in that
/// representation with angles in radians. This is the same result put on the
/// ABI's basis: the requested frame, the angular rows on the degree basis,
/// and every covariance surface moved together. The orbit, its full joint, the
/// 6x6, the 9x9 and the solved-parameter covariance all take the one
/// transform, so none of them can disagree about the basis they are in.
pub(crate) struct DeliveredBasis {
    /// The orbit rotated to the requested frame; `None` when the fit's own
    /// orbit is already in it.
    rotated: Option<Orbits<AU>>,
    /// The Cartesian image of the delivered orbit when it is not Cartesian
    /// itself; the source of the Cartesian state fields.
    cart: Option<Orbits<AU>>,
    /// The elements in `representation`, angles in degrees.
    pub(crate) elements: [f64; 6],
    pub(crate) representation: CoordinateRepresentation,
    /// The 6x6 state covariance in `representation`, angular rows in degrees.
    pub(crate) covariance: [[f64; 6]; 6],
    pub(crate) covariance_9x9: Option<[[f64; 9]; 9]>,
    pub(crate) solved_covariance: Option<SolvedCovariance>,
    /// The posterior of the fit on the same basis (its own 6x6 from its
    /// joint; the 9x9 and solved-parameter matrices follow the delivered
    /// row only). `None` only on the posterior's own basis.
    posterior: Option<Box<DeliveredBasis>>,
    /// The alternate law's fit on the same basis; `None` when the fit has
    /// no alternate.
    alternate_law: Option<Box<DeliveredBasis>>,
}

impl DeliveredBasis {
    /// The Cartesian state fields of the delivered orbit, in the delivered
    /// frame, with the delivered covariance beside them.
    pub(crate) fn state(&self, od: &ODResult) -> Result<EmpyreanPropagatedState, String> {
        self.state_of(&od.orbit)
    }

    /// The same, for the orbit this basis was built from (`base`).
    fn state_of(&self, base: &Orbits<AU>) -> Result<EmpyreanPropagatedState, String> {
        let src = self
            .cart
            .as_ref()
            .unwrap_or_else(|| self.rotated.as_ref().unwrap_or(base));
        od_orbit_to_propagated(src, &self.covariance)
    }

    /// The delivered orbit (the rotated one, or the fit's own).
    pub(crate) fn orbit<'a>(&'a self, od: &'a ODResult) -> &'a Orbits<AU> {
        self.rotated.as_ref().unwrap_or(&od.orbit)
    }

    /// The posterior (the fit itself at its own epoch), on the same basis
    /// as the delivered orbit.
    pub(crate) fn posterior_orbit<'a>(&'a self, od: &'a ODResult) -> &'a Orbits<AU> {
        match &self.posterior {
            Some(p) => p.rotated.as_ref().unwrap_or(&od.posterior),
            None => &od.posterior,
        }
    }

    /// The posterior's elements in the delivered representation, angles in
    /// degrees.
    pub(crate) fn posterior_elements(&self) -> [f64; 6] {
        self.posterior
            .as_ref()
            .map_or([f64::NAN; 6], |p| p.elements)
    }

    /// The posterior's state record, on the delivered basis.
    pub(crate) fn posterior_state(&self, od: &ODResult) -> Result<EmpyreanPropagatedState, String> {
        match &self.posterior {
            Some(p) => p.state_of(&od.posterior),
            None => Err("the fit's posterior was not put on the delivery basis".to_string()),
        }
    }
}

/// Scale the angular rows and columns of a covariance by `k` per axis (the
/// congruence \\( D P D \\) with \\( D = \mathrm{diag}(k) \\) on the listed axes).
fn scale_angular_axes<const N: usize>(m: &mut [[f64; N]; N], axes: &[usize], k: f64) {
    for &a in axes {
        for v in m[a].iter_mut() {
            *v *= k;
        }
    }
    for row in m.iter_mut() {
        for &a in axes {
            row[a] *= k;
        }
    }
}

/// Rotate a symmetric matrix of width `N >= 6` by `blockdiag(R, R, I)`:
/// the Cartesian state rows take the frame rotation, parameter rows are
/// basis-invariant.
fn rotate_state_axes<const N: usize>(m: &[[f64; N]; N], r: &[[f64; 3]; 3]) -> [[f64; N]; N] {
    let mut j = [[0.0f64; N]; N];
    for (i, row) in j.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for blk in 0..2 {
        for a in 0..3 {
            for b in 0..3 {
                j[blk * 3 + a][blk * 3 + b] = r[a][b];
            }
        }
    }
    let mut jm = [[0.0f64; N]; N];
    for a in 0..N {
        for b in 0..N {
            jm[a][b] = (0..N).map(|k| j[a][k] * m[k][b]).sum();
        }
    }
    let mut out = [[0.0f64; N]; N];
    for a in 0..N {
        for b in 0..N {
            out[a][b] = (0..N).map(|k| jm[a][k] * j[b][k]).sum();
        }
    }
    out
}

/// The 3x3 rotation taking a Cartesian vector from `from` to `to`, read off
/// the engine's own transform by carrying the three unit vectors through it.
fn frame_rotation(
    ctx: &EmpyreanContext,
    epoch_mjd_tdb: f64,
    from: empyrean_core::coordinates::Frame,
    to: empyrean_core::coordinates::Frame,
) -> Result<[[f64; 3]; 3], String> {
    let mut r = [[0.0f64; 3]; 3];
    for k in 0..3 {
        let mut el = [0.0f64; 6];
        el[k] = 1.0;
        let (coords, _) =
            coordinate_state_to_coordinates(&empyrean_core::convert::CoordinateState {
                epoch_mjd_tdb,
                elements: el,
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: EMPYREAN_REPRESENTATION_CARTESIAN,
                frame: frame_to_int(from),
                origin: Origin::SolarSystemBarycenter.naif_id(),
            })
            .map_err(|e| e.to_string())?;
        let out = empyrean_core::coordinates::transform_coordinates_single(
            ctx,
            coords,
            CoordinateRepresentation::Cartesian,
            to,
            Origin::SolarSystemBarycenter,
        )
        .map_err(|e| e.to_string())?;
        let Coordinates::Cartesian(c) = out else {
            return Err("the frame probe did not come back Cartesian".to_string());
        };
        r[0][k] = c.x;
        r[1][k] = c.y;
        r[2][k] = c.z;
    }
    Ok(r)
}

/// Put a fit on the ABI's delivery basis: rotate to `frame_code` when the
/// fit's frame differs, take the Cartesian state fields, the elements in the
/// requested representation, and every covariance surface on the degree basis.
///
/// Refusals, by name: an unknown frame code; a frame change together with a
/// non-Cartesian representation when the fit carries a solved-parameter
/// covariance (the 9x9 / solved matrices are re-expressed by the Cartesian
/// rotation only); a transform that raises a warning (this call has no
/// warnings channel to carry it).
pub(crate) fn deliver_basis(
    ctx: Option<&EmpyreanContext>,
    od: &ODResult,
    frame_code: i32,
) -> Result<DeliveredBasis, String> {
    let mut basis = deliver_basis_for(
        ctx,
        &od.orbit,
        od.covariance,
        od.covariance_9x9,
        od.solved_covariance,
        frame_code,
    )?;
    // The posterior rides the same basis; its 6x6 is read off its own joint.
    let post_cov = od
        .posterior
        .uncertainty(0)
        .map(|u| u.state_block())
        .ok_or_else(|| "the fit's posterior carries no covariance".to_string())?;
    let post = deliver_basis_for(ctx, &od.posterior, post_cov, None, None, frame_code)?;
    post.state_of(&od.posterior)?;
    basis.posterior = Some(Box::new(post));
    // The other law's fit, when the fit carries one, rides the same delivery.
    if let Some(alt) = &od.alternate_law_fit {
        basis.alternate_law = Some(Box::new(deliver_basis(ctx, alt, frame_code)?));
    }
    Ok(basis)
}

/// [`deliver_basis`] for one orbit and the covariance surfaces that go with it.
fn deliver_basis_for(
    ctx: Option<&EmpyreanContext>,
    od_orbit: &Orbits<AU>,
    od_covariance: [[f64; 6]; 6],
    od_covariance_9x9: Option<[[f64; 9]; 9]>,
    od_solved_covariance: Option<SolvedCovariance>,
    frame_code: i32,
) -> Result<DeliveredBasis, String> {
    use empyrean_core::determination::EngineUncertaintyMethod;
    let target_frame =
        empyrean_core::convert::int_to_frame(frame_code).map_err(|e| e.to_string())?;
    let need_ctx = |what: &str| -> Result<&EmpyreanContext, String> {
        ctx.ok_or_else(|| {
            format!("{what} needs the engine context, which this entry point does not carry")
        })
    };
    let (_id, coord) = od_orbit
        .get(0)
        .ok_or_else(|| "OD result orbit is empty".to_string())?;
    let rep = coord.representation();
    let origin = coord.origin();
    let mut cov6 = od_covariance;
    let mut cov9 = od_covariance_9x9;
    let mut solved = od_solved_covariance;
    let mut rotated: Option<Orbits<AU>> = None;
    if coord.frame() != target_frame {
        let legacy = cov9.is_some() || solved.is_some();
        if legacy && rep != CoordinateRepresentation::Cartesian {
            return Err(format!(
                "frame {target_frame:?} requested with a {rep:?} output representation, \
                 but the fit carries a solved-parameter covariance that is re-expressed only \
                 by the Cartesian rotation: request Cartesian output or the fit's own frame"
            ));
        }
        let ctx = need_ctx("the frame rotation")?;
        let t = od_orbit
            .transform(
                rep,
                target_frame,
                origin,
                None,
                ctx.gm(),
                &EngineUncertaintyMethod::FirstOrder,
            )
            .map_err(|e| format!("frame rotation of the fitted orbit failed: {e}"))?;
        if let Some(w) = t.warnings.first() {
            return Err(format!(
                "the frame rotation raised {} warning(s) and this result carries no warnings \
                 channel; first: {w}",
                t.warnings.len()
            ));
        }
        cov6 = match t.orbits.uncertainty(0) {
            Some(u) => u.state_block(),
            None => return Err("the rotated orbit lost its covariance".to_string()),
        };
        if legacy {
            let r = frame_rotation(ctx, coord.time().mjd_tdb(), coord.frame(), target_frame)?;
            cov9 = cov9.map(|m| rotate_state_axes(&m, &r));
            solved = solved.map(|sc| SolvedCovariance {
                matrix: rotate_state_axes(&sc.matrix, &r),
                ..sc
            });
        }
        rotated = Some(t.orbits);
    }
    let orbit = rotated.as_ref().unwrap_or(od_orbit);
    let (_id, coord) = orbit
        .get(0)
        .ok_or_else(|| "OD result orbit is empty".to_string())?;
    // Elements in the delivered representation, angles in degrees.
    let mut elements = match coord {
        Coordinates::Cartesian(c) => [c.x, c.y, c.z, c.vx, c.vy, c.vz],
        Coordinates::Keplerian(k) => [k.a, k.e, k.i, k.raan, k.ap, k.ma],
        Coordinates::Cometary(c) => [c.q, c.e, c.i, c.raan, c.ap, c.tp],
        Coordinates::Spherical(_) => {
            return Err("a Spherical OD result has no delivery basis".to_string());
        }
    };
    let angular = rep.angular_element_indices();
    for &a in angular {
        elements[a] = elements[a].to_degrees();
    }
    if !angular.is_empty() {
        scale_angular_axes(&mut cov6, angular, 180.0 / std::f64::consts::PI);
        if let Some(m) = cov9.as_mut() {
            scale_angular_axes(m, angular, 180.0 / std::f64::consts::PI);
        }
        if let Some(sc) = solved.as_mut() {
            scale_angular_axes(&mut sc.matrix, angular, 180.0 / std::f64::consts::PI);
        }
    }
    // The Cartesian state fields: the delivered orbit itself, or its
    // Cartesian image in the same frame.
    let cart: Option<Orbits<AU>> = if rep == CoordinateRepresentation::Cartesian {
        None
    } else {
        let ctx = need_ctx("the Cartesian image of a non-Cartesian result")?;
        let t = orbit
            .transform(
                CoordinateRepresentation::Cartesian,
                coord.frame(),
                coord.origin(),
                None,
                ctx.gm(),
                &EngineUncertaintyMethod::FirstOrder,
            )
            .map_err(|e| format!("Cartesian image of the delivered orbit failed: {e}"))?;
        Some(t.orbits)
    };
    let basis = DeliveredBasis {
        rotated,
        cart,
        elements,
        representation: rep,
        covariance: cov6,
        covariance_9x9: cov9,
        solved_covariance: solved,
        posterior: None,
        alternate_law: None,
    };
    // Build the state once here so a result that cannot be expressed is
    // refused at delivery, not half-written.
    basis.state_of(od_orbit)?;
    Ok(basis)
}

fn od_orbit_to_propagated(
    orbit: &Orbits<AU>,
    covariance: &[[f64; 6]; 6],
) -> Result<EmpyreanPropagatedState, String> {
    let (_id, coord) = orbit
        .get(0)
        .ok_or_else(|| "OD result orbit is empty".to_string())?;
    let (epoch, x, y, z, vx, vy, vz, frame, origin) = match coord {
        Coordinates::Cartesian(c) => (c.t, c.x, c.y, c.z, c.vx, c.vy, c.vz, c.frame, c.origin),
        _ => return Err("OD result orbit is not in Cartesian representation".to_string()),
    };
    Ok(EmpyreanPropagatedState {
        epoch_mjd_tdb: epoch.mjd_tdb(),
        x,
        y,
        z,
        vx,
        vy,
        vz,
        origin: origin.naif_id(),
        frame: frame_to_int(frame),
        covariance: *covariance,
        has_covariance: 1,
        stm: [[0.0; 6]; 6],
        has_stm: 0,
        stt: [[[0.0; 6]; 6]; 6],
        has_stt: 0,
        resolved_kind: 0,
        // Absent at construction: `write_orbit_covariance` fills it
        // from the fitted orbit once the result struct exists.
        orbit_cov: crate::joint::empty_packed_joint(),
        // An OD fit's covariance is linear, never a mixture.
        has_mixture_tally: 0,
        mixture_tally: crate::joint::absent_mixture_tally(),
        covariance_refusal: crate::propagate::EmpyreanRowRefusal::none(),
    })
}

/// Translate one C disposition byte into the engine's
/// [`ParamDisposition`].
///
/// **Strict**: `0`, `1` and `2` are accepted and everything else is
/// refused, naming the field, the value and the legal set. A bare
/// non-zero test would be the same silent widening this tri-state
/// exists to remove, one layer down, and it would swallow a *future*
/// fourth disposition (a conditioned axis, say) as "solved" rather than
/// failing on a library that cannot perform it.
fn param_disposition_from_c(v: u8, field: &str) -> Result<ParamDisposition, String> {
    match v {
        EMPYREAN_PARAM_FIXED => Ok(ParamDisposition::Fixed),
        EMPYREAN_PARAM_SOLVED => Ok(ParamDisposition::Solved),
        EMPYREAN_PARAM_CONSIDERED => Ok(ParamDisposition::Considered),
        other => Err(format!(
            "solve_for_flags.{field} = {other} is not a parameter disposition; the legal \
             values are {EMPYREAN_PARAM_FIXED} (fixed), {EMPYREAN_PARAM_SOLVED} (solved) \
             and {EMPYREAN_PARAM_CONSIDERED} (considered)"
        )),
    }
}

/// Translate the engine's [`ParamDisposition`] into its C byte.
///
/// Total by construction; every variant maps, so a disposition the
/// engine grows later is a compile error here rather than a value that
/// crosses the ABI wearing another's meaning.
fn param_disposition_to_c(d: ParamDisposition) -> u8 {
    match d {
        ParamDisposition::Fixed => EMPYREAN_PARAM_FIXED,
        ParamDisposition::Solved => EMPYREAN_PARAM_SOLVED,
        ParamDisposition::Considered => EMPYREAN_PARAM_CONSIDERED,
    }
}

/// Read the per-axis disposition struct into scott's [`SolveFor`].
///
/// Every byte is validated: an out-of-range value on any axis, or on any
/// entry of the thrust array, refuses the call by name and value rather
/// than resolving to something the caller did not ask for.
fn solve_for_from_c(f: &EmpyreanSolveFor) -> Result<SolveFor, String> {
    let mut thrust = [ParamDisposition::Fixed; EMPYREAN_MAX_THRUST_SEGMENTS];
    for (i, d) in f.thrust_dispositions.iter().enumerate() {
        thrust[i] = param_disposition_from_c(*d, &format!("thrust_dispositions[{i}]"))?;
    }
    Ok(SolveFor {
        marsden: [
            param_disposition_from_c(f.marsden[0], "marsden[0]")?,
            param_disposition_from_c(f.marsden[1], "marsden[1]")?,
            param_disposition_from_c(f.marsden[2], "marsden[2]")?,
        ],
        dt: param_disposition_from_c(f.dt, "dt")?,
        amrat: param_disposition_from_c(f.amrat, "amrat")?,
        thrust,
    })
}

/// Flatten scott's [`SolveFor`] into the C disposition struct, for the
/// result path's echo of the partition the fit actually ran.
fn solve_for_to_c(s: &SolveFor) -> EmpyreanSolveFor {
    let mut thrust_dispositions = [EMPYREAN_PARAM_FIXED; EMPYREAN_MAX_THRUST_SEGMENTS];
    for (i, d) in s.thrust.iter().enumerate() {
        thrust_dispositions[i] = param_disposition_to_c(*d);
    }
    EmpyreanSolveFor {
        marsden: s.marsden.map(param_disposition_to_c),
        dt: param_disposition_to_c(s.dt),
        amrat: param_disposition_to_c(s.amrat),
        thrust_dispositions,
    }
}

fn int_to_solve_for(v: i32) -> Result<SolveForParams, String> {
    match v {
        EMPYREAN_SOLVE_FOR_STATE_ONLY => Ok(SolveForParams::state_only()),
        EMPYREAN_SOLVE_FOR_STATE_AND_NONGRAV => Ok(SolveForParams::state_and_non_grav()),
        EMPYREAN_SOLVE_FOR_AUTO => Ok(SolveForParams::Auto),
        EMPYREAN_SOLVE_FOR_EXPLICIT => Err(
            "solve_for = EXPLICIT (3) requires the per-axis dispositions \
             (marsden / dt / amrat / thrust_dispositions); pass them via the \
             EmpyreanSolveFor struct on EmpyreanODConfig"
                .to_string(),
        ),
        other => Err(format!("unknown solve_for code: {other}")),
    }
}

/// Map the config photometry-model code (`EMPYREAN_PHOTOMETRY_MODEL_*`)
/// to scott's [`PhotometryModel`].
fn photometry_model_from_int(v: i32) -> Result<PhotometryModel, String> {
    match v {
        EMPYREAN_PHOTOMETRY_MODEL_AUTO => Ok(PhotometryModel::Auto),
        EMPYREAN_PHOTOMETRY_MODEL_HONLY => Ok(PhotometryModel::HOnly),
        EMPYREAN_PHOTOMETRY_MODEL_HG => Ok(PhotometryModel::HG),
        EMPYREAN_PHOTOMETRY_MODEL_HG12 => Ok(PhotometryModel::HG12),
        EMPYREAN_PHOTOMETRY_MODEL_HG1G2 => Ok(PhotometryModel::HG1G2),
        other => Err(format!("unknown photometry model code: {other}")),
    }
}

/// Build a scott [`PhotometryConfig`] from the C request. Sentinel rule:
/// `0` / `0.0` on a tuning field requests the upstream default.
pub(crate) fn photometry_config_from_c(
    c: &EmpyreanPhotometryConfig,
) -> Result<PhotometryConfig, String> {
    let mut pc = PhotometryConfig {
        model: photometry_model_from_int(c.model)?,
        ..PhotometryConfig::default()
    };
    if c.sigma_lightcurve > 0.0 {
        pc.sigma_lightcurve = c.sigma_lightcurve;
    }
    pc.include_rejected = c.include_rejected != 0;
    if c.max_irls_iterations > 0 {
        pc.max_irls_iterations = c.max_irls_iterations as usize;
    }
    if c.huber_k > 0.0 {
        pc.huber_k = c.huber_k;
    }
    // Band→V conversions: start from the MPC Magnitude Bands table (the
    // default) and apply each supplied row on top. Zero rows leaves the
    // fit on the MPC table. A supplied row replaces an existing code or
    // adds one the default does not carry (the LSST `L*` codes, …).
    if !c.band_conversions.is_null() && c.band_conversions_len > 0 {
        let rows =
            unsafe { std::slice::from_raw_parts(c.band_conversions, c.band_conversions_len) };
        let mut table = BandConversions::default();
        for (i, row) in rows.iter().enumerate() {
            if row.code.is_null() {
                return Err(format!("band_conversions[{i}].code is null"));
            }
            let code = unsafe { CStr::from_ptr(row.code) }
                .to_str()
                .map_err(|_| format!("band_conversions[{i}].code is not valid UTF-8"))?;
            table = table.with(
                code,
                BandConversion {
                    offset_to_v: row.offset_to_v,
                    sigma: row.sigma,
                },
            );
        }
        pc.band_conversions = table;
    }
    Ok(pc)
}

fn int_to_coord_rep(v: i32) -> Result<CoordinateRepresentation, String> {
    match v {
        EMPYREAN_REPRESENTATION_CARTESIAN => Ok(CoordinateRepresentation::Cartesian),
        EMPYREAN_REPRESENTATION_KEPLERIAN => Ok(CoordinateRepresentation::Keplerian),
        EMPYREAN_REPRESENTATION_COMETARY => Ok(CoordinateRepresentation::Cometary),
        EMPYREAN_REPRESENTATION_SPHERICAL => Ok(CoordinateRepresentation::Spherical),
        other => Err(format!("unknown output_representation code: {other}")),
    }
}

/// Decode [`EmpyreanWeightingLayer::nightly_scope`]; an unknown value is
/// refused by name, never read as the default.
fn nightly_scope_from_c(v: u8) -> Result<empyrean_core::determination::NightlyScope, String> {
    use empyrean_core::determination::NightlyScope;
    match v {
        EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW => Ok(NightlyScope::EveryRow),
        EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS => Ok(NightlyScope::CcdRows),
        other => Err(format!(
            "unsupported nightly_scope = {other} (expected EVERY_ROW = {} / CCD_ROWS = {})",
            EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW, EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS
        )),
    }
}

/// Decode [`EmpyreanWeightingLayer::sigma_scope`]; an unknown value is
/// refused by name, never read as the default.
fn sigma_scope_from_c(v: u8) -> Result<empyrean_core::determination::SigmaScope, String> {
    use empyrean_core::determination::SigmaScope;
    match v {
        EMPYREAN_SIGMA_SCOPE_EVERY_ROW => Ok(SigmaScope::EveryRow),
        EMPYREAN_SIGMA_SCOPE_STATED_ONLY => Ok(SigmaScope::StatedOnly),
        other => Err(format!(
            "unsupported sigma_scope = {other} (expected EVERY_ROW = {} / STATED_ONLY = {})",
            EMPYREAN_SIGMA_SCOPE_EVERY_ROW, EMPYREAN_SIGMA_SCOPE_STATED_ONLY
        )),
    }
}

/// Decode [`EmpyreanWeightingLayer::nightly_scheme`]; an unknown value is
/// refused by name, never read as the default.
fn nightly_scheme_from_c(
    v: u8,
) -> Result<empyrean_core::determination::NightlyDeweighting, String> {
    use empyrean_core::determination::NightlyDeweighting;
    match v {
        EMPYREAN_NIGHTLY_SCHEME_PAPER => Ok(NightlyDeweighting::VFCC2017),
        EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH => Ok(NightlyDeweighting::FullBatch),
        other => Err(format!(
            "unsupported nightly_scheme = {other} (expected PAPER = {} / FULL_BATCH = {})",
            EMPYREAN_NIGHTLY_SCHEME_PAPER, EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH
        )),
    }
}

pub(crate) fn build_weighting_from_c(
    c: &EmpyreanWeightingConfig,
) -> Result<Option<empyrean_core::determination::WeightingConfig>, String> {
    use empyrean_core::determination::{SigmaPolicy, WeightingConfig, WeightingLayer};
    use empyrean_core::time::Epoch;

    if c.enabled == 0 && c.preset_nightly_off != 0 {
        return Err(
            "weighting.preset_nightly_off is set, but weighting is disabled (enabled = 0): \
             there is no preset whose nightly law could be removed"
                .to_string(),
        );
    }
    if c.enabled == 0 {
        // Weighting disabled is one sigma on every row: `default_sigma_arcsec`
        // (1" when unset), the engine's uniform primitive under the
        // `Replace` policy, so a row's own stated sigma is overwritten too.
        // Under `DefaultOnly` the sigma would fill only the rows that state
        // none and every other row would keep its own, which is not uniform.
        // The global law is honoured beside it: a non-Gaussian law over the
        // uniform sigma, and the covariance information choice.
        let law = noise_model_from_c(&c.noise_model)?;
        let sigma = c.default_sigma_arcsec;
        if sigma < 0.0 || !sigma.is_finite() {
            return Err(format!(
                "weighting default_sigma_arcsec must be finite and >= 0 \
                 (0.0 means \"unset\", resolving to 1.0 arcsec); got {sigma}"
            ));
        }
        let mut wcfg = WeightingConfig::uniform(if sigma > 0.0 { sigma } else { 1.0 });
        wcfg.sigma_policy = SigmaPolicy::Replace;
        wcfg.noise_model = law;
        wcfg.covariance_information = covariance_information_from_c(c.covariance_information)?;
        return Ok(Some(wcfg));
    }

    // `preset = NONE` means exactly what it says: no preset rules, the
    // caller's `default_sigma_arcsec` applies uniformly (Replace
    // policy unless `sigma_policy` overrides it). There is NO silent
    // substitution of the production preset; a caller who wants VFCC2017
    // must request it. (A zero-initialized struct never reaches this
    // code: `enabled = 0` returns above, i.e. zero-init = weighting
    // disabled, not the production default.)
    // `default_sigma_arcsec` splits into a real "unset" state and a caller
    // bug. Exactly 0.0 is the documented zero-init sentinel and resolves to
    // 1 arcsec; anything negative or non-finite is not a sentinel, it is a
    // nonsense sigma, and silently reading it as 1 arcsec would fit the arc
    // against a weight the caller never asked for.
    if c.default_sigma_arcsec < 0.0 || c.default_sigma_arcsec.is_nan() {
        return Err(format!(
            "weighting default_sigma_arcsec must be finite and >= 0 \
             (0.0 means \"unset\", resolving to 1.0 arcsec); got {}",
            c.default_sigma_arcsec
        ));
    }
    if c.default_sigma_arcsec.is_infinite() {
        return Err(
            "weighting default_sigma_arcsec must be finite (0.0 means \"unset\", \
             resolving to 1.0 arcsec); got inf"
                .to_string(),
        );
    }
    let mut wcfg = match c.preset {
        // `preset = NONE` is scott's explicit uniform primitive, not a
        // hand-assembled lookalike: it routes through
        // `WeightingConfig::uniform`, which is the one definition of "no
        // preset" the engine owns: `default_sigma_arcsec` on every row,
        // `SigmaPolicy::DefaultOnly` (no floors), and `FloorsTable::Custom`
        // (a caller-assembled chain carries no published-table identity).
        // Spelling it out here duplicated that definition and let the two
        // drift; the primitive cannot. `noise_model` /
        // `covariance_information` are overwritten uniformly for every
        // preset arm below from the C request, so the primitive's defaults
        // for them are placeholders this block never delivers.
        EMPYREAN_WEIGHTING_PRESET_NONE => {
            // Uniform is one sigma on every row, so the stated sigma is
            // replaced too (`Replace`); the primitive's own `DefaultOnly`
            // would give a row that states a sigma its own. A caller who
            // wants the stated sigma kept names `sigma_policy` explicitly.
            let mut uniform = WeightingConfig::uniform(if c.default_sigma_arcsec > 0.0 {
                c.default_sigma_arcsec
            } else {
                1.0
            });
            uniform.sigma_policy = SigmaPolicy::Replace;
            uniform
        }
        EMPYREAN_WEIGHTING_PRESET_VFCC2017 => {
            WeightingConfig::veres_farnocchia_chesley_chamberlin_2017()
        }
        EMPYREAN_WEIGHTING_PRESET_EMPYREAN => WeightingConfig::empyrean_default(),
        other => {
            return Err(format!(
                "unsupported weighting.preset = {other} (expected NONE = {} / VFCC2017 = {} / EMPYREAN = {})",
                EMPYREAN_WEIGHTING_PRESET_NONE,
                EMPYREAN_WEIGHTING_PRESET_VFCC2017,
                EMPYREAN_WEIGHTING_PRESET_EMPYREAN,
            ));
        }
    };

    if c.sigma_policy >= 0 {
        wcfg.sigma_policy = match c.sigma_policy {
            EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY => SigmaPolicy::DefaultOnly,
            EMPYREAN_SIGMA_POLICY_FLOOR => SigmaPolicy::Floor,
            EMPYREAN_SIGMA_POLICY_REPLACE => SigmaPolicy::Replace,
            other => {
                return Err(format!(
                    "unsupported weighting.sigma_policy = {other} (expected DEFAULT_ONLY = {} / \
                     FLOOR = {} / REPLACE = {}, or -1 for the preset's own)",
                    EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY,
                    EMPYREAN_SIGMA_POLICY_FLOOR,
                    EMPYREAN_SIGMA_POLICY_REPLACE
                ));
            }
        };
    }

    // The global error law and its posterior-information choice ride every
    // preset arm identically; the presets set the σ table, not the law.
    wcfg.noise_model = noise_model_from_c(&c.noise_model)?;
    wcfg.covariance_information = covariance_information_from_c(c.covariance_information)?;

    let mut caller_nightly_present = false;
    if c.num_additional_layers > 0 && !c.additional_layers.is_null() {
        let slice =
            unsafe { std::slice::from_raw_parts(c.additional_layers, c.num_additional_layers) };
        let mut user_layers: Vec<WeightingLayer> = Vec::with_capacity(slice.len());
        for (idx, layer) in slice.iter().enumerate() {
            let parsed = match layer.kind {
                EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE => {
                    // Strict obs_code decode. Station matching is exact
                    // and case-sensitive, so a malformed code silently
                    // matches nothing (or, after lossy repair/trim, the
                    // WRONG station), reject instead of repairing.
                    let nul = layer
                        .obs_code
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(layer.obs_code.len());
                    if layer.obs_code[nul..].iter().any(|&b| b != 0) {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: obs_code has non-zero bytes \
                             after the NUL terminator ({:?}); pack the code left-aligned and \
                             NUL-pad",
                            layer.obs_code
                        ));
                    }
                    let code = match std::str::from_utf8(&layer.obs_code[..nul]) {
                        Ok(s) => s,
                        Err(_) => {
                            return Err(format!(
                                "weighting.additional_layers[{idx}]: obs_code bytes {:?} are \
                                 not valid UTF-8",
                                &layer.obs_code[..nul]
                            ));
                        }
                    };
                    if code.is_empty() {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: ObservatoryRule has empty \
                             obs_code"
                        ));
                    }
                    if !code.chars().all(|ch| ch.is_ascii_graphic()) {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: obs_code {code:?} must be \
                             printable ASCII with no whitespace, MPC station matching is \
                             exact and case-sensitive"
                        ));
                    }
                    let start_epoch = if layer.start_epoch_mjd_tdb.is_finite() {
                        Some(Epoch::from_mjd(layer.start_epoch_mjd_tdb))
                    } else {
                        None
                    };
                    let end_epoch = if layer.end_epoch_mjd_tdb.is_finite() {
                        Some(Epoch::from_mjd(layer.end_epoch_mjd_tdb))
                    } else {
                        None
                    };
                    // A non-positive or non-finite scale was previously
                    // clamped to 1.0 silently (and +inf sailed through,
                    // yielding NaN/-0.0 chi2). Weight scaling is a
                    // physical claim about the observations; reject
                    // instead of substituting.
                    if !layer.scale.is_finite() || layer.scale <= 0.0 {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: ObservatoryRule scale must be \
                             finite and > 0, got {}; use 1.0 for no scaling",
                            layer.scale
                        ));
                    }
                    // σ is optional: a NaN pair is a law-only / scale-only
                    // rule that carries no σ of its own (it inherits the
                    // preset or reported σ). Both axes must agree; exactly
                    // one NaN is a caller mistake, not a documented state.
                    let ra_nan = layer.sigma_ra_arcsec.is_nan();
                    let dec_nan = layer.sigma_dec_arcsec.is_nan();
                    let sigma = match (ra_nan, dec_nan) {
                        (true, true) => None,
                        (false, false) => Some([layer.sigma_ra_arcsec, layer.sigma_dec_arcsec]),
                        _ => {
                            return Err(format!(
                                "weighting.additional_layers[{idx}]: ObservatoryRule sigma_ra_arcsec \
                                 and sigma_dec_arcsec must both be finite (a σ-carrying rule) or \
                                 both NaN (a law-only / scale-only rule); got ({}, {})",
                                layer.sigma_ra_arcsec, layer.sigma_dec_arcsec
                            ));
                        }
                    };
                    // Per-station error law: a presence flag guards it so a
                    // zero-initialized layer INHERITS the global law rather
                    // than forcing Gaussian on its station.
                    let noise_model = if layer.has_noise_model != 0 {
                        Some(
                            noise_model_from_c(&layer.noise_model)
                                .map_err(|e| format!("weighting.additional_layers[{idx}]: {e}"))?,
                        )
                    } else {
                        None
                    };
                    if layer.nightly_scope != EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: OBSERVATORY_RULE does not \
                             read nightly_scope (it scopes a NIGHTLY_DEWEIGHTING layer); leave \
                             it 0"
                        ));
                    }
                    if layer.nightly_scheme != EMPYREAN_NIGHTLY_SCHEME_PAPER {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: OBSERVATORY_RULE does not \
                             read nightly_scheme (it selects the law of a NIGHTLY_DEWEIGHTING \
                             layer); leave it 0"
                        ));
                    }
                    let sigma_scope = sigma_scope_from_c(layer.sigma_scope)
                        .map_err(|e| format!("weighting.additional_layers[{idx}]: {e}"))?;
                    if sigma_scope == empyrean_core::determination::SigmaScope::StatedOnly
                        && sigma.is_none()
                    {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: sigma_scope STATED_ONLY scopes \
                             a rule's sigma, but this rule carries none (a NaN pair); give it a \
                             sigma or leave sigma_scope 0"
                        ));
                    }
                    WeightingLayer::ObservatoryRule {
                        obs_code: code.to_string(),
                        sigma,
                        sigma_scope,
                        start_epoch,
                        end_epoch,
                        scale: layer.scale,
                        // A caller-written rule carries no published-table
                        // stamp; the σ it reports is `Layer`, never `Preset`.
                        preset: None,
                        noise_model,
                    }
                }
                EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING => {
                    // NightlyDeweighting reads ONLY max_gap_days. The
                    // ObservatoryRule fields have no effect on this
                    // kind, rather than accept-and-ignore them (the
                    // caller believes they scoped the layer; the
                    // scoping silently never happens), reject loudly.
                    if layer.obs_code.iter().any(|&b| b != 0) {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             support obs_code scoping (nightly de-weighting groups per station \
                             internally and always applies to every station); leave obs_code \
                             zeroed, or use an OBSERVATORY_RULE layer for per-station sigmas"
                        ));
                    }
                    if layer.sigma_ra_arcsec != 0.0 || layer.sigma_dec_arcsec != 0.0 {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             read sigma_ra_arcsec/sigma_dec_arcsec; set them to 0.0, or use an \
                             OBSERVATORY_RULE layer to assign sigmas"
                        ));
                    }
                    let epoch_set = |v: f64| v.is_finite() && v != 0.0;
                    if epoch_set(layer.start_epoch_mjd_tdb) || epoch_set(layer.end_epoch_mjd_tdb) {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             support a time range (start/end_epoch_mjd_tdb are not read); set \
                             them to NaN or 0.0"
                        ));
                    }
                    if layer.scale != 0.0 {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             read scale; set it to 0.0"
                        ));
                    }
                    // Previously 0.0 (and any non-positive/NaN value)
                    // silently became the 0.5-day default. Same-night
                    // grouping is a physical claim; reject instead of
                    // substituting.
                    if !layer.max_gap_days.is_finite() || layer.max_gap_days <= 0.0 {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING \
                             max_gap_days must be finite and > 0 (days), got {}; the \
                             production default is 0.5",
                            layer.max_gap_days
                        ));
                    }
                    if layer.sigma_scope != EMPYREAN_SIGMA_SCOPE_EVERY_ROW {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             read sigma_scope (it scopes an OBSERVATORY_RULE layer's sigma); \
                             leave it 0"
                        ));
                    }
                    if layer.has_noise_model != 0 {
                        return Err(format!(
                            "weighting.additional_layers[{idx}]: NIGHTLY_DEWEIGHTING does not \
                             carry a noise model (the error law is per station, not per nightly \
                             layer); leave has_noise_model = 0, or set the law on an \
                             OBSERVATORY_RULE layer or the global weighting.noise_model"
                        ));
                    }
                    WeightingLayer::NightlyDeweighting {
                        max_gap_days: layer.max_gap_days,
                        scheme: nightly_scheme_from_c(layer.nightly_scheme)
                            .map_err(|e| format!("weighting.additional_layers[{idx}]: {e}"))?,
                        scope: nightly_scope_from_c(layer.nightly_scope)
                            .map_err(|e| format!("weighting.additional_layers[{idx}]: {e}"))?,
                    }
                }
                other => {
                    return Err(format!(
                        "unsupported weighting layer kind = {other} (expected OBSERVATORY_RULE = {} / NIGHTLY_DEWEIGHTING = {})",
                        EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE,
                        EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING,
                    ));
                }
            };
            user_layers.push(parsed);
        }
        // User layers must be able to override preset rules. scott's sigma
        // resolution is first-match-wins over the layer chain and the
        // preset rules are time-unbounded, so a user rule placed AFTER the
        // preset could never win its station. Assemble through
        // `WeightingConfig::with_user_layers_first`, scott's ONE assembly
        // point for mixing caller rules into a preset, rather than
        // appending by hand: the user layers go ahead of the preset chain
        // (relative order preserved) so user rules take their stations and
        // the preset stays the fallback, in both σ and law. Doing it by
        // hand here reads like composition but is a second definition of
        // the one ordering contract; the primitive cannot drift from it.
        //
        // The preset ends with the paper's nightly law. A caller's own
        // nightly layer takes ITS place, in gap and in scope: the preset's is
        // removed first, so the two never both apply and a station rule
        // alone keeps the preset's law. Two caller nightly layers are
        // refused below.
        let caller_nightly = user_layers
            .iter()
            .filter(|l| matches!(l, WeightingLayer::NightlyDeweighting { .. }))
            .count();
        caller_nightly_present = caller_nightly > 0;
        if caller_nightly > 1 {
            return Err(format!(
                "weighting layer chain contains {caller_nightly} NIGHTLY_DEWEIGHTING layers; \
                 each additional pass compounds the per-night de-weighting multiplicatively, \
                 include exactly one"
            ));
        }
        if caller_nightly == 1 {
            wcfg.layers
                .retain(|l| !matches!(l, WeightingLayer::NightlyDeweighting { .. }));
        }
        wcfg = wcfg.with_user_layers_first(user_layers);
    }
    if c.preset_nightly_off > 1 {
        return Err(format!(
            "unsupported weighting.preset_nightly_off = {} (expected 0 = keep the preset's \
             nightly law / 1 = remove it)",
            c.preset_nightly_off
        ));
    }
    if c.preset_nightly_off == 1 {
        // The preset's own nightly layer is what is removed, so a request
        // that has none to remove, or that also carries a nightly layer of
        // the caller's, contradicts itself: refused, never read as one side.
        if c.preset == EMPYREAN_WEIGHTING_PRESET_NONE {
            return Err(
                "weighting.preset_nightly_off = 1, but preset NONE has no nightly layer to \
                 remove"
                    .to_string(),
            );
        }
        if caller_nightly_present {
            return Err(
                "weighting.preset_nightly_off = 1 contradicts the NIGHTLY_DEWEIGHTING layer in \
                 additional_layers, which takes the preset's place; drop one of them"
                    .to_string(),
            );
        }
        wcfg.layers
            .retain(|l| !matches!(l, WeightingLayer::NightlyDeweighting { .. }));
    }

    // Whatever the assembly, the chain carries at most one nightly layer.
    let nightly_count = wcfg
        .layers
        .iter()
        .filter(|l| matches!(l, WeightingLayer::NightlyDeweighting { .. }))
        .count();
    if nightly_count > 1 {
        return Err(format!(
            "weighting layer chain contains {nightly_count} NIGHTLY_DEWEIGHTING layers; each \
             additional pass compounds the per-night de-weighting multiplicatively, include \
             exactly one"
        ));
    }

    Ok(Some(wcfg))
}

/// Three-state debiasing decision from the C ABI surface.
///
/// The conversion has to differentiate "user said disable" (which should
/// override scott's default) from "user said use the default" (which
/// should leave scott's lazy-loaded default in place). A bare
/// `Result<Option<Arc<DebiasingTable>>, _>` collapses those two cases
/// onto `Ok(None)`, so the caller would silently disable debiasing when
/// the user expected the production default.
enum DebiasingChoice {
    /// `enabled = 1` + null `bias_dat_path`: leave `cfg.debiasing` at
    /// scott's `ODConfig::default()` value (lazy-loads `bias.dat` from
    /// the platform data directory, e.g.
    /// `~/.local/share/empyrean/data/bias.dat` on Linux).
    KeepDefault,
    /// `enabled = 0`: explicit disable.
    Disable,
    /// `enabled = 1` + explicit path: load the table from disk.
    Override(std::sync::Arc<empyrean_core::determination::DebiasingTable>),
}

fn build_debiasing_from_c(c: &EmpyreanDebiasingConfig) -> Result<DebiasingChoice, String> {
    use empyrean_core::determination::{DebiasingResolution, DebiasingTable};
    use std::ffi::CStr;
    use std::sync::Arc;

    if c.enabled == 0 {
        return Ok(DebiasingChoice::Disable);
    }

    if c.table_id != EMPYREAN_DEBIASING_TABLE_EFCC2020 {
        return Err(format!(
            "unsupported debiasing.table_id = {} (expected EFCC2020 = {})",
            c.table_id, EMPYREAN_DEBIASING_TABLE_EFCC2020,
        ));
    }
    let resolution = match c.resolution {
        EMPYREAN_DEBIASING_RESOLUTION_STANDARD => DebiasingResolution::Standard,
        EMPYREAN_DEBIASING_RESOLUTION_HIRES => DebiasingResolution::Hires,
        other => {
            return Err(format!(
                "unsupported debiasing.resolution = {other} (expected STANDARD = {} / HIRES = {})",
                EMPYREAN_DEBIASING_RESOLUTION_STANDARD, EMPYREAN_DEBIASING_RESOLUTION_HIRES,
            ));
        }
    };

    if c.bias_dat_path.is_null() {
        // The default lookup loads the standard table only. A request for
        // the high-resolution table without its path would be answered with
        // the standard one, so it is refused by name instead.
        if resolution != DebiasingResolution::Standard {
            return Err(
                "debiasing.resolution HIRES needs debiasing.bias_dat_path: the default lookup \
                 loads the standard-resolution table only"
                    .to_string(),
            );
        }
        return Ok(DebiasingChoice::KeepDefault);
    }

    let path_cstr = unsafe { CStr::from_ptr(c.bias_dat_path) };
    let path = path_cstr
        .to_str()
        .map_err(|e| format!("debiasing.bias_dat_path is not valid UTF-8: {e}"))?;

    let dir = std::path::Path::new(path)
        .parent()
        .ok_or_else(|| format!("debiasing.bias_dat_path has no parent directory: {path}"))?;

    DebiasingTable::load(dir, resolution)
        .map(Arc::new)
        .map(DebiasingChoice::Override)
        .map_err(|e| format!("failed to load debiasing table from {path}: {e}"))
}

/// Decode the three-value [`EmpyreanRejectionConfig::enabled`] into scott's
/// tri-state `Option<bool>`: [`EMPYREAN_REJECTION_ENABLED_DEFAULT`] (0) =
/// engine default (`None`), [`EMPYREAN_REJECTION_ENABLED_ON`] (1) =
/// `Some(true)`, [`EMPYREAN_REJECTION_ENABLED_OFF`] (2) = `Some(false)`.
/// Any other value is a caller mistake, refused by name rather than clamped.
fn rejection_enabled_from_c(enabled: u8) -> Result<Option<bool>, String> {
    match enabled {
        EMPYREAN_REJECTION_ENABLED_DEFAULT => Ok(None),
        EMPYREAN_REJECTION_ENABLED_ON => Ok(Some(true)),
        EMPYREAN_REJECTION_ENABLED_OFF => Ok(Some(false)),
        other => Err(format!(
            "unsupported rejection.enabled = {other} (expected \
             EMPYREAN_REJECTION_ENABLED_DEFAULT = {EMPYREAN_REJECTION_ENABLED_DEFAULT}, \
             EMPYREAN_REJECTION_ENABLED_ON = {EMPYREAN_REJECTION_ENABLED_ON}, or \
             EMPYREAN_REJECTION_ENABLED_OFF = {EMPYREAN_REJECTION_ENABLED_OFF})"
        )),
    }
}

/// Build scott's [`RejectionConfig`] (the tri-state `enabled` paired with a
/// gate) from the C request struct. The `kind` selects the gate whether or
/// not rejection runs; the `Blunder` gate carries no thresholds, so its
/// `chi2_*` fields are ignored.
fn build_rejection_config_from_c(rej: &EmpyreanRejectionConfig) -> Result<RejectionConfig, String> {
    let enabled = rejection_enabled_from_c(rej.enabled)?;
    // A threshold that is not a number, or is negative, is a caller mistake:
    // refuse it by name rather than run the default in its place. The
    // documented sentinels are `0.0` (the default) for every threshold, and
    // exactly `-1.0` (the default, 1.0) for `lambda`, where `0.0` is a value
    // (adaptation off).
    let threshold = |name: &str, v: f64| -> Result<(), String> {
        if !v.is_finite() || v < 0.0 {
            Err(format!(
                "rejection.{name} = {v} is not a threshold (expected a finite value >= 0, \
                 or 0.0 for the default)"
            ))
        } else {
            Ok(())
        }
    };
    match rej.kind {
        EMPYREAN_REJECTION_KIND_ADAPTIVE => {
            threshold("chi2_base", rej.chi2_base)?;
            threshold("max_threshold", rej.max_threshold)?;
            if !rej.lambda.is_finite() || (rej.lambda < 0.0 && rej.lambda != -1.0) {
                return Err(format!(
                    "rejection.lambda = {} is not an information-loss weight (expected a \
                     finite value >= 0, or exactly -1.0 for the default 1.0)",
                    rej.lambda
                ));
            }
        }
        EMPYREAN_REJECTION_KIND_CMC2003 => {
            threshold("chi2_rej", rej.chi2_rej)?;
            threshold("chi2_rec", rej.chi2_rec)?;
        }
        _ => {}
    }
    let kind = match rej.kind {
        EMPYREAN_REJECTION_KIND_ADAPTIVE => {
            let mut r = AdaptiveRejectionConfig::default();
            if rej.chi2_base > 0.0 {
                r.chi2_base = rej.chi2_base;
            }
            if rej.lambda >= 0.0 {
                r.lambda = rej.lambda;
            }
            if rej.max_threshold > 0.0 {
                r.max_threshold = rej.max_threshold;
            }
            RejectionKind::Adaptive(r)
        }
        EMPYREAN_REJECTION_KIND_CMC2003 => {
            let mut r = CMC2003Config::default();
            if rej.chi2_rej > 0.0 {
                r.chi2_rej = rej.chi2_rej;
            }
            if rej.chi2_rec > 0.0 {
                r.chi2_rec = rej.chi2_rec;
            }
            r.validate().map_err(|e| format!("CMC2003 config: {e}"))?;
            RejectionKind::CMC2003(r)
        }
        EMPYREAN_REJECTION_KIND_BLUNDER => RejectionKind::Blunder,
        other => {
            return Err(format!(
                "unsupported rejection.kind = {other} (expected EMPYREAN_REJECTION_KIND_ADAPTIVE = {EMPYREAN_REJECTION_KIND_ADAPTIVE}, EMPYREAN_REJECTION_KIND_CMC2003 = {EMPYREAN_REJECTION_KIND_CMC2003}, or EMPYREAN_REJECTION_KIND_BLUNDER = {EMPYREAN_REJECTION_KIND_BLUNDER})"
            ));
        }
    };
    // The removal schedule: the engine's own choice (`None`, the rejection
    // loop picks worst-first and falls back by its swamping test) unless the
    // caller names one.
    let schedule = match rej.schedule {
        EMPYREAN_REJECTION_REQUEST_SCHEDULE_ENGINE => None,
        EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST => {
            Some(empyrean_core::determination::RejectionSchedule::WorstFirst)
        }
        EMPYREAN_REJECTION_REQUEST_SCHEDULE_SIMULTANEOUS => {
            Some(empyrean_core::determination::RejectionSchedule::Simultaneous)
        }
        other => {
            return Err(format!(
                "unsupported rejection.schedule = {other} (expected the engine's choice = {}, \
                 worst first = {}, or simultaneous = {})",
                EMPYREAN_REJECTION_REQUEST_SCHEDULE_ENGINE,
                EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST,
                EMPYREAN_REJECTION_REQUEST_SCHEDULE_SIMULTANEOUS
            ));
        }
    };
    if rej.has_max_rejected_rows > 1 {
        return Err(format!(
            "unsupported rejection.has_max_rejected_rows = {} (expected 0 = no cap / 1 = a cap)",
            rej.has_max_rejected_rows
        ));
    }
    if enabled == Some(false) {
        if schedule.is_some() {
            return Err(
                "rejection.schedule names a removal schedule, but rejection is off \
                 (enabled = OFF): no row is removed, so no schedule applies"
                    .to_string(),
            );
        }
        if rej.has_max_rejected_rows == 1 {
            return Err(
                "rejection.max_rejected_rows caps the rows rejection removes, but rejection is \
                 off (enabled = OFF)"
                    .to_string(),
            );
        }
    }
    Ok(RejectionConfig {
        enabled,
        kind,
        schedule,
    })
}

/// The cap on rows one rejection run may remove, from the C request: `None`
/// when no cap is requested, else the count (a cap of zero is a value).
fn max_rejected_rows_from_c(rej: &EmpyreanRejectionConfig) -> Result<Option<usize>, String> {
    if rej.has_max_rejected_rows == 0 {
        return Ok(None);
    }
    usize::try_from(rej.max_rejected_rows)
        .map(Some)
        .map_err(|_| {
            format!(
                "rejection.max_rejected_rows = {} does not fit this platform's row count",
                rej.max_rejected_rows
            )
        })
}

/// Decode an [`EmpyreanNoiseModel`] into scott's [`NoiseModel`], refusing
/// each malformed law by name: a `nu` on a Gaussian, a `nu ≤ 2` (or
/// non-finite) on a Student-t / night-scale, and an unknown tag. None of
/// these falls back to Gaussian.
fn noise_model_from_c(nm: &EmpyreanNoiseModel) -> Result<NoiseModel, String> {
    // A finite non-zero `nu` is "set"; 0.0 or NaN is "unset".
    let nu_is_set = nm.nu.is_finite() && nm.nu != 0.0;
    match nm.tag {
        EMPYREAN_NOISE_MODEL_GAUSSIAN => {
            if nu_is_set {
                return Err(format!(
                    "noise_model: the Gaussian law takes no degrees-of-freedom parameter, but nu \
                     = {} was set; use tag EMPYREAN_NOISE_MODEL_STUDENT_T for a heavy-tailed law",
                    nm.nu
                ));
            }
            Ok(NoiseModel::Gaussian)
        }
        EMPYREAN_NOISE_MODEL_STUDENT_T => {
            NoiseModel::student_t(nm.nu).map_err(|e| format!("noise_model: {e}"))
        }
        EMPYREAN_NOISE_MODEL_NIGHT_SCALE => {
            NoiseModel::night_scale(nm.nu).map_err(|e| format!("noise_model: {e}"))
        }
        other => Err(format!(
            "unknown noise_model tag = {other} (expected EMPYREAN_NOISE_MODEL_GAUSSIAN = {EMPYREAN_NOISE_MODEL_GAUSSIAN}, EMPYREAN_NOISE_MODEL_STUDENT_T = {EMPYREAN_NOISE_MODEL_STUDENT_T}, or EMPYREAN_NOISE_MODEL_NIGHT_SCALE = {EMPYREAN_NOISE_MODEL_NIGHT_SCALE})"
        )),
    }
}

/// Decode the [`EmpyreanWeightingConfig::covariance_information`] selector
/// into scott's [`CovarianceInformation`], refusing an unknown value.
fn covariance_information_from_c(v: u8) -> Result<CovarianceInformation, String> {
    match v {
        EMPYREAN_COVARIANCE_INFORMATION_OBSERVED => Ok(CovarianceInformation::Observed),
        EMPYREAN_COVARIANCE_INFORMATION_EXPECTED => Ok(CovarianceInformation::Expected),
        other => Err(format!(
            "unknown covariance_information = {other} (expected EMPYREAN_COVARIANCE_INFORMATION_OBSERVED = {EMPYREAN_COVARIANCE_INFORMATION_OBSERVED} or EMPYREAN_COVARIANCE_INFORMATION_EXPECTED = {EMPYREAN_COVARIANCE_INFORMATION_EXPECTED})"
        )),
    }
}

/// Encode a delivered row's [`NoiseModel`] as its C tag + ν (NaN for the
/// Gaussian law, which has no ν).
fn noise_model_to_c(nm: &NoiseModel) -> (u8, f64) {
    match nm {
        NoiseModel::Gaussian => (EMPYREAN_NOISE_MODEL_GAUSSIAN, f64::NAN),
        NoiseModel::StudentT { nu } => (EMPYREAN_NOISE_MODEL_STUDENT_T, *nu),
        NoiseModel::NightScale { nu } => (EMPYREAN_NOISE_MODEL_NIGHT_SCALE, *nu),
    }
}

/// Encode the outlier-rejection gate a fit was configured with as its C tag.
fn rejection_kind_to_c(kind: &RejectionKind) -> u8 {
    match kind {
        RejectionKind::Adaptive(_) => EMPYREAN_REJECTION_KIND_ADAPTIVE,
        RejectionKind::CMC2003(_) => EMPYREAN_REJECTION_KIND_CMC2003,
        RejectionKind::Blunder => EMPYREAN_REJECTION_KIND_BLUNDER,
    }
}

/// Encode which branch of the weighting pipeline supplied a delivered row's
/// base σ as its C tag. [`SigmaSource`] is `#[non_exhaustive]` upstream, so
/// the compiler forces a catch-all; it maps to the distinct
/// [`EMPYREAN_SIGMA_SOURCE_UNKNOWN`], NEVER to
/// [`EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED`], which would falsely claim a row
/// the engine weighted carried no σ.
pub(crate) fn sigma_source_to_c(src: &SigmaSource) -> u8 {
    match src {
        SigmaSource::Reported => EMPYREAN_SIGMA_SOURCE_REPORTED,
        SigmaSource::Preset { .. } => EMPYREAN_SIGMA_SOURCE_PRESET,
        SigmaSource::Layer { .. } => EMPYREAN_SIGMA_SOURCE_LAYER,
        SigmaSource::Default { .. } => EMPYREAN_SIGMA_SOURCE_DEFAULT,
        SigmaSource::NotWeighted => EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED,
        _ => EMPYREAN_SIGMA_SOURCE_UNKNOWN,
    }
}

/// Encode the reading behind a row's observation type. The engine's enum is
/// `#[non_exhaustive]`: a reading added after this build is its own code,
/// never [`EMPYREAN_TYPE_READING_NONE`], which would claim the row stated its
/// own type.
fn type_reading_to_c(r: Option<&empyrean_core::determination::Vfcc2017TypeReading>) -> u8 {
    use empyrean_core::determination::Vfcc2017TypeReading as R;
    match r {
        None => EMPYREAN_TYPE_READING_NONE,
        Some(R::UnknownAsPhotographic) => EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC,
        #[allow(unreachable_patterns)]
        Some(_) => EMPYREAN_TYPE_READING_UNRECOGNIZED,
    }
}

/// Build a scott [`ODConfig`] from the C request struct.
///
/// **The single OD-config parser in the C ABI.** Every entry point that
/// accepts an [`EmpyreanODConfig`], the one-shot `determine` /
/// `evaluate` / `refine` surfaces here and
/// [`empyrean_session_new`](crate::session::empyrean_session_new), goes
/// through this function, so the weighting chain
/// ([`build_weighting_from_c`]), the debiasing decision
/// ([`build_debiasing_from_c`]) and every other field resolve
/// identically on all of them. A second, partial parser would let a
/// change to the weighting contract land on one surface and not the
/// other, and would silently drop whatever it forgot to read: do not
/// add one.
pub(crate) fn build_od_config_from_c(c: &EmpyreanODConfig) -> Result<ODConfig, String> {
    let fm = int_to_force_model(c.force_model)?;
    let mut cfg = ODConfig::default();
    cfg.force_model = fm.into();

    // ── Shared ────────────────────────────────────────────────────
    cfg.epsilon = if c.epsilon > 0.0 {
        c.epsilon
    } else {
        crate::propagate::EMPYREAN_DEFAULT_GR15_EPSILON
    };
    cfg.num_threads = std::num::NonZeroUsize::new(c.num_threads);
    cfg.weighting = build_weighting_from_c(&c.weighting)?;
    match build_debiasing_from_c(&c.debiasing)? {
        DebiasingChoice::KeepDefault => {
            // Leave `cfg.debiasing` at the value `ODConfig::default()`
            // installed (scott's lazy-loaded EFCC2020). Overriding here
            // would silently disable debiasing in the FFI path while
            // the direct-scott path keeps it on, exactly the kind of
            // distribution-vs-core parity bug the validation suite
            // catches.
        }
        DebiasingChoice::Disable => cfg.debiasing = None,
        DebiasingChoice::Override(t) => cfg.debiasing = Some(t),
    }
    if c.num_excluded_perturbers > 0 && !c.excluded_perturbers_naif.is_null() {
        let slice = unsafe {
            std::slice::from_raw_parts(c.excluded_perturbers_naif, c.num_excluded_perturbers)
        };
        let mut out: Vec<Origin> = Vec::with_capacity(slice.len());
        for &naif in slice {
            let origin = Origin::from_naif_id(naif)
                .ok_or_else(|| format!("unknown NAIF id in excluded_perturbers: {naif}"))?;
            out.push(origin);
        }
        cfg.excluded_perturbers = out;
    }

    // ── IOD ───────────────────────────────────────────────────────
    let iod = &c.iod;
    if iod.max_triplet_attempts > 0 {
        cfg.max_triplet_attempts = iod.max_triplet_attempts as usize;
    }
    if iod.max_triplet_span_days > 0.0 {
        cfg.max_triplet_span_days = iod.max_triplet_span_days;
    }
    if iod.opposition_gap_days < 0.0 {
        cfg.opposition_gap_days = None;
    } else if iod.opposition_gap_days > 0.0 {
        cfg.opposition_gap_days = Some(iod.opposition_gap_days);
    }
    if iod.max_iod_arc_days > 0.0 {
        cfg.max_iod_arc_days = iod.max_iod_arc_days;
    }
    if iod.curvature_snr_threshold > 0.0 {
        cfg.curvature_snr_threshold = iod.curvature_snr_threshold;
    }
    if iod.max_iod_fractional_sigma_a > 0.0 {
        cfg.max_iod_fractional_sigma_a = iod.max_iod_fractional_sigma_a;
    }

    // ── Origin policy ─────────────────────────────────────────────
    cfg.origin = match c.origin.policy {
        EMPYREAN_ORIGIN_POLICY_AUTO => OriginPolicy::Auto,
        EMPYREAN_ORIGIN_POLICY_EXPLICIT => {
            let origin = Origin::from_naif_id(c.origin.explicit_naif).ok_or_else(|| {
                format!(
                    "unknown NAIF body id for origin.explicit_naif: {}",
                    c.origin.explicit_naif
                )
            })?;
            OriginPolicy::Explicit(origin)
        }
        other => return Err(format!("unknown origin.policy: {other}")),
    };

    // ── DC ────────────────────────────────────────────────────────
    cfg.output_epoch = match c.output_epoch.mode {
        EMPYREAN_OUTPUT_EPOCH_MID_ARC => OutputEpoch::MidArc,
        EMPYREAN_OUTPUT_EPOCH_LAST_OBSERVATION => OutputEpoch::LastObservation,
        EMPYREAN_OUTPUT_EPOCH_IOD_EPOCH => OutputEpoch::IODEpoch,
        EMPYREAN_OUTPUT_EPOCH_EXPLICIT => OutputEpoch::Epoch(c.output_epoch.explicit_mjd_tdb),
        other => return Err(format!("unknown output_epoch.mode: {other}")),
    };
    if c.max_iterations > 0 {
        cfg.max_iterations = c.max_iterations as usize;
    }
    if c.convergence_tol > 0.0 {
        cfg.convergence_tol = c.convergence_tol;
    }
    // Tri-state: negative keeps the engine default, so a zero-initialized
    // struct is NOT read as "forbid truncation" / "disable the co-orbital
    // lane". Both knobs pick a documented behaviour, never a silent one.
    if c.allow_arc_truncation >= 0 {
        cfg.allow_arc_truncation = c.allow_arc_truncation != 0;
    }
    if c.coorbital_enabled >= 0 {
        cfg.coorbital.enabled = c.coorbital_enabled != 0;
    }
    // `radar_annealing` and `linear_cache` are solver policy, not fit
    // definition: they change how the escalation anneals radar σ and
    // whether trial evaluations are memoized, never what is delivered.
    // They stay at their engine defaults with no C-side knob: reach for
    // the empyrean-core Rust API to tune them.

    cfg.solve_for = if c.solve_for == EMPYREAN_SOLVE_FOR_EXPLICIT {
        // Explicit multi-axis request: the coarse code can't name it, so
        // read the per-axis disposition struct.
        SolveForParams::Explicit(solve_for_from_c(&c.solve_for_flags)?)
    } else {
        int_to_solve_for(c.solve_for)?
    };
    cfg.allow_unbracketed_maneuvers = c.allow_unbracketed_maneuvers != 0;
    cfg.photometry = if c.has_photometry != 0 {
        Some(photometry_config_from_c(&c.photometry)?)
    } else {
        None
    };
    // Uncertainty method: translated verbatim through the same flat
    // decoder the propagation seam uses, then converted to the engine
    // enum. A zero-init struct decodes to `First`, which `ODConfig`'s own
    // default already carries, so an unset field is behaviour-preserving.
    // A valid-but-unsupported method (Second/SigmaPoint/MonteCarlo/Mixture)
    // decodes cleanly here and is refused by name inside `determine`.
    cfg.uncertainty_method = flat_to_uncertainty_method(&c.uncertainty_method)?.into();
    cfg.assess_expansion_validity = c.assess_expansion_validity != 0;
    cfg.seed_prior = match c.seed_prior {
        EMPYREAN_SEED_PRIOR_STARTING_POINT => {
            empyrean_core::determination::SeedPrior::StartingPoint
        }
        EMPYREAN_SEED_PRIOR_PARAMETERS => empyrean_core::determination::SeedPrior::Parameters,
        other => {
            return Err(format!(
                "unknown seed_prior {other} (0 = starting_point, 1 = parameters)"
            ));
        }
    };

    // ── Auto-escalation ───────────────────────────────────────────
    let ae = &c.auto_escalation;
    if ae.reduced_chi2 > 0.0 {
        cfg.auto_escalation.reduced_chi2 = ae.reduced_chi2;
    }
    if ae.at_ct_ratio > 0.0 {
        cfg.auto_escalation.at_ct_ratio = ae.at_ct_ratio;
    }
    if ae.min_arc_days > 0.0 {
        cfg.auto_escalation.min_arc_days = ae.min_arc_days;
    }
    if ae.min_n_obs > 0 {
        cfg.auto_escalation.min_n_obs = ae.min_n_obs as usize;
    }

    // ── Acceptability ─────────────────────────────────────────────
    let ac = &c.acceptability;
    if ac.reduced_chi2 > 0.0 {
        cfg.acceptability.reduced_chi2 = ac.reduced_chi2;
    }
    if ac.rms_arcsec > 0.0 {
        cfg.acceptability.rms_arcsec = ac.rms_arcsec;
    }
    if ac.at_ct_ratio > 0.0 {
        cfg.acceptability.at_ct_ratio = ac.at_ct_ratio;
    }
    if ac.min_arc_days > 0.0 {
        cfg.acceptability.min_arc_days = ac.min_arc_days;
    }
    if ac.fractional_sigma_a > 0.0 {
        cfg.acceptability.fractional_sigma_a = ac.fractional_sigma_a;
    }
    let gates = &c.selection_gates;
    if gates.min_selected_fraction > 0.0 {
        cfg.acceptability.min_selected_fraction = gates.min_selected_fraction;
    }
    if gates.min_selected_arc_fraction > 0.0 {
        cfg.acceptability.min_selected_arc_fraction = gates.min_selected_arc_fraction;
    }
    if gates.max_trailing_gap_days > 0.0 {
        cfg.acceptability.max_trailing_gap_days = gates.max_trailing_gap_days;
    }

    if c.fit_station_biases != 0 {
        let sigma = if c.station_radec.sigma_prior_arcsec > 0.0 {
            c.station_radec.sigma_prior_arcsec
        } else {
            0.3
        };
        let min_obs = if c.station_radec.min_obs_per_station > 0 {
            c.station_radec.min_obs_per_station
        } else {
            5
        };
        cfg.nuisance.push(BiasKind::StationRADec {
            sigma_prior_arcsec: sigma,
            per_station_sigma_arcsec: std::collections::HashMap::new(),
            scope: BiasScope::AllStations,
            min_obs_per_station: min_obs,
        });
    }
    cfg.use_span_grouping = c.use_span_grouping != 0;

    // ── Rejection ─────────────────────────────────────────────────
    let rej = &c.rejection;
    cfg.rejection = build_rejection_config_from_c(rej)?;
    cfg.max_rejected_rows = max_rejected_rows_from_c(rej)?;
    cfg.auto_force_model = c.auto_force_model != 0;
    cfg.output_representation = int_to_coord_rep(c.output_representation)?;

    Ok(cfg)
}

/// Return the ADES object identifier of an observation, or "unknown"
/// when none is set. Used as the HashMap key for batch determine /
/// evaluate / refine calls.
fn ades_object_id(obs: &ADESObservations) -> String {
    obs.object_id()
        .map(|s| s.to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Build a single-row `Orbits<AU>` from an EmpyreanOrbit (orbit_id required).
pub(crate) fn empyrean_orbit_to_orbits(
    orbit: &EmpyreanOrbit,
    id: &str,
) -> Result<Orbits<AU>, crate::joint::AbiError> {
    let state = orbit.state.to_empyrean();
    let (coords, state_cov) =
        coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit conversion: {e}"))?;
    let mut out = Orbits::empty();
    // Attaches the 6×6, the state↔Marsden border and the wide carrier
    // together, converting all three from the caller's degrees in one
    // step. The OD paths consume the joint as their prior, so a carrier
    // dropped here would silently substitute a block-diagonal prior for
    // the correlated one the caller supplied.
    crate::joint::push_orbit_with_joint(&mut out, id.to_string(), coords, state_cov, orbit)
        .map_err(|e| e.prefixed("orbit push"))?;
    // Carry the caller's non-grav model onto the orbit. Without this the OD
    // entry points (evaluate / refine / seeded determine) would fit a
    // gravity-only orbit and silently discard A1/A2/A3 + g(r) + dt.
    if let Some(params) = crate::propagate::empyrean_orbit_non_grav_params(orbit)
        .map_err(|e| format!("orbit {id}: {e}"))?
    {
        out.set_non_grav_params(0, Some(params));
    }
    // Carry the caller's continuous-thrust model onto the orbit so the
    // radar/optical planning (evaluate_plan) and OD (evaluate / refine)
    // single-orbit paths never silently discard thrust arcs + corrections.
    crate::propagate::refuse_thrust_axes_without_record(orbit)
        .map_err(|e| format!("orbit {id}: {e}"))?;
    if let Some(tp) = crate::propagate::empyrean_orbit_thrust_params(orbit)? {
        out.set_thrust_params(0, Some(tp));
    }
    // Carry the caller's SRP slot onto the orbit so refine / evaluate never
    // silently drop the AMRAT prior. `srp_amrat_variance` (finite, > 0) is the
    // trigger + Bayesian prior that opens the AMRAT column in a StateAndAMRAT /
    // StateAndNonGravAndAMRAT fit; without this the AMRAT solve errors loudly
    // upstream (SRPParamsMissing / AMRATPriorMissing) rather than fitting a
    // gravity-only orbit.
    if let Some(srp) = crate::propagate::empyrean_orbit_srp_params(orbit)? {
        out.set_srp_params(0, Some(srp));
    }
    // Carry the caller's photometry (phase function + H / slopes + optional
    // 3×3) onto the orbit through the same `empyrean_orbit_photometric_params`
    // chokepoint the propagate / ephemeris / file paths use. Without it the
    // planning (compute_visibility / evaluate_plan) and OD single-orbit paths
    // fed the engine a photometry-less orbit, so apparent magnitude came back
    // NaN on every visibility point and the magnitude gate could never pass.
    if let Some(ph) = crate::propagate::empyrean_orbit_photometric_params(orbit)
        .map_err(|e| format!("orbit photometry: {e}"))?
    {
        out.set_photometric_params(0, Some(ph));
    }
    Ok(out)
}

// ── empyrean_read_ades ──────────────────────────────────────

/// Read ADES PSV / MPC80 data from a string and pack into the C array.
///
/// `path_or_content` is a null-terminated UTF-8 string with the ADES
/// content directly (not a file path).
///
/// Returns 0 on success, `-1` for a null pointer or content that is not valid
/// UTF-8 and for a record the reader refuses (an unknown header column, a data
/// record before any header, a deprecated mark other than `X`, an unparsable
/// field, a radar record with both or neither of delay and Doppler): the
/// remedy is a different file, and `empyrean_last_error()` names the line and
/// the refusal. Before 0.12.0 a refused record was `-2`. After a refusal,
/// `empyrean_last_ades_error()` returns the line, the column, the value and
/// which refusal it was as fields.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_read_ades(
    content: *const c_char,
    observations_out: *mut *mut EmpyreanObservation,
    num_observations_out: *mut usize,
    radar_out: *mut *mut EmpyreanRadarObservation,
    num_radar_out: *mut usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if content.is_null()
            || observations_out.is_null()
            || num_observations_out.is_null()
            || radar_out.is_null()
            || num_radar_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }
        let input_str = match unsafe { CStr::from_ptr(content) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8: {e}"));
                return -1;
            }
        };
        let observations = match parse_ades(input_str) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&format!("ADES parse error: {e}"));
                // The typed cause (line, column, value, which refusal)
                // beside the message, for `empyrean_last_ades_error`.
                if let Some(rec) = crate::AdesErrorRecord::from_core(&e) {
                    crate::set_ades_error(rec);
                }
                // The engine's own category: a malformed record is the
                // caller's input (`-1`, the remedy is a different file), not
                // missing data (`-2`, which it was before 0.12.0).
                return e.error_code();
            }
        };

        fn opt_cstr(s: Option<&String>) -> *mut c_char {
            match s {
                Some(v) if !v.is_empty() => CString::new(v.as_str())
                    .unwrap_or_else(|_| CString::new("").unwrap())
                    .into_raw(),
                _ => std::ptr::null_mut(),
            }
        }

        // ── Optical table ──
        let n = observations.optical.len();
        if n == 0 {
            unsafe {
                *observations_out = std::ptr::null_mut();
                *num_observations_out = 0;
            }
        } else {
            let layout = std::alloc::Layout::array::<EmpyreanObservation>(n)
                .unwrap_or(std::alloc::Layout::new::<EmpyreanObservation>());
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservation;
            if ptr.is_null() {
                set_last_error("allocation failed for observations array");
                return -5;
            }

            for (i, obs) in observations.optical.iter().enumerate() {
                // Full 4-byte obs code, NUL-padded (engine codes are 3 bytes
                // today, but the field admits four; never clip to a 3-byte
                // prefix).
                let mut obs_code = [0u8; 4];
                let stn_bytes = obs.stn.as_bytes();
                for (j, b) in stn_bytes.iter().take(4).enumerate() {
                    obs_code[j] = *b;
                }

                let entry = EmpyreanObservation {
                    perm_id: opt_cstr(obs.perm_id.as_ref()),
                    prov_id: opt_cstr(obs.prov_id.as_ref()),
                    trk_sub: opt_cstr(obs.trk_sub.as_ref()),
                    obs_id: opt_cstr(obs.obs_id.as_ref()),
                    obs_sub_id: opt_cstr(obs.obs_sub_id.as_ref()),
                    trk_id: opt_cstr(obs.trk_id.as_ref()),
                    obs_code,
                    mode: opt_cstr(obs.mode.as_ref()),
                    prog: opt_cstr(obs.prog.as_ref()),
                    sys: opt_cstr(obs.sys.as_ref()),
                    ctr: obs.ctr.unwrap_or(f64::NAN),
                    pos1: obs.pos1.unwrap_or(f64::NAN),
                    pos2: obs.pos2.unwrap_or(f64::NAN),
                    pos3: obs.pos3.unwrap_or(f64::NAN),
                    obs_time: CString::new(obs.obs_time.as_str())
                        .unwrap_or_else(|_| CString::new("").unwrap())
                        .into_raw(),
                    ra_deg: obs.ra,
                    dec_deg: obs.dec,
                    rms_ra_arcsec: obs.rms_ra.unwrap_or(f64::NAN),
                    rms_dec_arcsec: obs.rms_dec.unwrap_or(f64::NAN),
                    rms_corr: obs.rms_corr.unwrap_or(f64::NAN),
                    rms_time_s: obs.rms_time.unwrap_or(f64::NAN),
                    prec_time_microday: obs.prec_time.unwrap_or(f64::NAN),
                    ast_cat: opt_cstr(obs.ast_cat.as_ref()),
                    mag: obs.mag.unwrap_or(f64::NAN),
                    rms_mag: obs.rms_mag.unwrap_or(f64::NAN),
                    band: opt_cstr(obs.band.as_ref()),
                    phot_cat: opt_cstr(obs.phot_cat.as_ref()),
                    phot_ap: obs.phot_ap.unwrap_or(f64::NAN),
                    log_snr: obs.log_snr.unwrap_or(f64::NAN),
                    seeing: obs.seeing.unwrap_or(f64::NAN),
                    exp: obs.exp.unwrap_or(f64::NAN),
                    rms_fit: obs.rms_fit.unwrap_or(f64::NAN),
                    n_stars: obs.n_stars.map(|v| v as i32).unwrap_or(-1),
                    notes: opt_cstr(obs.notes.as_ref()),
                    remarks: opt_cstr(obs.remarks.as_ref()),
                    trk_mpc: opt_cstr(obs.trk_mpc.as_ref()),
                    prec_ra: obs.prec_ra.unwrap_or(f64::NAN),
                    prec_dec: obs.prec_dec.unwrap_or(f64::NAN),
                    unc_time: obs.unc_time.unwrap_or(f64::NAN),
                    reference: opt_cstr(obs.reference.as_ref()),
                    disc: opt_cstr(obs.disc.as_ref()),
                    sub_frm: opt_cstr(obs.sub_frm.as_ref()),
                    sub_fmt: opt_cstr(obs.sub_fmt.as_ref()),
                    deprecated: opt_cstr(obs.deprecated.as_ref()),
                };
                unsafe {
                    ptr.add(i).write(entry);
                }
            }

            unsafe {
                *observations_out = ptr;
                *num_observations_out = n;
            }
        }

        // ── Radar table ──
        //
        // Pack each `RadarObservation` ADES-native via the shared
        // `scott_radar_to_c` marshaler; see its doc comment for the
        // unit / tri-state contract.
        let nr = observations.radar.len();
        if nr == 0 {
            unsafe {
                *radar_out = std::ptr::null_mut();
                *num_radar_out = 0;
            }
        } else {
            let layout = std::alloc::Layout::array::<EmpyreanRadarObservation>(nr)
                .unwrap_or(std::alloc::Layout::new::<EmpyreanRadarObservation>());
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanRadarObservation;
            if ptr.is_null() {
                set_last_error("allocation failed for radar observations array");
                return -5;
            }
            for (i, r) in observations.radar.iter().enumerate() {
                unsafe {
                    ptr.add(i).write(scott_radar_to_c(r));
                }
            }
            unsafe {
                *radar_out = ptr;
                *num_radar_out = nr;
            }
        }

        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_read_ades");
            -99
        }
    }
}

/// Free an observation array previously returned by `empyrean_read_ades()`.
/// Copy a caller-owned array of [`EmpyreanObservation`] into a fresh
/// allocation that matches the layout produced by
/// [`empyrean_read_ades`].
///
/// The strings on the input observations (`perm_id` / `prov_id` /
/// `obs_time`) are duplicated into freshly-allocated `CString`s so the
/// returned array owns its own memory independent of the input.
///
/// On success populates `*out_ptr` with the new array and `*out_num`
/// with its length, both freeable with [`empyrean_observations_free`].
///
/// Returns 0 on success; negative error code on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_observations_from_array(
    input: *const EmpyreanObservation,
    num: usize,
    out_ptr: *mut *mut EmpyreanObservation,
    out_num: *mut usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if out_ptr.is_null() || out_num.is_null() {
            set_last_error("null output pointer");
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_num = 0;
        }
        if num == 0 {
            return 0;
        }
        if input.is_null() {
            set_last_error("null input pointer with num > 0");
            return -1;
        }
        let layout = std::alloc::Layout::array::<EmpyreanObservation>(num)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanObservation>());
        let dst = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservation;
        if dst.is_null() {
            set_last_error("allocation failed for observations array");
            return -5;
        }

        let dup_cstr = |p: *mut c_char| -> *mut c_char {
            if p.is_null() {
                std::ptr::null_mut()
            } else {
                let s = unsafe { CStr::from_ptr(p) };
                CString::new(s.to_bytes())
                    .unwrap_or_else(|_| CString::new("").unwrap())
                    .into_raw()
            }
        };

        for i in 0..num {
            let src = unsafe { &*input.add(i) };
            let entry = EmpyreanObservation {
                perm_id: dup_cstr(src.perm_id),
                prov_id: dup_cstr(src.prov_id),
                trk_sub: dup_cstr(src.trk_sub),
                obs_id: dup_cstr(src.obs_id),
                obs_sub_id: dup_cstr(src.obs_sub_id),
                trk_id: dup_cstr(src.trk_id),
                obs_code: src.obs_code,
                mode: dup_cstr(src.mode),
                prog: dup_cstr(src.prog),
                sys: dup_cstr(src.sys),
                ctr: src.ctr,
                pos1: src.pos1,
                pos2: src.pos2,
                pos3: src.pos3,
                obs_time: dup_cstr(src.obs_time),
                ra_deg: src.ra_deg,
                dec_deg: src.dec_deg,
                rms_ra_arcsec: src.rms_ra_arcsec,
                rms_dec_arcsec: src.rms_dec_arcsec,
                rms_corr: src.rms_corr,
                rms_time_s: src.rms_time_s,
                prec_time_microday: src.prec_time_microday,
                ast_cat: dup_cstr(src.ast_cat),
                mag: src.mag,
                rms_mag: src.rms_mag,
                band: dup_cstr(src.band),
                phot_cat: dup_cstr(src.phot_cat),
                phot_ap: src.phot_ap,
                log_snr: src.log_snr,
                seeing: src.seeing,
                exp: src.exp,
                rms_fit: src.rms_fit,
                n_stars: src.n_stars,
                notes: dup_cstr(src.notes),
                remarks: dup_cstr(src.remarks),
                trk_mpc: dup_cstr(src.trk_mpc),
                prec_ra: src.prec_ra,
                prec_dec: src.prec_dec,
                unc_time: src.unc_time,
                reference: dup_cstr(src.reference),
                disc: dup_cstr(src.disc),
                sub_frm: dup_cstr(src.sub_frm),
                sub_fmt: dup_cstr(src.sub_fmt),
                deprecated: dup_cstr(src.deprecated),
            };
            unsafe { dst.add(i).write(entry) };
        }
        unsafe {
            *out_ptr = dst;
            *out_num = num;
        }
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_observations_from_array");
            -99
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_observations_free(
    observations: *mut EmpyreanObservation,
    num: usize,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if observations.is_null() || num == 0 {
            return;
        }
        for i in 0..num {
            let obs = unsafe { &*observations.add(i) };
            for ptr in [
                obs.perm_id,
                obs.prov_id,
                obs.trk_sub,
                obs.obs_id,
                obs.obs_sub_id,
                obs.trk_id,
                obs.mode,
                obs.prog,
                obs.sys,
                obs.obs_time,
                obs.ast_cat,
                obs.band,
                obs.phot_cat,
                obs.notes,
                obs.remarks,
                obs.trk_mpc,
                obs.reference,
                obs.disc,
                obs.sub_frm,
                obs.sub_fmt,
                obs.deprecated,
            ] {
                if !ptr.is_null() {
                    drop(unsafe { CString::from_raw(ptr) });
                }
            }
        }
        let layout = std::alloc::Layout::array::<EmpyreanObservation>(num).unwrap();
        unsafe {
            std::alloc::dealloc(observations as *mut u8, layout);
        }
    }));
}

// ── empyrean radar observation array (copy + free) ──────────

/// Copy a caller-owned array of [`EmpyreanRadarObservation`] into a fresh
/// allocation matching the layout produced by [`empyrean_read_ades`].
///
/// The nullable `*mut c_char` fields (`perm_id` / `prov_id` / `trk_sub` /
/// `obs_time` / `remarks`) are duplicated into freshly-allocated
/// `CString`s so the returned array owns its own memory independent of the
/// input. All scalar fields (including the ADES-native delay/Doppler
/// values) are copied verbatim: no unit conversion, nothing zeroed.
///
/// On success populates `*out_ptr` with the new array and `*out_num` with
/// its length, both freeable with [`empyrean_radar_observations_free`].
///
/// Returns 0 on success; negative error code on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_radar_observations_from_array(
    input: *const EmpyreanRadarObservation,
    num: usize,
    out_ptr: *mut *mut EmpyreanRadarObservation,
    out_num: *mut usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if out_ptr.is_null() || out_num.is_null() {
            set_last_error("null output pointer");
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_num = 0;
        }
        if num == 0 {
            return 0;
        }
        if input.is_null() {
            set_last_error("null input pointer with num > 0");
            return -1;
        }
        let layout = std::alloc::Layout::array::<EmpyreanRadarObservation>(num)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanRadarObservation>());
        let dst = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanRadarObservation;
        if dst.is_null() {
            set_last_error("allocation failed for radar observations array");
            return -5;
        }

        let dup_cstr = |p: *mut c_char| -> *mut c_char {
            if p.is_null() {
                std::ptr::null_mut()
            } else {
                let s = unsafe { CStr::from_ptr(p) };
                CString::new(s.to_bytes())
                    .unwrap_or_else(|_| CString::new("").unwrap())
                    .into_raw()
            }
        };

        for i in 0..num {
            let src = unsafe { &*input.add(i) };
            let entry = EmpyreanRadarObservation {
                perm_id: dup_cstr(src.perm_id),
                prov_id: dup_cstr(src.prov_id),
                trk_sub: dup_cstr(src.trk_sub),
                trx: src.trx,
                rcv: src.rcv,
                obs_time: dup_cstr(src.obs_time),
                kind: src.kind,
                delay_seconds: src.delay_seconds,
                rms_delay_microseconds: src.rms_delay_microseconds,
                doppler_hz: src.doppler_hz,
                rms_doppler_hz: src.rms_doppler_hz,
                frq_mhz: src.frq_mhz,
                com: src.com,
                log_snr: src.log_snr,
                remarks: dup_cstr(src.remarks),
            };
            unsafe { dst.add(i).write(entry) };
        }
        unsafe {
            *out_ptr = dst;
            *out_num = num;
        }
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_radar_observations_from_array");
            -99
        }
    }
}

/// Free a radar observation array previously returned by
/// [`empyrean_read_ades`] or [`empyrean_radar_observations_from_array`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_radar_observations_free(
    observations: *mut EmpyreanRadarObservation,
    num: usize,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if observations.is_null() || num == 0 {
            return;
        }
        for i in 0..num {
            let obs = unsafe { &*observations.add(i) };
            for ptr in [
                obs.perm_id,
                obs.prov_id,
                obs.trk_sub,
                obs.obs_time,
                obs.remarks,
            ] {
                if !ptr.is_null() {
                    drop(unsafe { CString::from_raw(ptr) });
                }
            }
        }
        let layout = std::alloc::Layout::array::<EmpyreanRadarObservation>(num).unwrap();
        unsafe {
            std::alloc::dealloc(observations as *mut u8, layout);
        }
    }));
}

// ── empyrean_determine ──────────────────────────────────────

/// The whole batch ran but **no** object produced a fit.
///
/// `results_out` is still fully populated (every slot carries its
/// per-object `error` / `error_code`) and MUST be released with
/// [`empyrean_determine_results_free`]. This is a distinct code from the
/// batch-level abort ([`EMPYREAN_DETERMINE_BATCH_ABORT`], `-3`), which
/// writes nothing.
pub const EMPYREAN_DETERMINE_NONE_DELIVERED: i32 = -4;

/// A batch-level grouping refusal aborted the call before any object was
/// fitted; **nothing** is written to `results_out`, so there is nothing to
/// free.
///
/// Raised (scott #126) when an observation row carries no object
/// identifier (`permID` / `provID` / `trkSub` all absent); historically
/// such rows were silently skipped, making the batch look complete while
/// ignoring input data (the no-hidden-fallbacks failure mode). The recorded
/// [`empyrean_last_error`] message names the offending optical / radar row
/// indices so the caller can repair the exact rows.
pub const EMPYREAN_DETERMINE_BATCH_ABORT: i32 = -3;

/// Run the full orbit determination pipeline over every object in
/// `observations`.
///
/// The observations are grouped by ADES object identifier (permID /
/// provID / trkSub) and each group is fitted independently, so one call
/// determines a whole batch. `results_out` receives one
/// [`EmpyreanODObjectResult`] per group, ordered by `object_id`.
///
/// When `num_initial_orbits > 0`, the supplied orbits are used as DC
/// seeds (one per ADES object_id encountered in `observations`,
/// matched by orbit index). Pass `null, 0` to let the IOD pipeline
/// produce its own seeds. A seed that matches no group is reported in
/// [`EmpyreanDetermineResults::unmatched_orbit_ids`], never dropped.
///
/// # Return codes
///
/// - `0`: the batch ran and **at least one** object delivered a fit.
///   Individual failures do not abort the batch; check each slot's
///   `delivered` flag. `results_out` is populated.
/// - [`EMPYREAN_DETERMINE_NONE_DELIVERED`] (`-4`): the batch ran but
///   every object failed. `results_out` IS populated with the per-object
///   errors and must still be freed.
/// - `-1`: null pointer or malformed input; nothing is written.
/// - `-3`: a batch-level failure (an unparseable weighting config, an
///   observation row with no identifier at all) aborted the run before
///   any object was fitted; nothing is written.
///
/// A single-object input is not a special case: it produces a
/// one-row table.
///
/// # Ownership
///
/// On `0` and `-4`, release `results_out` with
/// [`empyrean_determine_results_free`]. On `-1` / `-3` there is nothing
/// to free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_determine(
    ctx: *const EmpyreanContext,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    initial_orbits: *const EmpyreanOrbit,
    num_initial_orbits: usize,
    config: *const EmpyreanODConfig,
    results_out: *mut EmpyreanDetermineResults,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        determine_with_handle(
            None,
            ctx,
            observations,
            num_observations,
            radar,
            num_radar,
            initial_orbits,
            num_initial_orbits,
            config,
            results_out,
        )
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_determine");
            -99
        }
    }
}

/// The body of [`empyrean_determine`], with the caller's pre-built force
/// model threaded in.
///
/// `handle` is `None` for the one-shot entry point (the engine then
/// injects a shared system of its own for the batch, exactly as before),
/// and `Some((handle, ctx))` for
/// [`empyrean_builtsystem_determine`](crate::built_system::empyrean_builtsystem_determine),
/// where it is validated against the frozen key and refused loudly on any
/// mismatch. Nothing else differs between the two paths, which is what
/// makes their results bit-identical on a matching handle.
///
/// # Safety
///
/// Every pointer follows the exported entry point's contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn determine_with_handle(
    handle: Option<(
        *const crate::built_system::EmpyreanBuiltSystem,
        *const EmpyreanContext,
    )>,
    ctx: *const EmpyreanContext,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    initial_orbits: *const EmpyreanOrbit,
    num_initial_orbits: usize,
    config: *const EmpyreanODConfig,
    results_out: *mut EmpyreanDetermineResults,
) -> i32 {
    (|| {
        if ctx.is_null() || observations.is_null() || config.is_null() || results_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let cfg_ref = unsafe { &*config };
        let obs_slice = unsafe { std::slice::from_raw_parts(observations, num_observations) };

        let obs_vec = match c_observations_to_optical(obs_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };

        // Radar table (optional). Optical-only callers pass `null, 0`.
        let radar_vec = match radar_rows_from_c(radar, num_radar) {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };

        let mut cfg = match build_od_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        // A caller-supplied handle wins over the one the engine would
        // inject for itself, and is validated against the frozen key
        // first: a mismatch refuses the fit rather than quietly falling
        // back to a per-solve assembly.
        match crate::built_system::od_handle_for(handle, &cfg) {
            Ok(h) => cfg.built_system = h,
            Err(code) => return code,
        }

        // Build the optional initial-orbit map. The HashMap key is the
        // ADES `object_id` of the matching observation group; we map
        // each input orbit to the i-th unique object_id encountered.
        let initial_map: Option<HashMap<String, Orbits<AU>>> = if num_initial_orbits > 0 {
            if initial_orbits.is_null() {
                set_last_error("initial_orbits pointer is null but num_initial_orbits > 0");
                return -1;
            }
            let init_slice =
                unsafe { std::slice::from_raw_parts(initial_orbits, num_initial_orbits) };
            // Collect unique object_ids in the order they first appear.
            let mut keys: Vec<String> = Vec::new();
            for obs in &obs_vec {
                let key = ades_object_id(obs);
                if !keys.iter().any(|k| k == &key) {
                    keys.push(key);
                }
            }
            let mut map: HashMap<String, Orbits<AU>> = HashMap::new();
            for (i, init) in init_slice.iter().enumerate() {
                let key = match keys.get(i) {
                    Some(k) => k.clone(),
                    None => format!("orbit_{i}"),
                };
                let orb = match empyrean_orbit_to_orbits(init, &key) {
                    Ok(o) => o,
                    Err(e) => {
                        set_last_error(&format!("initial orbit {i}: {e}"));
                        return e.code.unwrap_or(-1);
                    }
                };
                map.insert(key, orb);
            }
            Some(map)
        } else {
            None
        };

        // Batch-level failure (a row with no permID/provID/trkSub, an invalid
        // shared weighting config) aborts the whole call rather than producing
        // per-object results; surface it with its own message instead of
        // reporting the generic "produced no results". scott #126 made this
        // refusal typed: `determine` now returns `Err(DetermineError)` whose
        // `Display` names the offending row indices. Nothing is written to
        // `results_out`, exactly as the `-3` batch-abort contract documents.
        let determine_results = match determine(
            ctx_ref,
            Observations::new(obs_vec, radar_vec),
            initial_map.as_ref(),
            &cfg,
            None,
        ) {
            Ok(results) => results,
            Err(e) => {
                set_last_error(&e.to_string());
                return EMPYREAN_DETERMINE_BATCH_ABORT;
            }
        };

        // Sort by object_id so the table is a deterministic function of the
        // observation set, not of the order its rows happened to arrive in.
        let mut order: Vec<usize> = (0..determine_results.len()).collect();
        let ids = determine_results.orbit_ids();
        order.sort_by(|&a, &b| ids[a].cmp(&ids[b]));

        let mut slots: Vec<EmpyreanODObjectResult> = Vec::with_capacity(order.len());
        let mut delivered_count = 0usize;
        let mut failures: Vec<String> = Vec::new();
        for i in order {
            let object_id = &ids[i];
            let slot = match &determine_results.results()[i] {
                Ok(det) => {
                    // A fitted orbit whose state cannot be expressed as a
                    // Cartesian record is a delivery failure for THIS object,
                    // not for the batch.
                    match deliver_basis(Some(ctx_ref), &det.od, cfg_ref.frame) {
                        Ok(basis) => {
                            let mut result = poisoned_od_result();
                            // Marshaling is fallible (the joint's carrier
                            // arrays are heap-allocated), and a result
                            // that cannot carry its joint is a delivery
                            // failure for THIS object, reported like any
                            // other, never delivered a block short.
                            match unsafe {
                                write_od_result_fields(
                                    &mut result,
                                    &det.od,
                                    &basis,
                                    Some(object_id),
                                )
                            } {
                                Ok(()) => {
                                    delivered_count += 1;
                                    let (alt_ptr, alt_n) = unsafe {
                                        alternate_solutions_to_c(
                                            ctx_ref,
                                            &det.alternate_solutions,
                                            cfg_ref.frame,
                                            object_id,
                                        )
                                    };
                                    EmpyreanODObjectResult {
                                        object_id: alloc_cstring(object_id),
                                        delivered: 1,
                                        result,
                                        error: std::ptr::null_mut(),
                                        error_code: EMPYREAN_OD_FAILURE_NONE,
                                        od_error_code: EMPYREAN_OD_ERROR_NONE,
                                        alternate_solutions: alt_ptr,
                                        num_alternate_solutions: alt_n,
                                        iod_error: iod_error_none(),
                                        od_detail: od_detail_none(),
                                    }
                                }
                                Err(e) => {
                                    // Release whatever the partial write
                                    // did allocate before discarding it.
                                    unsafe { free_od_result_fields(&mut result) };
                                    failures.push(format!("{object_id}: {e}"));
                                    EmpyreanODObjectResult {
                                        object_id: alloc_cstring(object_id),
                                        delivered: 0,
                                        result: poisoned_od_result(),
                                        error: alloc_cstring(&e),
                                        error_code: EMPYREAN_OD_FAILURE_OD,
                                        // A distribution-side delivery
                                        // failure (result marshaling), not
                                        // an engine ODError; the detail is
                                        // in the message.
                                        od_error_code: EMPYREAN_OD_ERROR_NONE,
                                        alternate_solutions: std::ptr::null_mut(),
                                        num_alternate_solutions: 0,
                                        iod_error: iod_error_none(),
                                        od_detail: od_detail_none(),
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            failures.push(format!("{object_id}: {e}"));
                            EmpyreanODObjectResult {
                                object_id: alloc_cstring(object_id),
                                delivered: 0,
                                result: poisoned_od_result(),
                                error: alloc_cstring(&e),
                                error_code: EMPYREAN_OD_FAILURE_OD,
                                // Post-fit propagation failure (distribution
                                // side), not an engine ODError.
                                od_error_code: EMPYREAN_OD_ERROR_NONE,
                                alternate_solutions: std::ptr::null_mut(),
                                num_alternate_solutions: 0,
                                iod_error: iod_error_none(),
                                od_detail: od_detail_none(),
                            }
                        }
                    }
                }
                Err(e) => {
                    let message = e.to_string();
                    failures.push(format!("{object_id}: {message}"));
                    EmpyreanODObjectResult {
                        object_id: alloc_cstring(object_id),
                        delivered: 0,
                        result: poisoned_od_result(),
                        error: alloc_cstring(&message),
                        error_code: determine_error_code(e),
                        od_error_code: determine_od_error_code(e),
                        alternate_solutions: std::ptr::null_mut(),
                        num_alternate_solutions: 0,
                        iod_error: determine_iod_error(e),
                        od_detail: od_detail_to_c(e),
                    }
                }
            };
            slots.push(slot);
        }

        let (objects_ptr, num_objects) = object_results_to_c(slots);
        let (unmatched_ptr, num_unmatched) =
            string_vec_to_c(determine_results.unmatched_orbit_keys());
        unsafe {
            (*results_out).objects = objects_ptr;
            (*results_out).num_objects = num_objects;
            (*results_out).unmatched_orbit_ids = unmatched_ptr;
            (*results_out).num_unmatched_orbit_ids = num_unmatched;
        }

        if delivered_count == 0 {
            // Zero delivered is its own overall error, but the populated
            // table is the diagnosis; the caller still frees it.
            set_last_error(&format!(
                "orbit determination delivered no orbits ({} object(s) attempted): {}",
                num_objects,
                if failures.is_empty() {
                    "no observations to group".to_string()
                } else {
                    failures.join("; ")
                }
            ));
            return EMPYREAN_DETERMINE_NONE_DELIVERED;
        }
        0
    })()
}

/// A poisoned (all-absent) alternate record for `candidate`.
fn poisoned_alternate(candidate: usize) -> EmpyreanAlternateSolution {
    EmpyreanAlternateSolution {
        candidate: candidate as u64,
        outcome: EMPYREAN_ALTERNATE_OUTCOME_UNRECOGNIZED,
        delta_chi2: f64::NAN,
        distance2: f64::NAN,
        result: poisoned_od_result(),
        error: std::ptr::null_mut(),
        od_error_code: EMPYREAN_OD_ERROR_NONE,
    }
}

/// Marshal a fit's alternate solutions. An alternate whose fit cannot be
/// delivered in the requested basis is carried as refused with that
/// message (never dropped, never delivered a block short).
unsafe fn alternate_solutions_to_c(
    ctx: &EmpyreanContext,
    alternates: &[AlternateSolution],
    frame: i32,
    object_id: &str,
) -> (*mut EmpyreanAlternateSolution, usize) {
    if alternates.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let mut out: Vec<EmpyreanAlternateSolution> = Vec::with_capacity(alternates.len());
    for alt in alternates {
        let mut rec = poisoned_alternate(alt.candidate);
        match &alt.outcome {
            AlternateOutcome::Delivered { od, delta_chi2 } => {
                let delivered = deliver_basis(Some(ctx), od, frame).and_then(|basis| {
                    let mut result = poisoned_od_result();
                    match unsafe {
                        write_od_result_fields(&mut result, od, &basis, Some(object_id))
                    } {
                        Ok(()) => Ok(result),
                        Err(e) => {
                            unsafe { free_od_result_fields(&mut result) };
                            Err(e)
                        }
                    }
                });
                match delivered {
                    Ok(result) => {
                        rec.outcome = EMPYREAN_ALTERNATE_OUTCOME_DELIVERED;
                        rec.delta_chi2 = *delta_chi2;
                        rec.result = result;
                    }
                    Err(e) => {
                        rec.outcome = EMPYREAN_ALTERNATE_OUTCOME_REFUSED;
                        rec.error = alloc_cstring(&e);
                    }
                }
            }
            AlternateOutcome::SameSolution { distance2 } => {
                rec.outcome = EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION;
                rec.distance2 = *distance2;
            }
            AlternateOutcome::Refused { error } => {
                rec.outcome = EMPYREAN_ALTERNATE_OUTCOME_REFUSED;
                rec.error = alloc_cstring(&error.to_string());
                rec.od_error_code = od_error_to_c(error);
            }
            // `#[non_exhaustive]` upstream: an outcome added after this
            // build is named as unrecognized and carries no fit.
            _ => {}
        }
        out.push(rec);
    }
    let n = out.len();
    (
        Box::into_raw(out.into_boxed_slice()) as *mut EmpyreanAlternateSolution,
        n,
    )
}

unsafe fn free_alternate_solutions(ptr: *mut EmpyreanAlternateSolution, n: usize) {
    if ptr.is_null() || n == 0 {
        return;
    }
    let mut records = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    for r in records.iter_mut() {
        unsafe {
            free_od_result_fields(&mut r.result);
            free_cstring(r.error);
        }
    }
}

/// Move per-object slots into an owned C array.
fn object_results_to_c(slots: Vec<EmpyreanODObjectResult>) -> (*mut EmpyreanODObjectResult, usize) {
    let n = slots.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<EmpyreanODObjectResult>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanODObjectResult>());
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanODObjectResult;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    for (i, slot) in slots.into_iter().enumerate() {
        unsafe { ptr.add(i).write(slot) };
    }
    (ptr, n)
}

/// Release the owned allocations hanging off one [`EmpyreanODResult`].
///
/// Shared by [`empyrean_od_result_free`] and
/// [`empyrean_determine_results_free`] so a slot inside a batch table is
/// freed exactly the way a standalone result is.
pub(crate) unsafe fn free_od_result_fields(result: *mut EmpyreanODResult) {
    let res = unsafe { &*result };
    let n = res.num_observations;
    let sb_n = res.num_station_biases;
    unsafe {
        free_observation_results(res.observations, n);
        free_station_biases(res.station_biases, sb_n);
        // Photometry owned arrays (null / 0 when no photometry ran).
        free_band_stats(res.photometry.per_band, res.photometry.num_per_band);
        free_gate_records(res.photometry.gates, res.photometry.num_gates);
        free_string_array(
            res.photometry.dropped_bands,
            res.photometry.num_dropped_bands,
        );
        free_cstring(res.trust_event_body);
        free_string_array(res.warnings, res.num_warnings);
        free_od_warning_records(res.od_warnings, res.num_od_warnings);
        free_non_grav_significance(res.non_grav_significance);
        free_geodesic_decline(res.geodesic_decline_last);
        free_nuisance_covariance(res.nuisance_covariance);
        free_tt_minus_ut1_offsets(res.tt_minus_ut1_offsets, res.num_tt_minus_ut1_offsets);
        free_non_grav_selection(res.non_grav_selection);
        crate::auto::free_boxed(res.not_debiased_counts, res.num_not_debiased_counts);
        (*result).not_debiased_counts = std::ptr::null_mut();
        (*result).num_not_debiased_counts = 0;
        free_fit_path_fields(result);
        // The joint posterior's carrier arrays are library-owned on the
        // result (the mirror-image of the same fields on an input
        // orbit), so they are released here with everything else.
        crate::joint::free_packed_joint(&mut (*result).orbit.orbit_cov);
        crate::joint::free_packed_joint(&mut (*result).posterior.orbit_cov);
        crate::auto::free_boxed(res.possible_destructions, res.num_possible_destructions);
        (*result).possible_destructions = std::ptr::null_mut();
        (*result).num_possible_destructions = 0;
        (*result).observations = std::ptr::null_mut();
        (*result).num_observations = 0;
        (*result).station_biases = std::ptr::null_mut();
        (*result).num_station_biases = 0;
        (*result).photometry.per_band = std::ptr::null_mut();
        (*result).photometry.num_per_band = 0;
        (*result).photometry.gates = std::ptr::null_mut();
        (*result).photometry.num_gates = 0;
        (*result).photometry.dropped_bands = std::ptr::null_mut();
        (*result).photometry.num_dropped_bands = 0;
        (*result).trust_event_body = std::ptr::null_mut();
        (*result).warnings = std::ptr::null_mut();
        (*result).num_warnings = 0;
        (*result).od_warnings = std::ptr::null_mut();
        (*result).num_od_warnings = 0;
        (*result).non_grav_significance = std::ptr::null_mut();
        (*result).geodesic_decline_last = std::ptr::null_mut();
        (*result).nuisance_covariance = std::ptr::null_mut();
        (*result).tt_minus_ut1_offsets = std::ptr::null_mut();
        (*result).num_tt_minus_ut1_offsets = 0;
        (*result).non_grav_selection = std::ptr::null_mut();
    }
}

/// Free a batch result table previously written by
/// `empyrean_determine()`.
///
/// Releases every per-object slot (including the fits inside the
/// delivered ones), the per-object identifier / error strings, and the
/// unmatched-seed list. Safe to call on a table returned with
/// [`EMPYREAN_DETERMINE_NONE_DELIVERED`], and idempotent: the table is
/// left empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_determine_results_free(results: *mut EmpyreanDetermineResults) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if results.is_null() {
            return;
        }
        let res = unsafe { &*results };
        let n = res.num_objects;
        if !res.objects.is_null() && n > 0 {
            for i in 0..n {
                let slot = unsafe { &mut *res.objects.add(i) };
                unsafe {
                    free_od_result_fields(&mut slot.result);
                    free_alternate_solutions(
                        slot.alternate_solutions,
                        slot.num_alternate_solutions,
                    );
                    slot.alternate_solutions = std::ptr::null_mut();
                    slot.num_alternate_solutions = 0;
                    free_cstring(slot.object_id);
                    free_cstring(slot.error);
                    free_iod_error(&mut slot.iod_error);
                    free_od_detail(&mut slot.od_detail);
                }
                slot.object_id = std::ptr::null_mut();
                slot.error = std::ptr::null_mut();
            }
            let layout = std::alloc::Layout::array::<EmpyreanODObjectResult>(n)
                .unwrap_or(std::alloc::Layout::new::<EmpyreanODObjectResult>());
            unsafe {
                std::alloc::dealloc(res.objects as *mut u8, layout);
            }
        }
        unsafe {
            free_string_array(res.unmatched_orbit_ids, res.num_unmatched_orbit_ids);
            (*results).objects = std::ptr::null_mut();
            (*results).num_objects = 0;
            (*results).unmatched_orbit_ids = std::ptr::null_mut();
            (*results).num_unmatched_orbit_ids = 0;
        }
    }));
}

/// Free an OD result previously returned by `empyrean_refine()`.
///
/// Batch `empyrean_determine()` results are released with
/// [`empyrean_determine_results_free`] instead.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_od_result_free(result: *mut EmpyreanODResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }
        unsafe { free_od_result_fields(result) };
    }));
}

// ── empyrean_evaluate ───────────────────────────────────────

/// Evaluate residuals for a single orbit against observations.
///
/// # A supplied joint covariance changes nothing here
///
/// Evaluation measures how well a FIXED orbit predicts observations; it
/// forms no prior and performs no estimation, so an orbit carrying a
/// state↔Marsden border or a wide carrier scores exactly as the same
/// orbit without one. Nothing is dropped: there is simply nothing for
/// the joint to affect, and this result type carries no orbit to echo
/// one back on. The nine other orbit-reading entry points consume it.
///
/// # Radar rows
///
/// `radar` and `num_radar` carry the radar (delay and Doppler) rows of the
/// orbit's own object, fitted or scored with the optical rows exactly as
/// `empyrean_determine` takes them. `null` with `0` is none; `null` with a
/// count is refused, as are radar rows with no optical row and a radar row
/// whose object is not the orbit's `object_id` (an orbit that names none takes
/// the rows as given). Every radar result reaches the caller: the rows carry
/// residual, influence, test and minimal detectable bias, and the summary,
/// the warnings and the acceptability numbers are joint over both families.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_evaluate(
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanEvaluateResult,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        evaluate_with_handle(
            None,
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_evaluate");
            -99
        }
    }
}

/// The body of [`empyrean_evaluate`], with the caller's pre-built force
/// model threaded in. See [`determine_with_handle`].
///
/// # Safety
///
/// Every pointer follows the exported entry point's contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn evaluate_with_handle(
    handle: Option<(
        *const crate::built_system::EmpyreanBuiltSystem,
        *const EmpyreanContext,
    )>,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanEvaluateResult,
) -> i32 {
    (|| {
        if ctx.is_null()
            || orbit.is_null()
            || (observations.is_null() && num_observations > 0)
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let cfg_ref = unsafe { &*config };
        let obs_slice: &[EmpyreanObservation] = if num_observations == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(observations, num_observations) }
        };
        let orbit_ref = unsafe { &*orbit };

        let obs_vec = match c_observations_to_optical(obs_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let radar_vec = match radar_rows_from_c(radar, num_radar)
            .and_then(|r| refuse_radar_without_optical(obs_vec.len(), r.len()).map(|()| r))
            .and_then(|r| refuse_foreign_radar(orbit_ref, &r).map(|()| r))
        {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };

        let orbits_single = match empyrean_orbit_to_orbits(orbit_ref, "orbit_0") {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(-1);
            }
        };

        let mut cfg = match build_od_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        match crate::built_system::od_handle_for(handle, &cfg) {
            Ok(h) => cfg.built_system = h,
            Err(code) => return code,
        }

        // Single-orbit evaluate: residuals of this one orbit against ALL the
        // supplied observations, with no object-identifier keying.
        let eval_result = match evaluate_single(
            ctx_ref,
            &orbits_single,
            Observations::new(obs_vec, radar_vec),
            &cfg,
        ) {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&format!("evaluate failed: {e}"));
                return -3;
            }
        };

        // Single-orbit evaluate: no ADES grouping key, so the rows carry a
        // null object_id (see EmpyreanObservationResult::object_id).
        let (obs_ptr, obs_n) = observation_results_to_c(&eval_result.observations, None);
        let summary = summary_to_c(&eval_result.summary);

        unsafe {
            (*result_out).observations = obs_ptr;
            (*result_out).num_observations = obs_n;
            (*result_out).summary = summary;
            let (w_ptr, w_n) = od_warning_records_to_c(&eval_result.warnings);
            (*result_out).od_warnings = w_ptr;
            (*result_out).num_od_warnings = w_n;
            let (nd_ptr, nd_n) = not_debiased_counts_to_c(&eval_result.weighting.not_debiased);
            (*result_out).not_debiased_counts = nd_ptr;
            (*result_out).num_not_debiased_counts = nd_n;
        }
        0
    })()
}

/// Free an evaluate result previously returned by `empyrean_evaluate()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_evaluate_result_free(result: *mut EmpyreanEvaluateResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }
        let res = unsafe { &*result };
        let n = res.num_observations;
        unsafe {
            free_observation_results(res.observations, n);
            (*result).observations = std::ptr::null_mut();
            (*result).num_observations = 0;
            free_od_warning_records(res.od_warnings, res.num_od_warnings);
            (*result).od_warnings = std::ptr::null_mut();
            (*result).num_od_warnings = 0;
            crate::auto::free_boxed(res.not_debiased_counts, res.num_not_debiased_counts);
            (*result).not_debiased_counts = std::ptr::null_mut();
            (*result).num_not_debiased_counts = 0;
        }
    }));
}

// ── empyrean_refine ─────────────────────────────────────────

/// Refine a single orbit estimate with new observations using a
/// Bayesian prior.
///
/// # Radar rows
///
/// `radar` and `num_radar` carry the radar (delay and Doppler) rows of the
/// orbit's own object, fitted or scored with the optical rows exactly as
/// `empyrean_determine` takes them. `null` with `0` is none; `null` with a
/// count is refused, as are radar rows with no optical row and a radar row
/// whose object is not the orbit's `object_id` (an orbit that names none takes
/// the rows as given). Every radar result reaches the caller: the rows carry
/// residual, influence, test and minimal detectable bias, and the summary,
/// the warnings and the acceptability numbers are joint over both families.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_refine(
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        refine_with_handle(
            None,
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_refine");
            -99
        }
    }
}

/// The body of [`empyrean_refine`], with the caller's pre-built force
/// model threaded in. See [`determine_with_handle`].
///
/// # Safety
///
/// Every pointer follows the exported entry point's contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn refine_with_handle(
    handle: Option<(
        *const crate::built_system::EmpyreanBuiltSystem,
        *const EmpyreanContext,
    )>,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    (|| {
        if ctx.is_null()
            || orbit.is_null()
            || (observations.is_null() && num_observations > 0)
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let cfg_ref = unsafe { &*config };
        let obs_slice: &[EmpyreanObservation] = if num_observations == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(observations, num_observations) }
        };
        let orbit_ref = unsafe { &*orbit };

        let obs_vec = match c_observations_to_optical(obs_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let radar_vec = match radar_rows_from_c(radar, num_radar)
            .and_then(|r| refuse_radar_without_optical(obs_vec.len(), r.len()).map(|()| r))
            .and_then(|r| refuse_foreign_radar(orbit_ref, &r).map(|()| r))
        {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };

        let orbits_single = match empyrean_orbit_to_orbits(orbit_ref, "orbit_0") {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(-1);
            }
        };

        let mut cfg = match build_od_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        match crate::built_system::od_handle_for(handle, &cfg) {
            Ok(h) => cfg.built_system = h,
            Err(code) => return code,
        }

        // Single-orbit refine: Bayesian update of this one orbit against ALL
        // the supplied observations, with no object-identifier keying.
        let od_result: ODResult = match refine_single(
            ctx_ref,
            &orbits_single,
            Observations::new(obs_vec, radar_vec),
            &cfg,
        ) {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&format!("refine failed: {e}"));
                return -3;
            }
        };

        let basis = match deliver_basis(Some(ctx_ref), &od_result, cfg_ref.frame) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(&e);
                return -3;
            }
        };

        unsafe {
            // Single-orbit refine: the caller supplied the orbit, so the
            // rows carry a null object_id.
            if let Err(e) = write_od_result_fields(result_out, &od_result, &basis, None) {
                free_od_result_fields(result_out);
                set_last_error(&e);
                return -3;
            }
        }
        0
    })()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn rejection_config(kind: u8) -> EmpyreanRejectionConfig {
        EmpyreanRejectionConfig {
            enabled: 1,
            kind,
            chi2_base: 0.0,
            lambda: -1.0,
            max_threshold: 0.0,
            chi2_rej: 0.0,
            chi2_rec: 0.0,
            schedule: EMPYREAN_REJECTION_REQUEST_SCHEDULE_ENGINE,
            has_max_rejected_rows: 0,
            max_rejected_rows: 0,
        }
    }

    #[test]
    fn rejection_enabled_tristate_decodes() {
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
        c.enabled = EMPYREAN_REJECTION_ENABLED_DEFAULT; // 0 = engine default
        assert_eq!(build_rejection_config_from_c(&c).unwrap().enabled, None);
        c.enabled = EMPYREAN_REJECTION_ENABLED_ON; // 1
        assert_eq!(
            build_rejection_config_from_c(&c).unwrap().enabled,
            Some(true)
        );
        c.enabled = EMPYREAN_REJECTION_ENABLED_OFF; // 2
        assert_eq!(
            build_rejection_config_from_c(&c).unwrap().enabled,
            Some(false)
        );
    }

    #[test]
    fn rejection_enabled_invalid_value_is_rejected() {
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
        c.enabled = 3; // outside the DEFAULT/ON/OFF set
        let err = build_rejection_config_from_c(&c).unwrap_err();
        assert!(
            err.contains("unsupported rejection.enabled = 3"),
            "got {err}"
        );
    }

    // ── uncertainty_method translation (0.11.0) ───────────────────
    //
    // Drives the production marshal `build_od_config_from_c`, not a copy
    // of its branch. Mutation guard: pinning `uncertainty_method` back to
    // `FirstOrder` in `build_od_config_from_c` makes the SecondOrder case
    // below deliver `FirstOrder` → red.

    #[test]
    fn a_zero_init_od_config_fits_first_order() {
        // `memset(0)` carries tag 0, the historical first-order fit, so
        // the default is byte-identical to a pre-0.11.0 caller.
        let cfg = standard_od_config();
        assert_eq!(
            cfg.uncertainty_method.tag,
            crate::propagate::EMPYREAN_UNCERTAINTY_FIRST
        );
        let built = build_od_config_from_c(&cfg).expect("a zero-init OD config is well-formed");
        assert_eq!(
            built.uncertainty_method,
            empyrean_core::determination::EngineUncertaintyMethod::FirstOrder
        );
    }

    #[test]
    fn second_order_tag_passes_through_the_od_marshal() {
        // The marshal accepts a valid-but-unsupported method and passes it
        // verbatim; the fit itself is what refuses it by name. If the
        // marshal re-pinned FirstOrder, this would read FirstOrder, the
        // mutation this test guards.
        let mut cfg = standard_od_config();
        cfg.uncertainty_method.tag = crate::propagate::EMPYREAN_UNCERTAINTY_SECOND;
        let built = build_od_config_from_c(&cfg).expect("a SecondOrder request marshals");
        assert_eq!(
            built.uncertainty_method,
            empyrean_core::determination::EngineUncertaintyMethod::SecondOrder
        );
    }

    #[test]
    fn rejection_kind_adaptive_default_sentinels() {
        // enabled with all sentinels => upstream defaults.
        let c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
        match build_rejection_config_from_c(&c).unwrap().kind {
            RejectionKind::Adaptive(a) => {
                let d = AdaptiveRejectionConfig::default();
                assert_eq!(a.chi2_base, d.chi2_base);
                assert_eq!(a.lambda, d.lambda);
                assert_eq!(a.max_threshold, d.max_threshold);
            }
            other => panic!("expected Adaptive, got {other:?}"),
        }
    }

    /// A threshold that is NaN or negative is refused by name, not run as the
    /// default; `-1.0` stays the documented sentinel for `lambda` alone, and
    /// `0.0` for the thresholds.
    #[test]
    fn a_bad_rejection_threshold_is_refused_by_name_not_run_as_the_default() {
        for (field, set) in [
            (
                "lambda",
                (|c: &mut EmpyreanRejectionConfig| c.lambda = -2.0) as fn(&mut _),
            ),
            ("lambda", |c| c.lambda = f64::NAN),
            ("lambda", |c| c.lambda = f64::INFINITY),
            ("lambda", |c| c.lambda = f64::NEG_INFINITY),
            ("chi2_base", |c| c.chi2_base = f64::INFINITY),
            ("max_threshold", |c| c.max_threshold = f64::INFINITY),
            ("chi2_base", |c| c.chi2_base = -1.0),
            ("chi2_base", |c| c.chi2_base = f64::NAN),
            ("max_threshold", |c| c.max_threshold = f64::NAN),
        ] {
            let mut c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
            set(&mut c);
            let err = build_rejection_config_from_c(&c).unwrap_err();
            assert!(err.contains(&format!("rejection.{field}")), "{err}");
        }
        for (field, set) in [
            (
                "chi2_rej",
                (|c: &mut EmpyreanRejectionConfig| c.chi2_rej = f64::NAN) as fn(&mut _),
            ),
            ("chi2_rec", |c| c.chi2_rec = -3.0),
            ("chi2_rec", |c| c.chi2_rec = f64::INFINITY),
        ] {
            let mut c = rejection_config(EMPYREAN_REJECTION_KIND_CMC2003);
            set(&mut c);
            let err = build_rejection_config_from_c(&c).unwrap_err();
            assert!(err.contains(&format!("rejection.{field}")), "{err}");
        }
        // The sentinel and a real zero both still decode.
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
        c.lambda = -1.0;
        assert!(build_rejection_config_from_c(&c).is_ok());
        c.lambda = 0.0;
        assert!(build_rejection_config_from_c(&c).is_ok());
    }

    #[test]
    fn rejection_kind_adaptive_overrides() {
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_ADAPTIVE);
        c.chi2_base = 12.5;
        c.lambda = 2.0;
        c.max_threshold = 50.0;
        match build_rejection_config_from_c(&c).unwrap().kind {
            RejectionKind::Adaptive(a) => {
                assert_eq!(a.chi2_base, 12.5);
                assert_eq!(a.lambda, 2.0);
                assert_eq!(a.max_threshold, 50.0);
            }
            other => panic!("expected Adaptive, got {other:?}"),
        }
    }

    #[test]
    fn rejection_kind_cmc2003_default_sentinels() {
        let c = rejection_config(EMPYREAN_REJECTION_KIND_CMC2003);
        match build_rejection_config_from_c(&c).unwrap().kind {
            RejectionKind::CMC2003(r) => {
                let d = CMC2003Config::default();
                assert_eq!(r.chi2_rej, d.chi2_rej);
                assert_eq!(r.chi2_rec, d.chi2_rec);
            }
            other => panic!("expected CMC2003, got {other:?}"),
        }
    }

    #[test]
    fn rejection_kind_cmc2003_overrides() {
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_CMC2003);
        c.chi2_rej = 9.0;
        c.chi2_rec = 6.5;
        match build_rejection_config_from_c(&c).unwrap().kind {
            RejectionKind::CMC2003(r) => {
                assert_eq!(r.chi2_rej, 9.0);
                assert_eq!(r.chi2_rec, 6.5);
            }
            other => panic!("expected CMC2003, got {other:?}"),
        }
    }

    #[test]
    fn rejection_kind_blunder_carries_no_thresholds() {
        // The Blunder gate ignores the chi2_* fields: a name, not a knob.
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_BLUNDER);
        c.chi2_base = 12.5;
        c.chi2_rej = 99.0;
        assert!(matches!(
            build_rejection_config_from_c(&c).unwrap().kind,
            RejectionKind::Blunder
        ));
    }

    #[test]
    fn rejection_kind_cmc2003_rejects_inverted_thresholds() {
        // CMC2003Config::validate requires chi2_rec < chi2_rej.
        let mut c = rejection_config(EMPYREAN_REJECTION_KIND_CMC2003);
        c.chi2_rej = 6.0;
        c.chi2_rec = 7.0;
        let err = build_rejection_config_from_c(&c).unwrap_err();
        assert!(err.contains("CMC2003 config:"), "got {err}");
        assert!(err.contains("hysteresis"), "got {err}");
    }

    #[test]
    fn rejection_unknown_kind_is_rejected() {
        let c = rejection_config(99);
        let err = build_rejection_config_from_c(&c).unwrap_err();
        assert!(err.contains("unsupported rejection.kind = 99"), "got {err}");
    }

    #[test]
    fn rejection_reason_blunder_maps_to_code_16() {
        assert_eq!(EMPYREAN_REJECTION_BLUNDER, 16);
        assert_eq!(
            rejection_reason_to_c(&RejectionReason::Blunder),
            EMPYREAN_REJECTION_BLUNDER
        );
    }

    #[test]
    fn noise_model_gaussian_rejects_a_stray_nu() {
        let nm = EmpyreanNoiseModel {
            tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
            nu: 4.0,
        };
        let err = noise_model_from_c(&nm).unwrap_err();
        assert!(err.contains("Gaussian law takes no"), "got {err}");
    }

    #[test]
    fn noise_model_gaussian_accepts_unset_nu() {
        for nu in [0.0, f64::NAN] {
            let nm = EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu,
            };
            assert!(matches!(
                noise_model_from_c(&nm).unwrap(),
                NoiseModel::Gaussian
            ));
        }
    }

    #[test]
    fn noise_model_student_t_refuses_nu_at_or_below_two() {
        for nu in [2.0, 1.5, 0.0, -1.0, f64::INFINITY] {
            let nm = EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_STUDENT_T,
                nu,
            };
            assert!(noise_model_from_c(&nm).is_err(), "nu={nu} should refuse");
        }
        let nm = EmpyreanNoiseModel {
            tag: EMPYREAN_NOISE_MODEL_STUDENT_T,
            nu: 4.0,
        };
        assert!(matches!(
            noise_model_from_c(&nm).unwrap(),
            NoiseModel::StudentT { nu } if nu == 4.0
        ));
    }

    #[test]
    fn noise_model_unknown_tag_is_rejected() {
        let nm = EmpyreanNoiseModel { tag: 99, nu: 4.0 };
        let err = noise_model_from_c(&nm).unwrap_err();
        assert!(err.contains("unknown noise_model tag = 99"), "got {err}");
    }

    #[test]
    fn covariance_information_decodes_and_rejects_unknown() {
        assert_eq!(
            covariance_information_from_c(EMPYREAN_COVARIANCE_INFORMATION_OBSERVED).unwrap(),
            CovarianceInformation::Observed
        );
        assert_eq!(
            covariance_information_from_c(EMPYREAN_COVARIANCE_INFORMATION_EXPECTED).unwrap(),
            CovarianceInformation::Expected
        );
        assert!(covariance_information_from_c(9).is_err());
    }

    #[test]
    fn od_error_codes_are_distinct_contiguous_and_nonzero() {
        // Every EMPYREAN_OD_ERROR_* code (bar NONE) is unique, positive,
        // and covers 1..=94 less the retired code 6, a stable pinned numbering.
        let codes = [
            EMPYREAN_OD_ERROR_NOT_CARTESIAN,
            EMPYREAN_OD_ERROR_NO_COVARIANCE_ON_ORBIT,
            EMPYREAN_OD_ERROR_UNSUPPORTED_UNCERTAINTY_METHOD,
            EMPYREAN_OD_ERROR_NOT_SINGLE_ORBIT,
            EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION,
            EMPYREAN_OD_ERROR_NO_VALID_OBSERVATIONS,
            EMPYREAN_OD_ERROR_NO_OBSERVATIONS_FOR_ORBIT,
            EMPYREAN_OD_ERROR_NOT_CONVERGED,
            EMPYREAN_OD_ERROR_RETRY_LADDER_EXHAUSTED,
            EMPYREAN_OD_ERROR_NON_FINITE_TRIAL_COSTS,
            EMPYREAN_OD_ERROR_NON_FINITE_EVALUATION,
            EMPYREAN_OD_ERROR_PERIHELION_EPOCH_REQUIRES_HELIOCENTRIC,
            EMPYREAN_OD_ERROR_PERIHELION_EPOCH_NON_FINITE,
            EMPYREAN_OD_ERROR_SOLVER_CONTRACT_VIOLATION,
            EMPYREAN_OD_ERROR_INVALID_SOLVER_CONFIG,
            EMPYREAN_OD_ERROR_RETIRED_SOLVER_KNOB,
            EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION,
            EMPYREAN_OD_ERROR_THRUST_PARAMS_MISSING,
            EMPYREAN_OD_ERROR_THRUST_PRIOR_MISMATCH,
            EMPYREAN_OD_ERROR_CONSIDER_PRIOR_UNAVAILABLE,
            EMPYREAN_OD_ERROR_MANEUVER_NOT_BRACKETED,
            EMPYREAN_OD_ERROR_NON_GRAV_DT_MISSING,
            EMPYREAN_OD_ERROR_DT_PRIOR_MISSING,
            EMPYREAN_OD_ERROR_UNSUPPORTED_SOLVED_WIDTH,
            EMPYREAN_OD_ERROR_SRP_PARAMS_MISSING,
            EMPYREAN_OD_ERROR_AMRAT_PRIOR_MISSING,
            EMPYREAN_OD_ERROR_AMRAT_NOT_PHYSICAL,
            EMPYREAN_OD_ERROR_ARC_TRUNCATION_DISABLED,
            EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY,
            EMPYREAN_OD_ERROR_OBSERVATION_CONVERSION,
            EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION,
            EMPYREAN_OD_ERROR_EARTH_ORIENTATION_COVERAGE_INCOMPLETE,
            EMPYREAN_OD_ERROR_PATHOLOGICAL_IOD,
            EMPYREAN_OD_ERROR_PROPAGATION_OUT_OF_COVERAGE,
            EMPYREAN_OD_ERROR_UNSUPPORTED_OUTPUT_REPRESENTATION,
            EMPYREAN_OD_ERROR_DEGENERATE_REPRESENTATION,
            EMPYREAN_OD_ERROR_PHOTOMETRIC_FIT,
            EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET,
            EMPYREAN_OD_ERROR_NIGHT_SCALE_NOT_YET_VALIDATED,
            EMPYREAN_OD_ERROR_NOISE_MODEL_COMPOSITION_UNSUPPORTED,
            EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE,
            EMPYREAN_OD_ERROR_NOISE_MODEL_IRLS_NOT_CONVERGED,
            EMPYREAN_OD_ERROR_ORBIT_PROPAGATION_FAILED,
            EMPYREAN_OD_ERROR_ORBIT_EPHEMERIS_FAILED,
            EMPYREAN_OD_ERROR_POSTERIOR_JOINT_CONSTRUCTION,
            EMPYREAN_OD_ERROR_THREAD_BUDGET,
            EMPYREAN_OD_ERROR_SPK_SUBSTITUTED_BODY,
            EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE,
            EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG,
            EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX,
            EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE,
            EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED,
            EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF,
            EMPYREAN_OD_ERROR_SEED_ORIGIN_NOT_RESOLVABLE_TO_SSB,
            EMPYREAN_OD_ERROR_SEED_REPRESENTATION_NOT_CONVERTIBLE,
            EMPYREAN_OD_ERROR_SEED_JOINT_NOT_TRANSPORTABLE,
            EMPYREAN_OD_ERROR_MISSING_GRAVITATIONAL_PARAMETER,
            EMPYREAN_OD_ERROR_ORIGIN_NOT_RESOLVABLE,
            EMPYREAN_OD_ERROR_CURVATURE_FLIGHT_REFUSED,
            EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX,
            EMPYREAN_OD_ERROR_NON_POSITIVE_DEGREES_OF_FREEDOM,
            EMPYREAN_OD_ERROR_REJECTION_FLOOR_REACHED,
            EMPYREAN_OD_ERROR_REJECTION_DID_NOT_SETTLE,
            EMPYREAN_OD_ERROR_INVALID_NON_GRAV_MODEL,
            EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITHOUT_NON_GRAV_FIT,
            EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITH_UNSOLVED_COEFFICIENT,
            EMPYREAN_OD_ERROR_DECLARED_COVARIANCE_NEEDS_CONSIDER,
            EMPYREAN_OD_ERROR_THRUST_SEGMENT_PRIOR_MISSING,
            EMPYREAN_OD_ERROR_MARSDEN_PRIOR_MISSING,
            EMPYREAN_OD_ERROR_SEED_WINDOW_ROWS_NOT_ABSORBED,
            EMPYREAN_OD_ERROR_OUTPUT_EPOCH_CONFIRMATION,
            EMPYREAN_OD_ERROR_CONFIRMATION_POSTERIOR_DISAGREES,
            EMPYREAN_OD_ERROR_POST_FIT_EVALUATION,
            EMPYREAN_OD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE,
            EMPYREAN_OD_ERROR_DEBIASING_TABLE_MISSING,
            EMPYREAN_OD_ERROR_TRAJECTORY_IMPACTS_BODY,
            EMPYREAN_OD_ERROR_PARAMETER_AXIS_WITHOUT_FORCE_RECORD,
            EMPYREAN_OD_ERROR_THRUST_CENTRAL_BODY_UNRESOLVED,
            EMPYREAN_OD_ERROR_THRUST_SEGMENT_OUTSIDE_AXIS_TABLE,
            EMPYREAN_OD_ERROR_TRANSFERRED_COVARIANCE_WITHHELD,
            EMPYREAN_OD_ERROR_INFLUENCE,
            EMPYREAN_OD_ERROR_NUISANCE,
            EMPYREAN_OD_ERROR_TIMING_RATES_MISSING,
            EMPYREAN_OD_ERROR_TIMING_INFLATION_NOT_CONVERGED,
            EMPYREAN_OD_ERROR_EOP_SIGMA_NOT_COVERED,
            EMPYREAN_OD_ERROR_EOP_SIGMA_TABLE_MISSING,
            EMPYREAN_OD_ERROR_OBSERVATION_LIGHT_TIME,
            EMPYREAN_OD_ERROR_OBSERVABLE_KIND_MISMATCH,
            EMPYREAN_OD_ERROR_RADAR_ONLY,
            EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED,
            EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED,
            EMPYREAN_OD_ERROR_OUTPUT_EPOCH_TRANSPORT,
            EMPYREAN_OD_ERROR_SAMPLED_COVARIANCE_AS_PRIOR,
        ];
        assert_eq!(codes.len(), 93);
        assert_eq!(EMPYREAN_OD_ERROR_NONE, 0);
        // The unconstrained axis keeps 53; the 37 variants the engine added
        // follow in its own declaration order, from 54.
        assert_eq!(EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED, 53);
        assert_eq!(EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF, 54);
        // Code 6 (the singular normal matrix) is retired: the engine
        // replaced it with the rank-deficient variant, and a retired code
        // is never reissued.
        let mut sorted = codes;
        sorted.sort_unstable();
        let expected: Vec<i32> = (1..=94).filter(|c| *c != 6).collect();
        assert_eq!(
            sorted.to_vec(),
            expected,
            "codes must be 1..=94 less the retired 6"
        );
        // The wildcard code for an engine variant this build does not name is
        // outside that range and distinct from every code.
        assert_eq!(EMPYREAN_OD_ERROR_UNRECOGNIZED, 255);
        assert!(!codes.contains(&EMPYREAN_OD_ERROR_UNRECOGNIZED));
    }

    /// Every constructible initial-orbit variant reaches C with its own code
    /// and each field it carries. The two variants that hold a whole refused
    /// seed and the one that holds an observation-uncertainty error cannot be built
    /// outside the engine and are checked by a real failure at the layers above.
    #[test]
    fn every_iod_error_variant_keeps_its_code_and_fields() {
        use empyrean_core::determination::{IODError as E, IODSolver, ObservationFamily};
        let take = |e: E| {
            let mut r = iod_error_to_c(&e);
            let t = (
                r.text.is_null().then(String::new).unwrap_or_else(|| {
                    unsafe { CStr::from_ptr(r.text) }
                        .to_string_lossy()
                        .into_owned()
                }),
                r.text_b.is_null().then(String::new).unwrap_or_else(|| {
                    unsafe { CStr::from_ptr(r.text_b) }
                        .to_string_lossy()
                        .into_owned()
                }),
            );
            let none_b = r.text_b.is_null();
            unsafe { free_iod_error(&mut r) };
            (r, t, none_b)
        };
        let naif = |o: Origin| o.try_naif_id().unwrap();

        let (r, _, _) = take(E::DegenerateGeometry);
        assert_eq!(r.code, EMPYREAN_IOD_ERROR_DEGENERATE_GEOMETRY);
        assert_eq!(r.count_a, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert!(r.real_a.is_nan());
        assert_eq!(take(E::NoSolution).0.code, EMPYREAN_IOD_ERROR_NO_SOLUTION);
        assert_eq!(
            take(E::NegativeSlantRange).0.code,
            EMPYREAN_IOD_ERROR_NEGATIVE_SLANT_RANGE
        );
        assert_eq!(
            take(E::HergetGridHasNoRange).0.code,
            EMPYREAN_IOD_ERROR_HERGET_GRID_HAS_NO_RANGE
        );
        let (r, _, _) = take(E::NoConvergence { iterations: 17 });
        assert_eq!((r.code, r.count_a), (EMPYREAN_IOD_ERROR_NO_CONVERGENCE, 17));
        let (r, t, _) = take(E::ChiSolveFailed("chi".into()));
        assert_eq!(
            (r.code, t.0.as_str()),
            (EMPYREAN_IOD_ERROR_CHI_SOLVE_FAILED, "chi")
        );
        let (r, _, _) = take(E::InsufficientObservations { n_obs: 2 });
        assert_eq!(
            (r.code, r.count_a),
            (EMPYREAN_IOD_ERROR_INSUFFICIENT_OBSERVATIONS, 2)
        );
        let (r, _, _) = take(E::InsufficientNights {
            nights: 2,
            span_days: 3.5,
        });
        assert_eq!(
            (r.code, r.count_a, r.real_a),
            (EMPYREAN_IOD_ERROR_INSUFFICIENT_NIGHTS, 2, 3.5)
        );
        let (r, t, _) = take(E::RefinementFailed("ref".into()));
        assert_eq!(
            (r.code, t.0.as_str()),
            (EMPYREAN_IOD_ERROR_REFINEMENT_FAILED, "ref")
        );
        let (r, _, _) = take(E::OriginConfigMismatch {
            expected: Origin::Sun,
            gauss_origin: Origin::Earth,
            herget_origin: Origin::SolarSystemBarycenter,
        });
        assert_eq!(
            (r.code, r.origin_a, r.origin_b, r.origin_c),
            (
                EMPYREAN_IOD_ERROR_ORIGIN_CONFIG_MISMATCH,
                naif(Origin::Sun),
                naif(Origin::Earth),
                naif(Origin::SolarSystemBarycenter)
            )
        );
        let (r, _, _) = take(E::ObservableKindMismatch {
            row: 4,
            expected: ObservationFamily::Optical,
            found: ObservationFamily::Radar,
        });
        assert_eq!(
            (r.code, r.count_a, r.family_expected, r.family_found),
            (
                EMPYREAN_IOD_ERROR_OBSERVABLE_KIND_MISMATCH,
                4,
                EMPYREAN_IOD_FAMILY_OPTICAL,
                EMPYREAN_IOD_FAMILY_RADAR
            )
        );
        let (r, t, none_b) = take(E::ObserverPositionWithoutCentre {
            row: 6,
            obs_id: Some("obs-6".into()),
            sys: "ICRF".into(),
        });
        assert_eq!(
            (r.code, r.count_a, t.0.as_str(), t.1.as_str(), none_b),
            (
                EMPYREAN_IOD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE,
                6,
                "ICRF",
                "obs-6",
                false
            )
        );
        let (_, _, none_b) = take(E::ObserverPositionWithoutCentre {
            row: 6,
            obs_id: None,
            sys: "ICRF".into(),
        });
        assert!(none_b, "an observation without an id leaves text_b null");
        let (r, _, _) = take(E::HergetNotConverged { attempts: vec![] });
        assert_eq!(
            (r.code, r.count_a),
            (EMPYREAN_IOD_ERROR_HERGET_NOT_CONVERGED, 0)
        );
        let (r, _, _) = take(E::SingularNormalMatrix {
            solver: IODSolver::TwoBodyRefinement,
            iteration: 3,
        });
        assert_eq!(
            (r.code, r.solver, r.count_a),
            (
                EMPYREAN_IOD_ERROR_SINGULAR_NORMAL_MATRIX,
                EMPYREAN_IOD_SOLVER_TWO_BODY_REFINEMENT,
                3
            )
        );
        let (r, _, _) = take(E::NoCandidateFitsWindow {
            candidates: vec![],
            limit: 2.5,
            curvature_snr: 1.5,
        });
        assert_eq!(
            (r.code, r.count_a, r.real_a, r.real_b),
            (EMPYREAN_IOD_ERROR_NO_CANDIDATE_FITS_WINDOW, 0, 2.5, 1.5)
        );
        let (r, _, _) = take(E::NoCandidateGenerated {
            candidates: vec![],
            generators: vec![],
            curvature_snr: 0.5,
        });
        assert_eq!(
            (r.code, r.count_a, r.count_b, r.real_b),
            (EMPYREAN_IOD_ERROR_NO_CANDIDATE_GENERATED, 0, 0, 0.5)
        );
        let (r, _, _) = take(E::RequestRefused {
            error: Box::new(ODError::NotCartesian),
        });
        assert_eq!(
            (r.code, r.nested_od_error_code),
            (
                EMPYREAN_IOD_ERROR_REQUEST_REFUSED,
                od_error_to_c(&ODError::NotCartesian)
            )
        );
        let (r, _, _) = take(E::NoRangingSample {
            origin: Origin::Sun,
            rho_min: 0.1,
            rho_max: 9.0,
            grid_points: 50,
            admissible: 20,
            converged: 7,
        });
        assert_eq!(
            (
                r.code, r.origin_a, r.real_a, r.real_b, r.count_a, r.count_b, r.count_c
            ),
            (
                EMPYREAN_IOD_ERROR_NO_RANGING_SAMPLE,
                naif(Origin::Sun),
                0.1,
                9.0,
                50,
                20,
                7
            )
        );
        let (r, _, _) = take(E::ObservationsOfPerturber {
            body: Origin::Earth,
            reduced_chi2: 4.25,
        });
        assert_eq!(
            (r.code, r.origin_a, r.real_a),
            (
                EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER,
                naif(Origin::Earth),
                4.25
            )
        );
        assert_eq!(iod_error_none().code, EMPYREAN_IOD_ERROR_NONE);
    }

    /// Each seed-prior and rejection-cycle refusal has its own code, and the
    /// four codes are the ones the header publishes.
    /// Mutations that must fail it: drop an arm (the code becomes
    /// UNRECOGNIZED); map two variants to one code.
    #[test]
    fn the_seed_prior_and_cycle_refusals_each_have_their_own_code() {
        for (e, code, want) in [
            (
                ODError::RejectionCycled {
                    orbit_id: "o".into(),
                    first_pass: 0,
                    pass: 2,
                    rows: vec!["a".into()],
                },
                EMPYREAN_OD_ERROR_REJECTION_CYCLED,
                95,
            ),
            (
                ODError::SeedPriorWithoutSeed,
                EMPYREAN_OD_ERROR_SEED_PRIOR_WITHOUT_SEED,
                96,
            ),
            (
                ODError::SeedPriorDeclaresNoParameter {
                    orbit_id: "o".into(),
                    solve_for: "dt".into(),
                },
                EMPYREAN_OD_ERROR_SEED_PRIOR_DECLARES_NO_PARAMETER,
                97,
            ),
            (
                ODError::SeedPriorOnRefine { entry: "refine" },
                EMPYREAN_OD_ERROR_SEED_PRIOR_ON_REFINE,
                98,
            ),
        ] {
            assert_eq!(od_error_to_c(&e), code, "{e}");
            assert_eq!(code, want);
        }
    }

    /// `seed_prior` crosses the C configuration as the engine's setting, the
    /// zero value is the starting point, and an unknown value is refused by
    /// name. Mutations that must fail it: read 1 as the starting point; read an
    /// unknown value as 0.
    #[test]
    fn seed_prior_crosses_the_c_config_and_an_unknown_value_is_refused() {
        use empyrean_core::determination::SeedPrior;
        let mut c: EmpyreanODConfig = unsafe { std::mem::zeroed() };
        unsafe { crate::defaults::empyrean_od_config_default(&mut c) };
        assert_eq!(
            build_od_config_from_c(&c).unwrap().seed_prior,
            SeedPrior::StartingPoint
        );
        c.seed_prior = EMPYREAN_SEED_PRIOR_PARAMETERS;
        assert_eq!(
            build_od_config_from_c(&c).unwrap().seed_prior,
            SeedPrior::Parameters
        );
        c.seed_prior = 7;
        let e = build_od_config_from_c(&c).unwrap_err();
        assert!(e.contains("unknown seed_prior 7"), "{e}");
    }

    /// The six radar warnings carry their rows and numbers, and every warning
    /// carries the engine's own name. Mutations that must fail it: leave a
    /// row list unset; swap `statistic` and `bound`.
    #[test]
    fn the_radar_warnings_carry_their_rows_numbers_and_name() {
        fn text(p: *mut c_char) -> Option<String> {
            (!p.is_null()).then(|| {
                unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
            })
        }
        fn strings(p: *mut *mut c_char, n: usize) -> Vec<String> {
            (0..n)
                .map(|i| text(unsafe { *p.add(i) }).unwrap())
                .collect()
        }
        let rows = vec!["r1".to_string(), "r2".to_string()];
        let w = ODWarning::RadarMisfitNotRemoved {
            rows: rows.clone(),
            worst_q: 12.5,
            strikes: 3,
            tracks: 2,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_RADAR_MISFIT_NOT_REMOVED);
        assert_eq!(strings(r.row_ids, r.num_row_ids), rows);
        assert_eq!((r.statistic, r.count, r.other_count), (12.5, 2, 3));
        assert_eq!(text(r.name).as_deref(), Some("RadarMisfitNotRemoved"));
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::RadarRowsInseparable {
            rows: rows.clone(),
            rho: vec![1.0, 0.98],
            tracks: 1,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_RADAR_ROWS_INSEPARABLE);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(r.values, r.num_values) },
            [1.0, 0.98]
        );
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::RadarBlundersAmbiguous {
            removed: vec!["r1".into()],
            coupled: vec!["r2".into()],
            tracks: 2,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_RADAR_BLUNDERS_AMBIGUOUS);
        assert_eq!(strings(r.row_ids, r.num_row_ids), ["r1"]);
        assert_eq!(strings(r.other_row_ids, r.num_other_row_ids), ["r2"]);
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::RadarRemovalsCouldBeMissingForce {
            rows: rows.clone(),
            tracks: 2,
            chi2_every_row_in: 21.0,
            bar_every_row_in: 9.2,
            refine: true,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE
        );
        assert_eq!((r.statistic, r.bound, r.count), (21.0, 9.2, 2));
        assert_eq!(r.other_count, 1, "a refine raised it");
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };
        let w = ODWarning::RadarRemovalsCouldBeMissingForce {
            rows: rows.clone(),
            tracks: 2,
            chi2_every_row_in: 21.0,
            bar_every_row_in: 9.2,
            refine: false,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.other_count, 0, "a determination raised it");
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::PriorUsedUntested {
            orbit_id: "o1".into(),
            group_index: 3,
            axes_without_prior: vec!["A2".into(), "thrust[0].x".into()],
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED);
        assert_eq!(text(r.orbit_id).as_deref(), Some("o1"));
        assert_eq!(r.index, 3);
        assert_eq!(strings(r.row_ids, r.num_row_ids), ["A2", "thrust[0].x"]);
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::EveryRadarRowRemoved { rows: rows.clone() };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_EVERY_RADAR_ROW_REMOVED);
        assert_eq!(strings(r.row_ids, r.num_row_ids), rows);
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let w = ODWarning::RadarRowUntestable {
            row: "r1".into(),
            leverage: 0.9999,
            minimal_detectable_bias: f64::INFINITY,
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_RADAR_ROW_UNTESTABLE);
        assert_eq!(text(r.detail).as_deref(), Some("r1"));
        assert_eq!((r.statistic, r.bound), (0.9999, f64::INFINITY));
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn od_error_to_c_maps_variants_and_bucketing_holds() {
        // A representative fieldless and payload-carrying variant map to
        // their own codes; a non-OD DetermineError carries NONE.
        assert_eq!(
            od_error_to_c(&ODError::NotCartesian),
            EMPYREAN_OD_ERROR_NOT_CARTESIAN
        );
        assert_eq!(
            od_error_to_c(&ODError::ObservedInformationNotPositiveDefinite),
            EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE
        );
        // The unconstrained-axis refusal maps to its own code 53, carrying
        // the named axis and both σ in its message across the ABI. The
        // mutation point: route this arm to any sibling code and it goes red.
        assert_eq!(
            od_error_to_c(&ODError::SolvedAxisUnconstrained {
                axis: "Marsden A2".to_string(),
                posterior_sigma: 8.2e-15,
                prior_sigma: 8.2e-15,
            }),
            EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED
        );
        assert_eq!(
            determine_od_error_code(&DetermineError::OD(ODError::SolvedAxisUnconstrained {
                axis: "DT".to_string(),
                posterior_sigma: f64::NAN,
                prior_sigma: 1.0,
            })),
            EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED
        );
        assert_eq!(
            determine_od_error_code(&DetermineError::OD(ODError::NoiseModelRejectionUnset {
                law: "student_t(nu=4)".to_string(),
            })),
            EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET
        );
        // A determine failure whose kind is not OD carries no OD code.
        assert_eq!(
            determine_od_error_code(&DetermineError::RadarOnly { n_radar: 3 }),
            EMPYREAN_OD_ERROR_NONE
        );
    }

    /// scott's weighting-contract refusals (scott v1.19.0 commits 1 + 4)
    /// cross the C ABI with their own codes, named, not a generic
    /// `OBSERVER_CONSTRUCTION` / `OD` bucket. Each assertion is the
    /// mutation point: map any arm to a sibling code and it goes red.
    ///
    /// `InvalidWeightingConfig` is built from the engine's own
    /// `WeightingConfig::validate()`, so this exercises the whole chain a
    /// degenerate σ takes: `σ = +∞` (and `σ < 0`) refused BY NAME at
    /// construction, returning a typed `ODError` rather than reaching
    /// `compute_weights`, which before scott commit 1 squared the value
    /// into an infinite/sign-flipped weight and panicked in the Cholesky
    /// factorization. A panic across the C ABI is caught and reported as
    /// the `-99` sentinel; routing through the typed error means `-99` is
    /// now unreachable for this input (the code is a stable, named 50).
    #[test]
    fn weighting_contract_refusals_cross_the_ffi_by_name() {
        use empyrean_core::determination::WeightingConfig;

        // σ = +∞ → InvalidWeightingConfig(non-finite), the old panic path.
        let non_finite = WeightingConfig::uniform(f64::INFINITY)
            .validate()
            .expect_err("+inf default sigma must be refused by the engine");
        assert_eq!(
            od_error_to_c(&ODError::InvalidWeightingConfig(non_finite)),
            EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG
        );
        // σ < 0 → InvalidWeightingConfig(non-positive): the sign would
        // vanish in squaring, weighting as |σ|; refused by name.
        let non_positive = WeightingConfig::uniform(-1.0)
            .validate()
            .expect_err("negative default sigma must be refused by the engine");
        assert_eq!(
            od_error_to_c(&ODError::InvalidWeightingConfig(non_positive)),
            EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG
        );
        // The two weight-matrix guards (the last line before the solve's
        // factorization) each carry their own axis.
        assert_eq!(
            od_error_to_c(&ODError::NonFiniteWeightMatrix {
                observation: 7,
                matrix: [[f64::INFINITY, 0.0], [0.0, 1.0]],
            }),
            EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX
        );
        assert_eq!(
            od_error_to_c(&ODError::WeightMatrixNotPositiveDefinite {
                observation: 7,
                matrix: [[0.0, 0.0], [0.0, 0.0]],
            }),
            EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE
        );
        // An unresolvable observatory code (a hard refusal, never a
        // deselect) on BOTH surfacing enums: the single-fit `ODError`
        // code and the batch `DetermineError` failure code, which carries
        // no OD code of its own.
        assert_eq!(
            od_error_to_c(&ODError::UnknownObservatoryCode {
                code: "ZZZ".to_string(),
                observation_index: 3,
            }),
            EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE
        );
        let batch = DetermineError::UnknownObservatoryCode {
            code: "ZZZ".to_string(),
            observation_index: 3,
        };
        assert_eq!(
            determine_error_code(&batch),
            EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE
        );
        assert_eq!(determine_od_error_code(&batch), EMPYREAN_OD_ERROR_NONE);
        // Every new code is distinct from the generic buckets a lazy
        // mapping would have reused.
        for code in [
            EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE,
            EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG,
            EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX,
            EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE,
        ] {
            assert_ne!(code, EMPYREAN_OD_ERROR_NONE);
            assert_ne!(code, EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION);
        }
        assert_ne!(
            EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE,
            EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION
        );
    }

    /// `photometry_config_from_c` carries the band→V table across the ABI:
    /// no supplied rows leaves the fit on the MPC Magnitude Bands default,
    /// a supplied row makes a code the default refuses convertible, and the
    /// comet flags `T`/`N` are refused regardless of any supplied row.
    #[test]
    fn photometry_config_from_c_builds_the_band_table() {
        // No rows → the MPC default table. Spot-check the pinned values and
        // that an LSST code is refused by name (it carries no default).
        let bare = EmpyreanPhotometryConfig {
            model: 0,
            sigma_lightcurve: 0.0,
            include_rejected: 0,
            max_irls_iterations: 0,
            huber_k: 0.0,
            band_conversions: std::ptr::null(),
            band_conversions_len: 0,
        };
        let pc = photometry_config_from_c(&bare).expect("bare config builds");
        assert_eq!(pc.band_conversions.to_v("u").unwrap().offset_to_v, -2.5);
        assert_eq!(pc.band_conversions.to_v("g").unwrap().offset_to_v, -0.28);
        assert_eq!(pc.band_conversions.to_v("r").unwrap().offset_to_v, 0.23);
        assert!(
            pc.band_conversions.to_v("Lu").is_err(),
            "the LSST Lu code carries no default and must be refused by name"
        );

        // A supplied Lu row makes it convertible; r stays on the MPC value.
        let lu = CString::new("Lu").unwrap();
        let rows = [EmpyreanBandConversion {
            code: lu.as_ptr(),
            offset_to_v: -1.41,
            sigma: 0.30,
        }];
        let cfg = EmpyreanPhotometryConfig {
            band_conversions: rows.as_ptr(),
            band_conversions_len: rows.len(),
            ..bare
        };
        let pc = photometry_config_from_c(&cfg).expect("config with a Lu row builds");
        let conv = pc.band_conversions.to_v("Lu").expect("Lu now convertible");
        assert_eq!(conv.offset_to_v, -1.41);
        assert_eq!(conv.sigma, 0.30);
        assert_eq!(pc.band_conversions.to_v("r").unwrap().offset_to_v, 0.23);

        // The comet flag `T` is refused even when a row supplies it; it is
        // not a band.
        let comet = CString::new("T").unwrap();
        let comet_rows = [EmpyreanBandConversion {
            code: comet.as_ptr(),
            offset_to_v: 0.0,
            sigma: 0.1,
        }];
        let cfg = EmpyreanPhotometryConfig {
            band_conversions: comet_rows.as_ptr(),
            band_conversions_len: comet_rows.len(),
            ..bare
        };
        let pc = photometry_config_from_c(&cfg).expect("config with a T row builds");
        assert!(
            pc.band_conversions.to_v("T").is_err(),
            "the comet total-magnitude flag T is refused regardless of a supplied row"
        );
    }

    #[test]
    fn rejection_reason_cmc2003_maps_to_dedicated_code() {
        // Regression: CMC2003 was previously folded into ADAPTIVE.
        assert_eq!(
            rejection_reason_to_c(&RejectionReason::CMC2003),
            EMPYREAN_REJECTION_CMC2003
        );
        assert_ne!(EMPYREAN_REJECTION_CMC2003, EMPYREAN_REJECTION_ADAPTIVE);
    }

    /// Round-trips a radar array through the C-ABI deep-copy + free path to
    /// guard the query_radar marshaling: every field must survive the copy
    /// (incl. NaN on the inactive measurement pair and the `com` tri-state,
    /// per the no-silent-fallback contract), and the free must reclaim every
    /// allocated string exactly once. A future drift, e.g. adding a sixth
    /// allocated string to the marshaler without updating the free loop,
    /// would leak/double-free here.
    #[test]
    fn radar_observations_round_trip_preserves_fields_and_frees() {
        use std::ffi::{CStr, CString};

        let mk = |s: &str| CString::new(s).unwrap().into_raw();
        let cstr = |p: *mut c_char| -> Option<String> {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };

        // A delay row (com=true, full strings) + a Doppler row (com absent,
        // sparse strings), both measurement arms, both com edge values.
        let mut input = vec![
            EmpyreanRadarObservation {
                perm_id: mk("99942"),
                prov_id: std::ptr::null_mut(),
                trk_sub: std::ptr::null_mut(),
                trx: *b"253\0",
                rcv: *b"253\0",
                obs_time: mk("2021-03-11T08:20:00Z"),
                kind: EMPYREAN_RADAR_KIND_DELAY,
                delay_seconds: 120.5,
                rms_delay_microseconds: 0.25,
                doppler_hz: f64::NAN,
                rms_doppler_hz: f64::NAN,
                frq_mhz: 8560.0,
                com: 1,
                log_snr: 2.5,
                remarks: mk("note"),
            },
            EmpyreanRadarObservation {
                perm_id: std::ptr::null_mut(),
                prov_id: mk("2004 MN4"),
                trk_sub: std::ptr::null_mut(),
                trx: *b"253\0",
                rcv: *b"257\0",
                obs_time: mk("2021-03-08T02:50:00Z"),
                kind: EMPYREAN_RADAR_KIND_DOPPLER,
                delay_seconds: f64::NAN,
                rms_delay_microseconds: f64::NAN,
                doppler_hz: -5000.0,
                rms_doppler_hz: 0.2,
                frq_mhz: 2380.0,
                com: -1,
                log_snr: f64::NAN,
                remarks: std::ptr::null_mut(),
            },
        ];

        let mut out_ptr: *mut EmpyreanRadarObservation = std::ptr::null_mut();
        let mut out_num: usize = 0;
        let code = unsafe {
            empyrean_radar_observations_from_array(
                input.as_ptr(),
                input.len(),
                &mut out_ptr,
                &mut out_num,
            )
        };
        assert_eq!(code, 0);
        assert_eq!(out_num, 2);
        assert!(!out_ptr.is_null());

        let d = unsafe { &*out_ptr };
        assert_eq!(cstr(d.perm_id).as_deref(), Some("99942"));
        assert_eq!(cstr(d.prov_id), None);
        assert_eq!(&d.trx, b"253\0");
        assert_eq!(d.kind, EMPYREAN_RADAR_KIND_DELAY);
        assert_eq!(d.delay_seconds, 120.5);
        assert_eq!(d.rms_delay_microseconds, 0.25);
        assert!(d.doppler_hz.is_nan() && d.rms_doppler_hz.is_nan());
        assert_eq!(d.com, 1);
        assert_eq!(d.frq_mhz, 8560.0);
        assert_eq!(cstr(d.remarks).as_deref(), Some("note"));

        let dop = unsafe { &*out_ptr.add(1) };
        assert_eq!(dop.kind, EMPYREAN_RADAR_KIND_DOPPLER);
        assert!(dop.delay_seconds.is_nan() && dop.rms_delay_microseconds.is_nan());
        assert_eq!(dop.doppler_hz, -5000.0);
        assert_eq!(dop.com, -1); // absent stays -1, never silently 0
        assert!(dop.log_snr.is_nan());
        assert_eq!(cstr(dop.perm_id), None);
        assert_eq!(cstr(dop.prov_id).as_deref(), Some("2004 MN4"));

        // Free the deep copy via the C ABI (balances every dup'd string).
        unsafe { empyrean_radar_observations_free(out_ptr, out_num) };

        // Reclaim the hand-built input strings so the test itself is clean.
        for obs in input.drain(..) {
            for p in [
                obs.perm_id,
                obs.prov_id,
                obs.trk_sub,
                obs.obs_time,
                obs.remarks,
            ] {
                if !p.is_null() {
                    drop(unsafe { CString::from_raw(p) });
                }
            }
        }
    }

    /// A 4-character observatory code survives the optical observation-input
    /// decode byte-for-byte: the engine-facing `stn` carries all four
    /// characters, never a clipped 3-byte prefix. A shorter code is read up
    /// to its NUL. (Restoring the old `obs_code[..3]` decode reddens the
    /// 4-character case; the engine then names the full code itself.)
    #[test]
    fn four_char_obs_code_round_trips_through_optical_decode() {
        use std::ffi::CString;
        let t1 = CString::new("2026-01-01T00:00:00Z").unwrap().into_raw();
        let t2 = CString::new("2026-01-01T00:00:00Z").unwrap().into_raw();
        let mut four: EmpyreanObservation = unsafe { std::mem::zeroed() };
        four.obs_code = *b"W68a";
        four.obs_time = t1;
        let mut three: EmpyreanObservation = unsafe { std::mem::zeroed() };
        three.obs_code = *b"703\0";
        three.obs_time = t2;

        let decoded = c_observations_to_optical(&[four, three]).expect("decode");
        assert_eq!(
            decoded[0].stn, "W68a",
            "4-character code must survive the FFI field, not be clipped"
        );
        assert_eq!(decoded[1].stn, "703", "shorter code read up to its NUL");

        unsafe {
            drop(CString::from_raw(t1));
            drop(CString::from_raw(t2));
        }
    }

    /// A 4-character station code survives the radar observation decode in
    /// both `trx` and `rcv`, read up to the NUL. (Restoring the old `[..3]`
    /// decode reddens the 4-character case.)
    #[test]
    fn four_char_station_code_round_trips_through_radar_decode() {
        use std::ffi::CString;
        let t = CString::new("2021-03-11T08:20:00Z").unwrap().into_raw();
        let mut r: EmpyreanRadarObservation = unsafe { std::mem::zeroed() };
        r.trx = *b"W68a";
        r.rcv = *b"703\0";
        r.obs_time = t;
        r.kind = EMPYREAN_RADAR_KIND_DELAY;
        r.delay_seconds = 120.5;
        r.rms_delay_microseconds = 0.25;
        r.doppler_hz = f64::NAN;
        r.rms_doppler_hz = f64::NAN;

        let decoded = c_radar_to_scott(&[r]).expect("radar decode");
        assert_eq!(
            decoded[0].trx, "W68a",
            "4-character trx must not be clipped"
        );
        assert_eq!(decoded[0].rcv, "703", "shorter rcv read up to its NUL");

        unsafe {
            drop(CString::from_raw(t));
        }
    }

    // ── OD output-redesign acceptance tests (locks c37m + 833t at the ABI) ──
    //
    // The determine / evaluate / refine OUTPUT redesign (plug-and-play OD
    // outputs) shipped without acceptance tests. These two tests close that
    // gap at the C-ABI chokepoint, the single point every distribution
    // channel (Rust wrapper, Python, CLI) funnels through.
    //
    //   1. CONVERTER NON-GRAV CARRY (c37m): the input-side converter
    //      `empyrean_orbit_to_orbits` must carry the caller's ABSOLUTE
    //      non-grav (A1/A2/A3 + g(r) model) onto the `Orbits<AU>` it builds,
    //      so a fitted orbit re-fed through the ABI keeps fitting WITH its
    //      non-gravitational acceleration instead of silently reverting to a
    //      gravity-only orbit. A negative control proves a gravity-only orbit
    //      stays gravity-only (no fabricated non-grav).
    //
    //   2. FFI NO-KEYING SMOKE (833t): `empyrean_evaluate` / `empyrean_refine`
    //      evaluate the single supplied orbit against EVERY supplied
    //      observation with NO object-identifier ⇄ orbit-tag keying. The C ABI
    //      internally tags the orbit `"orbit_0"`; the observations carry a
    //      different designation (Eros = "433"). The mismatch must NOT collapse
    //      to a NoValidObservations failure; both calls must return code 0
    //      with `num_observations > 0`.

    /// Helper: a Cartesian `EmpyreanOrbit` carrying a known A2 (Yarkovsky,
    /// inverse-square g(r)) and otherwise-zero non-grav. The state itself is a
    /// throwaway heliocentric placeholder; the converter only touches the
    /// non-grav fields, which is all this test exercises.
    fn orbit_with_a2(a2: f64) -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                // A plausible heliocentric Cartesian state (au, au/day).
                // Only origin=Sun(10) + representation=Cartesian(0) matter for
                // the converter; the numbers never reach an integrator here.
                elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: EMPYREAN_REPRESENTATION_CARTESIAN, // Cartesian
                frame: 0,                                          // ICRF
                origin: 10,                                        // Sun (NAIF)
            },
            orbit_id: std::ptr::null(),
            object_id: std::ptr::null(),
            a1: 0.0,
            a2,
            a3: 0.0,
            // All-zero g(r) fields ⇒ inverse-square model (Yarkovsky / SRP).
            ng_alpha: 0.0,
            ng_r0: 0.0,
            ng_m: 0.0,
            ng_n: 0.0,
            ng_k: 0.0,
            // NaN ⇒ no thermal-lag delay (asteroid default).
            non_grav_dt: f64::NAN,
            // NaN ⇒ no DT prior (DT column stays closed).
            phot_system: 0,
            h_mag: f64::NAN,
            slope1: f64::NAN,
            slope2: f64::NAN,
            // No continuous thrust (gravity + non-grav only).
            thrust_arcs: std::ptr::null(),
            n_thrust_arcs: 0,
            dv_corrections: std::ptr::null(),
            n_dv_corrections: 0,
            dv_frame: crate::propagate::EMPYREAN_THRUST_FRAME_UNSET,
            has_srp: 0,
            srp_amrat: 0.0,
            srp_cr: 0.0,
            // Gravity + non-grav only: no solved-parameter joint prior.
            covariance: crate::joint::empty_packed_joint(),
            has_phot_covariance: 0,
            phot_covariance: [[0.0; 3]; 3],
        }
    }

    /// c37m: the input converter carries an ABSOLUTE A2 (with the
    /// inverse-square g(r) model) onto the `Orbits<AU>` it builds, so the OD
    /// entry points fit WITH the Yarkovsky acceleration instead of silently
    /// discarding it. Without the `set_non_grav_params` call in
    /// `empyrean_orbit_to_orbits`, `non_grav_params(0)` would be `None` and
    /// this assertion would fail, which is exactly the silent-fallback
    /// regression this test pins.
    #[test]
    fn converter_carries_absolute_a2_with_inverse_square_model() {
        let a2 = -2.9e-14; // Apophis-scale transverse Yarkovsky (AU/day²).
        let orbit = orbit_with_a2(a2);

        let orbits = empyrean_orbit_to_orbits(&orbit, "test")
            .expect("converter must build a single-row Orbits<AU>");

        let ng = orbits
            .non_grav_params(0)
            .expect("non-grav must survive the converter (c37m: no silent drop)");

        // The ABSOLUTE A-coefficients carry through verbatim.
        assert_eq!(ng.a1, 0.0, "A1 must stay zero");
        assert_eq!(ng.a2, a2, "A2 must carry through the converter unchanged");
        assert_eq!(ng.a3, 0.0, "A3 must stay zero");

        // The model must be Marsden-Sekanina with the inverse-square g(r)
        // (α=1, r0=1, m=2, n=0, k=0) selected by the all-zero g-fields.
        // NonGravModel is Marsden-only in v1.20.0: irrefutable binding.
        let NonGravModel::MarsdenSekanina(g) = &ng.model;
        assert_eq!(g.alpha, 1.0, "inverse-square α");
        assert_eq!(g.r0, 1.0, "inverse-square r0");
        assert_eq!(g.m, 2.0, "inverse-square m");
        assert_eq!(g.n, 0.0, "inverse-square n");
        assert_eq!(g.k, 0.0, "inverse-square k");

        // No thermal-lag delay was requested (NaN input).
        assert!(ng.dt.is_none(), "non_grav_dt=NaN must map to dt=None");
    }

    /// c37m negative control: an all-zero-A orbit stays gravity-only. The
    /// converter must NOT fabricate a non-grav model out of thin air; that
    /// would silently turn every gravity-only re-feed into a (spurious)
    /// Yarkovsky fit.
    #[test]
    fn converter_leaves_gravity_only_orbit_without_non_grav() {
        let orbit = orbit_with_a2(0.0); // a1 = a2 = a3 = 0
        let orbits = empyrean_orbit_to_orbits(&orbit, "test")
            .expect("converter must build a single-row Orbits<AU>");
        assert!(
            orbits.non_grav_params(0).is_none(),
            "all-zero-A orbit must carry NO non-grav model (no fabrication)"
        );
    }

    // ── 833t FFI no-keying smoke (needs ephemeris; gated on data dir) ──

    /// Build a full Standard-tier context from the local data dir, or `None`
    /// when the ephemeris is unavailable (so CI without kernels skips the
    /// heavy smoke instead of failing). Resolves `EMPYREAN_DATA_DIR` / XDG
    /// exactly like the production constructor.
    pub(super) fn try_context() -> Option<EmpyreanContext> {
        empyrean_core::Context::from_data_dir(None).ok()
    }

    /// Parse the bundled Eros ADES fixture into a freshly-allocated C
    /// `EmpyreanObservation` array via the real `empyrean_read_ades` ABI entry
    /// point (the same path a C caller uses). Returns the pointer + count;
    /// the caller frees with `empyrean_observations_free`.
    pub(crate) fn read_eros_observations() -> (*mut EmpyreanObservation, usize) {
        let psv = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/433_eros.psv");
        let content = std::fs::read_to_string(psv).expect("read bundled Eros fixture");
        read_eros_observations_from(&content)
    }

    /// The same parse, over caller-supplied ADES content, used by the
    /// join-back test, which composes a two-object batch out of the same
    /// bundled arc.
    pub(super) fn read_eros_observations_from(content: &str) -> (*mut EmpyreanObservation, usize) {
        let c_content = CString::new(content).expect("fixture has no interior NUL");

        let mut obs_ptr: *mut EmpyreanObservation = std::ptr::null_mut();
        let mut obs_n: usize = 0;
        let mut radar_ptr: *mut EmpyreanRadarObservation = std::ptr::null_mut();
        let mut radar_n: usize = 0;
        let code = unsafe {
            empyrean_read_ades(
                c_content.as_ptr(),
                &mut obs_ptr,
                &mut obs_n,
                &mut radar_ptr,
                &mut radar_n,
            )
        };
        assert_eq!(code, 0, "empyrean_read_ades must parse the Eros fixture");
        assert!(
            obs_n > 0 && !obs_ptr.is_null(),
            "fixture must yield optical obs"
        );
        // The Eros optical-only fixture carries no radar rows.
        assert_eq!(radar_n, 0);
        (obs_ptr, obs_n)
    }

    /// A zero-initialized `EmpyreanODConfig` maps to upstream defaults; we
    /// only override the force-model tier to Standard so the fit is realistic
    /// (Approximate is too coarse for an OD smoke). `std::mem::zeroed` is sound
    /// here: every field is `#[repr(C)]` POD and the lone pointer
    /// (`excluded_perturbers_naif`) zero-inits to null with count 0.
    pub(crate) fn standard_od_config() -> EmpyreanODConfig {
        let mut cfg: EmpyreanODConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2; // Standard tier
        cfg
    }

    /// Reconstruct a re-feedable `EmpyreanOrbit` from a fitted
    /// `EmpyreanPropagatedState` (the determine/refine output orbit). Mirrors
    /// the output→input re-feed a real caller performs: flatten the propagated
    /// Cartesian state + 6×6 covariance back into an input orbit.
    pub(super) fn refeed_orbit(p: &EmpyreanPropagatedState) -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: p.epoch_mjd_tdb,
                elements: [p.x, p.y, p.z, p.vx, p.vy, p.vz],
                covariance: p.covariance,
                has_covariance: p.has_covariance,
                representation: EMPYREAN_REPRESENTATION_CARTESIAN,
                frame: p.frame,
                origin: p.origin,
            },
            orbit_id: std::ptr::null(),
            object_id: std::ptr::null(),
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            ng_alpha: 0.0,
            ng_r0: 0.0,
            ng_m: 0.0,
            ng_n: 0.0,
            ng_k: 0.0,
            non_grav_dt: f64::NAN,
            phot_system: 0,
            h_mag: f64::NAN,
            slope1: f64::NAN,
            slope2: f64::NAN,
            // Re-fed OD output orbits carry no thrust arcs.
            thrust_arcs: std::ptr::null(),
            n_thrust_arcs: 0,
            dv_corrections: std::ptr::null(),
            n_dv_corrections: 0,
            dv_frame: crate::propagate::EMPYREAN_THRUST_FRAME_UNSET,
            has_srp: 0,
            srp_amrat: 0.0,
            srp_cr: 0.0,
            // The re-fed joint is attached by the caller; the basic re-feed
            // carries the state 6×6 on the flat state, no wide joint.
            covariance: crate::joint::empty_packed_joint(),
            has_phot_covariance: 0,
            phot_covariance: [[0.0; 3]; 3],
        }
    }

    /// scott #126 at the ABI: an observation row with no object identifier
    /// (`permID` / `provID` / `trkSub` all null) refuses the WHOLE batch by
    /// name instead of being silently skipped. `empyrean_determine` must
    /// return [`EMPYREAN_DETERMINE_BATCH_ABORT`] (`-3`), write nothing to
    /// `results_out`, and record a message naming the offending optical rows.
    ///
    /// Mutation guard: collapsing the `Err` arm at the `determine` call site
    /// to proceed (or returning `0`) makes this assertion fail: the batch
    /// would look complete while ignoring id-less input, the exact
    /// no-hidden-fallbacks failure mode scott #126 closes.
    #[test]
    fn ffi_determine_refuses_id_less_rows_by_name() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run ffi_determine_refuses_id_less_rows_by_name: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let (obs_ptr, obs_n) = read_eros_observations();
        // Strip every identifier from the arc so no row can be grouped. The
        // old pointers are reclaimed (not leaked) and nulled, so the later
        // `empyrean_observations_free` skips them rather than double-freeing.
        unsafe {
            for obs in std::slice::from_raw_parts_mut(obs_ptr, obs_n) {
                for field in [&mut obs.perm_id, &mut obs.prov_id, &mut obs.trk_sub] {
                    let old = std::mem::replace(field, std::ptr::null_mut());
                    if !old.is_null() {
                        drop(CString::from_raw(old));
                    }
                }
            }
        }

        let cfg = standard_od_config();
        let mut det_results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut det_results,
            )
        };

        let msg = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(
            code, EMPYREAN_DETERMINE_BATCH_ABORT,
            "an id-less batch must abort by name, got code {code}: {msg}"
        );
        assert!(
            msg.contains("no object identifier"),
            "the batch-abort message must name the refusal; got: {msg}"
        );
        assert!(
            msg.contains("optical rows"),
            "the batch-abort message must name the offending optical row indices; got: {msg}"
        );
        // `-3` writes nothing, so there is nothing to free on `det_results`.
        assert!(det_results.objects.is_null());
        assert_eq!(det_results.num_objects, 0);
        unsafe { empyrean_observations_free(obs_ptr, obs_n) };
    }

    /// 833t at the ABI: a determine→evaluate→refine round-trip where the
    /// observations' designation ("433") never matches the orbit tag the C
    /// ABI assigns internally ("orbit_0"). `empyrean_evaluate` and
    /// `empyrean_refine` dispatch to the single-orbit path, which evaluates
    /// the orbit against ALL supplied observations with no keying, so the
    /// id mismatch must NOT collapse to NoValidObservations. Both calls must
    /// return code 0 with `num_observations > 0`.
    #[test]
    fn ffi_evaluate_refine_ignore_orbit_tag() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run ffi_evaluate_refine_ignore_orbit_tag: no ephemeris data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let (obs_ptr, obs_n) = read_eros_observations();
        let cfg = standard_od_config();

        // ── Fit Eros via the ABI to get a covariance-bearing orbit ──
        // determine is batch-first: one slot per ADES object. The Eros
        // arc is one object, so the table has exactly one row.
        let mut det_results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let det_code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut det_results,
            )
        };
        assert_eq!(
            det_code,
            0,
            "empyrean_determine must fit Eros (code {det_code}, last_error: {})",
            unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy()
        );
        assert_eq!(
            det_results.num_objects, 1,
            "the single-object Eros arc must produce a one-row table"
        );
        assert_eq!(
            det_results.num_unmatched_orbit_ids, 0,
            "no seeds were supplied, so nothing can be unmatched"
        );
        let slot = unsafe { &*det_results.objects };
        assert_eq!(
            slot.delivered,
            1,
            "Eros must deliver (error: {})",
            unsafe { CStr::from_ptr(slot.error) }.to_string_lossy()
        );
        assert_eq!(slot.error_code, EMPYREAN_OD_FAILURE_NONE);
        assert!(slot.error.is_null(), "a delivered slot carries no error");
        let object_id = unsafe { CStr::from_ptr(slot.object_id) }.to_string_lossy();
        assert!(
            !object_id.is_empty(),
            "every slot is keyed by its ADES identifier"
        );
        let od_result = &slot.result;
        assert!(
            od_result.num_observations > 0,
            "determine must report fitted observations"
        );
        assert_eq!(od_result.converged, 1, "Eros DC must converge");
        assert_eq!(
            od_result.orbit.has_covariance, 1,
            "fitted orbit must carry covariance for refine's prior"
        );
        // Every residual row is attributable to the object it was fit against.
        let first_row = unsafe { &*od_result.observations };
        assert_eq!(
            unsafe { CStr::from_ptr(first_row.object_id) }.to_string_lossy(),
            object_id,
            "each residual row carries its own object_id"
        );

        // The re-feedable orbit, tagged INTERNALLY as "orbit_0" by the ABI,
        // which never matches the observations' designation ("433").
        let refed = refeed_orbit(&od_result.orbit);

        // ── evaluate: residuals of this orbit against ALL obs, no keying ──
        let mut eval_result: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
        let eval_code = unsafe {
            empyrean_evaluate(
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut eval_result,
            )
        };
        assert_eq!(
            eval_code,
            0,
            "empyrean_evaluate must succeed despite the obs-id ⇄ orbit-tag \
             mismatch (833t); last_error: {}",
            unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy()
        );
        assert!(
            eval_result.num_observations > 0,
            "evaluate must report a NON-ZERO observation count, not collapse to \
             NoValidObservations (got {})",
            eval_result.num_observations
        );
        assert!(
            eval_result.summary.num_obs > 0 && eval_result.summary.num_selected > 0,
            "evaluate summary must show selected observations (num_obs={}, num_selected={})",
            eval_result.summary.num_obs,
            eval_result.summary.num_selected
        );
        assert!(
            eval_result.summary.rms_combined_arcsec.is_finite(),
            "evaluate combined RMS must be finite"
        );
        eprintln!(
            "ffi_evaluate (tag mismatch): num_obs={} num_selected={} rms_comb={:.3}\"",
            eval_result.summary.num_obs,
            eval_result.summary.num_selected,
            eval_result.summary.rms_combined_arcsec,
        );

        // ── refine: Bayesian update of this orbit against ALL obs, no keying ──
        let mut refine_result: EmpyreanODResult = unsafe { std::mem::zeroed() };
        let refine_code = unsafe {
            empyrean_refine(
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut refine_result,
            )
        };
        assert_eq!(
            refine_code,
            0,
            "empyrean_refine must succeed despite the obs-id ⇄ orbit-tag \
             mismatch (833t); last_error: {}",
            unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy()
        );
        assert!(
            refine_result.num_observations > 0,
            "refine must report a NON-ZERO observation count, not collapse to \
             NoValidObservations (got {})",
            refine_result.num_observations
        );
        assert!(
            refine_result.summary.num_obs > 0 && refine_result.summary.num_selected > 0,
            "refine summary must show selected observations (num_obs={}, num_selected={})",
            refine_result.summary.num_obs,
            refine_result.summary.num_selected
        );
        eprintln!(
            "ffi_refine (tag mismatch): num_obs={} num_selected={} converged={}",
            refine_result.summary.num_obs,
            refine_result.summary.num_selected,
            refine_result.converged,
        );

        // ── Free everything via the ABI free paths ──
        unsafe {
            empyrean_evaluate_result_free(&mut eval_result);
            empyrean_od_result_free(&mut refine_result);
            empyrean_determine_results_free(&mut det_results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
    }
}

/// The weighting-config identity fields scott grew (`floors_table` on the
/// config, `scheme` on a nightly layer) and what this ABI resolves them to.
///
/// `build_weighting_from_c` names both directly (`FloorsTable::Custom`,
/// `NightlyDeweighting::VFCC2017`) now that both are re-exported from
/// `empyrean_core::determination`. These pin the resolved identities: the
/// identity a delivered fit reports must be `Custom` for a hand-assembled
/// chain, and a `NIGHTLY_DEWEIGHTING` layer must apply the current published
/// law, not the pre-2017 one. Asserted by direct variant equality against
/// the named types; a compile-time failure if a field's type changes to
/// another enum with a same-named variant, which `Debug`-string pinning
/// could not catch.
#[cfg(test)]
mod weighting_identity_tests {
    use super::*;
    use empyrean_core::determination::{FloorsTable, NightlyDeweighting, WeightingLayer};

    fn enabled_config(preset: u8) -> EmpyreanWeightingConfig {
        let mut c: EmpyreanWeightingConfig = unsafe { std::mem::zeroed() };
        c.enabled = 1;
        c.preset = preset;
        c.sigma_policy = -1;
        c
    }

    fn layer(kind: i32) -> EmpyreanWeightingLayer {
        let nightly = kind == EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING;
        EmpyreanWeightingLayer {
            kind,
            obs_code: if nightly { [0; 4] } else { *b"F51\0" },
            sigma_ra_arcsec: if nightly { 0.0 } else { 0.5 },
            sigma_dec_arcsec: if nightly { 0.0 } else { 0.5 },
            start_epoch_mjd_tdb: f64::NAN,
            end_epoch_mjd_tdb: f64::NAN,
            scale: if nightly { 0.0 } else { 1.0 },
            max_gap_days: 0.5,
            has_noise_model: 0,
            noise_model: EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu: 0.0,
            },
            nightly_scope: EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
            sigma_scope: EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
            nightly_scheme: EMPYREAN_NIGHTLY_SCHEME_PAPER,
        }
    }

    fn build_with(
        mut c: EmpyreanWeightingConfig,
        layers: &[EmpyreanWeightingLayer],
    ) -> Result<empyrean_core::determination::WeightingConfig, String> {
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        build_weighting_from_c(&c).map(|w| w.expect("weighting is enabled"))
    }

    /// The preset's own nightly layer is removed by `preset_nightly_off`, and
    /// only that one: the rest of the preset stands. A request with nothing
    /// to remove, or with a nightly layer of its own, is refused by name.
    #[test]
    fn preset_nightly_off_removes_the_presets_layer_and_refuses_contradictions() {
        let count = |w: &empyrean_core::determination::WeightingConfig| {
            w.layers
                .iter()
                .filter(|l| matches!(l, WeightingLayer::NightlyDeweighting { .. }))
                .count()
        };
        let on = build_with(enabled_config(EMPYREAN_WEIGHTING_PRESET_EMPYREAN), &[]).unwrap();
        assert_eq!(count(&on), 1);
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_EMPYREAN);
        c.preset_nightly_off = 1;
        let off = build_with(c, &[]).unwrap();
        assert_eq!(count(&off), 0);
        assert_eq!(
            off.layers.len() + 1,
            on.layers.len(),
            "only the nightly layer goes"
        );

        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE);
        c.preset_nightly_off = 1;
        let e = build_with(c, &[]).unwrap_err();
        assert!(
            e.contains("preset_nightly_off") && e.contains("preset NONE"),
            "{e}"
        );
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_EMPYREAN);
        c.preset_nightly_off = 1;
        let nightly = layer(EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING);
        let e = build_with(c, &[nightly]).unwrap_err();
        assert!(
            e.contains("preset_nightly_off") && e.contains("NIGHTLY_DEWEIGHTING"),
            "{e}"
        );
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_EMPYREAN);
        c.preset_nightly_off = 2;
        let e = build_with(c, &[]).unwrap_err();
        assert!(e.contains("preset_nightly_off = 2"), "{e}");
        let mut c: EmpyreanWeightingConfig = unsafe { std::mem::zeroed() };
        c.preset_nightly_off = 1;
        let e = build_weighting_from_c(&c).unwrap_err();
        assert!(
            e.contains("preset_nightly_off") && e.contains("disabled"),
            "{e}"
        );
    }

    /// The scheme and the sigma scope are decoded, an unknown value is
    /// refused by name, and each is refused on the layer kind that does not
    /// read it.
    #[test]
    fn nightly_scheme_and_sigma_scope_decode_and_refuse_by_name() {
        let nightly = |edit: &dyn Fn(&mut EmpyreanWeightingLayer)| {
            let mut l = layer(EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING);
            edit(&mut l);
            build_with(enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE), &[l])
        };
        let rule = |edit: &dyn Fn(&mut EmpyreanWeightingLayer)| {
            let mut l = layer(EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE);
            edit(&mut l);
            build_with(enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE), &[l])
        };
        let w = nightly(&|l| l.nightly_scheme = EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH).unwrap();
        assert!(w.layers.iter().any(|l| matches!(
            l,
            WeightingLayer::NightlyDeweighting {
                scheme: NightlyDeweighting::FullBatch,
                ..
            }
        )));
        let e = nightly(&|l| l.nightly_scheme = 7).unwrap_err();
        assert!(e.contains("nightly_scheme = 7"), "{e}");
        let e = nightly(&|l| l.sigma_scope = EMPYREAN_SIGMA_SCOPE_STATED_ONLY).unwrap_err();
        assert!(e.contains("sigma_scope"), "{e}");

        let w = rule(&|l| l.sigma_scope = EMPYREAN_SIGMA_SCOPE_STATED_ONLY).unwrap();
        assert!(w.layers.iter().any(|l| matches!(
            l,
            WeightingLayer::ObservatoryRule {
                sigma_scope: empyrean_core::determination::SigmaScope::StatedOnly,
                ..
            }
        )));
        let e = rule(&|l| l.sigma_scope = 9).unwrap_err();
        assert!(e.contains("sigma_scope = 9"), "{e}");
        let e = rule(&|l| l.nightly_scheme = EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH).unwrap_err();
        assert!(e.contains("nightly_scheme"), "{e}");
        let e = rule(&|l| {
            l.sigma_scope = EMPYREAN_SIGMA_SCOPE_STATED_ONLY;
            l.sigma_ra_arcsec = f64::NAN;
            l.sigma_dec_arcsec = f64::NAN;
        })
        .unwrap_err();
        assert!(e.contains("STATED_ONLY") || e.contains("stated"), "{e}");
    }

    /// The rejection schedule and the cap are decoded; a cap of zero is a
    /// value; each is refused with rejection off and when out of range.
    #[test]
    fn rejection_schedule_and_cap_decode_and_refuse_by_name() {
        use empyrean_core::determination::RejectionSchedule;
        let base = || EmpyreanRejectionConfig {
            enabled: EMPYREAN_REJECTION_ENABLED_ON,
            kind: EMPYREAN_REJECTION_KIND_ADAPTIVE,
            chi2_base: 0.0,
            lambda: -1.0,
            max_threshold: 0.0,
            chi2_rej: 0.0,
            chi2_rec: 0.0,
            schedule: EMPYREAN_REJECTION_REQUEST_SCHEDULE_ENGINE,
            has_max_rejected_rows: 0,
            max_rejected_rows: 0,
        };
        let mut c = base();
        assert_eq!(build_rejection_config_from_c(&c).unwrap().schedule, None);
        c.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST;
        assert_eq!(
            build_rejection_config_from_c(&c).unwrap().schedule,
            Some(RejectionSchedule::WorstFirst)
        );
        c.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_SIMULTANEOUS;
        assert_eq!(
            build_rejection_config_from_c(&c).unwrap().schedule,
            Some(RejectionSchedule::Simultaneous)
        );
        c.schedule = 9;
        assert!(
            build_rejection_config_from_c(&c)
                .unwrap_err()
                .contains("schedule")
        );

        let mut c = base();
        assert_eq!(max_rejected_rows_from_c(&c).unwrap(), None);
        c.has_max_rejected_rows = 1;
        assert_eq!(max_rejected_rows_from_c(&c).unwrap(), Some(0));
        c.max_rejected_rows = 5;
        assert_eq!(max_rejected_rows_from_c(&c).unwrap(), Some(5));
        c.has_max_rejected_rows = 2;
        assert!(
            build_rejection_config_from_c(&c)
                .unwrap_err()
                .contains("has_max_rejected_rows")
        );

        let mut off = base();
        off.enabled = EMPYREAN_REJECTION_ENABLED_OFF;
        off.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST;
        assert!(
            build_rejection_config_from_c(&off)
                .unwrap_err()
                .contains("schedule")
        );
        let mut off = base();
        off.enabled = EMPYREAN_REJECTION_ENABLED_OFF;
        off.has_max_rejected_rows = 1;
        assert!(
            build_rejection_config_from_c(&off)
                .unwrap_err()
                .contains("max_rejected_rows")
        );
    }

    /// A high-resolution debiasing table asked for without its path is
    /// refused by name, not answered with the standard table.
    #[test]
    fn hires_debiasing_without_a_path_is_refused() {
        let c = EmpyreanDebiasingConfig {
            enabled: 1,
            table_id: EMPYREAN_DEBIASING_TABLE_EFCC2020,
            resolution: EMPYREAN_DEBIASING_RESOLUTION_HIRES,
            bias_dat_path: std::ptr::null(),
        };
        let e = build_debiasing_from_c(&c).err().expect("refused");
        assert!(e.contains("HIRES") && e.contains("bias_dat_path"), "{e}");
    }

    /// Owner ruling (2026-10-03): the distribution's OD weighting defaults
    /// equal scott's `WeightingConfig::default()` for `noise_model` and
    /// `covariance_information`: one default across the stack. Compared
    /// against the engine default struct (read through core at the pinned
    /// rev), never literal copies of the values, so a scott default change
    /// surfaces here rather than drifting silently.
    #[test]
    fn the_none_preset_default_mirrors_scotts_weighting_default() {
        let built = build_weighting_from_c(&enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE))
            .expect("preset NONE converts")
            .expect("weighting is enabled");
        let scott_default = empyrean_core::determination::WeightingConfig::default();
        assert_eq!(
            built.noise_model, scott_default.noise_model,
            "the C NONE-preset noise_model must mirror scott's WeightingConfig::default()"
        );
        assert_eq!(
            built.covariance_information, scott_default.covariance_information,
            "the C NONE-preset covariance_information must mirror scott's WeightingConfig::default()"
        );
    }

    /// A `preset = NONE` chain is caller-assembled, so it carries no
    /// published floors-table identity. Reporting one would let a config
    /// that merely resembles a published table be delivered as being it.
    #[test]
    fn a_hand_assembled_chain_reports_a_custom_floors_table() {
        let cfg = build_weighting_from_c(&enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE))
            .expect("preset NONE converts")
            .expect("weighting is enabled");
        assert_eq!(
            cfg.floors_table,
            FloorsTable::Custom,
            "a hand-assembled layer chain must not claim a published table"
        );
    }

    /// The VFC17 preset's own constructor records its identity; routing
    /// through this converter must not overwrite it with `Custom`.
    #[test]
    fn the_vfc17_preset_keeps_its_recorded_identity() {
        let cfg = build_weighting_from_c(&enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017))
            .expect("preset VFC17 converts")
            .expect("weighting is enabled");
        assert_eq!(
            cfg.floors_table,
            FloorsTable::VFCC2017,
            "the preset's recorded identity must survive the conversion"
        );
    }

    /// A `NIGHTLY_DEWEIGHTING` layer applies Vereš et al. (2017) §3
    /// (σ unchanged to N = 4, then σ√(N/4)). The engine still carries the
    /// pre-2017 σ√N law as a historical baseline, and it shipped as a
    /// library default once; this pins that the ABI does not select it.
    #[test]
    fn a_nightly_layer_applies_the_current_published_law() {
        let layers = [EmpyreanWeightingLayer {
            kind: EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING,
            obs_code: [0; 4],
            sigma_ra_arcsec: 0.0,
            sigma_dec_arcsec: 0.0,
            start_epoch_mjd_tdb: f64::NAN,
            end_epoch_mjd_tdb: f64::NAN,
            scale: 0.0,
            max_gap_days: 0.5,
            has_noise_model: 0,
            noise_model: EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu: 0.0,
            },
            nightly_scope: EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
            sigma_scope: EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
            nightly_scheme: EMPYREAN_NIGHTLY_SCHEME_PAPER,
        }];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();

        let cfg = build_weighting_from_c(&c)
            .expect("a nightly layer converts")
            .expect("weighting is enabled");
        let (scheme, max_gap_days) = cfg
            .layers
            .iter()
            .find_map(|l| match l {
                WeightingLayer::NightlyDeweighting {
                    scheme,
                    max_gap_days,
                    ..
                } => Some((*scheme, *max_gap_days)),
                _ => None,
            })
            .expect("the nightly layer reaches the engine config");
        assert_eq!(
            scheme,
            NightlyDeweighting::VFCC2017,
            "a nightly layer must apply the current published law, not the \
             pre-2017 sqrt(N) baseline"
        );
        assert_eq!(max_gap_days, 0.5, "max_gap_days must survive");
    }

    /// Weighting disabled is one sigma on every row: the engine's uniform
    /// primitive under `Replace`, at `default_sigma_arcsec` (1 arcsec unset).
    ///
    /// Mutation: return `Ok(None)` for a disabled Gaussian config, or leave
    /// the primitive's `DefaultOnly`, and a row's stated sigma survives.
    #[test]
    fn disabled_weighting_is_one_sigma_on_every_row() {
        use empyrean_core::determination::SigmaPolicy;
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE);
        c.enabled = 0;
        let cfg = build_weighting_from_c(&c)
            .unwrap()
            .expect("a config, not the engine's own");
        assert_eq!(cfg.sigma_policy, SigmaPolicy::Replace);
        assert_eq!(cfg.default_sigma_arcsec, 1.0);
        assert!(cfg.layers.is_empty());
        c.default_sigma_arcsec = 2.0;
        let cfg = build_weighting_from_c(&c).unwrap().unwrap();
        assert_eq!(
            cfg.default_sigma_arcsec, 2.0,
            "default_sigma applies when disabled"
        );
        c.default_sigma_arcsec = f64::NAN;
        assert!(build_weighting_from_c(&c).is_err());
    }

    /// `preset = NONE` is scott's explicit uniform primitive: the caller's
    /// `default_sigma_arcsec` on every row, `SigmaPolicy::Replace` (the
    /// stated sigma is replaced too), `FloorsTable::Custom`, and an empty layer
    /// chain. Routed
    /// through `WeightingConfig::uniform`, not hand-assembled, so it cannot
    /// drift from the engine's own definition of "no preset".
    ///
    /// Mutation: promote the NONE arm to VFCC17
    /// (`veres_farnocchia_chesley_chamberlin_2017()`) and the chain is
    /// non-empty with `SigmaPolicy::Floor` and `FloorsTable::VFCC2017`,
    /// every assertion here goes red.
    #[test]
    fn preset_none_is_scotts_uniform_primitive() {
        use empyrean_core::determination::SigmaPolicy;
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE);
        c.default_sigma_arcsec = 2.5;
        let cfg = build_weighting_from_c(&c)
            .expect("preset NONE converts")
            .expect("weighting is enabled");
        // Compared field by field against the primitive the arm now routes
        // through, so the test states the whole contract without assuming
        // the engine struct derives PartialEq.
        let uniform = empyrean_core::determination::WeightingConfig::uniform(2.5);
        assert!(cfg.layers.is_empty(), "no preset rules under NONE");
        assert_eq!(cfg.layers.len(), uniform.layers.len());
        assert_eq!(
            cfg.sigma_policy,
            SigmaPolicy::Replace,
            "NONE is one sigma on every row: a row that states its own sigma is \
             weighted at default_sigma_arcsec too, and reports SigmaSource::Default"
        );
        assert_eq!(
            cfg.floors_table,
            FloorsTable::Custom,
            "a caller-assembled chain claims no published table"
        );
        assert_eq!(cfg.floors_table, uniform.floors_table);
        assert_eq!(
            cfg.default_sigma_arcsec, 2.5,
            "default_sigma_arcsec passes through"
        );
        assert_eq!(cfg.default_sigma_arcsec, uniform.default_sigma_arcsec);
    }

    /// The caller's layers resolve AHEAD of the preset's, the one assembly
    /// point, `WeightingConfig::with_user_layers_first`. A caller rule for
    /// 703 (a station the VFCC2017 table names) wins 703 in σ; F51, which the
    /// caller did not name, keeps the preset's floor.
    ///
    /// Mutation: append the user layers after the preset chain and the
    /// user 703 rule is no longer `layers[0]` (a preset rule is), so it
    /// could never win 703 under first-match-wins, this goes red.
    #[test]
    fn caller_layers_resolve_ahead_of_the_preset() {
        let mut layer: EmpyreanWeightingLayer = unsafe { std::mem::zeroed() };
        layer.kind = EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE;
        layer.obs_code = [b'7', b'0', b'3', 0];
        layer.sigma_ra_arcsec = 5.0;
        layer.sigma_dec_arcsec = 5.0;
        layer.start_epoch_mjd_tdb = f64::NAN;
        layer.end_epoch_mjd_tdb = f64::NAN;
        layer.scale = 1.0;
        let layers = [layer];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();

        let cfg = build_weighting_from_c(&c)
            .expect("VFCC2017 + user layer converts")
            .expect("weighting is enabled");

        // The caller's 703 rule is first in the chain and carries no preset
        // stamp; it wins 703 under first-match-wins.
        match &cfg.layers[0] {
            WeightingLayer::ObservatoryRule {
                obs_code, preset, ..
            } => {
                assert_eq!(obs_code, "703", "the caller's rule leads the chain");
                assert!(
                    preset.is_none(),
                    "a caller rule carries no published-table stamp"
                );
            }
            other => panic!("expected the caller's 703 rule at layers[0], got {other:?}"),
        }
        // The preset's own 703 rule survives, later in the chain, as the
        // fallback; the caller overrode, it did not delete.
        // Old: the preset's rule was an `ObservatoryRule` stamped with its
        // table. New: the engine carries the paper's rules as
        // `Vfcc2017Rule` layers (scott's `VFCC2017_STATION_FLOORS`), so the
        // fallback is the table rule that names 703.
        let preset_703 =
            cfg.layers.iter().skip(1).any(
                |l| matches!(l, WeightingLayer::Vfcc2017Rule(r) if r.stations.contains(&"703")),
            );
        assert!(preset_703, "the preset's 703 rule stays as the fallback");
        // F51, which the caller did not name, is covered by no caller rule.
        let f51_caller_rule = cfg.layers.iter().any(
            |l| matches!(l, WeightingLayer::ObservatoryRule { obs_code, .. } if obs_code == "F51"),
        );
        assert!(
            !f51_caller_rule,
            "an unnamed station keeps the preset's floor"
        );
    }

    fn nightly_layer(max_gap_days: f64, scope: u8) -> EmpyreanWeightingLayer {
        EmpyreanWeightingLayer {
            kind: EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING,
            obs_code: [0; 4],
            sigma_ra_arcsec: 0.0,
            sigma_dec_arcsec: 0.0,
            start_epoch_mjd_tdb: f64::NAN,
            end_epoch_mjd_tdb: f64::NAN,
            scale: 0.0,
            max_gap_days,
            has_noise_model: 0,
            noise_model: EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu: 0.0,
            },
            nightly_scope: scope,
            sigma_scope: EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
            nightly_scheme: EMPYREAN_NIGHTLY_SCHEME_PAPER,
        }
    }

    fn station_rule(code: &[u8; 4]) -> EmpyreanWeightingLayer {
        EmpyreanWeightingLayer {
            kind: EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE,
            obs_code: *code,
            sigma_ra_arcsec: 0.5,
            sigma_dec_arcsec: 0.5,
            start_epoch_mjd_tdb: f64::NAN,
            end_epoch_mjd_tdb: f64::NAN,
            scale: 1.0,
            max_gap_days: 0.0,
            has_noise_model: 0,
            noise_model: EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu: 0.0,
            },
            nightly_scope: EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
            sigma_scope: EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
            nightly_scheme: EMPYREAN_NIGHTLY_SCHEME_PAPER,
        }
    }

    /// The nightly layers of a built chain as `(gap, scope)`.
    fn nightly_of(cfg: &empyrean_core::determination::WeightingConfig) -> Vec<(f64, NightlyScope)> {
        cfg.layers
            .iter()
            .filter_map(|l| match l {
                WeightingLayer::NightlyDeweighting {
                    max_gap_days,
                    scope,
                    ..
                } => Some((*max_gap_days, *scope)),
                _ => None,
            })
            .collect()
    }

    use empyrean_core::determination::NightlyScope;

    /// The default is the preset and nothing else: exactly the one nightly
    /// layer the preset ends with, CCD-class rows, the paper's 0.5-day gap,
    /// and the chain core's own constructor builds.
    #[test]
    fn the_default_chain_is_the_preset_with_its_one_nightly_layer() {
        let cfg = build_weighting_from_c(&enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017))
            .unwrap()
            .unwrap();
        assert_eq!(nightly_of(&cfg), vec![(0.5, NightlyScope::CcdRows)]);
        let core =
            empyrean_core::determination::WeightingConfig::veres_farnocchia_chesley_chamberlin_2017(
            );
        assert_eq!(
            cfg.layers.len(),
            core.layers.len(),
            "no layer is added to the preset"
        );
    }

    /// A caller's nightly layer takes the preset's place, in gap and scope:
    /// one nightly layer in the chain, the caller's.
    #[test]
    fn a_caller_nightly_layer_replaces_the_presets_in_gap_and_scope() {
        for (gap, code, want) in [
            (
                0.3,
                EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
                NightlyScope::EveryRow,
            ),
            (0.7, EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS, NightlyScope::CcdRows),
        ] {
            let layers = [nightly_layer(gap, code)];
            let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017);
            c.num_additional_layers = layers.len();
            c.additional_layers = layers.as_ptr();
            let cfg = build_weighting_from_c(&c).unwrap().unwrap();
            assert_eq!(nightly_of(&cfg), vec![(gap, want)]);
        }
    }

    /// A station rule alone leaves the preset's nightly law in place.
    #[test]
    fn a_station_rule_alone_keeps_the_presets_nightly_law() {
        let layers = [station_rule(b"F51\0")];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        let cfg = build_weighting_from_c(&c).unwrap().unwrap();
        assert_eq!(nightly_of(&cfg), vec![(0.5, NightlyScope::CcdRows)]);
    }

    /// Two caller nightly layers are refused, as before.
    #[test]
    fn two_caller_nightly_layers_are_refused() {
        let layers = [nightly_layer(0.5, 0), nightly_layer(0.3, 1)];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        let err = build_weighting_from_c(&c).unwrap_err();
        assert!(err.contains("NIGHTLY_DEWEIGHTING"), "{err}");
    }

    /// An unknown scope is refused by name; a scope on a station rule is
    /// refused (the layer does not read it).
    #[test]
    fn an_unknown_scope_and_a_scope_on_a_station_rule_are_refused() {
        let layers = [nightly_layer(0.5, 9)];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_VFCC2017);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        let err = build_weighting_from_c(&c).unwrap_err();
        assert!(err.contains("nightly_scope = 9"), "{err}");

        let mut rule = station_rule(b"F51\0");
        rule.nightly_scope = EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS;
        let layers = [rule];
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        let err = build_weighting_from_c(&c).unwrap_err();
        assert!(err.contains("does not read nightly_scope"), "{err}");
    }

    /// With no preset, a caller's nightly layer is the chain's one nightly
    /// layer.
    #[test]
    fn a_caller_nightly_layer_without_a_preset_is_the_only_one() {
        let layers = [nightly_layer(0.4, 0)];
        let mut c = enabled_config(EMPYREAN_WEIGHTING_PRESET_NONE);
        c.num_additional_layers = layers.len();
        c.additional_layers = layers.as_ptr();
        let cfg = build_weighting_from_c(&c).unwrap().unwrap();
        assert_eq!(nightly_of(&cfg), vec![(0.4, NightlyScope::EveryRow)]);
    }
}

#[cfg(test)]
mod batch_determine_tests {
    use super::*;

    /// Build the C-side per-observation record with the fields the free
    /// path walks. Everything else is zeroed; this fixture exists to
    /// exercise ownership, not numerics.
    fn observation_row(obs_id: &str, object_id: Option<&str>) -> EmpyreanObservationResult {
        let mut row: EmpyreanObservationResult = unsafe { std::mem::zeroed() };
        row.obs_id = alloc_cstring(obs_id);
        row.object_id = match object_id {
            Some(id) => alloc_cstring(id),
            None => std::ptr::null_mut(),
        };
        row.ast_cat = alloc_cstring("Gaia3");
        row
    }

    fn read_cstring(p: *mut c_char) -> Option<String> {
        (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    /// A failed object's slot must not look like a converged fit at the
    /// origin. Every f64 is NaN and every enumerated code is outside its
    /// own value set, so a caller that skips `delivered` cannot mistake
    /// the record for a result.
    #[test]
    fn poisoned_result_is_nan_not_zero() {
        let r = poisoned_od_result();
        assert!(r.update_norm.is_nan(), "update_norm must be NaN, not 0.0");
        assert!(r.orbit.x.is_nan() && r.orbit.vz.is_nan());
        assert!(r.orbit.epoch_mjd_tdb.is_nan());
        assert!(r.covariance.iter().flatten().all(|v| v.is_nan()));
        assert!(r.summary.reduced_chi2.is_nan() && r.summary.rms_ra_arcsec.is_nan());
        assert!(r.non_grav.a1.is_nan() && r.srp.amrat.is_nan());
        assert!(r.dt_delta.is_nan() && r.amrat_delta.is_nan());
        // Enumerated codes: -1 is not a member of any EMPYREAN_* set.
        assert_eq!(r.force_model_used, -1);
        assert_eq!(r.solve_for_used, -1);
        assert_eq!(r.covariance_representation, -1);
        assert_eq!(r.dv_frame, -1);
        assert_eq!(r.covariance_trust, -1);
        assert_eq!(r.trust_event_kind, -1);
        assert_eq!(r.orbit.origin, -1);
        assert_eq!(r.orbit.frame, -1);
        // Solver termination + stall delivery. Asserted BY NAME, and
        // the enumerated codes at -1 rather than at their NOT_REPORTED
        // (0) reading: 0 is a real delivered value here, so a field
        // left at zero would slip through a blanket "not the delivered
        // sentinel" check.
        assert!(r.gn_step_qnorm.is_nan(), "gn_step_qnorm must be NaN");
        assert!(r.mu_final.is_nan(), "mu_final must be NaN");
        assert!(r.stall_gn_qnorm.is_nan(), "stall_gn_qnorm must be NaN");
        assert!(
            r.stall_convergence_tol.is_nan(),
            "stall_convergence_tol must be NaN"
        );
        assert!(
            r.stall_optical_reduced_chi2.is_nan(),
            "stall_optical_reduced_chi2 must be NaN"
        );
        assert_eq!(r.termination, -1);
        assert_eq!(r.stall_delivered, -1);
        assert_eq!(r.stall_underlying_stop, -1);
        assert_eq!(r.final_solve_iterations, -1);
        assert_eq!(r.accepted_steps, 0);
        // Owned pointers null / counts zero so the free path is a no-op.
        assert!(r.observations.is_null() && r.num_observations == 0);
        assert!(r.station_biases.is_null() && r.num_station_biases == 0);
        assert!(r.photometry.per_band.is_null() && r.photometry.num_per_band == 0);
        assert!(r.photometry.gates.is_null() && r.photometry.num_gates == 0);
        assert!(r.photometry.dropped_bands.is_null());
        assert!(r.trust_event_body.is_null());
        // `converged` reads false, and no acceptability gate passes.
        assert_eq!(r.converged, 0);
        assert_eq!(r.acceptability.fit_acceptable, 0);
        assert_eq!(r.acceptability.extrapolation_acceptable, 0);
    }

    /// The `_ok` booleans stay readable on a poisoned slot even though
    /// every measurement is NaN; that is the documented ABI contract.
    #[test]
    fn poisoned_acceptability_keeps_ok_flags_valid() {
        let a = poisoned_acceptability_report();
        for ok in [
            a.converged_ok,
            a.reduced_chi2_ok,
            a.rms_ok,
            a.residual_isotropy_ok,
            a.covariance_ok,
            a.arc_coverage_ok,
            a.fractional_sigma_a_ok,
            a.selection_fraction_ok,
            a.selected_arc_coverage_ok,
            a.trailing_gap_ok,
        ] {
            assert!(ok == 0 || ok == 1, "an _ok flag must stay a valid bool");
        }
        for v in [
            a.reduced_chi2_value,
            a.rms_value_arcsec,
            a.at_ct_ratio_value,
            a.arc_days_value,
            a.fractional_sigma_a_value,
            a.selection_fraction_value,
            a.selected_arc_days_value,
            a.selected_arc_fraction_value,
            a.trailing_gap_days_value,
        ] {
            assert!(v.is_nan(), "a non-computable value must be NaN, not 0.0");
        }
        // "no radar" must never read as "radar failed".
        assert_eq!(a.radar_fit_ok, -1);
    }

    /// Every `DetermineError` variant gets its own code, so a consumer
    /// can branch on the cause without string-matching the message.
    #[test]
    fn failure_codes_are_distinct() {
        let codes = [
            EMPYREAN_OD_FAILURE_OBSERVATION_CONVERSION,
            EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION,
            EMPYREAN_OD_FAILURE_UNSUPPORTED_COORDINATE_SYSTEM,
            EMPYREAN_OD_FAILURE_EARTH_ORIENTATION_COVERAGE,
            EMPYREAN_OD_FAILURE_IOD,
            EMPYREAN_OD_FAILURE_OD,
            EMPYREAN_OD_FAILURE_DUPLICATE_OBS_IDS,
            EMPYREAN_OD_FAILURE_RADAR_ONLY,
            EMPYREAN_OD_FAILURE_NON_GRAV_NOT_RECOVERED,
        ];
        let mut seen: Vec<i32> = codes.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), codes.len(), "failure codes must be distinct");
        assert!(
            !codes.contains(&EMPYREAN_OD_FAILURE_NONE),
            "no failure may share the delivered code"
        );

        // Spot-check the classifier on the variants that are cheap to build.
        assert_eq!(
            determine_error_code(&DetermineError::RadarOnly { n_radar: 3 }),
            EMPYREAN_OD_FAILURE_RADAR_ONLY
        );
        assert_eq!(
            determine_error_code(&DetermineError::DuplicateObsIds(vec!["a".into()])),
            EMPYREAN_OD_FAILURE_DUPLICATE_OBS_IDS
        );
        assert_eq!(
            determine_error_code(&DetermineError::UnsupportedCoordinateSystem {
                obs_index: 0,
                sys: "WGS84".into(),
            }),
            EMPYREAN_OD_FAILURE_UNSUPPORTED_COORDINATE_SYSTEM
        );
        assert_eq!(
            determine_error_code(&DetermineError::EarthOrientationCoverageIncomplete {
                loaded: "none".into(),
                required: "historical+predict".into(),
            }),
            EMPYREAN_OD_FAILURE_EARTH_ORIENTATION_COVERAGE
        );
    }

    /// Freeing a table releases the per-object strings, the per-slot
    /// fits, and the unmatched-seed list, and leaves the table empty so
    /// a second free is a no-op rather than a double free.
    #[test]
    fn determine_results_free_releases_everything_and_is_idempotent() {
        // One delivered slot owning an observation array, one failed slot.
        let rows = vec![
            observation_row("obs-1", Some("2024 YR4")),
            observation_row("obs-2", Some("2024 YR4")),
        ];
        let n_rows = rows.len();
        let layout = std::alloc::Layout::array::<EmpyreanObservationResult>(n_rows).unwrap();
        let rows_ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservationResult;
        for (i, row) in rows.into_iter().enumerate() {
            unsafe { rows_ptr.add(i).write(row) };
        }

        let mut delivered = poisoned_od_result();
        delivered.observations = rows_ptr;
        delivered.num_observations = n_rows;
        delivered.trust_event_body = alloc_cstring("Earth");

        let slots = vec![
            EmpyreanODObjectResult {
                object_id: alloc_cstring("2024 YR4"),
                delivered: 1,
                result: delivered,
                error: std::ptr::null_mut(),
                error_code: EMPYREAN_OD_FAILURE_NONE,
                od_error_code: EMPYREAN_OD_ERROR_NONE,
                alternate_solutions: std::ptr::null_mut(),
                num_alternate_solutions: 0,
                iod_error: iod_error_none(),
                od_detail: od_detail_none(),
            },
            EmpyreanODObjectResult {
                object_id: alloc_cstring("K25A00B"),
                delivered: 0,
                result: poisoned_od_result(),
                error: alloc_cstring("IOD failed: no viable seed"),
                error_code: EMPYREAN_OD_FAILURE_IOD,
                od_error_code: EMPYREAN_OD_ERROR_NONE,
                alternate_solutions: std::ptr::null_mut(),
                num_alternate_solutions: 0,
                iod_error: iod_error_none(),
                od_detail: od_detail_none(),
            },
        ];
        let (objects, num_objects) = object_results_to_c(slots);
        let (unmatched, num_unmatched) =
            string_vec_to_c(&["seed-that-matched-nothing".to_string()]);
        let mut table = EmpyreanDetermineResults {
            objects,
            num_objects,
            unmatched_orbit_ids: unmatched,
            num_unmatched_orbit_ids: num_unmatched,
        };

        assert_eq!(table.num_objects, 2);
        let first = unsafe { &*table.objects };
        assert_eq!(read_cstring(first.object_id).as_deref(), Some("2024 YR4"));
        assert_eq!(first.delivered, 1);
        assert!(first.error.is_null());
        let second = unsafe { &*table.objects.add(1) };
        assert_eq!(second.delivered, 0);
        assert_eq!(second.error_code, EMPYREAN_OD_FAILURE_IOD);
        assert!(read_cstring(second.error).unwrap().contains("IOD failed"));
        // The per-row grouping key survives into the observation array.
        let row0 = unsafe { &*first.result.observations };
        assert_eq!(read_cstring(row0.object_id).as_deref(), Some("2024 YR4"));

        unsafe { empyrean_determine_results_free(&mut table) };
        assert!(table.objects.is_null());
        assert_eq!(table.num_objects, 0);
        assert!(table.unmatched_orbit_ids.is_null());
        assert_eq!(table.num_unmatched_orbit_ids, 0);

        // Idempotent: the emptied table frees again without touching
        // anything that was already released.
        unsafe { empyrean_determine_results_free(&mut table) };
        assert!(table.objects.is_null());

        // Null is accepted.
        unsafe { empyrean_determine_results_free(std::ptr::null_mut()) };
    }

    /// A row from the single-object paths carries a null `object_id`;
    /// freeing must handle both shapes.
    #[test]
    fn observation_rows_free_with_and_without_object_id() {
        for object_id in [Some("2024 YR4"), None] {
            let n = 1usize;
            let layout = std::alloc::Layout::array::<EmpyreanObservationResult>(n).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservationResult;
            unsafe { ptr.write(observation_row("obs-1", object_id)) };
            assert_eq!(
                read_cstring(unsafe { &*ptr }.object_id).as_deref(),
                object_id
            );
            unsafe { free_observation_results(ptr, n) };
        }
    }

    /// An empty batch produces an empty table, not a null-pointer walk.
    #[test]
    fn empty_batch_frees_cleanly() {
        let (objects, num_objects) = object_results_to_c(Vec::new());
        assert!(objects.is_null() && num_objects == 0);
        let mut table = EmpyreanDetermineResults {
            objects,
            num_objects,
            unmatched_orbit_ids: std::ptr::null_mut(),
            num_unmatched_orbit_ids: 0,
        };
        unsafe { empyrean_determine_results_free(&mut table) };
        assert_eq!(table.num_objects, 0);
    }

    /// The zero-delivered return code is distinct from both success and
    /// the batch-level abort, because it is the one case where the
    /// caller must still free a populated table.
    #[test]
    fn none_delivered_code_is_its_own_signal() {
        assert_ne!(EMPYREAN_DETERMINE_NONE_DELIVERED, 0);
        assert_ne!(EMPYREAN_DETERMINE_NONE_DELIVERED, -1);
        assert_ne!(EMPYREAN_DETERMINE_NONE_DELIVERED, -3);
    }
}

#[cfg(test)]
mod residual_join_back_tests {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::*;

    /// The bundled single-object arc, plus a copy of it filed under a
    /// second designation.
    ///
    /// Two objects out of one real arc: no new fixture, and the fits are
    /// necessarily identical, which makes "the rows did not get mixed up
    /// between objects" checkable rather than merely plausible. The
    /// `obsID` column is rewritten on the copy so the join key stays
    /// unique across the batch, exactly as it would be for two genuinely
    /// different objects.
    fn two_object_eros_psv() -> String {
        let psv = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/433_eros.psv");
        let content = std::fs::read_to_string(psv).expect("read bundled Eros fixture");
        let mut lines = content.lines();
        let version = lines.next().expect("version line");
        let header = lines.next().expect("header line");
        let rows: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();

        let mut out = format!("{version}\n{header}\n");
        for row in &rows {
            out.push_str(row);
            out.push('\n');
        }
        for row in &rows {
            // permID 433 -> 4330, and obsID gets a suffix so the join key
            // is unique batch-wide.
            let mut fields: Vec<String> = row.split('|').map(|s| s.to_string()).collect();
            fields[0] = "4330".to_string();
            fields[3] = format!("{}X", fields[3]);
            out.push_str(&fields.join("|"));
            out.push('\n');
        }
        out
    }

    /// Residuals written by a multi-object fit join back to the
    /// observations they came from, on `(object_id, obs_id)`, with the
    /// rejection attribution intact.
    ///
    /// This is the property a five-column residual file could not
    /// support: without `obs_id` there is no join key at all, and
    /// without `object_id` a batch's rows are unattributable.
    #[test]
    fn residuals_join_back_to_their_observations() {
        let Some(ctx) = try_context() else {
            panic!("cannot run: no engine data directory available");
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let (obs_ptr, obs_n) = read_eros_observations_from(&two_object_eros_psv());
        let cfg = standard_od_config();

        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(
            code,
            0,
            "the two-object batch must deliver; last_error: {}",
            unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy()
        );
        assert_eq!(results.num_objects, 2, "one slot per designation");

        // The input join keys, per object.
        let input: std::collections::HashSet<String> = (0..obs_n)
            .map(|i| {
                let o = unsafe { &*obs_ptr.add(i) };
                let id = |p: *mut c_char| -> String {
                    if p.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                    }
                };
                let object = {
                    let perm = id(o.perm_id);
                    if perm.is_empty() {
                        let prov = id(o.prov_id);
                        if prov.is_empty() { id(o.trk_sub) } else { prov }
                    } else {
                        perm
                    }
                };
                format!("{object}\u{1}{}", id(o.obs_id))
            })
            .collect();

        // Flatten every delivered object's rows into one table, which is
        // exactly what the CLI writes.
        let mut flat: Vec<EmpyreanObservationResult> = Vec::new();
        let slots = unsafe { std::slice::from_raw_parts(results.objects, results.num_objects) };
        let mut delivered = 0usize;
        for slot in slots {
            if slot.delivered == 0 {
                continue;
            }
            delivered += 1;
            let rows = unsafe {
                std::slice::from_raw_parts(slot.result.observations, slot.result.num_observations)
            };
            for r in rows {
                // Shallow copy: the writer only reads, and the originals
                // stay owned by the batch table.
                flat.push(unsafe { std::ptr::read(r) });
            }
        }
        assert_eq!(delivered, 2, "both designations must deliver");
        assert!(!flat.is_empty(), "a delivered fit reports its residuals");

        let dir = std::env::temp_dir().join(format!("empyrean-join-back-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("residuals.csv");
        let c_path = CString::new(path.display().to_string()).unwrap();
        let wcode = unsafe {
            crate::io::empyrean_residuals_write_csv(c_path.as_ptr(), flat.as_ptr(), flat.len())
        };
        assert_eq!(wcode, 0, "residual CSV write must succeed");

        // Read back and join.
        let text = std::fs::read_to_string(&path).expect("read residuals.csv");
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().expect("header").split(',').collect();
        let col = |name: &str| header.iter().position(|h| *h == name).expect(name);
        let (i_object, i_obs, i_reason) =
            (col("object_id"), col("obs_id"), col("rejection_reason"));

        let known_reasons = [
            "accepted",
            "chi_squared",
            "sigma_clip",
            "cooks_distance",
            "adaptive",
            "unsupported_observatory",
            "cmc2003",
            "radar_observations_unsupported",
            "occultation_observations_unsupported",
            "outside_arc",
            "non_finite_chi2",
            "missing_jacobian",
            "spacecraft_kernel_missing",
            "observer_construction_failed",
            "never_absorbed",
            "not_evaluated",
        ];

        let mut seen_objects: std::collections::HashSet<String> = Default::default();
        let mut n_rows = 0usize;
        for line in lines.filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split(',').collect();
            let object = f[i_object];
            let obs = f[i_obs];
            let reason = f[i_reason];
            n_rows += 1;
            seen_objects.insert(object.to_string());
            assert!(
                input.contains(&format!("{object}\u{1}{obs}")),
                "residual row ({object}, {obs}) joins back to no input observation"
            );
            assert!(
                known_reasons.contains(&reason),
                "rejection attribution must survive the trip, got {reason:?}"
            );
        }
        assert_eq!(n_rows, flat.len(), "every residual row reached the file");
        assert_eq!(
            seen_objects.len(),
            2,
            "both designations appear in the flat table: {seen_objects:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
    }
}

/// The parameter partition at the boundary: strict tri-state
/// validation, the disposition echo, and the per-declared-segment thrust
/// index space.
#[cfg(test)]
mod parameter_partition_tests {
    use super::*;

    fn flags(
        marsden: u8,
        dt: u8,
        amrat: u8,
        thrust: [u8; EMPYREAN_MAX_THRUST_SEGMENTS],
    ) -> EmpyreanSolveFor {
        EmpyreanSolveFor {
            marsden: [marsden; 3],
            dt,
            amrat,
            thrust_dispositions: thrust,
        }
    }

    /// `memset(0)` is every axis FIXED, exactly what a `false` flag
    /// always meant. This is what makes the semantic widening safe in
    /// the old-caller direction.
    #[test]
    fn a_zero_init_solve_for_is_every_axis_fixed() {
        let f = EmpyreanSolveFor::default();
        let s = solve_for_from_c(&f).expect("a zero-init struct is well-formed");
        assert_eq!(s.marsden, [ParamDisposition::Fixed; 3]);
        assert_eq!(s.dt, ParamDisposition::Fixed);
        assert_eq!(s.amrat, ParamDisposition::Fixed);
        assert!(s.thrust.iter().all(|d| *d == ParamDisposition::Fixed));
        assert_eq!(s.solved_thrust_segments(), 0);
    }

    /// `1` still means solved, on every axis. An older caller's values
    /// are unchanged by the widening.
    #[test]
    fn one_still_means_solved_on_every_axis() {
        let s = solve_for_from_c(&flags(1, 1, 1, [1, 1, 1])).expect("all-solved is legal");
        assert_eq!(s.marsden, [ParamDisposition::Solved; 3]);
        assert_eq!(s.dt, ParamDisposition::Solved);
        assert_eq!(s.amrat, ParamDisposition::Solved);
        assert_eq!(s.solved_thrust_segments(), 3);
    }

    /// `2` is considered, and it is a distinct third state rather than a
    /// synonym for solved. A library that read the byte as a bare
    /// non-zero test would silently SOLVE a considered axis: a wider
    /// solved set, a different fitted answer, and no error anywhere.
    #[test]
    fn two_is_considered_and_is_not_solved() {
        let s = solve_for_from_c(&flags(2, 0, 2, [0, 2, 0])).expect("considered is legal");
        assert_eq!(s.marsden, [ParamDisposition::Considered; 3]);
        assert_eq!(s.amrat, ParamDisposition::Considered);
        assert!(
            s.marsden.iter().all(|d| !d.is_solved()),
            "considered must not read as solved"
        );
        assert_eq!(s.solved_thrust_segments(), 0);
        assert_eq!(s.considered_thrust_segments(), 1);
    }

    /// Any value outside `0 | 1 | 2` is refused by name and value. This
    /// is what makes a FUTURE fourth disposition fail loudly against
    /// this release instead of degrading into one of the three it knows.
    #[test]
    fn an_unknown_disposition_is_refused_by_name_and_value() {
        for (f, field) in [
            (flags(3, 0, 0, [0; 3]), "marsden"),
            (flags(0, 7, 0, [0; 3]), "dt"),
            (flags(0, 0, 255, [0; 3]), "amrat"),
            (flags(0, 0, 0, [0, 4, 0]), "thrust_dispositions[1]"),
        ] {
            let err = solve_for_from_c(&f).expect_err("an unknown disposition is refused");
            assert!(err.contains(field), "the error names the field: {err}");
            assert!(
                err.contains("fixed") && err.contains("solved") && err.contains("considered"),
                "the error lists the legal set: {err}"
            );
        }
    }

    /// The disposition round trip: what a caller writes is what the
    /// result echoes back, including WHICH thrust segment carries which
    /// disposition. A count could not express the middle-segment case
    /// this asserts.
    #[test]
    fn the_disposition_echo_names_which_segment_is_which() {
        // Three declared burns; only the MIDDLE one solved, the first
        // considered, the last fixed.
        let supplied = flags(1, 0, 2, [2, 1, 0]);
        let engine = solve_for_from_c(&supplied).expect("legal");
        assert_eq!(engine.thrust[0], ParamDisposition::Considered);
        assert_eq!(engine.thrust[1], ParamDisposition::Solved);
        assert_eq!(engine.thrust[2], ParamDisposition::Fixed);
        assert_eq!(engine.solved_thrust_segments(), 1);

        let echoed = solve_for_to_c(&engine);
        assert_eq!(echoed.marsden, supplied.marsden);
        assert_eq!(echoed.dt, supplied.dt);
        assert_eq!(echoed.amrat, supplied.amrat);
        assert_eq!(
            echoed.thrust_dispositions, supplied.thrust_dispositions,
            "the echo must preserve per-segment identity, not just the counts"
        );
    }

    /// The coarse `EMPYREAN_SOLVE_FOR_*` code names a SOLVED set, so a
    /// fit that CONSIDERS an axis must not be reported as the coarse
    /// code its solved set alone suggests. A considered axis contributes
    /// to the delivered σ, and reporting such a fit as `STATE_ONLY`
    /// would hide that from every consumer that branches on the code.
    #[test]
    fn a_considered_axis_disqualifies_the_coarse_codes() {
        let state_only =
            SolveForParams::Explicit(solve_for_from_c(&flags(0, 0, 0, [0; 3])).unwrap());
        assert_eq!(solve_for_to_int(&state_only), EMPYREAN_SOLVE_FOR_STATE_ONLY);

        let marsden_only =
            SolveForParams::Explicit(solve_for_from_c(&flags(1, 0, 0, [0; 3])).unwrap());
        assert_eq!(
            solve_for_to_int(&marsden_only),
            EMPYREAN_SOLVE_FOR_STATE_AND_NONGRAV
        );

        // The discriminating pair: identical SOLVED sets, one with a
        // considered axis. They must not report the same code.
        let considered_amrat =
            SolveForParams::Explicit(solve_for_from_c(&flags(0, 0, 2, [0; 3])).unwrap());
        assert_eq!(
            solve_for_to_int(&considered_amrat),
            EMPYREAN_SOLVE_FOR_EXPLICIT,
            "a fit considering AMRAT solves nothing extra but reports a wider sigma; \
             it is not the state-only fit STATE_ONLY names"
        );

        let considered_thrust =
            SolveForParams::Explicit(solve_for_from_c(&flags(1, 0, 0, [0, 2, 0])).unwrap());
        assert_eq!(
            solve_for_to_int(&considered_thrust),
            EMPYREAN_SOLVE_FOR_EXPLICIT,
            "a considered burn disqualifies STATE_AND_NONGRAV for the same reason"
        );
    }

    /// EXPLICIT without the disposition struct is refused, and the
    /// message names the field to set rather than the field that used to
    /// exist.
    #[test]
    fn explicit_without_the_disposition_struct_is_refused() {
        let err = int_to_solve_for(EMPYREAN_SOLVE_FOR_EXPLICIT)
            .expect_err("EXPLICIT needs the per-axis struct");
        assert!(err.contains("thrust_dispositions"), "{err}");
        assert!(
            !err.contains("thrust_segments)"),
            "the message must not name the removed count field: {err}"
        );
    }

    /// Every rejection reason maps to a distinct code, including the one
    /// added in this release. A collision would merge two causes in the
    /// attribution census, which is the hole the reserved-code
    /// discipline exists to keep closed.
    #[test]
    fn every_rejection_code_is_distinct_and_contiguous() {
        let codes = [
            EMPYREAN_REJECTION_ACCEPTED,
            EMPYREAN_REJECTION_CHI_SQUARED,
            EMPYREAN_REJECTION_SIGMA_CLIP,
            EMPYREAN_REJECTION_ADAPTIVE,
            EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY,
            EMPYREAN_REJECTION_CMC2003,
            EMPYREAN_REJECTION_RADAR_UNSUPPORTED,
            EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED,
            EMPYREAN_REJECTION_OUTSIDE_ARC,
            EMPYREAN_REJECTION_NON_FINITE_CHI2,
            EMPYREAN_REJECTION_MISSING_JACOBIAN,
            EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING,
            EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED,
            EMPYREAN_REJECTION_NEVER_ABSORBED,
            EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED,
        ];
        let mut sorted = codes.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), codes.len(), "no two reasons share a code");
        // Code 3 (the Cook's distance reason) is retired and never reissued,
        // so the set is contiguous from 0 apart from that one named hole.
        let retired = 3;
        assert!(
            !codes.contains(&retired),
            "the retired code is not reissued"
        );
        let mut with_hole = sorted.clone();
        with_hole.insert(retired as usize, retired);
        assert_eq!(
            with_hole,
            (0..with_hole.len() as i32).collect::<Vec<_>>(),
            "the codes stay contiguous from 0 apart from the retired code 3, so the next free code is unambiguous"
        );
        assert!(
            !codes.contains(&EMPYREAN_REJECTION_NOT_EVALUATED),
            "the not-evaluated sentinel is outside the reason set"
        );
    }

    /// The worked case: three declared burns with only the MIDDLE
    /// one solved. Both per-segment arrays are indexed by DECLARED
    /// segment, so the solved burn's Δv and its posterior covariance
    /// land on the same index, 1, and the two unsolved neighbours are
    /// NaN in both.
    ///
    /// Under the retired pairing the Δv array was in SOLVED order, so the
    /// single solved burn's Δv sat at index 0 while its covariance sat
    /// at index 1: a consumer reading `thrust_delta_m_per_s[i]` beside
    /// `thrust_correction_covariances[i]` would have attributed the
    /// middle burn's Δv to the FIRST burn's covariance, silently, having
    /// followed the header.
    #[test]
    fn the_thrust_arrays_share_one_declared_index_space() {
        let dv = [None, Some([1.0e-6, 2.0e-6, 3.0e-6]), None];
        let cov = [
            None,
            Some([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]),
            None,
        ];

        let (declared, dv_out, cov_out) = thrust_posterior_arrays(Some(&dv), Some(&cov));

        assert_eq!(
            declared, 3,
            "the count is DECLARED, not the one solved burn"
        );

        // The solved burn is at declared index 1 in BOTH arrays.
        assert!(
            dv_out[1].iter().all(|v| v.is_finite()),
            "the solved burn's Δv lands at its declared index"
        );
        assert_eq!(cov_out[1][1][1], 5.0, "and so does its covariance");

        // Its neighbours carry no posterior, in both arrays.
        for i in [0usize, 2] {
            assert!(
                dv_out[i].iter().all(|v| v.is_nan()),
                "segment {i} was not solved: its Δv must be NaN, never 0"
            );
            assert!(
                cov_out[i].iter().flatten().all(|v| v.is_nan()),
                "segment {i} was not solved: its 3x3 must be NaN-filled rather than \
                 echoing the prior under a posterior's name"
            );
        }

        // The Δv is converted to m/s, not passed through in au/day.
        assert!(
            dv_out[1][0] > 1.0,
            "1e-6 au/day is ~1.7 m/s; a passthrough would leave it at 1e-6"
        );
    }

    /// An orbit that declared no thrust reports a zero count and an
    /// all-NaN pair of arrays, never zeros, which would read as a
    /// fitted Δv of exactly zero with a singular covariance.
    #[test]
    fn no_declared_thrust_reports_nan_rather_than_zero() {
        let (declared, dv, cov) = thrust_posterior_arrays(None, None);
        assert_eq!(declared, 0);
        assert!(dv.iter().flatten().all(|v| v.is_nan()));
        assert!(cov.iter().flatten().flatten().all(|v| v.is_nan()));
    }

    /// Declared segments whose covariance is absent still count toward
    /// the declared width: the count describes what the ORBIT declared,
    /// not how many posteriors came back. A count derived from the
    /// solved entries would shrink the array bound and hide the
    /// trailing declared burns from a consumer entirely.
    #[test]
    fn the_declared_count_is_the_orbits_width_not_the_solved_one() {
        let cov = [Some([[1.0; 3]; 3]), None, None];
        let (declared, _, _) = thrust_posterior_arrays(None, Some(&cov));
        assert_eq!(
            declared, 3,
            "three burns were declared even though one posterior came back"
        );
    }

    /// The engine's per-observation-site reason maps to code 15 rather
    /// than being folded into one of the two codes it deliberately is
    /// not: the observatory IS known (so not UNSUPPORTED_OBSERVATORY),
    /// and no kernel is missing (so not SPACECRAFT_KERNEL_MISSING).
    #[test]
    fn the_per_observation_site_reason_maps_to_its_own_code() {
        assert_eq!(
            rejection_reason_to_c(&RejectionReason::PerObservationSiteRequired),
            EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED
        );
        assert_ne!(
            EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED,
            EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY
        );
        assert_ne!(
            EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED,
            EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING
        );
    }
}

/// The OD **output** half of the joint: the posterior blocks the result
/// re-sources from the fitted orbit, the joint on `orbit.orbit_cov`, the
/// disposition echo, the warning channel, and the re-feed round trip.
///
/// The input half is covered in `joint.rs`; this module exists because
/// the output half shipped untested; every field here is one a caller
/// re-feeds, so a silently absent or wrongly-sourced block is a wrong
/// prior on the next fit rather than a visible failure.
#[cfg(test)]
mod od_output_joint_tests {
    use super::tests::{read_eros_observations, refeed_orbit, standard_od_config};
    use super::*;

    fn last_err_text() -> String {
        unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Fit the bundled Eros arc with the Marsden block solved, which is
    /// the narrowest fit that produces a state↔Marsden border, the
    /// output block this surface exists to carry.
    ///
    /// Returns the delivered result table; the caller frees it.
    fn determine_eros_with_marsden(
        ctx: *const EmpyreanContext,
    ) -> Option<EmpyreanDetermineResults> {
        let (obs_ptr, obs_n) = read_eros_observations();
        let mut cfg = standard_od_config();
        cfg.solve_for = EMPYREAN_SOLVE_FOR_EXPLICIT;
        cfg.solve_for_flags.marsden = [EMPYREAN_PARAM_SOLVED; 3];

        let mut out: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_determine(
                ctx,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut out,
            )
        };
        unsafe { crate::od::empyrean_observations_free(obs_ptr, obs_n) };
        if code != 0 {
            // A fit that does not deliver is a failure of this test, never a
            // skip: both headline tests would otherwise be green while they
            // assert nothing.
            let msg = format!(
                "Marsden determine did not deliver (code {code}): {}",
                last_err_text()
            );
            if code == EMPYREAN_DETERMINE_NONE_DELIVERED {
                unsafe { empyrean_determine_results_free(&mut out) };
            }
            panic!("{msg}");
        }
        Some(out)
    }

    /// The fitted joint reaches the caller, and every block of it is the
    /// engine's own posterior rather than a re-derivation.
    #[test]
    fn a_marsden_fit_publishes_its_posterior_joint() {
        let Some(ctx) =
            crate::testing::context_or_skip("a_marsden_fit_publishes_its_posterior_joint")
        else {
            return;
        };
        let Some(mut results) = determine_eros_with_marsden(&ctx) else {
            return;
        };
        assert_eq!(results.num_objects, 1);
        let slot = unsafe { &*results.objects };
        assert_eq!(
            slot.delivered,
            1,
            "the Eros arc must deliver: {}",
            last_err_text()
        );
        let res = &slot.result;

        // A Marsden fit publishes its posterior as ONE packed joint on the
        // fitted orbit, the state block plus the solved A1/A2/A3 axes in a
        // single triangle (width ≥ 9). The state↔Marsden correlation and the
        // Marsden block that used to ride a separate border + 3×3 now live in
        // that one triangle; an absent or all-zero joint would mean the marshal
        // ran but carried nothing.
        let joint = &res.orbit.orbit_cov;
        assert!(
            joint.width >= 9,
            "a Marsden fit's joint must carry the solved A1/A2/A3 axes (width {})",
            joint.width
        );
        assert!(
            !joint.tri.is_null() && joint.tri_len > 0,
            "the posterior joint must carry a triangle"
        );
        let tri = unsafe { std::slice::from_raw_parts(joint.tri, joint.tri_len) };
        assert!(
            tri.iter().all(|v| v.is_finite()),
            "every posterior joint entry must be finite"
        );
        assert!(
            tri.iter().any(|v| *v != 0.0),
            "the joint must carry real covariance, not a zero block"
        );

        // The legacy 9×9 is still published on a width-9 Marsden fit.
        assert_eq!(
            res.has_covariance_9x9, 1,
            "a width-9 Marsden fit must populate the legacy 9x9"
        );

        // The disposition echo names what the fit actually did.
        assert_eq!(
            res.dispositions.marsden, [EMPYREAN_PARAM_SOLVED; 3],
            "the echo must report Marsden solved"
        );
        assert_eq!(res.dispositions.dt, EMPYREAN_PARAM_FIXED);
        assert_eq!(res.dispositions.amrat, EMPYREAN_PARAM_FIXED);
        assert!(
            res.dispositions
                .thrust_dispositions
                .iter()
                .all(|d| *d == EMPYREAN_PARAM_FIXED),
            "no thrust was declared, so every segment is fixed"
        );

        // No thrust declared: the per-segment arrays report zero
        // declared segments and stay NaN, never zeros.
        assert_eq!(res.n_thrust_segments, 0);
        assert_eq!(res.thrust_delta_count, 0);
        assert!(
            res.thrust_correction_covariances
                .iter()
                .flatten()
                .flatten()
                .all(|v| v.is_nan()),
            "an orbit with no declared burn reports NaN, not a zero covariance"
        );

        // The warnings channel is well-formed. Empty is the common case
        // and is what this fit should produce; what must never happen is
        // a non-zero count with a null array.
        assert!(
            res.num_warnings == 0 || !res.warnings.is_null(),
            "a non-zero warning count must come with an array"
        );
        for k in 0..res.num_warnings {
            let p = unsafe { *res.warnings.add(k) };
            assert!(!p.is_null(), "warning {k} must not be null");
            let text = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            assert!(!text.trim().is_empty(), "warning {k} must carry text");
        }

        unsafe { empyrean_determine_results_free(&mut results) };
    }

    /// The round trip the whole surface exists for: fit, copy the joint
    /// onto an input orbit, refine again. The re-fed orbit must be
    /// ACCEPTED: a border without its 3×3, or a carrier naming an
    /// undeclared parameter, is refused by the engine, so acceptance is
    /// the assertion that the marshaled pair is coherent.
    #[test]
    fn a_fitted_joint_re_feeds_into_a_refine() {
        let Some(ctx) = crate::testing::context_or_skip("a_fitted_joint_re_feeds_into_a_refine")
        else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let Some(mut results) = determine_eros_with_marsden(&ctx) else {
            return;
        };
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1);
        let res = &slot.result;

        // The re-feed: the fitted posterior rides ONE packed joint. Copy it
        // onto the input orbit (a field copy; the triangle is library-owned by
        // `results`, freed after the refine). The Marsden VALUES ride their own
        // fields; the prior covariance (border, 3×3 and crosses folded) is the
        // joint.
        let mut refed = refeed_orbit(&res.orbit);
        let src = &res.orbit.orbit_cov;
        refed.covariance = crate::joint::EmpyreanPackedJoint {
            layout_present: src.layout_present,
            layout_considered: src.layout_considered,
            layout_marginalized: src.layout_marginalized,
            width: src.width,
            tri: src.tri,
            tri_len: src.tri_len,
            kind: src.kind,
            quality: src.quality,
            cov_rank: src.cov_rank,
            cov_null_axes: src.cov_null_axes,
            cov_min_eig_corr: src.cov_min_eig_corr,
            functional: src.functional,
            provenance: src.provenance,
            asserted_source: src.asserted_source,
            expansion_index: src.expansion_index,
        };
        // The Marsden coefficient VALUES still ride their own fields.
        refed.a1 = res.non_grav.a1;
        refed.a2 = res.non_grav.a2;
        refed.a3 = res.non_grav.a3;

        let (obs_ptr, obs_n) = read_eros_observations();
        let mut cfg = standard_od_config();
        cfg.solve_for = EMPYREAN_SOLVE_FOR_EXPLICIT;
        cfg.solve_for_flags.marsden = [EMPYREAN_PARAM_SOLVED; 3];

        let mut refined: EmpyreanODResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_refine(
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut refined,
            )
        };
        unsafe { crate::od::empyrean_observations_free(obs_ptr, obs_n) };

        assert_eq!(
            code,
            0,
            "a refine given the fit's own joint must be accepted, not refused. \
             A refusal here means the marshaled border and its 3×3 disagree, or the \
             carrier names a parameter the orbit does not declare. last_error: {}",
            last_err_text()
        );
        assert_eq!(refined.orbit.has_covariance, 1);
        assert!(
            refined.covariance.iter().flatten().all(|v| v.is_finite()),
            "the re-fed fit must deliver a finite covariance"
        );

        unsafe { empyrean_od_result_free(&mut refined) };
        unsafe { empyrean_determine_results_free(&mut results) };
    }
}

/// The solver-termination + stall-delivery block on a real fit.
///
/// The struct-level tests upstream of this one pin the poisoned slot and
/// the constants; this one pins the only thing they cannot: that a fit
/// which actually ran writes the block, and writes it consistently with
/// itself. Before this block existed a caller had `update_norm` and
/// nothing else, and reading it as a convergence metric is wrong in both
/// directions.
#[cfg(test)]
mod solver_termination_tests {
    use super::tests::{read_eros_observations, standard_od_config};
    use super::*;

    /// A converged Eros fit names its stop, publishes step diagnostics
    /// that obey their own absent-convention, and, not being a stall,
    /// leaves the whole `stall_*` family absent.
    #[test]
    fn a_real_fit_reports_how_its_solver_stopped() {
        let Some(ctx) =
            crate::testing::context_or_skip("a_real_fit_reports_how_its_solver_stopped")
        else {
            return;
        };
        let (obs_ptr, obs_n) = read_eros_observations();
        let cfg = standard_od_config();
        let mut out: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_determine(
                &ctx,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut out,
            )
        };
        unsafe { crate::od::empyrean_observations_free(obs_ptr, obs_n) };
        assert_eq!(code, 0, "the bundled Eros arc must deliver a fit");
        let slot = unsafe { &*out.objects };
        assert_eq!(slot.delivered, 1);
        let r = &slot.result;

        // A fit that ran names its stop. NOT_REPORTED is reserved for
        // results that never saw a solver, so seeing it here would mean
        // the marshal wrote a default instead of the engine's verdict.
        assert!(
            r.termination > EMPYREAN_SOLVER_STOP_NOT_REPORTED
                && r.termination <= EMPYREAN_SOLVER_STOP_UNRECOGNIZED,
            "a delivered fit must name its stop, got {}",
            r.termination
        );
        assert_ne!(
            r.termination, EMPYREAN_SOLVER_STOP_UNRECOGNIZED,
            "an unrecognized stop means this build's mapping has fallen \
             behind the solver's own enum"
        );

        // The step norm is either a real number or the documented NaN,
        // never 0.0 standing in for absence, and it IS present under
        // the one stop that promises it is bounded by the tolerance.
        assert!(
            r.gn_step_qnorm.is_finite() || r.gn_step_qnorm.is_nan(),
            "gn_step_qnorm must be finite or NaN, got {}",
            r.gn_step_qnorm
        );
        if r.termination == EMPYREAN_SOLVER_STOP_STEP_TOLERANCE {
            assert!(
                r.gn_step_qnorm.is_finite(),
                "a StepTolerance stop is DECIDED on the undamped step, so that \
                 step must be published"
            );
        }
        assert!(
            r.mu_final.is_finite() || r.mu_final.is_nan(),
            "mu_final must be finite or NaN, got {}",
            r.mu_final
        );

        // `accepted_steps` disambiguates `update_norm`'s 0.0 sentinel,
        // and this arc is the case that needs it: `determine` converges,
        // transfers to the mid-arc epoch and re-solves, so its FINAL
        // solve is a re-fit of an already-stationary orbit. It therefore
        // latches at its starting point, accepts nothing, and reports
        // `update_norm` of exactly 0.0, which on the pre-0.10.0 surface
        // was indistinguishable from "a step of size zero was taken",
        // and is the ambiguity this whole block exists to remove.
        //
        // Branching rather than pinning zero: an entry point whose final
        // solve does move is equally valid, and the contract worth
        // holding is that the two fields never disagree: ON A CONVERGED
        // (or stall-delivered) fit. The engine publishes INFINITY for a
        // no-step iterate delivered without convergence (a refine that
        // stalls outside the stall contract), so the guard below is part
        // of the contract, not caution.
        if r.accepted_steps == 0 && r.converged != 0 {
            assert_eq!(
                r.update_norm, 0.0,
                "a converged solve that accepted no step took no step, so \
                 its damped step norm is exactly 0.0, any other value \
                 would mean the two fields describe different solves"
            );
        } else if r.accepted_steps != 0 {
            assert!(
                r.update_norm.is_finite(),
                "a solve that accepted a step must report that step's norm"
            );
        }
        assert!(
            r.final_solve_iterations >= 0,
            "a delivered fit's final solve must report its iteration count"
        );
        assert!(
            r.final_solve_iterations as u32 <= r.iterations,
            "the final solve's iterations ({}) cannot exceed the total across \
             every solve the path ran ({})",
            r.final_solve_iterations,
            r.iterations
        );

        // Stall delivery: absent on the ordinary path, and when absent
        // EVERY member of the family is absent. Branching rather than
        // asserting `== 0` outright, because a stall delivery is a
        // legitimate outcome and the contract worth pinning is that the
        // flag and the numbers never disagree.
        if r.stall_delivered == 0 {
            assert_eq!(
                r.stall_underlying_stop, EMPYREAN_SOLVER_STOP_NOT_REPORTED,
                "no stall block means no underlying stop to report"
            );
            assert!(
                r.stall_gn_qnorm.is_nan()
                    && r.stall_convergence_tol.is_nan()
                    && r.stall_optical_reduced_chi2.is_nan(),
                "a non-stall fit must leave every stall float NaN, not 0.0"
            );
            assert_ne!(
                r.termination, EMPYREAN_SOLVER_STOP_STALLED_DELIVERED,
                "a StalledDelivered termination without a stall block would \
                 leave the numbers that earned the delivery unreadable"
            );
        } else {
            assert_eq!(r.stall_delivered, 1);
            assert_eq!(
                r.termination, EMPYREAN_SOLVER_STOP_STALLED_DELIVERED,
                "a stall-delivered fit's termination is the DELIVERY's verdict"
            );
            assert!(
                r.stall_underlying_stop == EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED
                    || r.stall_underlying_stop == EMPYREAN_SOLVER_STOP_INNER_TRIALS_EXHAUSTED,
                "the acceptance considers only those two stops, got {}",
                r.stall_underlying_stop
            );
            assert!(
                r.stall_gn_qnorm.is_finite()
                    && r.stall_convergence_tol.is_finite()
                    && r.stall_optical_reduced_chi2.is_finite(),
                "a stall block must carry the numbers that earned the delivery"
            );
        }

        unsafe { empyrean_determine_results_free(&mut out) };
    }
}

/// The named handle-backed OD entry points: bit-identity with the
/// one-shots, proof that the caller's own handle serves the fit, and
/// every identity-guard axis as its own loud code.
///
/// The whole point of a named reuse API is that a caller who thinks they
/// are amortizing actually is. That claim splits in two, and both halves
/// need their own test: the numbers must not move (bit-identity), and the
/// handle must actually be the one that produced them (`Arc` identity;
/// bit-identity cannot see it, because a matching key makes the engine's
/// own system indistinguishable). The engine's adoption filter degrades
/// silently on a mismatch, correct there, since it costs only speed,
/// but at this surface a mismatched handle, or a config that would move
/// the key mid-fit, must refuse, so these pin every axis by code.
///
/// Gated on a real data directory; skipped without one, and **not**
/// skipped on a runner that was pointed at one.
#[cfg(test)]
mod builtsystem_od_tests {
    use super::tests::{read_eros_observations, refeed_orbit, standard_od_config};
    use super::*;
    use crate::built_system::{
        EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY, EMPYREAN_BUILTSYSTEM_DATA_MISMATCH,
        EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL, EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME,
        EMPYREAN_BUILTSYSTEM_OK, EMPYREAN_BUILTSYSTEM_STALE, EmpyreanBuiltSystem,
        empyrean_builtsystem_determine, empyrean_builtsystem_evaluate, empyrean_builtsystem_free,
        empyrean_builtsystem_new, empyrean_builtsystem_new_for_od, empyrean_builtsystem_refine,
    };
    // The crate-wide loud helper: a context failure on a runner that was
    // pointed at a data directory fails the test instead of skipping it.
    // These tests carry the whole warrant for this surface, so a
    // silent self-disable here would be the most expensive false green in
    // the suite.
    use crate::testing::context_or_skip;

    /// Standard tier, the tier `standard_od_config` fits under.
    const STANDARD: i32 = 2;

    fn last_err() -> String {
        unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// An OD-keyed handle over `ctx` at the Standard tier.
    fn od_handle(ctx: *const EmpyreanContext) -> *mut EmpyreanBuiltSystem {
        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let code = unsafe { empyrean_builtsystem_new_for_od(ctx, STANDARD, &mut handle) };
        assert_eq!(
            code,
            EMPYREAN_BUILTSYSTEM_OK,
            "OD handle build failed: {}",
            last_err()
        );
        assert!(!handle.is_null());
        handle
    }

    /// A plain heliocentric orbit the optical forward model can run over
    /// the bundled arc. Not a fit and not meant to be one; the tests
    /// that use it assert return codes and handle identity, never
    /// residual quality.
    fn probe_orbit() -> EmpyreanOrbit {
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = crate::CoordinateState {
            epoch_mjd_tdb: 59000.0,
            elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit.phot_system = -1;
        orbit.h_mag = f64::NAN;
        orbit
    }

    /// Every f64 the fitted state carries, for a bit-identity comparison.
    fn fitted_bits(p: &EmpyreanPropagatedState) -> Vec<u64> {
        let mut bits: Vec<u64> = [p.x, p.y, p.z, p.vx, p.vy, p.vz, p.epoch_mjd_tdb]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        for row in &p.covariance {
            bits.extend(row.iter().map(|v| v.to_bits()));
        }
        bits
    }

    /// The OD key recipe, pinned.
    ///
    /// `empyrean_builtsystem_new_for_od` exists so the frame and the
    /// divisor an OD fit runs under cannot be got wrong by hand. If the
    /// engine's ephemeris defaults ever move, every documented handle
    /// would start failing the guard, so the recipe is asserted here
    /// rather than discovered in the field.
    #[test]
    fn the_od_key_recipe_is_pinned() {
        use empyrean_core::coordinates::Frame;
        use empyrean_core::ephemeris::EphemerisConfig;

        let key = EphemerisConfig::default().propagation;
        assert_eq!(
            key.frame,
            Frame::EclipticJ2000,
            "OD integrates in EclipticJ2000; an ICRF handle is the documented footgun"
        );
        // The encounter-timescale divisor knob was retired from the engine
        // integrator config (the encounter floor now derives from epsilon), so
        // the OD key recipe no longer pins a divisor, only the frame.

        let Some(ctx) = context_or_skip("the_od_key_recipe_is_pinned (handle half)") else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let handle = od_handle(ctx_ptr);
        let mut desc: crate::built_system::EmpyreanSystemDescription =
            unsafe { std::mem::zeroed() };
        let code = unsafe { crate::built_system::empyrean_builtsystem_describe(handle, &mut desc) };
        assert_eq!(code, EMPYREAN_BUILTSYSTEM_OK, "describe: {}", last_err());
        assert_eq!(desc.force_model, STANDARD);
        assert_eq!(desc.frame, 1, "EclipticJ2000 is frame code 1");
        unsafe {
            crate::built_system::empyrean_builtsystem_description_free(&mut desc);
            empyrean_builtsystem_free(handle);
        }
    }

    /// All three handle-backed entry points reproduce their one-shot
    /// bit-for-bit on a matching handle. The handle changes *when* the
    /// force model is assembled, never the numbers.
    #[test]
    fn handle_backed_od_matches_the_one_shots() {
        let Some(ctx) = context_or_skip("handle_backed_od_matches_the_one_shots") else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let (obs_ptr, obs_n) = read_eros_observations();
        let cfg = standard_od_config();
        let handle = od_handle(ctx_ptr);

        // ── determine ────────────────────────────────────────────
        let mut one_shot: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut one_shot,
            )
        };
        assert_eq!(rc, 0, "one-shot determine: {}", last_err());

        let mut via_handle: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_builtsystem_determine(
                handle,
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut via_handle,
            )
        };
        assert_eq!(rc, 0, "handle determine: {}", last_err());
        assert_eq!(one_shot.num_objects, via_handle.num_objects);
        assert_eq!(one_shot.num_objects, 1);
        let a = unsafe { &*one_shot.objects };
        let b = unsafe { &*via_handle.objects };
        assert_eq!(a.delivered, 1);
        assert_eq!(b.delivered, 1, "handle determine must deliver");
        assert_eq!(
            fitted_bits(&a.result.orbit),
            fitted_bits(&b.result.orbit),
            "determine through the handle must be bit-identical to the one-shot"
        );
        assert_eq!(
            a.result.summary.reduced_chi2.to_bits(),
            b.result.summary.reduced_chi2.to_bits()
        );

        let refed = refeed_orbit(&a.result.orbit);

        // ── evaluate ─────────────────────────────────────────────
        let mut eval_one: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_evaluate(
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut eval_one,
            )
        };
        assert_eq!(rc, 0, "one-shot evaluate: {}", last_err());
        let mut eval_handle: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_builtsystem_evaluate(
                handle,
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut eval_handle,
            )
        };
        assert_eq!(rc, 0, "handle evaluate: {}", last_err());
        assert_eq!(eval_one.num_observations, eval_handle.num_observations);
        assert!(eval_one.num_observations > 0);
        assert_eq!(
            eval_one.summary.rms_combined_arcsec.to_bits(),
            eval_handle.summary.rms_combined_arcsec.to_bits(),
            "evaluate through the handle must be bit-identical to the one-shot"
        );
        for i in 0..eval_one.num_observations {
            let ra = unsafe { &*eval_one.observations.add(i) };
            let rb = unsafe { &*eval_handle.observations.add(i) };
            assert_eq!(
                ra.ra_residual_arcsec.to_bits(),
                rb.ra_residual_arcsec.to_bits(),
                "residual RA row {i}"
            );
            assert_eq!(
                ra.dec_residual_arcsec.to_bits(),
                rb.dec_residual_arcsec.to_bits(),
                "residual Dec row {i}"
            );
        }

        // ── refine ───────────────────────────────────────────────
        let mut ref_one: EmpyreanODResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_refine(
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut ref_one,
            )
        };
        assert_eq!(rc, 0, "one-shot refine: {}", last_err());
        let mut ref_handle: EmpyreanODResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_builtsystem_refine(
                handle,
                ctx_ptr,
                &refed,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &cfg,
                &mut ref_handle,
            )
        };
        assert_eq!(rc, 0, "handle refine: {}", last_err());
        assert_eq!(
            fitted_bits(&ref_one.orbit),
            fitted_bits(&ref_handle.orbit),
            "refine through the handle must be bit-identical to the one-shot"
        );

        unsafe {
            empyrean_evaluate_result_free(&mut eval_one);
            empyrean_evaluate_result_free(&mut eval_handle);
            empyrean_od_result_free(&mut ref_one);
            empyrean_od_result_free(&mut ref_handle);
            empyrean_determine_results_free(&mut one_shot);
            empyrean_determine_results_free(&mut via_handle);
            empyrean_observations_free(obs_ptr, obs_n);
            empyrean_builtsystem_free(handle);
        }
    }

    /// The fit runs against the caller's *own* handle, not merely against
    /// some handle.
    ///
    /// Bit-identity cannot show this and never will: on a matching key
    /// the system the engine assembles for itself is physically
    /// indistinguishable from the caller's, which is exactly why
    /// `handle_backed_od_matches_the_one_shots` is a valid parity test.
    /// The one thing that *does* distinguish "the caller's `Arc` served
    /// this fit" from "the engine built its own and threw it away" is the
    /// identity of the `Arc`, so this watches its strong count across a
    /// real exported call.
    ///
    /// Adopted, the count is elevated for essentially the whole call: the
    /// guard's clone lives in `ODConfig::built_system` until the call
    /// returns, the engine's `with_shared_system` clones it again rather
    /// than building one, and scott's `ODProblem` holds a third for the
    /// solve. Not adopted, it falls back to the baseline the instant the
    /// guard's clone is dropped, and the engine assembles a system of its
    /// own that this `Arc` knows nothing about: the same numbers, none of
    /// the amortization, and a `0` return either way.
    ///
    /// All three entry points inject the handle on their own line, so all
    /// three are watched: delete `cfg.built_system = h` from
    /// `determine_with_handle`, `evaluate_with_handle` or
    /// `refine_with_handle` and this goes red naming the verb, while every
    /// other test in the branch stays green.
    #[test]
    fn the_fit_runs_against_the_callers_handle() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        let Some(ctx) = context_or_skip("the_fit_runs_against_the_callers_handle") else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let (obs_ptr, obs_n) = read_eros_observations();
        let cfg = standard_od_config();
        let handle = od_handle(ctx_ptr);

        // The very `Arc` the guard hands the fit. Taken through the guard
        // itself so the test cannot drift from what the entry point
        // injects, and so a guard that stopped returning the caller's
        // handle would fail here first.
        let cfg_rs = build_od_config_from_c(&cfg).expect("the Standard-tier config must translate");
        let watched = crate::built_system::od_handle_for(Some((handle, ctx_ptr)), &cfg_rs)
            .expect("the guard must accept a matching OD handle")
            .expect("a handle was supplied, so the guard must return one");
        let baseline = std::sync::Arc::strong_count(&watched);

        /// Run `call` while a second thread samples the watched `Arc`'s
        /// strong count, and assert the count stayed above `baseline` for
        /// the call.
        ///
        /// Adopted, the elevation covers all but the marshaling prologue:
        /// measured 2302/2309 samples on `evaluate`. Not adopted, the only
        /// window is the few nanoseconds the guard's clone exists before it
        /// is dropped: measured 0/2322 with the injection deleted. A simple
        /// majority sits orders of magnitude away from either measurement,
        /// so the threshold is a formality, not a tuning knob.
        fn watched_call(
            verb: &str,
            watched: &std::sync::Arc<empyrean_core::propagation::BuiltSystem>,
            baseline: usize,
            call: impl FnOnce() -> i32,
        ) {
            let stop = AtomicBool::new(false);
            let samples = AtomicUsize::new(0);
            let elevated = AtomicUsize::new(0);
            let code = std::thread::scope(|s| {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        samples.fetch_add(1, Ordering::Relaxed);
                        if std::sync::Arc::strong_count(watched) > baseline {
                            elevated.fetch_add(1, Ordering::Relaxed);
                        }
                        std::thread::sleep(Duration::from_micros(50));
                    }
                });
                let code = call();
                stop.store(true, Ordering::Relaxed);
                code
            });
            assert_eq!(code, EMPYREAN_BUILTSYSTEM_OK, "{verb} must succeed");

            let samples = samples.load(Ordering::Relaxed);
            let elevated = elevated.load(Ordering::Relaxed);
            assert!(
                samples >= 8,
                "{verb}: the watcher must observe the call, not race past it \
                 ({samples} samples)"
            );
            assert!(
                elevated * 2 > samples,
                "{verb} must hold the caller's handle for the call rather than assemble \
                 its own: {elevated}/{samples} samples saw a strong count above the \
                 {baseline} the test itself holds"
            );
        }

        // The guard passes, so each call runs a real forward model over
        // every observation in the arc, long enough to watch. `determine`
        // goes first because `refine` needs the prior it produces.
        let mut fit: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        watched_call("determine", &watched, baseline, || unsafe {
            empyrean_builtsystem_determine(
                handle,
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut fit,
            )
        });
        assert_eq!(fit.num_objects, 1);
        let delivered = unsafe { &*fit.objects };
        assert_eq!(delivered.delivered, 1, "the arc must fit: {}", last_err());
        let orbit = refeed_orbit(&delivered.result.orbit);

        watched_call("refine", &watched, baseline, || {
            let mut out: EmpyreanODResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_builtsystem_refine(
                    handle,
                    ctx_ptr,
                    &orbit,
                    obs_ptr,
                    obs_n,
                    std::ptr::null(),
                    0,
                    &cfg,
                    &mut out,
                )
            };
            unsafe { empyrean_od_result_free(&mut out) };
            code
        });

        watched_call("evaluate", &watched, baseline, || {
            let mut out: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_builtsystem_evaluate(
                    handle,
                    ctx_ptr,
                    &orbit,
                    obs_ptr,
                    obs_n,
                    std::ptr::null(),
                    0,
                    &cfg,
                    &mut out,
                )
            };
            unsafe { empyrean_evaluate_result_free(&mut out) };
            code
        });

        unsafe {
            empyrean_determine_results_free(&mut fit);
            empyrean_observations_free(obs_ptr, obs_n);
            empyrean_builtsystem_free(handle);
        }
    }

    /// Every identity-guard axis fires by code on the OD path, and the
    /// guard runs before any fitting; a mismatched handle refuses the
    /// fit rather than quietly assembling a per-solve system, which is
    /// what the engine's internal filter does and what a named reuse API
    /// must not. The sixth axis is on the *config*: a setting that will
    /// move the frozen key mid-fit is refused up front rather than
    /// accepted and dropped downstream.
    ///
    /// `evaluate` is the probe because the guard runs ahead of any work,
    /// so a rejection costs nothing.
    #[test]
    fn od_guard_fires_on_every_axis() {
        use std::sync::atomic::Ordering;

        let Some(ctx) = context_or_skip("od_guard_fires_on_every_axis") else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let (obs_ptr, obs_n) = read_eros_observations();
        let cfg = standard_od_config();

        // A minimal orbit to evaluate; on the refusal axes the guard
        // rejects before it is read, and on the two acceptance axes it is
        // simply an orbit the forward model can run.
        let orbit = probe_orbit();

        let evaluate_through = |handle: *mut EmpyreanBuiltSystem, ctx: *const EmpyreanContext| {
            let mut out: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_builtsystem_evaluate(
                    handle,
                    ctx,
                    &orbit,
                    obs_ptr,
                    obs_n,
                    std::ptr::null(),
                    0,
                    &cfg,
                    &mut out,
                )
            };
            unsafe { empyrean_evaluate_result_free(&mut out) };
            code
        };

        // ── frame: the documented footgun. Every propagation example in
        // the header builds ICRF handles; OD integrates in EclipticJ2000.
        let mut icrf: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        assert_eq!(
            unsafe { empyrean_builtsystem_new(ctx_ptr, STANDARD, 0, &mut icrf) },
            EMPYREAN_BUILTSYSTEM_OK,
            "{}",
            last_err()
        );
        assert_eq!(
            evaluate_through(icrf, ctx_ptr),
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME,
            "an ICRF handle must be refused by axis on the OD path: {}",
            last_err()
        );
        unsafe { empyrean_builtsystem_free(icrf) };

        // ── force model: Basic handle, Standard config.
        let mut basic: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        assert_eq!(
            unsafe { empyrean_builtsystem_new_for_od(ctx_ptr, 1, &mut basic) },
            EMPYREAN_BUILTSYSTEM_OK,
            "{}",
            last_err()
        );
        assert_eq!(
            evaluate_through(basic, ctx_ptr),
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL,
            "a Basic handle must not serve a Standard fit: {}",
            last_err()
        );
        unsafe { empyrean_builtsystem_free(basic) };

        // DELETED (0.11.0 ruling): the "divisor axis" key-mismatch sub-check.
        // `empyrean_builtsystem_new` no longer takes an encounter-timescale
        // divisor (the knob is gone), so a divisor-mismatched handle cannot be
        // built from the C side. The `_ENCOUNTER_FLOOR` axis exists (renamed
        // from `_DIVISOR`) but has no C knob to perturb: the floor derives
        // from the integrator epsilon, so its successor is out of scope here.

        // ── data identity: a handle from a second, independently loaded
        // context. Structurally identical kernels, different `Arc`s.
        //
        // The first context built, so this one must too. Returning early
        // here would silently drop the DATA_MISMATCH and STALE axes from
        // a run that is otherwise fully provisioned: a half-executed
        // test reported as a whole one.
        // Serialized through the ABI's own construction lock, so this cannot
        // race another test's first-init cache I/O and turn a transient
        // provisioning collision into a hard failure below.
        let other = {
            let _guard = crate::construct_lock();
            EmpyreanContext::from_data_dir(None)
                .expect("the first context built, so a second independent load must build too")
        };
        let other_ptr: *const EmpyreanContext = &other;
        let foreign = od_handle(other_ptr);
        assert_eq!(
            evaluate_through(foreign, ctx_ptr),
            EMPYREAN_BUILTSYSTEM_DATA_MISMATCH,
            "a handle from a foreign context must never serve this one: {}",
            last_err()
        );
        // …and the same handle against its OWN context SERVES THE FIT, so
        // the rejection above is specific rather than blanket. Asserting
        // success rather than "not DATA_MISMATCH" is the point: ten other
        // codes satisfy the inequality, so a guard that had started
        // refusing every valid handle would still have passed it.
        assert_eq!(
            evaluate_through(foreign, other_ptr),
            EMPYREAN_BUILTSYSTEM_OK,
            "a matching handle must serve the fit, not merely avoid one code: {}",
            last_err()
        );
        unsafe { empyrean_builtsystem_free(foreign) };

        // ── the config axis: `auto_force_model` re-picks the tier
        // part-way through the fit, so the engine's own adoption filter
        // would drop this handle downstream while the call still reported
        // success: the caller pays a per-solve assembly and is never
        // told. Nothing about the handle is wrong here (it is the same
        // handle every other axis accepts), which is why the refusal has
        // to be on the config, before any fitting.
        let auto_handle = od_handle(ctx_ptr);
        let auto_cfg = EmpyreanODConfig {
            auto_force_model: 1,
            ..standard_od_config()
        };
        let mut auto_out: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
        let auto_code = unsafe {
            empyrean_builtsystem_evaluate(
                auto_handle,
                ctx_ptr,
                &orbit,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &auto_cfg,
                &mut auto_out,
            )
        };
        unsafe { empyrean_evaluate_result_free(&mut auto_out) };
        assert_eq!(
            auto_code,
            EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY,
            "auto_force_model forfeits reuse, so it must be refused rather than accepted \
             with a caveat: {}",
            last_err()
        );
        assert!(
            last_err().contains("auto_force_model"),
            "the refusal must name the field the caller has to change: {}",
            last_err()
        );
        unsafe { empyrean_builtsystem_free(auto_handle) };

        // ── staleness: the source data mutated after the handle was
        // built. `empyrean_context_with_spk` cannot reach this state; it
        // refuses once the kernels are shared, which is the other half of
        // the same protection, so bump the very counter every `load_*`
        // bumps, which is what the handle's freshness check reads.
        let stale_handle = od_handle(ctx_ptr);
        ctx.ephemeris_data()
            .epoch_generation
            .fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            evaluate_through(stale_handle, ctx_ptr),
            EMPYREAN_BUILTSYSTEM_STALE,
            "a handle built before a kernel load must refuse to serve: {}",
            last_err()
        );
        unsafe { empyrean_builtsystem_free(stale_handle) };

        unsafe { empyrean_observations_free(obs_ptr, obs_n) };
    }
}

#[cfg(test)]
mod explicit_mapping_tests {
    use super::*;

    /// A `com` value outside the documented tri-state is refused by name,
    /// not read as "absent". Mutation: restoring `_ => None` goes red.
    #[test]
    fn a_radar_com_outside_the_tri_state_is_refused() {
        let t = std::ffi::CString::new("2021-03-11T08:20:00Z").unwrap();
        // SAFETY: `#[repr(C)]` POD; null pointers are the absent strings.
        let mut r: EmpyreanRadarObservation = unsafe { std::mem::zeroed() };
        r.obs_time = t.as_ptr() as *mut c_char;
        r.kind = EMPYREAN_RADAR_KIND_DELAY;
        r.delay_seconds = 1.0;
        r.rms_delay_microseconds = 1.0;
        r.frq_mhz = 8560.0;
        for ok in [-1i8, 0, 1] {
            r.com = ok;
            assert!(
                c_radar_to_scott(std::slice::from_ref(&r)).is_ok(),
                "com {ok}"
            );
        }
        r.com = 5;
        let err = c_radar_to_scott(std::slice::from_ref(&r)).unwrap_err();
        assert!(err.contains("com = 5"), "{err}");
    }
}

#[cfg(test)]
mod typed_warning_tests {
    use super::*;

    fn text(p: *mut c_char) -> Option<String> {
        (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    /// Every engine warning kind maps to its own code with its own payload,
    /// the fields that do not apply read as absent (never zero), and the
    /// record's message is the engine's text. Mutations that must fail it:
    /// drop an arm into the `UNRECOGNIZED` wildcard; swap two codes; zero an
    /// absent count.
    #[test]
    fn each_warning_kind_keeps_its_code_and_numbers() {
        let cases: Vec<(ODWarning, i32)> = vec![
            (
                ODWarning::MaskedSlotCrossDropped {
                    orbit_id: "o".into(),
                    slot: 7,
                    n_terms: 3,
                },
                EMPYREAN_OD_WARNING_MASKED_SLOT_CROSS_DROPPED,
            ),
            (
                ODWarning::AutoUncertaintyResolvedToFirstOrder,
                EMPYREAN_OD_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER,
            ),
            (
                ODWarning::EngineWarning {
                    stage: "output-epoch transfer",
                    kind: "CovarianceWithheld",
                    orbit_id: Some("o".into()),
                    detail: "d".into(),
                },
                EMPYREAN_OD_WARNING_ENGINE_WARNING,
            ),
            (
                ODWarning::PhotometricFitFailed {
                    reason: "SingularNormalMatrix",
                    detail: "d".into(),
                },
                EMPYREAN_OD_WARNING_PHOTOMETRIC_FIT_FAILED,
            ),
            (
                ODWarning::PriorDroppedAsInconsistent {
                    orbit_id: "o".into(),
                    group_index: 2,
                    detail: "d2 = 9".into(),
                },
                EMPYREAN_OD_WARNING_PRIOR_DROPPED_AS_INCONSISTENT,
            ),
            (
                ODWarning::RejectionCapReached {
                    removed: 4,
                    still_over_gate: 2,
                },
                EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED,
            ),
            (
                ODWarning::EarthCaptureUndetermined {
                    orbit_id: "o".into(),
                    detail: "60000".into(),
                },
                EMPYREAN_OD_WARNING_EARTH_CAPTURE_UNDETERMINED,
            ),
            (
                ODWarning::StatedSigmaRuleSkipped {
                    obs_code: "274".into(),
                    n_rows: 12,
                },
                EMPYREAN_OD_WARNING_STATED_SIGMA_RULE_SKIPPED,
            ),
            (
                ODWarning::MultipleSolutions { count: 2 },
                EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS,
            ),
            (
                ODWarning::SeedGateSoftened {
                    quantity: Some(SeedGateQuantity::PerihelionDistance),
                    fractional_sigma: Some(0.75),
                    threshold: 0.5,
                    window_rows: 3,
                    arc_rows: 40,
                },
                EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED,
            ),
        ];
        let mut codes: Vec<i32> = cases.iter().map(|(_, c)| *c).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), cases.len(), "two kinds share a code");
        for (w, code) in &cases {
            let r = od_warning_to_c(w);
            assert_eq!(r.code, *code, "{w:?}");
            assert_eq!(text(r.message).as_deref(), Some(w.to_string().as_str()));
            unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };
        }

        let masked = od_warning_to_c(&cases[0].0);
        assert_eq!(text(masked.orbit_id).as_deref(), Some("o"));
        assert_eq!((masked.index, masked.count), (7, 3));
        assert_eq!(masked.other_count, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert!(masked.fractional_sigma.is_nan() && masked.threshold.is_nan());
        assert_eq!(
            masked.seed_gate_quantity,
            EMPYREAN_SEED_GATE_QUANTITY_NOT_APPLICABLE
        );

        let engine = od_warning_to_c(&cases[2].0);
        assert_eq!(text(engine.stage).as_deref(), Some("output-epoch transfer"));
        assert_eq!(text(engine.kind).as_deref(), Some("CovarianceWithheld"));
        assert_eq!(text(engine.orbit_id).as_deref(), Some("o"));
        assert_eq!(text(engine.detail).as_deref(), Some("d"));
        assert_eq!(engine.index, EMPYREAN_COUNT_NOT_APPLICABLE);

        let cap = od_warning_to_c(&cases[5].0);
        assert_eq!((cap.count, cap.other_count), (4, 2));
        assert!(text(cap.orbit_id).is_none());

        let seed = od_warning_to_c(&cases[9].0);
        assert_eq!(
            seed.seed_gate_quantity,
            EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE
        );
        assert_eq!(seed.fractional_sigma, 0.75);
        assert_eq!(seed.threshold, 0.5);
        assert_eq!((seed.count, seed.other_count), (3, 40));
    }

    /// The two warnings of the captured-object and arc-block work arrive with
    /// their typed fields: an arc block carries its span, its rows and
    /// nights and each cause with its rows (a removed row with no rejection
    /// decision as its own code); a capture-check failure carries its
    /// variant name and its text.
    ///
    /// Mutations that must fail it: map either to the unrecognized code;
    /// drop `reasons`; read `None` as `NOT_EVALUATED`.
    #[test]
    fn the_arc_block_and_capture_check_warnings_carry_their_fields() {
        use empyrean_core::time::Epoch;
        let from = Epoch::from_mjd(60000.5);
        let to = Epoch::from_mjd(60100.25);
        let w = ODWarning::ArcBlockDiscarded {
            from,
            to,
            rows: 14,
            nights: 5,
            reason: vec![(Some(RejectionReason::ChiSquared), 9), (None, 5)],
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_ARC_BLOCK_DISCARDED);
        assert_eq!(r.from_mjd_tdb, 60000.5);
        assert_eq!(r.to_mjd_tdb, 60100.25);
        assert_eq!((r.count, r.other_count), (14, 5));
        assert_eq!(r.num_reasons, 2);
        let reasons = unsafe { std::slice::from_raw_parts(r.reasons, r.num_reasons) };
        assert_eq!(
            (reasons[0].rejection, reasons[0].count),
            (EMPYREAN_REJECTION_CHI_SQUARED, 9)
        );
        assert_eq!(
            (reasons[1].rejection, reasons[1].count),
            (EMPYREAN_DISCARD_REASON_NO_DECISION, 5)
        );
        assert_eq!(text(r.message).as_deref(), Some(w.to_string().as_str()));
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        let failure = captured::CaptureCheckFailure::Propagation {
            detail: "step failed".into(),
        };
        let w = ODWarning::CaptureCheckFailed {
            failure: failure.clone(),
        };
        let r = od_warning_to_c(&w);
        assert_eq!(r.code, EMPYREAN_OD_WARNING_CAPTURE_CHECK_FAILED);
        assert_eq!(text(r.kind).as_deref(), Some("propagation"));
        assert_eq!(
            text(r.detail).as_deref(),
            Some(failure.to_string().as_str())
        );
        assert!(r.reasons.is_null() && r.num_reasons == 0);
        assert!(r.from_mjd_tdb.is_nan() && r.to_mjd_tdb.is_nan());
        unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };

        for (w, code) in [
            (
                ODWarning::OutputEpochAutoResolvedAsMidArc {
                    orbit_id: "o1".into(),
                    detail: "flight failed".into(),
                },
                EMPYREAN_OD_WARNING_OUTPUT_EPOCH_AUTO_RESOLVED_AS_MID_ARC,
            ),
            (
                ODWarning::CovarianceTrustNotJudged {
                    orbit_id: "o2".into(),
                    detail: "no observations".into(),
                },
                EMPYREAN_OD_WARNING_COVARIANCE_TRUST_NOT_JUDGED,
            ),
        ] {
            let r = od_warning_to_c(&w);
            assert_eq!(r.code, code);
            let (id, detail) = match &w {
                ODWarning::OutputEpochAutoResolvedAsMidArc { orbit_id, detail }
                | ODWarning::CovarianceTrustNotJudged { orbit_id, detail } => (orbit_id, detail),
                _ => unreachable!(),
            };
            assert_eq!(text(r.orbit_id).as_deref(), Some(id.as_str()));
            assert_eq!(text(r.detail).as_deref(), Some(detail.as_str()));
            assert!(text(r.kind).is_none() && r.count == EMPYREAN_COUNT_NOT_APPLICABLE);
            assert_eq!(text(r.message).as_deref(), Some(w.to_string().as_str()));
            unsafe { free_od_warning_records(Box::into_raw(Box::new(r)), 1) };
        }
    }

    /// Every capture-check failure names its own variant.
    #[test]
    fn every_capture_check_failure_names_its_variant() {
        use captured::CaptureCheckFailure as F;
        use empyrean_core::time::Epoch;
        let epoch = Epoch::from_mjd(60000.0);
        for (f, name) in [
            (F::NotInternal { detail: "d".into() }, "not_internal"),
            (
                F::BodyState {
                    body: Origin::Earth,
                    epoch,
                    detail: "d".into(),
                },
                "body_state",
            ),
            (
                F::Undetermined {
                    body: Origin::Earth,
                    epoch,
                },
                "undetermined",
            ),
            (F::System { detail: "d".into() }, "system"),
            (F::Propagation { detail: "d".into() }, "propagation"),
            (
                F::Transform {
                    epoch,
                    detail: "d".into(),
                },
                "transform",
            ),
        ] {
            assert_eq!(capture_failure_kind(&f), name);
        }
    }

    /// An absent record is a null pointer, not an empty record.
    #[test]
    fn an_absent_selection_is_a_null_pointer() {
        assert!(non_grav_selection_to_c(&None).is_null());
    }

    /// A seed gate that read no quantity says so; one that read a quantity
    /// but no finite value carries NaN, not zero.
    #[test]
    fn a_seed_gate_that_read_nothing_says_so() {
        let r = od_warning_to_c(&ODWarning::SeedGateSoftened {
            quantity: None,
            fractional_sigma: None,
            threshold: 0.5,
            window_rows: 3,
            arc_rows: 9,
        });
        assert_eq!(r.seed_gate_quantity, EMPYREAN_SEED_GATE_QUANTITY_NONE);
        assert!(r.fractional_sigma.is_nan());
    }

    /// The typed array and the string array are one list: same length, and
    /// record `i` carries the text at index `i`.
    #[test]
    fn records_pair_with_the_strings() {
        let list = vec![
            ODWarning::AutoUncertaintyResolvedToFirstOrder,
            ODWarning::MultipleSolutions { count: 1 },
        ];
        let (strings, ns) = od_warnings_to_c(&list);
        let (records, nr) = od_warning_records_to_c(&list);
        assert_eq!((ns, nr), (2, 2));
        for i in 0..2 {
            let s = text(unsafe { *strings.add(i) });
            let m = text(unsafe { (*records.add(i)).message });
            assert_eq!(s, m);
        }
        unsafe {
            free_string_array(strings, ns);
            free_od_warning_records(records, nr);
        }
        let (p, n) = od_warning_records_to_c(&[]);
        assert!(p.is_null() && n == 0);
    }

    /// A poisoned alternate carries nothing that reads as a value, and an
    /// array of them frees cleanly.
    #[test]
    fn a_poisoned_alternate_is_all_absent() {
        let a = poisoned_alternate(3);
        assert_eq!(a.candidate, 3);
        assert_eq!(a.outcome, EMPYREAN_ALTERNATE_OUTCOME_UNRECOGNIZED);
        assert!(a.delta_chi2.is_nan() && a.distance2.is_nan());
        assert!(a.error.is_null());
        let boxed = vec![a, poisoned_alternate(4)].into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut EmpyreanAlternateSolution;
        unsafe { free_alternate_solutions(ptr, 2) };
    }
}

#[cfg(test)]
mod fit_record_tests {
    //! The six fit-record fields, from synthetic engine values: every variant
    //! of the closed enums maps to its own code, the numbers arrive whole,
    //! and an absent value is NaN, null or `COUNT_NOT_APPLICABLE`.
    use super::*;
    use empyrean_core::time::Epoch;

    fn text(p: *mut c_char) -> String {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    // `NonGravSignificance` is `#[non_exhaustive]`: only the engine builds
    // one, so the whole record is proved on real fits (the wrapper test, the
    // raw C program, Python and the CLI). Here: the mappers of its parts.
    #[test]
    fn an_absent_significance_is_a_null_pointer() {
        assert!(non_grav_significance_to_c(&None).is_null());
        assert_eq!(
            non_grav_test_to_c(&NonGravSignificanceTest::Wald),
            EMPYREAN_NON_GRAV_TEST_WALD
        );
    }

    #[test]
    fn every_unscored_cause_has_its_own_code_and_its_message() {
        use NonGravSignificanceUnscored as U;
        let causes = [
            (
                U::RowCount { narrow: 3, wide: 4 },
                EMPYREAN_NON_GRAV_UNSCORED_ROW_COUNT,
            ),
            (
                U::RowId {
                    row: 1,
                    narrow: "a".into(),
                    wide: "b".into(),
                },
                EMPYREAN_NON_GRAV_UNSCORED_ROW_ID,
            ),
            (
                U::Admission {
                    row: 2,
                    obs_id: "x".into(),
                },
                EMPYREAN_NON_GRAV_UNSCORED_ADMISSION,
            ),
            (
                U::NonFiniteRow {
                    row: 2,
                    obs_id: "x".into(),
                },
                EMPYREAN_NON_GRAV_UNSCORED_NON_FINITE_ROW,
            ),
            (
                U::RadarRowCount { narrow: 1, wide: 2 },
                EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_COUNT,
            ),
            (
                U::RadarRowId {
                    row: 0,
                    narrow: "a".into(),
                    wide: "b".into(),
                },
                EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_ID,
            ),
            (
                U::RadarChi2 { obs_id: "r".into() },
                EMPYREAN_NON_GRAV_UNSCORED_RADAR_CHI2,
            ),
            (
                U::RadarRows("bad".into()),
                EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROWS,
            ),
            (
                U::NoAdmittedRows,
                EMPYREAN_NON_GRAV_UNSCORED_NO_ADMITTED_ROWS,
            ),
            (U::Coefficients(4), EMPYREAN_NON_GRAV_UNSCORED_COEFFICIENTS),
            (U::NoCovariance, EMPYREAN_NON_GRAV_UNSCORED_NO_COVARIANCE),
            (U::Covariance, EMPYREAN_NON_GRAV_UNSCORED_COVARIANCE),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (cause, code) in causes {
            let message = cause.to_string();
            assert!(!message.is_empty());
            assert_eq!(non_grav_unscored_to_c(&cause), code, "{message}");
            assert!(seen.insert(code), "code {code} is used twice");
        }
        assert_eq!(
            non_grav_test_to_c(&NonGravSignificanceTest::CappedLikelihoodRatio),
            EMPYREAN_NON_GRAV_TEST_CAPPED_LIKELIHOOD_RATIO
        );
    }

    #[test]
    fn every_geodesic_decline_has_its_own_code_and_numbers() {
        let ep = |m: f64| Epoch::from_mjd(m);
        let earth = Origin::Earth;
        let cases = [
            (
                GeodesicDecline::NotStalled {
                    stall_trials: 2,
                    threshold: 3,
                },
                EMPYREAN_GEODESIC_DECLINE_NOT_STALLED,
            ),
            (
                GeodesicDecline::ForceModelParametersSolved { width: 9 },
                EMPYREAN_GEODESIC_DECLINE_FORCE_MODEL_PARAMETERS_SOLVED,
            ),
            (
                GeodesicDecline::StepBelowStateResolution,
                EMPYREAN_GEODESIC_DECLINE_STEP_BELOW_STATE_RESOLUTION,
            ),
            (
                GeodesicDecline::SystemUnavailable,
                EMPYREAN_GEODESIC_DECLINE_SYSTEM_UNAVAILABLE,
            ),
            (
                GeodesicDecline::NoCommittedGeometry,
                EMPYREAN_GEODESIC_DECLINE_NO_COMMITTED_GEOMETRY,
            ),
            (
                GeodesicDecline::ObservationPastImpact {
                    epoch: ep(60001.5),
                    impact_epoch: ep(60001.0),
                    body_origin: earth,
                },
                EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PAST_IMPACT,
            ),
            (
                GeodesicDecline::ObservationPinnedStateWithoutBPC {
                    epoch: ep(60001.5),
                    impact_epoch: ep(60001.0),
                    body_origin: earth,
                    bpc_loaded: false,
                },
                EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_WITHOUT_BPC,
            ),
            (
                GeodesicDecline::ObservationBeforeEgress {
                    epoch: ep(60000.5),
                    egress_epoch: ep(60001.0),
                    body_origin: earth,
                },
                EMPYREAN_GEODESIC_DECLINE_OBSERVATION_BEFORE_EGRESS,
            ),
            (
                GeodesicDecline::ObservationPinnedStateBeforeEgressWithoutBPC {
                    epoch: ep(60000.5),
                    egress_epoch: ep(60001.0),
                    body_origin: earth,
                    bpc_loaded: true,
                },
                EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC,
            ),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (decline, code) in cases {
            let r = geodesic_decline_to_c(&decline);
            assert_eq!(r.kind, code, "{decline:?}");
            assert!(seen.insert(code), "code {code} is used twice");
            match decline {
                GeodesicDecline::NotStalled { .. } => {
                    assert_eq!((r.count, r.other_count), (2, 3));
                }
                GeodesicDecline::ForceModelParametersSolved { .. } => {
                    assert_eq!((r.count, r.other_count), (9, EMPYREAN_COUNT_NOT_APPLICABLE));
                }
                GeodesicDecline::ObservationPastImpact { .. }
                | GeodesicDecline::ObservationPinnedStateWithoutBPC { .. } => {
                    assert_eq!((r.epoch_mjd_tdb, r.event_epoch_mjd_tdb), (60001.5, 60001.0));
                    assert_eq!(r.body_naif_id, 399);
                }
                GeodesicDecline::ObservationBeforeEgress { .. }
                | GeodesicDecline::ObservationPinnedStateBeforeEgressWithoutBPC { .. } => {
                    assert_eq!((r.epoch_mjd_tdb, r.event_epoch_mjd_tdb), (60000.5, 60001.0));
                    assert_eq!(r.body_naif_id, 399);
                }
                _ => {
                    assert_eq!(r.body_naif_id, EMPYREAN_NAIF_ID_NOT_APPLICABLE);
                    assert!(r.epoch_mjd_tdb.is_nan() && r.event_epoch_mjd_tdb.is_nan());
                }
            }
            // The kernel flag is carried exactly where the engine has it.
            let expected_bpc = match decline {
                GeodesicDecline::ObservationPinnedStateWithoutBPC { bpc_loaded, .. }
                | GeodesicDecline::ObservationPinnedStateBeforeEgressWithoutBPC {
                    bpc_loaded,
                    ..
                } => i8::from(bpc_loaded),
                _ => -1,
            };
            assert_eq!(r.bpc_loaded, expected_bpc, "{decline:?}");
        }
    }

    #[test]
    fn a_decline_count_and_its_last_reason_arrive_together() {
        let none = GeodesicDeclines::default();
        let (n, last) = geodesic_declines_to_c(&none);
        assert_eq!(n, 0);
        assert!(
            last.is_null(),
            "no decline is a null record, not a zeroed one"
        );
        let some = GeodesicDeclines {
            count: 7,
            last: Some(GeodesicDecline::NotStalled {
                stall_trials: 1,
                threshold: 2,
            }),
        };
        let (n, last) = geodesic_declines_to_c(&some);
        assert_eq!(n, 7);
        assert_eq!(
            unsafe { (*last).kind },
            EMPYREAN_GEODESIC_DECLINE_NOT_STALLED
        );
        unsafe { free_geodesic_decline(last) };
    }

    #[test]
    fn the_schedule_and_the_prior_outcome_map_every_variant() {
        let na = EMPYREAN_COUNT_NOT_APPLICABLE;
        assert_eq!(
            rejection_schedule_to_c(&RejectionScheduleRun::NotRun),
            (EMPYREAN_REJECTION_SCHEDULE_NOT_RUN, na, na, na)
        );
        assert_eq!(
            rejection_schedule_to_c(&RejectionScheduleRun::WorstFirst),
            (EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST, na, na, na)
        );
        // A schedule the caller set carries its pass and no counts; one the
        // engine chose carries both counts.
        assert_eq!(
            rejection_schedule_to_c(&RejectionScheduleRun::Simultaneous {
                from_pass: 2,
                violators_before: None,
                violators_after: None
            }),
            (EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS, 2, na, na)
        );
        assert_eq!(
            rejection_schedule_to_c(&RejectionScheduleRun::Simultaneous {
                from_pass: 0,
                violators_before: Some(11),
                violators_after: Some(3)
            }),
            (EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS, 0, 11, 3)
        );
        assert_eq!(
            prior_outcome_to_c(&PriorOutcome::Unused),
            EMPYREAN_PRIOR_OUTCOME_UNUSED
        );
        assert_eq!(
            prior_outcome_to_c(&PriorOutcome::Applied),
            EMPYREAN_PRIOR_OUTCOME_APPLIED
        );
        assert_eq!(
            prior_outcome_to_c(&PriorOutcome::DroppedAsInconsistent),
            EMPYREAN_PRIOR_OUTCOME_DROPPED_AS_INCONSISTENT
        );
    }

    #[test]
    fn the_nuisance_covariance_and_the_offsets_arrive_whole() {
        use empyrean_core::determination::NuisanceColumn;
        assert!(nuisance_covariance_to_c(&None).is_null());
        let cov = NuisanceCovariance {
            columns: vec![
                NuisanceColumn {
                    kind: NuisanceColumnKind::StationRA,
                    window_index: None,
                    obs_code: Some("675".into()),
                    unit: NuisanceUnit::Arcsec,
                },
                NuisanceColumn {
                    kind: NuisanceColumnKind::TTMinusUT1Window,
                    window_index: Some(70),
                    obs_code: None,
                    unit: NuisanceUnit::S,
                },
            ],
            packed: vec![1.0, 0.5, 2.0],
            solved_cross: vec![0.1, 0.2, 0.3, 0.4],
            solved_width: 2,
        };
        let p = nuisance_covariance_to_c(&Some(cov));
        let c = unsafe { &*p };
        assert_eq!(
            (
                c.num_columns,
                c.num_packed,
                c.num_solved_cross,
                c.solved_width
            ),
            (2, 3, 4, 2)
        );
        let cols = unsafe { std::slice::from_raw_parts(c.columns, 2) };
        assert_eq!(
            (cols[0].kind, cols[0].unit, cols[0].window_index),
            (
                EMPYREAN_NUISANCE_COLUMN_STATION_RA,
                EMPYREAN_NUISANCE_UNIT_ARCSEC,
                -1
            )
        );
        assert_eq!(text(cols[0].obs_code), "675");
        assert_eq!(
            (cols[1].kind, cols[1].unit, cols[1].window_index),
            (
                EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW,
                EMPYREAN_NUISANCE_UNIT_SECONDS,
                70
            )
        );
        assert!(cols[1].obs_code.is_null());
        assert_eq!(
            unsafe { std::slice::from_raw_parts(c.packed, 3) },
            [1.0, 0.5, 2.0]
        );
        assert_eq!(
            unsafe { std::slice::from_raw_parts(c.solved_cross, 4) },
            [0.1, 0.2, 0.3, 0.4]
        );
        unsafe { free_nuisance_covariance(p) };

        let offset = TTMinusUT1Offset {
            window_index: 70,
            window_start_mjd_ut: 36934.5,
            window_end_mjd_ut: 37025.5,
            offset_s: 0.002,
            sigma_s: 0.005,
            prior_sigma_s: 0.006,
            model_sigma_s: 0.007,
            common_fraction: 0.49,
            correlation_series: "AICAS".into(),
            correlation_resolution_days: 5.0,
            n_rows: 5,
            n_rows_fit: 4,
            significance: None,
            method: "linear".into(),
            orbit_conditioning: OffsetConditioning::Fixed,
            nuisance_column: 5,
        };
        let (p, n) = tt_minus_ut1_offsets_to_c(&[offset]);
        assert_eq!(n, 1);
        let o = unsafe { &*p };
        assert_eq!(
            (o.window_index, o.nuisance_column, o.n_rows, o.n_rows_fit),
            (70, 5, 5, 4)
        );
        assert_eq!(o.orbit_conditioning, EMPYREAN_OFFSET_CONDITIONING_FIXED);
        assert!(o.significance.is_nan(), "an absent significance is NaN");
        assert_eq!(
            (text(o.correlation_series), text(o.method)),
            ("AICAS".into(), "linear".into())
        );
        unsafe { free_tt_minus_ut1_offsets(p, n) };
        let (p, n) = tt_minus_ut1_offsets_to_c(&[]);
        assert!(p.is_null() && n == 0, "no window is a null array");
    }

    /// A failed object's slot reads nothing: every code is outside the value
    /// set, every count is not-applicable, every pointer null.
    #[test]
    fn a_failed_slot_reads_nothing() {
        let r = poisoned_od_result();
        assert_eq!((r.rejection_schedule, r.prior_outcome), (-1, -1));
        assert_eq!(r.geodesic_decline_count, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert_eq!(
            r.rejection_schedule_from_pass,
            EMPYREAN_COUNT_NOT_APPLICABLE
        );
        assert!(r.non_grav_significance.is_null() && r.nuisance_covariance.is_null());
        assert!(r.geodesic_decline_last.is_null() && r.tt_minus_ut1_offsets.is_null());
        assert_eq!(r.num_tt_minus_ut1_offsets, 0);
    }
}

/// The default weighting reaches every row as core weights it.
///
/// One arc (a CCD night of twelve rows, a second one, a night of eight rows
/// at a CCD station with two of them stating `UNK`, and four rows at another
/// station: one photographic, one CMOS) is fitted by the production request
/// of the C ABI (the VFCC2017 preset, no layer added) and by core's own
/// default, and every row's weight is compared bit for bit, with the σ source,
/// the scale and the reading behind its type. The same arc and the same values
/// are asserted through the Rust wrapper, Python and the CLI; the values pinned
/// there are the ones this test proves equal core's.
#[cfg(test)]
pub(crate) mod weights_parity {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::*;

    /// The arc's rows as PSV text (`tests/fixtures/weights_arc.psv`): four
    /// nights of a made-up object (`SYNWTS1`, no real observation) with the
    /// mode of six rows stated (two `UNK`, one `PHO`, one `CMO`).
    pub(crate) fn arc() -> String {
        let psv = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/weights_arc.psv"
        );
        std::fs::read_to_string(psv).expect("read the weights arc")
    }

    /// `(σ RA bits, σ Dec bits, σ source, scale bits, reading)` of each row.
    pub(crate) type Weight = (u64, u64, u8, u64, u8);

    #[test]
    fn a_default_fit_weights_each_row_as_core_does() {
        let ctx = try_context().expect("a data directory");
        let text = arc();

        // Core's own default, on core's own reading of the same text.
        let parsed = empyrean_core::io::ades::parse_ades(&text).expect("core parses the arc");
        // Core's own default weighting, on the configuration the C request
        // builds (so the tier, the tolerance and the rest are shared and only
        // the weighting is core's own).
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        // The rest of the request every other channel's default sends: the
        // wrapper states each of these (the zero value of some means another
        // thing at the ABI).
        cfg.max_iterations = 100;
        // The wrapper's default (the engine's 1e-10): a stated-sigma row of
        // 0.010 arcsec shows the last digits of where the fit ended.
        cfg.convergence_tol = 1e-10;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = 1;
        cfg.coorbital_enabled = 1;
        // The debiasing every other channel's default carries.
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        let mut core_cfg = build_od_config_from_c(&cfg).expect("the request builds");
        core_cfg.weighting = Some(empyrean_core::planning::WeightingConfig::empyrean_default());
        let core = empyrean_core::determination::determine(&ctx, parsed, None, &core_cfg, None)
            .expect("core fits the arc");
        let mut core_rows: Vec<Weight> = Vec::new();
        for res in core.results() {
            let fit = &res.as_ref().expect("core delivers the arc").od;
            for o in &fit.observations {
                core_rows.push((
                    o.sigma_ra_used_arcsec.to_bits(),
                    o.sigma_dec_used_arcsec.to_bits(),
                    sigma_source_to_c(&o.sigma_source),
                    o.sigma_scale_applied.to_bits(),
                    type_reading_to_c(o.modifications.type_reading.as_ref()),
                ));
            }
        }
        assert!(
            core_rows.len() > 30,
            "core delivered the arc's rows ({})",
            core_rows.len()
        );

        // The C ABI's production request: the preset, no layer added.
        let (obs_ptr, obs_n) = read_eros_observations_from(&text);
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1);
        let rows = unsafe {
            std::slice::from_raw_parts(slot.result.observations, slot.result.num_observations)
        };
        let c_rows: Vec<Weight> = rows
            .iter()
            .map(|o| {
                (
                    o.sigma_ra_used_arcsec.to_bits(),
                    o.sigma_dec_used_arcsec.to_bits(),
                    o.sigma_source,
                    o.sigma_scale_applied.to_bits(),
                    o.type_reading,
                )
            })
            .collect();
        if std::env::var("EMPYREAN_PRINT_WEIGHTS").is_ok() {
            for w in &c_rows {
                eprintln!(
                    "WEIGHT ({:#018x}, {:#018x}, {}, {:#018x}, {}),",
                    w.0, w.1, w.2, w.3, w.4
                );
            }
        }
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        assert_eq!(c_rows, core_rows, "every row's weight equals core's");

        // The arc exercises what it claims to: a night of more than four CCD
        // rows is inflated, a photographic and a CMOS row are weighted, and
        // the UNK rows say how they were read.
        assert!(
            c_rows.iter().any(|w| f64::from_bits(w.3) > 1.0),
            "a night of more than four CCD rows is deweighted"
        );
        assert_eq!(
            c_rows
                .iter()
                .filter(|w| w.4 == EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC)
                .count(),
            2,
            "the two UNK rows are read as photographic"
        );
    }

    /// The `(obs_id, sigma_ra_used, sigma_dec_used)` of every row of the arc
    /// fitted under `preset`, the rest of the request as the first test's.
    fn fit_sigmas(preset: u8) -> Vec<(String, f64, f64)> {
        let ctx = try_context().expect("a data directory");
        let (obs_ptr, obs_n) = read_eros_observations_from(&arc());
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = preset;
        cfg.weighting.sigma_policy = -1;
        cfg.max_iterations = 100;
        cfg.convergence_tol = 1e-5;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = 1;
        cfg.coorbital_enabled = 1;
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0);
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1);
        let rows = unsafe {
            std::slice::from_raw_parts(slot.result.observations, slot.result.num_observations)
        };
        let out = rows
            .iter()
            .map(|o| {
                (
                    unsafe { CStr::from_ptr(o.obs_id) }
                        .to_string_lossy()
                        .into_owned(),
                    o.sigma_ra_used_arcsec,
                    o.sigma_dec_used_arcsec,
                )
            })
            .collect();
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        out
    }

    /// The default keeps the stated σ of a Webb row (station 274, floor
    /// 0.010 arcsec); the paper alone does not list the station and weights
    /// the row at its satellite floor of 1.5 arcsec whatever it states.
    #[test]
    fn the_default_keeps_a_stated_webb_sigma_and_the_paper_alone_does_not() {
        let webb = |rows: &[(String, f64, f64)]| {
            rows.iter()
                .filter(|r| r.0.starts_with("SYNWEBB"))
                .cloned()
                .collect::<Vec<_>>()
        };
        let default = webb(&fit_sigmas(EMPYREAN_WEIGHTING_PRESET_EMPYREAN));
        assert_eq!(default.len(), 2);
        let stated = default.iter().find(|r| r.0.ends_with('1')).unwrap();
        // σ is carried as RA·cosδ and Dec through the fit's own unit
        // conversion, so the stated 0.010 returns to within its last digits;
        // the bit-for-bit comparison against core is the parity test's.
        for v in [stated.1, stated.2] {
            assert!((v - 0.010).abs() < 1e-8, "the stated σ is kept, got {v}");
        }
        let paper = webb(&fit_sigmas(EMPYREAN_WEIGHTING_PRESET_VFCC2017));
        assert_eq!(paper.len(), 2);
        for r in &paper {
            for v in [r.1, r.2] {
                assert!(
                    (v - 1.5).abs() < 1e-6,
                    "{}: the paper's satellite floor, got {v}",
                    r.0
                );
            }
        }
    }

    /// The arc with every row's `mode` (column 5) replaced by `mode`.
    fn arc_with_mode(mode: &str) -> String {
        arc()
            .lines()
            .enumerate()
            .map(|(i, line)| {
                if i < 2 {
                    return line.to_string();
                }
                let mut cols: Vec<&str> = line.split('|').collect();
                cols[5] = mode;
                cols.join("|")
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// Fit the arc with `mode` on every row under the default request and
    /// return the one failed slot's typed record.
    fn refused_with(mode: &str) -> (i32, i32, u64, String, String, Option<String>) {
        let ctx = try_context().expect("a data directory");
        let (obs_ptr, obs_n) = read_eros_observations_from(&arc_with_mode(mode));
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(
            code, EMPYREAN_DETERMINE_NONE_DELIVERED,
            "the batch is not aborted: its one object failed, by name"
        );
        let slot = unsafe { &*results.objects };
        assert_eq!(
            slot.delivered, 0,
            "a row of unknown type refuses the object"
        );
        let text = |p: *mut c_char| -> Option<String> {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };
        let d = &slot.od_detail;
        let out = (
            slot.od_error_code,
            d.category,
            d.row,
            text(d.obs_id).unwrap_or_default(),
            text(d.obs_code).unwrap_or_default(),
            text(d.mode),
        );
        assert_eq!(
            slot.od_detail.code,
            if mode.is_empty() {
                EMPYREAN_OD_DETAIL_NO_OBSERVATION_TYPE
            } else {
                EMPYREAN_OD_DETAIL_TYPE_NOT_IN_PAPER
            }
        );
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        out
    }

    /// A row with no observation type is refused by name, with its row
    /// index, observation id, station and mode, and the refusal is an
    /// invalid-argument category. Mutation: drop any of the four fields in
    /// `od_detail_to_c` and this goes red.
    #[test]
    fn a_row_with_no_type_is_refused_with_its_fields() {
        let (od_code, category, row, obs_id, obs_code, mode) = refused_with("");
        assert_eq!(od_code, EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED);
        assert_eq!(category, -1, "invalid argument");
        assert_eq!(row, 0);
        assert_eq!(obs_id, "SYNWEIGHTS000000000000001");
        assert_eq!(obs_code, "006");
        assert_eq!(mode, None, "a row that states no mode has no mode");
    }

    #[test]
    fn a_row_of_a_type_the_paper_lacks_is_refused_with_its_mode() {
        let (od_code, category, row, obs_id, obs_code, mode) = refused_with("BOGUS");
        assert_eq!(od_code, EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED);
        assert_eq!(category, -1);
        assert_eq!(row, 0);
        assert_eq!(obs_id, "SYNWEIGHTS000000000000001");
        assert_eq!(obs_code, "006");
        assert_eq!(mode.as_deref(), Some("BOGUS"));
    }
}

/// The captured-object record and the arc-block warning at the C ABI, on
/// synthetic objects about the Earth (nothing here is a catalogued object):
/// the record the C result carries equals core's for the same fit, for a
/// kept radial force, a force refused for its magnitude, and an object that
/// needs none.
#[cfg(test)]
pub(crate) mod captured_parity {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::*;
    use empyrean_core::coordinates::{CartesianCoordinates, Coordinates};
    use empyrean_core::ephemeris::{EphemerisConfig, generate_ephemeris};
    use empyrean_core::nongrav::{GFunction, NonGravModel, NonGravParams};
    use empyrean_core::observers::Observer;
    use empyrean_core::photometry::PhotometricParams;
    use empyrean_core::time::Epoch;

    const T0: f64 = 60200.0;
    const ARCSEC: f64 = std::f64::consts::PI / 648_000.0;
    const STATIONS: [&str; 3] = ["F51", "G96", "I41"];

    struct Rng(u64);
    impl Rng {
        fn normal(&mut self) -> f64 {
            let mut next = || {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as f64 / (1u64 << 53) as f64
            };
            let (u1, u2) = (next().max(1e-300), next());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// The Earth's state at `T0` plus an offset (au, au/d), ICRF about the
    /// barycentre.
    fn about_the_earth(ctx: &EmpyreanContext, d: [f64; 6]) -> [f64; 6] {
        let e = ctx
            .ephemeris_data()
            .get_state(
                Origin::Earth,
                Origin::SolarSystemBarycenter,
                Epoch::from_mjd(T0),
                empyrean_core::coordinates::Frame::ICRF,
            )
            .expect("the Earth's state");
        [
            e.x + d[0],
            e.y + d[1],
            e.z + d[2],
            e.vx + d[3],
            e.vy + d[4],
            e.vz + d[5],
        ]
    }

    /// Bound to the Earth: 0.0051 au out at 0.40 km/s.
    const BOUND: [f64; 6] = [0.004, 0.003, 0.001, 1e-4, -2e-4, 0.5e-4];
    /// The radial coefficient (au/d^2) the arc feels at many times its noise.
    const A1: f64 = 1e-9;

    fn truth_orbit(ctx: &EmpyreanContext, id: &str, a1: f64, h: f64) -> Orbits<AU> {
        let s = about_the_earth(ctx, BOUND);
        let c = CartesianCoordinates::new(
            Epoch::from_mjd(T0),
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            empyrean_core::coordinates::Frame::ICRF,
            Origin::SolarSystemBarycenter,
        );
        let mut orbit =
            Orbits::new(vec![id.to_string()], vec![Coordinates::Cartesian(c)]).expect("orbits");
        if a1 != 0.0 {
            orbit.set_non_grav_params(
                0,
                Some(NonGravParams {
                    a1,
                    a2: 0.0,
                    a3: 0.0,
                    model: NonGravModel::MarsdenSekanina(GFunction::inverse_square()),
                    dt: None,
                }),
            );
        }
        orbit.set_photometric_params(0, Some(PhotometricParams::hg(h, 0.15)));
        orbit
    }

    /// Two rows a night for 40 nights from three stations in turn, 0.3
    /// arcsec and 0.1 mag of noise, as PSV text.
    fn arc(ctx: &EmpyreanContext, id: &str, a1: f64, h: f64, seed: u64) -> String {
        let truth = truth_orbit(ctx, id, a1, h);
        let mut rng = Rng(seed);
        let mut out = String::from(
            "# version=2022\npermID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|mag|rmsMag|band\n",
        );
        for night in 0..40 {
            for k in 0..2 {
                let t = T0 + night as f64 + 0.37 * (night % 5) as f64 / 5.0 + 0.03 * k as f64;
                let code = STATIONS[night % 3];
                let observer =
                    Observer::from_obs_code(code, Epoch::from_mjd(t), ctx.ephemeris_data())
                        .expect("observer");
                let eph = generate_ephemeris(
                    ctx,
                    &truth,
                    std::slice::from_ref(&observer),
                    &EphemerisConfig {
                        compute_diagnostics: true,
                        ..EphemerisConfig::default()
                    },
                )
                .expect("ephemeris")
                .ephemeris;
                let c = eph.coordinates()[0];
                let (mut ra, mut dec) = (c.lon.to_radians(), c.lat.to_radians());
                dec += 0.3 * rng.normal() * ARCSEC;
                ra += 0.3 * rng.normal() * ARCSEC / dec.cos();
                let mag = eph.mag(0).expect("a predicted magnitude") + 0.1 * rng.normal();
                let stamp = Epoch::from_mjd(t)
                    .to_utc()
                    .and_then(|e| e.to_iso())
                    .expect("a UTC stamp");
                out.push_str(&format!(
                    "{id}|CCD|{code}|{stamp}|{:.9}|{:.9}|0.3|0.3|{mag:.3}|0.1|V\n",
                    ra.to_degrees().rem_euclid(360.0),
                    dec.to_degrees()
                ));
            }
        }
        out
    }

    fn start_orbit(ctx: &EmpyreanContext, id: &std::ffi::CStr) -> EmpyreanOrbit {
        let mut s = about_the_earth(ctx, BOUND);
        s[0] += 7e-6;
        s[1] -= 5e-6;
        s[5] += 6e-7;
        let mut cov = [[0.0; 6]; 6];
        for i in 0..3 {
            cov[i][i] = 1e-8;
            cov[i + 3][i + 3] = 1e-10;
        }
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = crate::CoordinateState {
            epoch_mjd_tdb: T0,
            elements: s,
            covariance: cov,
            has_covariance: 1,
            representation: EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: frame_to_int(empyrean_core::coordinates::Frame::ICRF),
            origin: Origin::SolarSystemBarycenter.naif_id(),
        };
        orbit.orbit_id = id.as_ptr();
        orbit.object_id = id.as_ptr();
        orbit.non_grav_dt = f64::NAN;
        orbit.h_mag = f64::NAN;
        orbit.slope1 = f64::NAN;
        orbit.slope2 = f64::NAN;
        orbit.covariance = crate::joint::empty_packed_joint();
        orbit
    }

    /// The request every channel's default sends, debiasing off (the rows
    /// state no catalogue).
    fn request() -> EmpyreanODConfig {
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.max_iterations = 100;
        cfg.convergence_tol = 1e-5;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = 1;
        cfg.coorbital_enabled = 1;
        cfg
    }

    /// Fit `text` from the starting orbit through the C ABI and through core
    /// on the same request; return both records.
    fn both(
        id: &str,
        text: &str,
    ) -> (
        captured::NonGravSelection,
        Option<captured::CrAreaToMass>,
        EmpyreanDetermineResults,
        *mut EmpyreanObservation,
        usize,
    ) {
        let ctx = try_context().expect("a data directory");
        let cid = CString::new(id).unwrap();
        let init = start_orbit(&ctx, &cid);
        let cfg = request();
        let mut core_cfg = build_od_config_from_c(&cfg).expect("the request builds");
        core_cfg.weighting = Some(empyrean_core::planning::WeightingConfig::empyrean_default());
        let parsed = empyrean_core::io::ades::parse_ades(text).expect("core parses the arc");
        let mut map: HashMap<String, Orbits<AU>> = HashMap::new();
        map.insert(
            id.to_string(),
            empyrean_orbit_to_orbits(&init, id).expect("the start"),
        );
        let core = determine(&ctx, parsed, Some(&map), &core_cfg, None).expect("core fits");
        let fit = &core.results()[0].as_ref().expect("core delivers").od;
        let core_sel = fit
            .non_grav_selection
            .clone()
            .expect("core ran the selection");
        let core_cr = fit.cr_area_to_mass;

        let (obs_ptr, obs_n) = read_eros_observations_from(text);
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &init,
                1,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        (core_sel, core_cr, results, obs_ptr, obs_n)
    }

    fn cstr(p: *const c_char) -> String {
        assert!(!p.is_null());
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// The C record equals core's for one fit: the capture check, every
    /// candidate with its outcome, the radial test, the delivered model and
    /// the area-to-mass, to the bit.
    fn assert_record_equals(id: &str, a1: f64, h: f64, seed: u64) -> (u32, usize) {
        let ctx = try_context().expect("a data directory");
        let text = arc(&ctx, id, a1, h, seed);
        let (sel, cr, mut results, obs_ptr, obs_n) = both(id, &text);
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1);
        let r = &slot.result;
        assert!(!r.non_grav_selection.is_null(), "the record crosses");
        let c = unsafe { &*r.non_grav_selection };
        match &sel.capture {
            captured::CaptureCheck::Bound(e) => {
                assert_eq!(c.capture, EMPYREAN_CAPTURE_CHECK_BOUND);
                assert_eq!(c.capture_body_naif_id, e.body.naif_id());
                assert_eq!(
                    c.capture_epoch_mjd_tdb.to_bits(),
                    e.epoch.mjd_tdb().to_bits()
                );
            }
            captured::CaptureCheck::NotBound => {
                assert_eq!(c.capture, EMPYREAN_CAPTURE_CHECK_NOT_BOUND)
            }
            other => panic!("unexpected check {other:?}"),
        }
        assert_eq!(c.num_candidates, sel.candidates.len());
        let cands = unsafe { std::slice::from_raw_parts(c.candidates, c.num_candidates) };
        for (cc, kc) in cands.iter().zip(&sel.candidates) {
            assert_eq!(cc.fits, kc.fits as u64);
            let want = match &kc.outcome {
                captured::CandidateOutcome::Kept => EMPYREAN_CANDIDATE_OUTCOME_KEPT,
                captured::CandidateOutcome::NotSignificant => {
                    EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT
                }
                captured::CandidateOutcome::Refused(_) => EMPYREAN_CANDIDATE_OUTCOME_REFUSED,
                captured::CandidateOutcome::DidNotConverge(_) => {
                    EMPYREAN_CANDIDATE_OUTCOME_DID_NOT_CONVERGE
                }
                _ => unreachable!(),
            };
            assert_eq!(cc.outcome, want);
            if let captured::CandidateOutcome::Refused(
                captured::CandidateRefusal::ImplausibleMagnitude(m),
            ) = &kc.outcome
            {
                assert_eq!(cc.refusal, EMPYREAN_CANDIDATE_REFUSAL_IMPLAUSIBLE_MAGNITUDE);
                assert_eq!(cc.magnitude.max_a1.to_bits(), m.max_a1.to_bits());
                assert_eq!(cc.magnitude.h.to_bits(), m.h.to_bits());
            }
        }
        assert_eq!(c.gravity_only_fits, sel.gravity_only_fits as u64);
        assert_eq!(c.solves, sel.solves as u64);
        assert_eq!(
            c.gravity_only_refit_improved,
            u8::from(sel.gravity_only_refit_improved)
        );
        match &sel.test {
            Some(t) => {
                assert_eq!(c.has_test, 1);
                assert_eq!(c.test.statistic.to_bits(), t.statistic.to_bits());
                assert_eq!(c.test.wald.to_bits(), t.wald.to_bits());
                assert_eq!(c.test.critical.to_bits(), t.critical.to_bits());
                assert_eq!(c.test.a1.to_bits(), t.a1.to_bits());
                assert_eq!(c.test.sigma_a1.to_bits(), t.sigma_a1.to_bits());
                assert_eq!(c.test.rows, t.rows as u64);
                assert_eq!(c.test.has_magnitude, u8::from(t.magnitude.is_some()));
            }
            None => assert_eq!(c.has_test, 0),
        }
        let delivered_radial = matches!(
            sel.delivered,
            captured::NonGravCandidateModel::Radial { .. }
        );
        assert_eq!(
            c.delivered_model,
            if delivered_radial {
                EMPYREAN_NON_GRAV_CANDIDATE_MODEL_RADIAL
            } else {
                EMPYREAN_NON_GRAV_CANDIDATE_MODEL_GRAVITY_ONLY
            }
        );
        match cr {
            Some(k) => {
                assert_eq!(r.cr_area_to_mass.to_bits(), k.value.to_bits());
                assert_eq!(r.cr_area_to_mass_sigma.to_bits(), k.sigma.to_bits());
            }
            None => assert!(r.cr_area_to_mass.is_nan() && r.cr_area_to_mass_sigma.is_nan()),
        }
        let n_candidates = c.num_candidates;
        let outcome = cands.first().map_or(0, |c| c.outcome as u32);
        let _ = cstr; // the failure strings are covered by the unit tests
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        (outcome, n_candidates)
    }

    /// Writes the arc of the first case where the other channels read it.
    #[test]
    fn write_the_captured_arc_fixture() {
        let Ok(path) = std::env::var("EMPYREAN_WRITE_CAPTURED_ARC") else {
            return;
        };
        let ctx = try_context().expect("a data directory");
        std::fs::write(path, arc(&ctx, "91004", A1, 28.0, 0x5eed_0004)).unwrap();
    }

    #[test]
    fn a_kept_radial_force_crosses_the_abi_equal_to_cores() {
        let (outcome, n) = assert_record_equals("91004", A1, 28.0, 0x5eed_0004);
        assert_eq!(outcome as i32, EMPYREAN_CANDIDATE_OUTCOME_KEPT);
        assert!(n >= 1);
    }

    #[test]
    fn a_force_too_large_for_the_brightness_crosses_as_a_named_refusal() {
        let (outcome, _) = assert_record_equals("91005", A1, 15.0, 0x5eed_0005);
        assert_eq!(outcome as i32, EMPYREAN_CANDIDATE_OUTCOME_REFUSED);
    }

    #[test]
    fn a_bound_object_with_no_radial_force_crosses_as_not_significant() {
        let (outcome, _) = assert_record_equals("91006", 0.0, 28.0, 0x5eed_0006);
        assert_eq!(outcome as i32, EMPYREAN_CANDIDATE_OUTCOME_NOT_SIGNIFICANT);
    }
}

/// The nine archive columns, the deprecation mark and the acceptability
/// verdict at the C ABI, on the weights arc (see `weights_parity`).
#[cfg(test)]
pub(crate) mod deprecated_rows {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::weights_parity::arc;
    use super::*;

    /// The arc of `weights_parity` with the nine archive columns appended:
    /// data row 0 states all of them, data row 3 states the deprecation mark.
    pub(crate) fn archive_arc() -> String {
        let mut out = Vec::new();
        for (i, line) in arc().lines().enumerate() {
            out.push(match i {
                0 => line.to_string(),
                1 => format!(
                    "{line}|trkMPC|precRA|precDec|uncTime|ref|disc|subFrm|subFmt|deprecated"
                ),
                2 => format!("{line}|T0001|0.0005|0.005|0.25|2024MPEC-A01|*|ICRF_AU|XML|"),
                5 => format!("{line}|||||||||X"),
                _ => format!("{line}|||||||||"),
            });
        }
        out.join("\n") + "\n"
    }

    fn text(p: *mut c_char) -> Option<String> {
        (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    /// The nine columns a row states cross the ABI both ways: out of the
    /// reader equal to core's own reading, and through the copy and back
    /// into core's observation. An unstated column is null or NaN, never an
    /// empty string or zero.
    ///
    /// Mutations that must fail it: drop one column from the reader's
    /// marshaling, from the copy, or from `c_observations_to_optical`.
    #[test]
    fn the_nine_archive_columns_cross_the_abi() {
        let text_arc = archive_arc();
        let core = empyrean_core::io::ades::parse_ades(&text_arc).expect("core parses the arc");
        let core_rows = &core.optical;
        let (obs_ptr, obs_n) = read_eros_observations_from(&text_arc);
        let rows = unsafe { std::slice::from_raw_parts(obs_ptr, obs_n) };
        assert_eq!(rows.len(), core_rows.len());
        let r = &rows[0];
        assert_eq!(text(r.trk_mpc).as_deref(), Some("T0001"));
        assert_eq!(r.prec_ra, 0.0005);
        assert_eq!(r.prec_dec, 0.005);
        assert_eq!(r.unc_time, 0.25);
        assert_eq!(text(r.reference).as_deref(), Some("2024MPEC-A01"));
        assert_eq!(text(r.disc).as_deref(), Some("*"));
        assert_eq!(text(r.sub_frm).as_deref(), Some("ICRF_AU"));
        assert_eq!(text(r.sub_fmt).as_deref(), Some("XML"));
        assert!(text(r.deprecated).is_none());
        assert_eq!(text(rows[3].deprecated).as_deref(), Some("X"));
        assert!(text(rows[1].trk_mpc).is_none());
        assert!(rows[1].prec_ra.is_nan() && rows[1].unc_time.is_nan());
        assert_eq!(rows.iter().filter(|o| !o.deprecated.is_null()).count(), 1);

        // Through the copy, then back into core's own observation.
        let mut copy_ptr: *mut EmpyreanObservation = std::ptr::null_mut();
        let mut copy_n = 0usize;
        let code =
            unsafe { empyrean_observations_from_array(obs_ptr, obs_n, &mut copy_ptr, &mut copy_n) };
        assert_eq!(code, 0);
        let copy = unsafe { std::slice::from_raw_parts(copy_ptr, copy_n) };
        let back = c_observations_to_optical(copy).expect("back into core's observation");
        for (i, (b, c)) in back.iter().zip(core_rows.iter()).enumerate() {
            assert_eq!(b.trk_mpc, c.trk_mpc, "row {i} trkMPC");
            assert_eq!(b.prec_ra, c.prec_ra, "row {i} precRA");
            assert_eq!(b.prec_dec, c.prec_dec, "row {i} precDec");
            assert_eq!(b.unc_time, c.unc_time, "row {i} uncTime");
            assert_eq!(b.reference, c.reference, "row {i} ref");
            assert_eq!(b.disc, c.disc, "row {i} disc");
            assert_eq!(b.sub_frm, c.sub_frm, "row {i} subFrm");
            assert_eq!(b.sub_fmt, c.sub_fmt, "row {i} subFmt");
            assert_eq!(b.deprecated, c.deprecated, "row {i} deprecated");
        }
        unsafe {
            empyrean_observations_free(copy_ptr, copy_n);
            empyrean_observations_free(obs_ptr, obs_n);
        }
    }

    /// A deprecated row comes back as a named, unselected row; every row's
    /// rejection reason and selection, and the acceptability verdict's four
    /// parts, equal core's for the same fit.
    ///
    /// Mutations that must fail it: leave `deprecated` out of the
    /// conversion into core's observation (the row is fitted); map reason 17
    /// to `NOT_EVALUATED`; drop `residuals_acceptable` or the coverage fields
    /// from `acceptability_to_c`.
    #[test]
    fn a_deprecated_row_is_named_and_the_verdict_equals_cores() {
        let ctx = try_context().expect("a data directory");
        let text_arc = archive_arc();
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.max_iterations = 100;
        cfg.convergence_tol = 1e-5;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = 1;
        cfg.coorbital_enabled = 1;
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        let mut core_cfg = build_od_config_from_c(&cfg).expect("the request builds");
        core_cfg.weighting = Some(empyrean_core::planning::WeightingConfig::empyrean_default());
        let parsed = empyrean_core::io::ades::parse_ades(&text_arc).expect("core parses");
        let core = determine(&ctx, parsed, None, &core_cfg, None).expect("core fits");
        let fit = &core.results()[0].as_ref().expect("core delivers").od;

        let (obs_ptr, obs_n) = read_eros_observations_from(&text_arc);
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1);
        let c_rows = unsafe {
            std::slice::from_raw_parts(slot.result.observations, slot.result.num_observations)
        };
        assert_eq!(c_rows.len(), fit.observations.len());
        for (c, k) in c_rows.iter().zip(&fit.observations) {
            let want = k
                .rejection
                .as_ref()
                .map_or(EMPYREAN_REJECTION_NOT_EVALUATED, |d| {
                    rejection_reason_to_c(&d.reason)
                });
            assert_eq!(c.rejection_reason, want);
            assert_eq!(c.selected, u8::from(k.selected));
        }
        let named: Vec<_> = c_rows
            .iter()
            .filter(|c| c.rejection_reason == EMPYREAN_REJECTION_DEPRECATED_OBSERVATION)
            .collect();
        assert_eq!(named.len(), 1, "exactly the marked row");
        assert_eq!(named[0].selected, 0);

        let a = &slot.result.acceptability;
        let k = &fit.acceptability;
        assert_eq!(a.residuals_acceptable, u8::from(k.residuals_acceptable));
        assert_eq!(a.kept_coverage_ok, u8::from(k.kept_coverage_ok));
        assert_eq!(
            a.kept_coverage_value.to_bits(),
            k.kept_coverage_value.to_bits()
        );
        assert_eq!(
            a.kept_coverage_threshold.to_bits(),
            k.kept_coverage_threshold.to_bits()
        );
        assert_eq!(a.fit_acceptable, u8::from(k.fit_acceptable));
        assert_eq!(
            a.fit_acceptable,
            a.residuals_acceptable & a.kept_coverage_ok,
            "the verdict is its two parts"
        );
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
    }
}

/// The engine's refusal of a flight row, named at the C ABI with its fields.
#[cfg(test)]
mod flight_row_refusals {
    use super::*;
    use empyrean_core::Origin;
    use empyrean_core::determination::FlightRowRefusal;
    use empyrean_core::time::Epoch;

    fn refused(reason: FlightRowRefusal) -> DetermineError {
        DetermineError::OD(ODError::FlightRowRefused {
            orbit_id: "99942".to_string(),
            stage: "output epoch propagation",
            epoch: Epoch::from_mjd(62240.5),
            reason,
        })
    }

    fn text(p: *mut c_char) -> Option<String> {
        (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    /// The impact, the egress and the struck component each have a code of
    /// their own (92 for the error, 3 to 5 for the refusal), category
    /// convergence (-4), and every field the engine names.
    ///
    /// Mutations that must fail it: drop the `FlightRowRefused` arm of
    /// `od_error_to_c` (code 255); read a body or an epoch from the wrong
    /// variant; leave `component` or `periapsis_altitude_km` unset.
    #[test]
    fn each_surface_refusal_is_named_with_its_fields() {
        let e = refused(FlightRowRefusal::RowPastNominalImpact {
            impact_epoch: Epoch::from_mjd(62240.25),
            body_origin: Origin::Earth,
        });
        let DetermineError::OD(od) = &e else {
            unreachable!()
        };
        assert_eq!(od_error_to_c(od), EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED);
        assert_eq!(EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED, 92);
        let mut d = od_detail_to_c(&e);
        assert_eq!(d.code, EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT);
        assert_eq!(d.category, -4, "convergence");
        assert_eq!(text(d.orbit_id).as_deref(), Some("99942"));
        assert_eq!(text(d.stage).as_deref(), Some("output epoch propagation"));
        assert_eq!(d.epoch_mjd_tdb, 62240.5);
        assert_eq!(d.event_epoch_mjd_tdb, 62240.25);
        assert_eq!(text(d.body_origin).as_deref(), Some("Earth"));
        assert_eq!(d.component, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert!(d.periapsis_altitude_km.is_nan());
        unsafe { free_od_detail(&mut d) };

        let e = refused(FlightRowRefusal::RowBeforeNominalEgress {
            egress_epoch: Epoch::from_mjd(62239.75),
            body_origin: Origin::Moon,
        });
        let mut d = od_detail_to_c(&e);
        assert_eq!(d.code, EMPYREAN_OD_DETAIL_ROW_BEFORE_NOMINAL_EGRESS);
        assert_eq!(d.category, -4);
        assert_eq!(d.event_epoch_mjd_tdb, 62239.75);
        assert_eq!(text(d.body_origin).as_deref(), Some("Moon"));
        unsafe { free_od_detail(&mut d) };

        let e = refused(FlightRowRefusal::RowPastStruckComponent {
            split_epoch: Epoch::from_mjd(62240.125),
            body_origin: Origin::Earth,
            component: 3,
            periapsis_altitude_km: -412.5,
        });
        let mut d = od_detail_to_c(&e);
        assert_eq!(d.code, EMPYREAN_OD_DETAIL_ROW_PAST_STRUCK_COMPONENT);
        assert_eq!(
            d.category, -4,
            "a struck component is a convergence refusal"
        );
        assert_eq!(d.event_epoch_mjd_tdb, 62240.125);
        assert_eq!(d.component, 3);
        assert_eq!(d.periapsis_altitude_km, -412.5);
        unsafe { free_od_detail(&mut d) };
    }

    /// A refusal scott does not name is category unrecognised (-6) carrying
    /// the engine's own text, never one of the axes or one of the three.
    ///
    /// Mutation that must fail it: map `Unrecognized` onto a surface code, or
    /// drop the message.
    #[test]
    fn an_unnamed_refusal_is_unrecognised_with_its_message() {
        let e = refused(FlightRowRefusal::Unrecognized(
            empyrean_core::propagation::UncertaintyError::NoInitialCovariance,
        ));
        let mut d = od_detail_to_c(&e);
        assert_eq!(d.code, EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED);
        assert_eq!(d.category, EMPYREAN_ERROR_CATEGORY_UNRECOGNIZED);
        assert_eq!(d.category, -6);
        let msg = text(d.message).expect("the message");
        assert!(!msg.is_empty());
        let want = match empyrean_core::determination::determine_error_category(&e) {
            empyrean_core::determination::DeterminationErrorCategory::Unrecognised { message } => {
                message
            }
            other => panic!("core reads this as {other:?}"),
        };
        assert_eq!(msg, want, "the message is core's own");
        assert_eq!(text(d.orbit_id).as_deref(), Some("99942"));
        assert_eq!(d.epoch_mjd_tdb, 62240.5);
        unsafe { free_od_detail(&mut d) };
    }
}

/// Every weighting and rejection control reaches the fit as core's does.
///
/// One request per control is run through the C ABI and through core's own
/// types, built by hand (not through this crate's decoding), on the weights
/// arc; the two fits are compared bit for bit: every row's σ and scale, which
/// rows were kept, and the fit's residual RMS and reduced χ². The digest of
/// each case is printed with `EMPYREAN_PRINT_DIGESTS=1`; the Rust wrapper, the
/// Python layer and the CLI pin the same digests, so a control that reaches
/// core through one channel reaches it through all four.
#[cfg(test)]
pub(crate) mod controls_parity {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::weights_parity::arc;
    use super::*;
    use empyrean_core::determination::{
        AdaptiveRejectionConfig, CMC2003Config, NightlyDeweighting, NightlyScope,
        RejectionSchedule, SigmaScope,
    };

    /// The weights arc with three rows moved off the orbit: data row 12 by
    /// +0.01 deg of RA (36 arcsec), row 18 by +0.002 deg (7.2 arcsec) and
    /// row 25 by +0.0008 deg (2.9 arcsec), so that a gross error, a blunder
    /// and a statistical outlier are each in the arc. The channels move the
    /// same rows by the same amounts. The arc's rows carry seeded noise of
    /// 1 arcsec (the preset's CCD sigma), so the moves are 36, 7.2 and 2.9
    /// sigma of the noise; the default fit leaves out the first two.
    pub(crate) fn outlier_arc(swamped: bool) -> String {
        let mut moves: Vec<(usize, f64)> = vec![(12, 0.01), (18, 0.002), (25, 0.0008)];
        if swamped {
            // Ten consecutive rows of one night by 2.2 arcsec of RA, a block
            // the worst-first removal cannot clear one row at a time.
            moves.extend((14..=24).filter(|r| *r != 18).map(|r| (r, 0.003)));
        }
        arc()
            .lines()
            .enumerate()
            .map(|(i, line)| {
                let Some(row) = i.checked_sub(2) else {
                    return line.to_string();
                };
                let mut cols: Vec<String> = line.split('|').map(str::to_string).collect();
                if let Some((_, d)) = moves.iter().find(|(r, _)| *r == row) {
                    let ra: f64 = cols[9].parse().expect("an RA in degrees");
                    cols[9] = format!("{:.5}", ra + d);
                }
                // Four rows state a sigma of 3 arcsec (rmsRA, rmsDec), above
                // what the preset gives them, so that the sigma policy has a
                // stated value to keep, floor or replace.
                if (3..=6).contains(&row) {
                    cols[11] = "3.0".to_string();
                    cols[12] = "3.0".to_string();
                }
                cols.join("|")
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// What of a fit the channels compare.
    #[derive(Debug, Clone, PartialEq)]
    pub(crate) struct Digest {
        /// `(σ RA bits, σ Dec bits, scale bits, kept)` per row.
        pub rows: Vec<(u64, u64, u64, bool)>,
        /// `(rms RA, rms Dec, reduced χ²)` bits and the number kept.
        pub fit: (u64, u64, u64, usize),
        /// The delivered orbit (x, y, z, vx, vy, vz) and the diagonal of its
        /// covariance, as bits: the information matrix a non-Gaussian fit
        /// inverts moves the covariance and not the rows.
        pub orbit: [u64; 12],
        /// The removal schedule the fit reports (`not_run`, `worst_first`,
        /// `simultaneous`). Compared here against core; not in the digest the
        /// other channels pin, which carry it in the fit record only.
        pub schedule: String,
        /// The rejection kind the fit states and whether it ran.
        pub kind: (u8, bool),
        /// `RejectionCapReached` warnings the fit carries.
        pub cap_warnings: usize,
        /// Rejection passes the fit made (not carried by every channel).
        pub passes: usize,
    }

    /// FNV-1a over the digest, the value the channels pin.
    pub(crate) fn fnv(d: &Digest) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        for r in &d.rows {
            eat(r.0);
            eat(r.1);
            eat(r.2);
            eat(u64::from(r.3));
        }
        eat(d.fit.0);
        eat(d.fit.1);
        eat(d.fit.2);
        eat(d.fit.3 as u64);
        for v in d.orbit {
            eat(v);
        }
        eat(u64::from(d.kind.0));
        eat(u64::from(d.kind.1));
        eat(d.cap_warnings as u64);
        h
    }

    fn orbit_bits(elements: &[f64; 6], covariance: &[[f64; 6]; 6]) -> [u64; 12] {
        let mut o = [0u64; 12];
        for i in 0..6 {
            o[i] = elements[i].to_bits();
            o[6 + i] = covariance[i][i].to_bits();
        }
        o
    }

    fn schedule_name(code: i32) -> &'static str {
        match code {
            EMPYREAN_REJECTION_SCHEDULE_NOT_RUN => "not_run",
            EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST => "worst_first",
            EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS => "simultaneous",
            other => panic!("unknown schedule code {other}"),
        }
    }

    fn rule(code: &[u8; 4], sigma: Option<f64>, scope: u8, scale: f64) -> EmpyreanWeightingLayer {
        EmpyreanWeightingLayer {
            kind: EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE,
            obs_code: *code,
            sigma_ra_arcsec: sigma.unwrap_or(f64::NAN),
            sigma_dec_arcsec: sigma.unwrap_or(f64::NAN),
            start_epoch_mjd_tdb: f64::NAN,
            end_epoch_mjd_tdb: f64::NAN,
            scale,
            max_gap_days: 0.0,
            has_noise_model: 0,
            noise_model: EmpyreanNoiseModel {
                tag: EMPYREAN_NOISE_MODEL_GAUSSIAN,
                nu: 0.0,
            },
            nightly_scope: EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
            sigma_scope: scope,
            nightly_scheme: EMPYREAN_NIGHTLY_SCHEME_PAPER,
        }
    }

    fn core_rule(
        code: &str,
        sigma: Option<f64>,
        scope: SigmaScope,
        scale: f64,
    ) -> empyrean_core::determination::WeightingLayer {
        empyrean_core::determination::WeightingLayer::ObservatoryRule {
            obs_code: code.to_string(),
            sigma: sigma.map(|s| [s, s]),
            sigma_scope: scope,
            start_epoch: None,
            end_epoch: None,
            scale,
            preset: None,
            noise_model: None,
        }
    }

    /// One control: the C request and core's hand-built equivalent.
    pub(crate) struct Case {
        pub name: &'static str,
        /// Whether the case runs on the swamped arc.
        pub swamped: bool,
        pub c: fn(&mut EmpyreanODConfig, &mut Vec<EmpyreanWeightingLayer>),
        pub core: fn(&mut empyrean_core::determination::ODConfig),
    }

    fn core_default_weighting() -> empyrean_core::determination::WeightingConfig {
        empyrean_core::determination::WeightingConfig::empyrean_default()
    }

    fn strip_nightly(w: &mut empyrean_core::determination::WeightingConfig) {
        w.layers.retain(|l| {
            !matches!(
                l,
                empyrean_core::determination::WeightingLayer::NightlyDeweighting { .. }
            )
        });
    }

    fn blunder_student(cfg: &mut EmpyreanODConfig) {
        cfg.weighting.noise_model = EmpyreanNoiseModel {
            tag: EMPYREAN_NOISE_MODEL_STUDENT_T,
            nu: 4.0,
        };
        cfg.weighting.covariance_information = EMPYREAN_COVARIANCE_INFORMATION_EXPECTED;
        cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
        cfg.rejection.kind = EMPYREAN_REJECTION_KIND_BLUNDER;
    }

    /// The controls. Each closure pair states one request twice.
    pub(crate) fn cases() -> Vec<Case> {
        vec![
            Case {
                name: "default",
                swamped: false,
                c: |_, _| {},
                core: |c| c.weighting = Some(core_default_weighting()),
            },
            Case {
                name: "nightly_off",
                swamped: false,
                c: |cfg, _| cfg.weighting.preset_nightly_off = 1,
                core: |c| {
                    let mut w = core_default_weighting();
                    strip_nightly(&mut w);
                    c.weighting = Some(w);
                },
            },
            Case {
                name: "nightly_full_batch",
                swamped: false,
                c: |cfg, layers| {
                    let mut l = rule(b"\0\0\0\0", None, 0, 0.0);
                    l.kind = EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING;
                    l.sigma_ra_arcsec = 0.0;
                    l.sigma_dec_arcsec = 0.0;
                    l.max_gap_days = 0.5;
                    l.nightly_scope = EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS;
                    l.nightly_scheme = EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH;
                    layers.push(l);
                    let _ = cfg;
                },
                core: |c| {
                    let mut w = core_default_weighting();
                    strip_nightly(&mut w);
                    c.weighting = Some(w.with_user_layers_first(vec![
                        empyrean_core::determination::WeightingLayer::NightlyDeweighting {
                            max_gap_days: 0.5,
                            scheme: NightlyDeweighting::FullBatch,
                            scope: NightlyScope::CcdRows,
                        },
                    ]));
                },
            },
            Case {
                name: "nightly_gap",
                swamped: false,
                c: |_, layers| {
                    let mut l = rule(b"\0\0\0\0", None, 0, 0.0);
                    l.kind = EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING;
                    l.sigma_ra_arcsec = 0.0;
                    l.sigma_dec_arcsec = 0.0;
                    l.max_gap_days = 0.0005;
                    l.nightly_scope = EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW;
                    layers.push(l);
                },
                core: |c| {
                    let mut w = core_default_weighting();
                    strip_nightly(&mut w);
                    c.weighting = Some(w.with_user_layers_first(vec![
                        empyrean_core::determination::WeightingLayer::NightlyDeweighting {
                            max_gap_days: 0.0005,
                            scheme: NightlyDeweighting::VFCC2017,
                            scope: NightlyScope::EveryRow,
                        },
                    ]));
                },
            },
            Case {
                name: "sigma_scope_every_row",
                swamped: false,
                c: |_, layers| {
                    layers.push(rule(
                        b"274\0",
                        Some(0.5),
                        EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
                        1.0,
                    ))
                },
                core: |c| {
                    c.weighting =
                        Some(
                            core_default_weighting().with_user_layers_first(vec![core_rule(
                                "274",
                                Some(0.5),
                                SigmaScope::EveryRow,
                                1.0,
                            )]),
                        );
                },
            },
            Case {
                name: "sigma_scope_stated_only",
                swamped: false,
                c: |_, layers| {
                    layers.push(rule(
                        b"274\0",
                        Some(0.5),
                        EMPYREAN_SIGMA_SCOPE_STATED_ONLY,
                        1.0,
                    ))
                },
                core: |c| {
                    c.weighting =
                        Some(
                            core_default_weighting().with_user_layers_first(vec![core_rule(
                                "274",
                                Some(0.5),
                                SigmaScope::StatedOnly,
                                1.0,
                            )]),
                        );
                },
            },
            Case {
                name: "rule_without_sigma",
                swamped: false,
                c: |_, layers| {
                    layers.push(rule(b"274\0", None, EMPYREAN_SIGMA_SCOPE_EVERY_ROW, 2.0))
                },
                core: |c| {
                    c.weighting =
                        Some(
                            core_default_weighting().with_user_layers_first(vec![core_rule(
                                "274",
                                None,
                                SigmaScope::EveryRow,
                                2.0,
                            )]),
                        );
                },
            },
            Case {
                name: "sigma_policy_replace",
                swamped: false,
                c: |cfg, _| {
                    cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_VFCC2017;
                    cfg.weighting.sigma_policy = EMPYREAN_SIGMA_POLICY_REPLACE;
                },
                core: |c| {
                    let mut w =
                        empyrean_core::determination::WeightingConfig::veres_farnocchia_chesley_chamberlin_2017();
                    w.sigma_policy = empyrean_core::determination::SigmaPolicy::Replace;
                    c.weighting = Some(w);
                },
            },
            Case {
                name: "sigma_policy_default_only",
                swamped: false,
                c: |cfg, _| {
                    cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_VFCC2017;
                    cfg.weighting.sigma_policy = EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY;
                },
                core: |c| {
                    let mut w =
                        empyrean_core::determination::WeightingConfig::veres_farnocchia_chesley_chamberlin_2017();
                    w.sigma_policy = empyrean_core::determination::SigmaPolicy::DefaultOnly;
                    c.weighting = Some(w);
                },
            },
            Case {
                name: "student_t_blunder_expected",
                swamped: false,
                c: |cfg, _| blunder_student(cfg),
                core: |c| {
                    let mut w = core_default_weighting();
                    w.noise_model = empyrean_core::determination::NoiseModel::StudentT { nu: 4.0 };
                    w.covariance_information =
                        empyrean_core::determination::CovarianceInformation::Expected;
                    c.weighting = Some(w);
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Blunder,
                        schedule: None,
                    };
                },
            },
            Case {
                name: "rejection_cmc2003",
                swamped: false,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.kind = EMPYREAN_REJECTION_KIND_CMC2003;
                    cfg.rejection.chi2_rej = 200.0;
                    cfg.rejection.chi2_rec = 100.0;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::CMC2003(CMC2003Config {
                            chi2_rej: 200.0,
                            chi2_rec: 100.0,
                        }),
                        schedule: None,
                    };
                },
            },
            Case {
                name: "rejection_blunder",
                swamped: false,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.kind = EMPYREAN_REJECTION_KIND_BLUNDER;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Blunder,
                        schedule: None,
                    };
                },
            },
            Case {
                name: "rejection_adaptive_worst_first",
                swamped: false,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.chi2_base = 2.5;
                    cfg.rejection.lambda = 20.0;
                    cfg.rejection.max_threshold = 3.0;
                    cfg.rejection.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Adaptive(
                            AdaptiveRejectionConfig {
                                chi2_base: 2.5,
                                lambda: 20.0,
                                max_threshold: 3.0,
                            },
                        ),
                        schedule: Some(RejectionSchedule::WorstFirst),
                    };
                },
            },
            Case {
                name: "rejection_adaptive_simultaneous",
                swamped: false,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.chi2_base = 2.5;
                    cfg.rejection.lambda = 20.0;
                    cfg.rejection.max_threshold = 3.0;
                    cfg.rejection.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_SIMULTANEOUS;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Adaptive(
                            AdaptiveRejectionConfig {
                                chi2_base: 2.5,
                                lambda: 20.0,
                                max_threshold: 3.0,
                            },
                        ),
                        schedule: Some(RejectionSchedule::Simultaneous),
                    };
                },
            },
            Case {
                name: "rejection_swamped_engine",
                swamped: true,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.chi2_base = 2.5;
                    cfg.rejection.lambda = 20.0;
                    cfg.rejection.max_threshold = 3.0;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Adaptive(
                            AdaptiveRejectionConfig {
                                chi2_base: 2.5,
                                lambda: 20.0,
                                max_threshold: 3.0,
                            },
                        ),
                        schedule: None,
                    };
                },
            },
            Case {
                name: "rejection_swamped_worst_first",
                swamped: true,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.chi2_base = 2.5;
                    cfg.rejection.lambda = 20.0;
                    cfg.rejection.max_threshold = 3.0;
                    cfg.rejection.schedule = EMPYREAN_REJECTION_REQUEST_SCHEDULE_WORST_FIRST;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Adaptive(
                            AdaptiveRejectionConfig {
                                chi2_base: 2.5,
                                lambda: 20.0,
                                max_threshold: 3.0,
                            },
                        ),
                        schedule: Some(RejectionSchedule::WorstFirst),
                    };
                },
            },
            Case {
                name: "rejection_cap_one_row",
                swamped: false,
                c: |cfg, _| {
                    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_ON;
                    cfg.rejection.chi2_base = 2.5;
                    cfg.rejection.lambda = 20.0;
                    cfg.rejection.max_threshold = 3.0;
                    cfg.rejection.has_max_rejected_rows = 1;
                    cfg.rejection.max_rejected_rows = 1;
                },
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(true),
                        kind: empyrean_core::determination::RejectionKind::Adaptive(
                            AdaptiveRejectionConfig {
                                chi2_base: 2.5,
                                lambda: 20.0,
                                max_threshold: 3.0,
                            },
                        ),
                        schedule: None,
                    };
                    c.max_rejected_rows = Some(1);
                },
            },
            Case {
                name: "rejection_off",
                swamped: false,
                c: |cfg, _| cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_OFF,
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.rejection = empyrean_core::determination::RejectionConfig {
                        enabled: Some(false),
                        kind: empyrean_core::determination::RejectionKind::default(),
                        schedule: None,
                    };
                },
            },
            // The statistical tolerance the engine used to default to: a
            // caller who asks for it reaches the fit on every channel.
            Case {
                name: "convergence_statistical",
                swamped: false,
                c: |cfg, _| cfg.convergence_tol = 1e-5,
                core: |c| {
                    c.weighting = Some(core_default_weighting());
                    c.convergence_tol = 1e-5;
                },
            },
        ]
    }

    /// The request every channel's default sends: the zeroed request, which
    /// resolves every field the engine has a default for to that default,
    /// with only the fields set where zero is not the engine's default (the
    /// named exceptions of `defaults_parity`): the tier, the weighting and
    /// debiasing switches, the solve-for set and the two tri-states. The
    /// tolerance, the iteration cap and the rejection gate are left at zero
    /// (a negative lambda), so a new engine default reaches this request and
    /// the channels' own, which the digests below compare, without an edit.
    fn base_request() -> EmpyreanODConfig {
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = -1;
        cfg.coorbital_enabled = -1;
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        cfg.rejection.lambda = -1.0;
        cfg
    }

    /// The case's fit through the C ABI: its digest and the weighting
    /// identity the result states.
    fn through_c(case: &Case) -> (Digest, [i64; 5], usize) {
        let ctx = try_context().expect("a data directory");
        let mut cfg = base_request();
        let mut layers: Vec<EmpyreanWeightingLayer> = Vec::new();
        (case.c)(&mut cfg, &mut layers);
        cfg.weighting.additional_layers = layers.as_ptr();
        cfg.weighting.num_additional_layers = layers.len();
        let (obs_ptr, obs_n) = read_eros_observations_from(&outlier_arc(case.swamped));
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}: {}", case.name, unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1, "{}: the arc is delivered", case.name);
        let r = &slot.result;
        let rows = unsafe { std::slice::from_raw_parts(r.observations, r.num_observations) };
        let warn_cap = if r.od_warnings.is_null() {
            0
        } else {
            unsafe { std::slice::from_raw_parts(r.od_warnings, r.num_od_warnings) }
                .iter()
                .filter(|w| w.code == EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED)
                .count()
        };
        let digest = Digest {
            rows: rows
                .iter()
                .map(|o| {
                    (
                        o.sigma_ra_used_arcsec.to_bits(),
                        o.sigma_dec_used_arcsec.to_bits(),
                        o.sigma_scale_applied.to_bits(),
                        o.selected != 0,
                    )
                })
                .collect(),
            fit: (
                r.summary.rms_ra_arcsec.to_bits(),
                r.summary.rms_dec_arcsec.to_bits(),
                r.summary.reduced_chi2.to_bits(),
                r.summary.num_selected,
            ),
            orbit: orbit_bits(&r.orbit_elements, &r.covariance),
            schedule: schedule_name(r.rejection_schedule).to_string(),
            kind: (r.rejection_kind, r.rejection_enabled != 0),
            cap_warnings: warn_cap,
            passes: r.rejection_passes as usize,
        };
        let identity = [
            i64::from(r.weighting_table),
            i64::from(r.weighting_sigma_policy),
            i64::from(r.weighting_nightly_scheme),
            i64::from(r.weighting_nightly_scope),
            r.weighting_nightly_gap_days.to_bits() as i64,
        ];
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        (digest, identity, warn_cap)
    }

    /// The case's fit through core, from types written by hand.
    fn through_core(case: &Case) -> (Digest, [i64; 5], usize) {
        let ctx = try_context().expect("a data directory");
        let parsed = empyrean_core::io::ades::parse_ades(&outlier_arc(case.swamped))
            .expect("core parses the arc");
        let mut core_cfg = build_od_config_from_c(&base_request()).expect("the request builds");
        (case.core)(&mut core_cfg);
        let core = empyrean_core::determination::determine(&ctx, parsed, None, &core_cfg, None)
            .expect("core fits the arc");
        let res = core.results().first().expect("one object");
        let fit = &res
            .as_ref()
            .unwrap_or_else(|_| panic!("{}: core delivers", case.name))
            .od;
        let warn_cap = fit
            .warnings
            .iter()
            .filter(|w| matches!(w, ODWarning::RejectionCapReached { .. }))
            .count();
        let basis = deliver_basis(Some(&ctx), fit, 0).expect("the delivered basis");
        let digest = Digest {
            rows: fit
                .observations
                .iter()
                .map(|o| {
                    (
                        o.sigma_ra_used_arcsec.to_bits(),
                        o.sigma_dec_used_arcsec.to_bits(),
                        o.sigma_scale_applied.to_bits(),
                        o.selected,
                    )
                })
                .collect(),
            fit: (
                fit.summary.rms_ra.to_bits(),
                fit.summary.rms_dec.to_bits(),
                fit.summary.reduced_chi2.to_bits(),
                fit.summary.num_selected,
            ),
            orbit: orbit_bits(&basis.elements, &basis.covariance),
            schedule: schedule_name(rejection_schedule_to_c(&fit.rejection_schedule).0).to_string(),
            kind: (
                rejection_kind_to_c(&fit.rejection_kind),
                fit.rejection_enabled,
            ),
            cap_warnings: warn_cap,
            passes: fit.rejection_passes,
        };
        let used = weighting_identity_to_c(&fit.weighting.config);
        let identity = [
            i64::from(used.table),
            i64::from(used.sigma_policy),
            i64::from(used.nightly_scheme),
            i64::from(used.nightly_scope),
            used.nightly_gap_days.to_bits() as i64,
        ];
        (digest, identity, warn_cap)
    }

    /// Every control: the C ABI's fit is core's, bit for bit, rows and fit
    /// and the weighting the result states. The digests are printed for the
    /// other channels to pin.
    #[test]
    fn every_control_reaches_the_fit_as_core_has_it() {
        for case in cases() {
            let (c, c_id, c_cap) = through_c(&case);
            let (k, k_id, k_cap) = through_core(&case);
            assert_eq!(c, k, "{}: the C fit is core's", case.name);
            assert_eq!(c_id, k_id, "{}: the weighting stated is core's", case.name);
            assert_eq!(c_cap, k_cap, "{}: the cap warning is core's", case.name);
            if std::env::var("EMPYREAN_PRINT_DIGESTS").is_ok() {
                eprintln!(
                    "DIGEST {} {:#018x} kept={} passes={} cap_warnings={}",
                    case.name,
                    fnv(&c),
                    c.fit.3,
                    c.passes,
                    c_cap
                );
            }
        }
    }

    /// On the swamped arc the engine's own schedule leaves worst-first for
    /// simultaneous removal, and the caller's explicit worst-first does not:
    /// the two fits differ in the schedule they report and in the rows kept.
    #[test]
    fn the_engines_schedule_and_an_explicit_worst_first_differ_on_a_swamped_arc() {
        let all = cases();
        let find = |n: &str| all.iter().find(|c| c.name == n).expect("the case");
        let (engine, _, _) = through_c(find("rejection_swamped_engine"));
        let (worst, _, _) = through_c(find("rejection_swamped_worst_first"));
        assert_eq!(engine.schedule, "simultaneous", "the engine switched");
        assert_eq!(worst.schedule, "worst_first", "the caller's choice held");
        assert_ne!(fnv(&engine), fnv(&worst));
    }

    /// Each control changes the fit it names, against the default: a case
    /// whose digest equals the default's would pass the parity test above
    /// with the control dropped.
    #[test]
    fn every_control_changes_the_fit() {
        let all = cases();
        let default = fnv(&through_c(&all[0]).0);
        for case in all[1..].iter().filter(|c| !c.swamped) {
            let (d, _, _) = through_c(case);
            assert_ne!(
                fnv(&d),
                default,
                "{}: the control left the fit as the default's",
                case.name
            );
        }
    }
}

/// A record the reader refuses is `-1` with its line and refusal named; it was `-2`.
#[cfg(test)]
mod ades_refusal_code_tests {
    use super::*;

    fn read(content: &str) -> (i32, String) {
        let c = CString::new(content).unwrap();
        let mut obs: *mut EmpyreanObservation = std::ptr::null_mut();
        let mut n = 0usize;
        let mut radar: *mut EmpyreanRadarObservation = std::ptr::null_mut();
        let mut nr = 0usize;
        let rc = unsafe { empyrean_read_ades(c.as_ptr(), &mut obs, &mut n, &mut radar, &mut nr) };
        let msg = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();
        (rc, msg)
    }

    #[test]
    fn each_refused_record_is_minus_one_naming_its_line() {
        let header = "permID|mode|stn|obsTime|ra|dec|astCat";
        let row = "433|CCD|F51|2020-01-01T00:00:00.000Z|10.0|10.0|Gaia2016";
        for (name, text, needle) in [
            (
                "UnknownColumn",
                format!("# version=2017\n{header}|fooBar\n{row}|1\n"),
                "line 2: header names column 'fooBar'",
            ),
            (
                "DataRowWithoutHeader",
                format!("# version=2017\n{row}\n"),
                "line 2: data record before any header",
            ),
            (
                "InvalidDeprecatedMark",
                format!("# version=2017\n{header}|deprecated\n{row}|Y\n"),
                "line 3: 'deprecated' holds 'Y'",
            ),
        ] {
            let text = text.replace("\\n", "\n");
            let (rc, msg) = read(&text);
            assert_eq!(rc, -1, "{name}: {msg}");
            assert!(
                msg.contains(needle),
                "{name}: {msg:?} should contain {needle:?}"
            );
        }
    }

    /// What `empyrean_last_ades_error` hands back for one refusal.
    fn typed(content: &str) -> (i32, u8, u64, Option<String>, Option<String>) {
        let _ = read(content);
        let mut out: crate::EmpyreanAdesError = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { crate::empyrean_last_ades_error(&mut out) }, 0);
        let text = |p: *mut c_char| {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };
        assert!(!out.message.is_null(), "the whole message rides along");
        let r = (
            out.code,
            out.has_line,
            out.line,
            text(out.column),
            text(out.value),
        );
        unsafe { crate::empyrean_ades_error_free(&mut out) };
        assert!(out.column.is_null() && out.value.is_null() && out.message.is_null());
        r
    }

    /// Each refusal reads back as its own code with its line, column and
    /// value, absent where the cause names none. Mutations that must fail
    /// it: swap two codes, drop the line, read the value into the column,
    /// leave a stale record after an unrelated failure.
    #[test]
    fn each_refusal_reads_back_with_its_line_column_and_value() {
        use crate::{
            EMPYREAN_ADES_ERROR_DATA_ROW_WITHOUT_HEADER as DATA,
            EMPYREAN_ADES_ERROR_INVALID_DEPRECATED_MARK as MARK,
            EMPYREAN_ADES_ERROR_MPC80_PARSE_ERROR as M80, EMPYREAN_ADES_ERROR_NONE as NONE,
            EMPYREAN_ADES_ERROR_PARSE_FLOAT as FLOAT, EMPYREAN_ADES_ERROR_UNKNOWN_COLUMN as COL,
        };
        let header = "permID|mode|stn|obsTime|ra|dec|astCat";
        let row = "433|CCD|F51|2020-01-01T00:00:00.000Z|10.0|10.0|Gaia2016";
        assert_eq!(
            typed(&format!("# version=2017\n{header}|fooBar\n{row}|1\n")),
            (COL, 1, 2, Some("fooBar".into()), None)
        );
        assert_eq!(
            typed(&format!("# version=2017\n{row}\n")),
            (DATA, 1, 2, None, None)
        );
        assert_eq!(
            typed(&format!("# version=2017\n{header}|deprecated\n{row}|Y\n")),
            (MARK, 1, 3, None, Some("Y".into()))
        );
        let bad = row.replace("|10.0|10.0|", "|abc|10.0|");
        let (code, has_line, line, column, value) =
            typed(&format!("# version=2017\n{header}\n{bad}\n"));
        assert_eq!((code, has_line, line), (FLOAT, 1, 3));
        assert_eq!(value.as_deref(), Some("abc"));
        assert_eq!(column.as_deref(), Some("ra"));
        // The 80-column twin: a short line is refused at its line.
        let (code, has_line, line, column, _) = typed("this is not an observation line\n");
        assert_eq!((code, has_line, line, column), (M80, 1, 1, None));
        // A failure that is not a refusal leaves no stale record.
        crate::set_last_error("something else failed");
        let mut out: crate::EmpyreanAdesError = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { crate::empyrean_last_ades_error(&mut out) }, 0);
        assert_eq!((out.code, out.has_line), (NONE, 0));
        assert!(unsafe { crate::empyrean_last_ades_error(std::ptr::null_mut()) } == -1);
    }
}

/// How a fit was delivered, through the C ABI and through core: the fit asked
/// for a date outside its data is solved at its own epoch and flown to the
/// date, the posterior and the delivered orbit cross whole, and the record of
/// the flight (kind, `Auto` basis, each encounter's destruction probability, the first
/// moment) crosses value for value.
#[cfg(test)]
mod delivery_parity {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::weights_parity::arc;
    use super::*;
    use empyrean_core::determination::{Delivery, PossibleDestruction};
    use empyrean_core::propagation::{AutoBase, AutoClimbTrigger, AutoRowBasis};

    /// The request every channel's default sends, with the output epoch.
    fn request(mode: i32, explicit: f64) -> EmpyreanODConfig {
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = -1;
        cfg.coorbital_enabled = -1;
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        cfg.rejection.lambda = -1.0;
        cfg.output_epoch = EmpyreanOutputEpoch {
            mode,
            explicit_mjd_tdb: explicit,
        };
        cfg
    }

    /// The last observation of the arc, MJD TDB (read from the fit itself).
    fn arc_end(ctx: &EmpyreanContext) -> f64 {
        let parsed = empyrean_core::io::ades::parse_ades(&arc()).expect("core parses the arc");
        let core = empyrean_core::determination::determine(
            ctx,
            parsed,
            None,
            &build_od_config_from_c(&request(EMPYREAN_OUTPUT_EPOCH_LAST_OBSERVATION, 0.0))
                .expect("the request builds"),
            None,
        )
        .expect("core fits the arc");
        let fit = &core
            .results()
            .first()
            .expect("one object")
            .as_ref()
            .unwrap()
            .od;
        fit.orbit.get(0).expect("an orbit").1.time().mjd_tdb()
    }

    struct Seen {
        fit_epoch: u64,
        delivery: i32,
        kind: i32,
        orbit: [u64; 6],
        posterior: [u64; 6],
        posterior_elements: [u64; 6],
        posterior_epoch: u64,
        orbit_epoch: u64,
        offset: Option<[u64; 6]>,
        n_possible_destructions: usize,
    }

    fn bits(v: [f64; 6]) -> [u64; 6] {
        v.map(f64::to_bits)
    }

    fn through_c(cfg: &EmpyreanODConfig) -> Seen {
        let ctx = try_context().expect("a data directory");
        let (obs_ptr, obs_n) = read_eros_observations_from(&arc());
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1, "the arc is delivered");
        let r = &slot.result;
        let p = &r.posterior;
        let o = &r.orbit;
        let seen = Seen {
            fit_epoch: r.fit_epoch_mjd_tdb.to_bits(),
            delivery: r.delivery,
            kind: r.transport_kind,
            orbit: bits([o.x, o.y, o.z, o.vx, o.vy, o.vz]),
            posterior: bits([p.x, p.y, p.z, p.vx, p.vy, p.vz]),
            posterior_elements: bits(r.posterior_elements),
            posterior_epoch: p.epoch_mjd_tdb.to_bits(),
            orbit_epoch: o.epoch_mjd_tdb.to_bits(),
            offset: (r.has_covariance_mean_offset != 0).then(|| bits(r.covariance_mean_offset)),
            n_possible_destructions: r.num_possible_destructions,
        };
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        seen
    }

    fn through_core(cfg: &EmpyreanODConfig) -> Seen {
        let ctx = try_context().expect("a data directory");
        let parsed = empyrean_core::io::ades::parse_ades(&arc()).expect("core parses the arc");
        let core_cfg = build_od_config_from_c(cfg).expect("the request builds");
        let core = empyrean_core::determination::determine(&ctx, parsed, None, &core_cfg, None)
            .expect("core fits the arc");
        let fit = &core
            .results()
            .first()
            .expect("one object")
            .as_ref()
            .unwrap()
            .od;
        let basis = deliver_basis(Some(&ctx), fit, 0).expect("the delivered basis");
        let state = basis.state(fit).unwrap();
        let post = basis.posterior_state(fit).unwrap();
        let (delivery, kind) = match &fit.delivery {
            Delivery::Solved => (EMPYREAN_DELIVERY_SOLVED, -1),
            Delivery::Transported { kind, .. } => (
                EMPYREAN_DELIVERY_TRANSPORTED,
                i32::from(covariance_kind_to_u8(*kind)),
            ),
        };
        Seen {
            fit_epoch: fit.fit_epoch.mjd_tdb().to_bits(),
            delivery,
            kind,
            orbit: bits([state.x, state.y, state.z, state.vx, state.vy, state.vz]),
            posterior: bits([post.x, post.y, post.z, post.vx, post.vy, post.vz]),
            posterior_elements: bits(basis.posterior_elements()),
            posterior_epoch: post.epoch_mjd_tdb.to_bits(),
            orbit_epoch: state.epoch_mjd_tdb.to_bits(),
            offset: fit.covariance_mean_offset.map(bits),
            n_possible_destructions: match &fit.delivery {
                Delivery::Solved => 0,
                Delivery::Transported {
                    possible_destructions,
                    ..
                } => possible_destructions.len(),
            },
        }
    }

    fn same(a: &Seen, b: &Seen, what: &str) {
        assert_eq!(a.fit_epoch, b.fit_epoch, "{what}: fit epoch");
        assert_eq!(a.delivery, b.delivery, "{what}: delivery");
        assert_eq!(a.kind, b.kind, "{what}: kind");
        assert_eq!(a.orbit, b.orbit, "{what}: orbit");
        assert_eq!(a.posterior, b.posterior, "{what}: posterior");
        assert_eq!(
            a.posterior_elements, b.posterior_elements,
            "{what}: elements"
        );
        assert_eq!(
            a.posterior_epoch, b.posterior_epoch,
            "{what}: posterior epoch"
        );
        assert_eq!(a.orbit_epoch, b.orbit_epoch, "{what}: orbit epoch");
        assert_eq!(a.offset, b.offset, "{what}: mean offset");
        assert_eq!(
            a.n_possible_destructions, b.n_possible_destructions,
            "{what}: count of possible destructions"
        );
    }

    /// A date inside the data: solved, and the posterior is the orbit.
    #[test]
    fn a_solved_fit_states_it_and_its_posterior_is_its_orbit() {
        let cfg = request(EMPYREAN_OUTPUT_EPOCH_MID_ARC, 0.0);
        let c = through_c(&cfg);
        let k = through_core(&cfg);
        same(&c, &k, "solved");
        assert_eq!(c.delivery, EMPYREAN_DELIVERY_SOLVED);
        assert_eq!(c.kind, -1, "no transport kind on a solved fit");
        assert_eq!(
            c.posterior, c.orbit,
            "the posterior is the orbit, bit for bit"
        );
        assert_eq!(c.posterior_epoch, c.orbit_epoch);
        assert_eq!(c.fit_epoch, c.orbit_epoch);
        assert!(c.offset.is_none(), "a solved fit has no mean offset");
        assert_eq!(c.n_possible_destructions, 0);
    }

    /// A date outside the data: the fit is solved at its own epoch and flown
    /// to the date; the delivered orbit is not the posterior.
    #[test]
    fn a_fit_past_its_data_is_transported_and_keeps_its_posterior() {
        let ctx = try_context().expect("a data directory");
        let date = arc_end(&ctx) + 400.0;
        let cfg = request(EMPYREAN_OUTPUT_EPOCH_EXPLICIT, date);
        let c = through_c(&cfg);
        let k = through_core(&cfg);
        same(&c, &k, "transported");
        assert_eq!(c.delivery, EMPYREAN_DELIVERY_TRANSPORTED);
        assert!(c.kind >= 0, "a transported fit names its kind");
        assert_ne!(
            c.posterior, c.orbit,
            "the orbit was flown away from the posterior"
        );
        assert_eq!(
            f64::from_bits(c.orbit_epoch),
            date,
            "the orbit is at the date"
        );
        assert_ne!(
            c.posterior_epoch, c.orbit_epoch,
            "the posterior is at the fit epoch"
        );
    }

    /// The record of a flight past a possible destruction crosses value for value: a Monte
    /// Carlo row with its `Auto` basis and two encounters' destruction probabilities,
    /// through the marshaler, and nothing published as an empty list.
    #[test]
    fn the_record_of_a_flight_past_a_possible_destruction_crosses_value_for_value() {
        let climb = AutoClimbTrigger::RowsPastPossibleDestruction {
            encounter_epoch: empyrean_core::Epoch::from_mjd(61234.5),
            body_origin: Origin::Earth,
            destruction_probability: 0.3125,
            destruction_probability_upper: 0.3125,
        };
        let possible = Delivery::Transported {
            kind: CovarianceKind::MonteCarlo { seed: Some(7) },
            auto_basis: Some(AutoRowBasis {
                base: AutoBase::InsideWindow,
                window: Some(2),
                climb: Some(climb),
            }),
            possible_destructions: vec![
                PossibleDestruction {
                    body_origin: Origin::Earth,
                    encounter_epoch: empyrean_core::Epoch::from_mjd(61234.5),
                    destruction_probability: 0.3125,
                    destruction_probability_upper: 0.3125,
                },
                PossibleDestruction {
                    body_origin: Origin::Venus,
                    encounter_epoch: empyrean_core::Epoch::from_mjd(61900.25),
                    destruction_probability: 0.0625,
                    destruction_probability_upper: 0.0625,
                },
            ],
        };
        let (code, kind, basis, possible_destructions) = delivery_record_to_c(&possible);
        assert_eq!(code, EMPYREAN_DELIVERY_TRANSPORTED);
        assert_eq!(
            kind,
            i32::from(crate::propagate::EMPYREAN_COVARIANCE_KIND_MONTE_CARLO)
        );
        assert_eq!(basis.present, 1);
        assert_eq!(basis.window, 2);
        assert_eq!(
            basis.climb,
            crate::auto::EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION
        );
        assert_eq!(basis.climb_destruction_probability, 0.3125);
        assert_eq!(possible_destructions.len(), 2);
        assert_eq!(possible_destructions[0].body, Origin::Earth.naif_id());
        assert_eq!(possible_destructions[0].encounter_epoch_mjd_tdb, 61234.5);
        assert_eq!(possible_destructions[0].destruction_probability, 0.3125);
        assert_eq!(possible_destructions[1].body, Origin::Venus.naif_id());
        assert_eq!(possible_destructions[1].encounter_epoch_mjd_tdb, 61900.25);
        assert_eq!(possible_destructions[1].destruction_probability, 0.0625);

        // Nothing published is `Transported` with no list, never a zero probability
        // and never "solved".
        let quiet = Delivery::Transported {
            kind: CovarianceKind::Linear,
            auto_basis: None,
            possible_destructions: vec![],
        };
        let (code, kind, basis, possible_destructions) = delivery_record_to_c(&quiet);
        assert_eq!(code, EMPYREAN_DELIVERY_TRANSPORTED);
        assert_eq!(
            kind,
            i32::from(crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR)
        );
        assert_eq!(basis.present, 0);
        assert!(possible_destructions.is_empty());
        let (code, kind, ..) = delivery_record_to_c(&Delivery::Solved);
        assert_eq!((code, kind), (EMPYREAN_DELIVERY_SOLVED, -1));

        // A failed slot states no delivery at all.
        let failed = poisoned_od_result();
        assert_eq!(failed.delivery, -1);
        assert_eq!(failed.transport_kind, -1);
        assert!(failed.fit_epoch_mjd_tdb.is_nan());
        assert!(failed.posterior.x.is_nan());
        assert!(failed.covariance_mean_offset.iter().all(|v| v.is_nan()));
    }
}

/// A fit transported past a real possible destruction, through the C ABI and
/// through core on the same request, value for value: a captured object (a
/// geocentre ellipse, perigee 100 km above the surface, apogee 100,000 km)
/// observed six times over 2.4 hours about its apogee from the three stations
/// in turn, fitted state only at first order and asked for 2.5 days on, past
/// two perigees (one capture, one encounter). The delivery lists the capture
/// once, named at its first perigee, with the best estimate below the bound.
#[cfg(test)]
pub(crate) mod possible_destruction_fit_parity {
    use super::tests::{read_eros_observations_from, standard_od_config, try_context};
    use super::*;
    use empyrean_core::determination::Delivery;

    pub(crate) const T_CA: f64 = 61000.0;

    /// The six observations, as PSV text, read off the truth orbit's own
    /// ephemeris: stations F51, G96 and I41 in turn, 0.3 arcsec stated
    /// sigmas, no noise.
    pub(crate) const ARC: &str = concat!(
        "# version=2022\n",
        "permID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec\n",
        "captured|CCD|F51|2025-11-20T22:46:50.817134078Z|175.041846597|-1.322432365|0.3|0.3\n",
        "captured|CCD|G96|2025-11-20T23:15:38.817133801Z|176.335297183|-1.897498394|0.3|0.3\n",
        "captured|CCD|I41|2025-11-20T23:44:26.817133524Z|177.067446486|-1.942468774|0.3|0.3\n",
        "captured|CCD|F51|2025-11-21T00:13:14.817133248Z|176.923426341|-1.288625664|0.3|0.3\n",
        "captured|CCD|G96|2025-11-21T00:42:02.817132343Z|179.074672904|-1.870111263|0.3|0.3\n",
        "captured|CCD|I41|2025-11-21T01:10:50.817132695Z|179.801044610|-1.920810640|0.3|0.3\n",
    );

    /// The seed: the truth state with an isotropic 1000 km, 1 m/s covariance.
    pub(crate) fn seed() -> EmpyreanOrbit {
        use crate::planning::plan_parity::{EARTH_AT_CA, orbit_c};
        let mu = 398_600.441_8_f64;
        let (r_p, r_a) = (6378.137 + 100.0, 100_000.0_f64);
        let a = 0.5 * (r_p + r_a);
        let v_a = (mu * (2.0 / r_a - 1.0 / a)).sqrt() * 86_400.0 / 149_597_870.7;
        let e = EARTH_AT_CA;
        let mut o = orbit_c(
            T_CA,
            [
                e[0] - r_a / 149_597_870.7,
                e[1],
                e[2],
                e[3],
                e[4] - v_a,
                e[5],
            ],
            1000.0,
            1.0,
        );
        let id = std::ffi::CString::new("captured").unwrap();
        o.orbit_id = id.into_raw();
        o.object_id = o.orbit_id;
        o
    }

    pub(crate) fn request() -> EmpyreanODConfig {
        let mut cfg = standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_STATE_ONLY;
        cfg.allow_arc_truncation = -1;
        cfg.coorbital_enabled = -1;
        cfg.rejection.lambda = -1.0;
        cfg.max_iterations = 100;
        cfg.convergence_tol = 1e-5;
        cfg.output_epoch = EmpyreanOutputEpoch {
            mode: EMPYREAN_OUTPUT_EPOCH_EXPLICIT,
            explicit_mjd_tdb: T_CA + 2.5,
        };
        cfg
    }

    /// What the C ABI and core say of the fit, to the bit.
    struct Seen {
        delivery: i32,
        kind: i32,
        possible_destructions: Vec<(i32, u64, u64, u64)>,
    }

    fn through_c() -> Seen {
        let ctx = try_context().expect("a data directory");
        let (obs_ptr, obs_n) = read_eros_observations_from(ARC);
        let init = seed();
        let cfg = request();
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let code = unsafe {
            empyrean_determine(
                ctx_ptr,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                &init,
                1,
                &cfg,
                &mut results,
            )
        };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        let slot = unsafe { &*results.objects };
        assert_eq!(slot.delivered, 1, "the arc is delivered");
        let r = &slot.result;
        let possible_destructions = if r.possible_destructions.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(r.possible_destructions, r.num_possible_destructions)
            }
            .iter()
            .map(|l| {
                (
                    l.body,
                    l.encounter_epoch_mjd_tdb.to_bits(),
                    l.destruction_probability.to_bits(),
                    l.destruction_probability_upper.to_bits(),
                )
            })
            .collect()
        };
        let seen = Seen {
            delivery: r.delivery,
            kind: r.transport_kind,
            possible_destructions,
        };
        unsafe {
            empyrean_determine_results_free(&mut results);
            empyrean_observations_free(obs_ptr, obs_n);
        }
        seen
    }

    fn through_core() -> Seen {
        let ctx = try_context().expect("a data directory");
        let parsed = empyrean_core::io::ades::parse_ades(ARC).expect("core parses the arc");
        let core_cfg = build_od_config_from_c(&request()).expect("the request builds");
        let mut map: HashMap<String, Orbits<AU>> = HashMap::new();
        map.insert(
            "captured".to_string(),
            empyrean_orbit_to_orbits(&seed(), "captured").expect("the seed"),
        );
        let core =
            empyrean_core::determination::determine(&ctx, parsed, Some(&map), &core_cfg, None)
                .expect("core fits the arc");
        let fit = &core
            .results()
            .first()
            .expect("one object")
            .as_ref()
            .unwrap()
            .od;
        match &fit.delivery {
            Delivery::Solved => Seen {
                delivery: EMPYREAN_DELIVERY_SOLVED,
                kind: -1,
                possible_destructions: Vec::new(),
            },
            Delivery::Transported {
                kind,
                possible_destructions,
                ..
            } => Seen {
                delivery: EMPYREAN_DELIVERY_TRANSPORTED,
                kind: i32::from(covariance_kind_to_u8(*kind)),
                possible_destructions: possible_destructions
                    .iter()
                    .map(|d| {
                        (
                            crate::auto::body_to_c(&d.body_origin),
                            d.encounter_epoch.mjd_tdb().to_bits(),
                            d.destruction_probability.to_bits(),
                            d.destruction_probability_upper.to_bits(),
                        )
                    })
                    .collect(),
            },
        }
    }

    /// A fit asked for a date past a capture's perigees lists the capture
    /// once, with both numbers, and the C record is core's to the bit.
    #[test]
    fn a_fit_past_a_captured_objects_perigees_states_both_probabilities() {
        let c = through_c();
        let k = through_core();
        assert_eq!(c.delivery, EMPYREAN_DELIVERY_TRANSPORTED);
        assert_eq!(c.delivery, k.delivery);
        assert_eq!(c.kind, k.kind);
        assert_eq!(
            c.possible_destructions, k.possible_destructions,
            "the list of possible destructions crosses to the bit"
        );
        assert_eq!(
            c.possible_destructions.len(),
            1,
            "one capture: {:?}",
            c.possible_destructions
        );
        let (body, epoch, probability, upper) = c.possible_destructions[0];
        assert_eq!(body, 399);
        assert!((f64::from_bits(epoch) - (T_CA + 0.7076)).abs() < 1e-3);
        let (probability, upper) = (f64::from_bits(probability), f64::from_bits(upper));
        assert!(
            probability > 0.0176 && probability < upper,
            "{probability} below {upper}"
        );
        println!(
            "DESTRUCTION {:?}",
            [f64::from_bits(epoch), probability, upper]
        );
    }
}

#[cfg(test)]
mod radar_arguments_tests;

/// ADES `rmsTime` and `precTime` at the C ABI: read, copied and handed to the
/// engine unchanged, carried into each row's weight exactly as core's own fit
/// carries them, and refused by name, with the row, when not positive.
#[cfg(test)]
pub(crate) mod timing_inputs {
    use super::tests::{read_eros_observations_from, try_context};
    use super::weights_parity::arc;
    use super::*;

    /// The weights arc with `rmsTime` and `precTime` appended. Data row 0
    /// states `first`; after it every even row states a 30 s clock error,
    /// every third row a stamp of 1000 millionths of a day, the rest none.
    pub(crate) fn timing_arc(first: (&str, &str)) -> String {
        let mut out = Vec::new();
        for (i, line) in arc().lines().enumerate() {
            out.push(match i {
                0 => line.to_string(),
                1 => format!("{line}|rmsTime|precTime"),
                2 => format!("{line}|{}|{}", first.0, first.1),
                _ => {
                    let k = i - 2;
                    let rms = if k % 2 == 0 { "30" } else { "" };
                    let prec = if k % 3 == 0 { "1000" } else { "" };
                    format!("{line}|{rms}|{prec}")
                }
            });
        }
        out.join("\n") + "\n"
    }

    /// The request every other channel's default sends (see
    /// `weights_parity`).
    fn default_request() -> EmpyreanODConfig {
        let mut cfg = super::tests::standard_od_config();
        cfg.weighting.enabled = 1;
        cfg.weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
        cfg.weighting.sigma_policy = -1;
        cfg.max_iterations = 100;
        cfg.convergence_tol = 1e-5;
        cfg.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
        cfg.allow_arc_truncation = 1;
        cfg.coorbital_enabled = 1;
        cfg.debiasing.enabled = 1;
        cfg.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
        cfg.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
        cfg
    }

    /// Fit `text` at the C ABI; the caller frees the results.
    fn c_fit(ctx: &EmpyreanContext, text: &str) -> EmpyreanDetermineResults {
        let (obs_ptr, obs_n) = read_eros_observations_from(text);
        let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
        let cfg = default_request();
        let code = unsafe {
            empyrean_determine(
                ctx,
                obs_ptr,
                obs_n,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &cfg,
                &mut results,
            )
        };
        unsafe { empyrean_observations_free(obs_ptr, obs_n) };
        assert_eq!(code, 0, "{}", unsafe {
            CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
        });
        results
    }

    fn state(r: &EmpyreanDetermineResults) -> [f64; 6] {
        let slot = unsafe { &*r.objects };
        assert_eq!(slot.delivered, 1, "the arc delivers");
        let o = &slot.result.orbit;
        [o.x, o.y, o.z, o.vx, o.vy, o.vz]
    }

    fn rows(r: &EmpyreanDetermineResults) -> &[EmpyreanObservationResult] {
        let slot = unsafe { &*r.objects };
        unsafe {
            std::slice::from_raw_parts(slot.result.observations, slot.result.num_observations)
        }
    }

    /// Both columns a row states cross the ABI both ways: out of the reader
    /// equal to core's own reading, through the copy and back into core's
    /// observation. An unstated column is NaN, never zero.
    #[test]
    fn rms_time_and_prec_time_cross_the_abi() {
        let text = timing_arc(("0.5", "10"));
        let core = empyrean_core::io::ades::parse_ades(&text).expect("core parses the arc");
        let (obs_ptr, obs_n) = read_eros_observations_from(&text);
        let read = unsafe { std::slice::from_raw_parts(obs_ptr, obs_n) };
        assert_eq!(
            (read[0].rms_time_s, read[0].prec_time_microday),
            (0.5, 10.0)
        );
        assert!(read[1].rms_time_s.is_nan() && read[1].prec_time_microday.is_nan());
        assert_eq!(
            (read[2].rms_time_s, read[3].prec_time_microday),
            (30.0, 1000.0)
        );
        let mut copy_ptr: *mut EmpyreanObservation = std::ptr::null_mut();
        let mut copy_n = 0usize;
        let code =
            unsafe { empyrean_observations_from_array(obs_ptr, obs_n, &mut copy_ptr, &mut copy_n) };
        assert_eq!(code, 0);
        let copy = unsafe { std::slice::from_raw_parts(copy_ptr, copy_n) };
        let back = c_observations_to_optical(copy).expect("back into core's observation");
        assert_eq!(back.len(), core.optical.len());
        for (i, (b, c)) in back.iter().zip(core.optical.iter()).enumerate() {
            assert_eq!(b.rms_time, c.rms_time, "row {i} rmsTime");
            assert_eq!(b.prec_time, c.prec_time, "row {i} precTime");
        }
        assert_eq!(back[0].rms_time, Some(0.5));
        unsafe {
            empyrean_observations_free(copy_ptr, copy_n);
            empyrean_observations_free(obs_ptr, obs_n);
        }
    }

    /// A stated time error enters each row's weight exactly as core's own fit
    /// enters it (every row's time fields and sigmas bit for bit), and moves
    /// the fitted orbit away from the fit of the same rows without it.
    ///
    /// Mutations that must fail it: drop either field from
    /// `c_observations_to_optical`, or from the result row.
    #[test]
    fn a_stated_time_error_weights_the_rows_as_core_does_and_moves_the_fit() {
        let ctx = try_context().expect("a data directory");
        let text = timing_arc(("0.5", "10"));
        let parsed = empyrean_core::io::ades::parse_ades(&text).expect("core parses the arc");
        let mut core_cfg = build_od_config_from_c(&default_request()).expect("the request builds");
        core_cfg.weighting = Some(empyrean_core::planning::WeightingConfig::empyrean_default());
        let core = empyrean_core::determination::determine(&ctx, parsed, None, &core_cfg, None)
            .expect("core fits the arc");
        let core_rows: Vec<[u64; 6]> = core
            .results()
            .iter()
            .flat_map(|r| r.as_ref().expect("core delivers").od.observations.iter())
            .map(|o| {
                let t = o.timing.as_ref();
                [
                    t.and_then(|t| t.rms_time_s).unwrap_or(f64::NAN).to_bits(),
                    t.and_then(|t| t.stamp_resolution_s)
                        .unwrap_or(f64::NAN)
                        .to_bits(),
                    o.sigma_ra_used_arcsec.to_bits(),
                    o.sigma_dec_used_arcsec.to_bits(),
                    o.sigma_ra_pre_timing_arcsec.to_bits(),
                    o.sigma_dec_pre_timing_arcsec.to_bits(),
                ]
            })
            .collect();

        let mut timed = c_fit(&ctx, &text);
        let c_rows: Vec<[u64; 6]> = rows(&timed)
            .iter()
            .map(|o| {
                [
                    o.rms_time_s.to_bits(),
                    o.stamp_resolution_s.to_bits(),
                    o.sigma_ra_used_arcsec.to_bits(),
                    o.sigma_dec_used_arcsec.to_bits(),
                    o.sigma_ra_pre_timing_arcsec.to_bits(),
                    o.sigma_dec_pre_timing_arcsec.to_bits(),
                ]
            })
            .collect();
        assert_eq!(c_rows, core_rows, "every row weighted as core weights it");
        let r = rows(&timed);
        assert_eq!(r[0].rms_time_s, 0.5);
        assert_eq!(r[0].stamp_resolution_s, 10.0 * 0.0864);
        assert!(r[1].rms_time_s.is_nan(), "a row that states none has none");
        assert!(
            r[2].sigma_ra_used_arcsec > r[2].sigma_ra_pre_timing_arcsec,
            "a 30 s clock error widens the row's weight"
        );
        assert!(
            r.iter().all(|o| o.sigma_radar_pre_timing.is_nan()),
            "no radar row"
        );

        let mut plain = c_fit(&ctx, &arc());
        let (a, b) = (state(&timed), state(&plain));
        let moved = (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
        assert!(
            moved > 1e-9,
            "the stated time errors move the fitted position by {moved} au"
        );
        unsafe {
            empyrean_determine_results_free(&mut timed);
            empyrean_determine_results_free(&mut plain);
        }
    }

    /// A stated `rmsTime` or `precTime` that is not positive refuses the
    /// object with code 30 (the call answers `-4`, none delivered), and the
    /// message names the row and the value. A
    /// non-finite one, which no file can state, refuses the same way when a
    /// caller writes it into the struct.
    #[test]
    fn a_time_error_that_is_not_positive_is_refused_with_its_row() {
        let ctx = try_context().expect("a data directory");
        let refused = |obs: &[EmpyreanObservation], needle: &str| {
            let mut results: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
            let cfg = default_request();
            let code = unsafe {
                empyrean_determine(
                    &ctx,
                    obs.as_ptr(),
                    obs.len(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    &cfg,
                    &mut results,
                )
            };
            assert_eq!(
                code, EMPYREAN_DETERMINE_NONE_DELIVERED,
                "the one object is refused, with its slot"
            );
            let slot = unsafe { &*results.objects };
            assert_eq!(slot.delivered, 0);
            assert_eq!(
                slot.od_error_code,
                EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY
            );
            let message = unsafe { CStr::from_ptr(slot.error) }
                .to_string_lossy()
                .into_owned();
            assert!(message.contains("observation row 0"), "{message}");
            assert!(message.contains(needle), "{message}");
            unsafe { empyrean_determine_results_free(&mut results) };
        };
        for (first, needle) in [
            (("0", ""), "reported rmsTime must be > 0"),
            (("-1", ""), "reported rmsTime must be > 0"),
            (("", "0"), "reported precTime must be > 0"),
            (("", "-2"), "reported precTime must be > 0"),
        ] {
            let (ptr, n) = read_eros_observations_from(&timing_arc(first));
            refused(unsafe { std::slice::from_raw_parts(ptr, n) }, needle);
            unsafe { empyrean_observations_free(ptr, n) };
        }
        let (ptr, n) = read_eros_observations_from(&timing_arc(("", "")));
        let obs = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        obs[0].rms_time_s = f64::INFINITY;
        refused(obs, "reported rmsTime is non-finite");
        obs[0].rms_time_s = f64::NAN;
        obs[0].prec_time_microday = f64::INFINITY;
        refused(obs, "reported precTime is non-finite");
        unsafe { empyrean_observations_free(ptr, n) };
    }
}
