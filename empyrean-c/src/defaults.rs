//! Initialisers: a configuration struct filled with what the Rust, Python and
//! command-line channels send when nothing is set.
//!
//! A zero-initialised configuration is valid and keeps its meaning (zero reads
//! "the engine's value" wherever the field documents it), but zero is not
//! always the default: a tier code of 0 is the approximate force model, a flag
//! of 0 is off, and a threshold of 0.0 is the value 0.0. Start from the
//! initialiser for the configuration you call with, then change only the
//! fields you mean to. Each initialiser overwrites the whole struct, so it is
//! safe on uninitialised memory; pointers it does not fill are null and counts
//! are zero.
//!
//! The values are pinned against the engine's own defaults by
//! `defaults_parity`: the initialised struct builds the configuration the
//! engine calls its default, apart from the integration tolerance, which is
//! the one ruled difference (1e-7 in the distribution, 1e-9 in the engine).

use crate::ephemeris::EmpyreanEphemerisConfig;
use crate::od::{
    EMPYREAN_DEBIASING_RESOLUTION_STANDARD, EMPYREAN_DEBIASING_TABLE_EFCC2020,
    EMPYREAN_SOLVE_FOR_AUTO, EMPYREAN_WEIGHTING_PRESET_EMPYREAN, EmpyreanODConfig,
};
use crate::planning::EmpyreanPlanningConfig;
use crate::propagate::{
    EMPYREAN_CAPTURE_CRITERION_POPULATION, EMPYREAN_DEFAULT_GR15_EPSILON,
    EMPYREAN_DENSE_ORIGIN_BODYCENTRIC, EMPYREAN_EVENT_DETECTION_OFF, EMPYREAN_EVENT_DETECTION_ON,
    EmpyreanPropagationConfig,
};

/// The force-model tier every wrapper sends: the standard model.
const STANDARD_TIER: i32 = 2;
/// The code of the J2000 ecliptic frame, the engine's propagation default.
const FRAME_ECLIPTIC_J2000: i32 = 1;

/// Fill `out` with the orbit-determination defaults of every channel.
///
/// Returns 0, or -1 (with the last error set) if `out` is null.
///
/// # Safety
/// `out` must be null or point to writable memory for one
/// `EmpyreanODConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_od_config_default(out: *mut EmpyreanODConfig) -> i32 {
    guarded(out, |out| {
        // SAFETY: an all-zero configuration is the documented valid base.
        *out = unsafe { std::mem::zeroed() };
        fill_od(out);
    })
}

/// The engine's default weighting: the empyrean preset, a stated sigma kept
/// (the policy left to the preset).
pub(crate) fn fill_weighting(w: &mut crate::od::EmpyreanWeightingConfig) {
    w.enabled = 1;
    w.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
    w.default_sigma_arcsec = 1.0;
    w.sigma_policy = -1;
}

pub(crate) fn fill_od(out: &mut EmpyreanODConfig) {
    out.force_model = STANDARD_TIER;
    out.epsilon = EMPYREAN_DEFAULT_GR15_EPSILON;
    fill_weighting(&mut out.weighting);
    out.debiasing.enabled = 1;
    out.debiasing.table_id = EMPYREAN_DEBIASING_TABLE_EFCC2020;
    out.debiasing.resolution = EMPYREAN_DEBIASING_RESOLUTION_STANDARD;
    out.coorbital_enabled = 1;
    out.allow_arc_truncation = 1;
    out.solve_for = EMPYREAN_SOLVE_FOR_AUTO;
    // The rest are fields where zero already reads "the engine's value"; the
    // initialiser states them so that what a C caller sees is what the other
    // channels send, and a caller reading the struct sees the number.
    out.iod.max_triplet_attempts = 10;
    out.iod.max_triplet_span_days = 30.0;
    out.iod.opposition_gap_days = 90.0;
    out.iod.max_iod_arc_days = 30.0;
    out.iod.curvature_snr_threshold = 3.0;
    out.iod.max_iod_fractional_sigma_a = 1.0;
    out.max_iterations = 100;
    out.convergence_tol = 1e-10;
    out.auto_escalation.reduced_chi2 = 10.0;
    out.auto_escalation.at_ct_ratio = 3.0;
    out.auto_escalation.min_arc_days = 30.0;
    out.auto_escalation.min_n_obs = 50;
    out.acceptability.reduced_chi2 = 3.0;
    out.acceptability.rms_arcsec = 1.0;
    out.acceptability.at_ct_ratio = 3.0;
    out.acceptability.min_arc_days = 7.0;
    out.acceptability.fractional_sigma_a = 0.1;
    out.station_radec.sigma_prior_arcsec = 0.3;
    out.station_radec.min_obs_per_station = 5;
    out.rejection.chi2_base = 9.21;
    out.rejection.lambda = 1.0;
    out.rejection.max_threshold = 100.0;
    out.rejection.chi2_rej = 8.0;
    out.rejection.chi2_rec = 7.0;
    out.assess_expansion_validity = 0;
    out.selection_gates.min_selected_fraction = 0.5;
    out.selection_gates.min_selected_arc_fraction = 0.8;
    out.selection_gates.max_trailing_gap_days = 30.0;
}

/// Fill `out` with the propagation defaults of every channel: the standard
/// force model, the J2000 ecliptic frame, every event kind on, the engine's
/// own step choice and no diagnostic thresholds.
///
/// Returns 0, or -1 (with the last error set) if `out` is null.
///
/// # Safety
/// `out` must be null or point to writable memory for one
/// `EmpyreanPropagationConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_config_default(
    out: *mut EmpyreanPropagationConfig,
) -> i32 {
    guarded(out, |out| {
        // SAFETY: an all-zero configuration is the documented valid base.
        *out = unsafe { std::mem::zeroed() };
        fill_propagation(out);
        let ev = &mut out.events;
        ev.close_approaches = 1;
        ev.impacts = 1;
        ev.atmospheric = 1;
        ev.possible_impacts = 1;
        ev.shadow_events = 1;
        ev.dense_output_cadence_days = 5.0 / 1440.0;
        ev.detection_enabled = EMPYREAN_EVENT_DETECTION_ON;
        ev.dense_origin = EMPYREAN_DENSE_ORIGIN_BODYCENTRIC;
        ev.capture_criterion = EMPYREAN_CAPTURE_CRITERION_POPULATION;
    })
}

fn fill_propagation(out: &mut EmpyreanPropagationConfig) {
    out.force_model = STANDARD_TIER;
    out.frame = FRAME_ECLIPTIC_J2000;
    // Off, the engine's default: only `Auto` forms the expansion index.
    out.assess_expansion_validity = 0;
    out.diagnostics.sensitivity_threshold = f64::NAN;
    out.diagnostics.lyapunov_threshold = f64::NAN;
    out.diagnostics.nonlinearity_threshold = f64::NAN;
    // Zero: the integrator's own tolerance (1e-7 for GR15).
    out.advanced.epsilon = 0.0;
    out.advanced.max_steps = 10_000_000;
    out.advanced.max_dense_steps = 100_000;
    out.advanced.origin_switching.enabled = 1;
    out.advanced.origin_switching.hysteresis = 0.2;
    out.advanced.dt_initial = f64::NAN;
    out.advanced.dt_min = f64::NAN;
}

/// Fill `out` with the ephemeris defaults of every channel: the propagation
/// defaults without events (an ephemeris reads states, not events) and the
/// diagnostics on.
///
/// Returns 0, or -1 (with the last error set) if `out` is null.
///
/// # Safety
/// `out` must be null or point to writable memory for one
/// `EmpyreanEphemerisConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ephemeris_config_default(
    out: *mut EmpyreanEphemerisConfig,
) -> i32 {
    guarded(out, |out| {
        // SAFETY: an all-zero configuration is the documented valid base.
        *out = unsafe { std::mem::zeroed() };
        fill_propagation(&mut out.propagation);
        out.propagation.events.detection_enabled = EMPYREAN_EVENT_DETECTION_OFF;
        out.compute_diagnostics = 1;
    })
}

/// Fill `out` with the planning defaults of every channel: the standard force
/// model, every available core, and no observatory (the caller states the
/// survey's limits, which have no default).
///
/// Returns 0, or -1 (with the last error set) if `out` is null.
///
/// # Safety
/// `out` must be null or point to writable memory for one
/// `EmpyreanPlanningConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_planning_config_default(out: *mut EmpyreanPlanningConfig) -> i32 {
    guarded(out, |out| {
        // SAFETY: an all-zero configuration is the documented valid base.
        *out = unsafe { std::mem::zeroed() };
        out.force_model = STANDARD_TIER;
        out.epsilon = EMPYREAN_DEFAULT_GR15_EPSILON;
        out.num_threads = -1;
        out.assess_expansion_validity = 0;
        fill_weighting(&mut out.weighting);
    })
}

fn guarded<T>(out: *mut T, fill: impl FnOnce(&mut T)) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            crate::set_last_error("null pointer argument");
            return -1;
        }
        // SAFETY: non-null, and the caller promises writable memory.
        fill(unsafe { &mut *out });
        0
    }));
    result.unwrap_or_else(|_| {
        crate::set_last_error("internal panic in a configuration initialiser");
        -1
    })
}
