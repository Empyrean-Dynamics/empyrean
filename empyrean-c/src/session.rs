//! C ABI exports for stateful orbit-determination sessions.
//!
//! Wraps [`empyrean_core::determination::Session`] (re-exported from
//! `scott::session`). A session owns an observation set, a mask of
//! currently-disabled observations, and a fit history. The typical
//! workflow is *fit → look at residuals → mask one bad night → re-fit
//! → compare χ²*; see the upstream Session docs for the rationale.
//!
//! This is the only place in the C ABI where a long-lived mutable
//! handle (other than `EmpyreanContext`) is exposed. All mutations
//! return `i32` codes (0 = success); queries return values directly.

use std::panic::AssertUnwindSafe;

use empyrean_core::determination::{ODResult, Session, SessionDiff};

use crate::od::{
    EmpyreanODConfig, EmpyreanODResult, EmpyreanObservation, build_od_config_from_c,
    c_observations_to_optical,
};
use crate::{EmpyreanContext, set_last_error};

// ────────────────────────────────────────────────────────────────────
// Opaque handle + result types
// ────────────────────────────────────────────────────────────────────

/// Opaque handle to an `empyrean_core::determination::Session`.
///
/// Owns observations, the mask state, and the fit history. Construct
/// with [`empyrean_session_new`]; release with
/// [`empyrean_session_free`]. The handle is **not** thread-safe: do
/// not share between threads without external synchronization.
pub type EmpyreanSession = Session;

/// Pairwise diagnostic returned by [`empyrean_session_diff`].
#[repr(C)]
pub struct EmpyreanSessionDiff {
    /// Δ reduced χ² (positive ⇒ current fit is worse than prior).
    pub reduced_chi2_delta: f64,
    /// Δ iteration count, over
    /// [`EmpyreanODResult::iterations`](crate::od::EmpyreanODResult::iterations),
    /// a TOTAL across each fit's solves. Two fits that reached the
    /// same orbit by different ladders differ here without either being
    /// worse.
    pub iterations_delta: i64,
    /// Δ number of observations used (negative ⇒ observations were
    /// masked between prior and current).
    pub n_observations_delta: i64,
    /// [`EmpyreanODResult::update_norm`](crate::od::EmpyreanODResult::update_norm)
    /// on the current fit, the μ-DAMPED last accepted step, **not** a
    /// convergence metric and **not** comparable to
    /// [`EmpyreanODConfig::convergence_tol`](crate::od::EmpyreanODConfig::convergence_tol).
    /// It is here as a damping-trajectory diagnostic between two fits of
    /// the same arc. For whether either fit converged, and on what, read
    /// that fit's `termination` / `gn_step_qnorm`.
    pub update_norm_current: f64,
    /// The same quantity on the prior fit, with the same caveat.
    pub update_norm_prior: f64,
}

impl EmpyreanSessionDiff {
    fn from_upstream(d: &SessionDiff) -> Self {
        Self {
            reduced_chi2_delta: d.reduced_chi2_delta,
            iterations_delta: d.iterations_delta,
            n_observations_delta: d.n_observations_delta,
            update_norm_current: d.update_norm_current,
            update_norm_prior: d.update_norm_prior,
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// Construction / destruction
// ────────────────────────────────────────────────────────────────────

/// Construct a new orbit-determination session over a fixed
/// observation set: the optical rows and, beside them, the radar rows (`null`
/// with 0 is none; `null` with a count is refused). Radar rows with no optical
/// row are refused. The masking, history and diff index the optical rows
/// first and the radar rows after them, as one list of
/// `num_observations + num_radar`.
///
/// `config` is parsed by the same builder the one-shot
/// `empyrean_determine` / `empyrean_evaluate` / `empyrean_refine`
/// entry points use, so every field, weighting preset and additional
/// layers, debiasing, rejection, solve-for, origin and output-epoch
/// policy, resolves identically on both surfaces. A malformed
/// weighting layer is rejected here, before any fitting: the call
/// returns null with the reason in `empyrean_last_error`.
///
/// Returns a heap-allocated handle on success, or null on error.
/// The caller owns the returned pointer and must free it with
/// [`empyrean_session_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_new(
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const crate::od::EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
) -> *mut EmpyreanSession {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if (observations.is_null() && num_observations > 0) || config.is_null() {
            set_last_error("null pointer argument");
            return std::ptr::null_mut();
        }
        let cfg_ref = unsafe { &*config };
        let obs_slice: &[EmpyreanObservation] = if num_observations == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(observations, num_observations) }
        };
        let obs_vec = match c_observations_to_optical(obs_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return std::ptr::null_mut();
            }
        };
        let radar_vec = match crate::od::radar_rows_from_c(radar, num_radar) {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&e);
                return std::ptr::null_mut();
            }
        };
        if let Err(e) = crate::od::refuse_radar_without_optical(obs_vec.len(), radar_vec.len()) {
            set_last_error(&e);
            return std::ptr::null_mut();
        }
        // Parsed by the SAME builder the one-shot determine / evaluate /
        // refine entry points use. A session-local parser existed here
        // and read only the force model and the four convergence knobs,
        // so a caller who configured weighting or debiasing on a session
        // silently got scott's `ODConfig::default()` instead, no
        // diagnostic, no parity with the one-shot surface. Every layer
        // validation error the shared builder raises now propagates out
        // of this constructor as a null return + `set_last_error`, which
        // the wrapper turns into a typed error.
        let cfg = match build_od_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return std::ptr::null_mut();
            }
        };
        // A session hands out the fit's own basis. A frame or a
        // representation the one-shot entry points would deliver is refused
        // by name here rather than ignored.
        if cfg_ref.frame != 0 {
            set_last_error(
                "a session delivers ICRF only; request another frame on the one-shot \
                 determine or refine entry points",
            );
            return std::ptr::null_mut();
        }
        if cfg_ref.output_representation != crate::od::EMPYREAN_REPRESENTATION_CARTESIAN {
            set_last_error(
                "a session delivers Cartesian only; request another representation on \
                 the one-shot determine or refine entry points",
            );
            return std::ptr::null_mut();
        }
        let session = Session::new(
            empyrean_core::determination::Observations::new(obs_vec, radar_vec),
            cfg,
        );
        Box::into_raw(Box::new(session))
    }));
    match result {
        Ok(p) => p,
        Err(_) => {
            set_last_error("panic in empyrean_session_new");
            std::ptr::null_mut()
        }
    }
}

/// Free a session previously returned by [`empyrean_session_new`].
/// Passing null is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_free(session: *mut EmpyreanSession) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !session.is_null() {
            unsafe { drop(Box::from_raw(session)) };
        }
    }));
}

// ────────────────────────────────────────────────────────────────────
// Mask state
// ────────────────────────────────────────────────────────────────────

/// Total number of observations in the session (masked or not).
/// Returns 0 if `session` is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_n_observations(session: *const EmpyreanSession) -> usize {
    if session.is_null() {
        return 0;
    }
    unsafe { (*session).n_observations() }
}

/// Number of observations currently masked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_n_masked(session: *const EmpyreanSession) -> usize {
    if session.is_null() {
        return 0;
    }
    unsafe { (*session).n_masked() }
}

/// Number of observations active (not masked) in the next refine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_n_active(session: *const EmpyreanSession) -> usize {
    if session.is_null() {
        return 0;
    }
    unsafe { (*session).n_active() }
}

/// Mask the observation at `idx`. Returns 0 on success, -1 on null
/// or out-of-bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_mask(session: *mut EmpyreanSession, idx: usize) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() {
            set_last_error("null session");
            return -1;
        }
        let s = unsafe { &mut *session };
        if idx >= s.n_observations() {
            set_last_error(&format!(
                "mask index {idx} out of bounds (session has {} observations)",
                s.n_observations()
            ));
            return -1;
        }
        s.mask(idx);
        0
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_session_mask");
            -99
        }
    }
}

/// Unmask the observation at `idx`. Returns 0 on success, -1 on null
/// or out-of-bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_unmask(session: *mut EmpyreanSession, idx: usize) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() {
            set_last_error("null session");
            return -1;
        }
        let s = unsafe { &mut *session };
        if idx >= s.n_observations() {
            set_last_error(&format!(
                "unmask index {idx} out of bounds (session has {} observations)",
                s.n_observations()
            ));
            return -1;
        }
        s.unmask(idx);
        0
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_session_unmask");
            -99
        }
    }
}

/// Clear all masks. Returns 0 on success, -1 on null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_unmask_all(session: *mut EmpyreanSession) -> i32 {
    if session.is_null() {
        set_last_error("null session");
        return -1;
    }
    unsafe { (*session).unmask_all() };
    0
}

/// Whether the observation at `idx` is masked. Returns 1 = masked,
/// 0 = active, 255 (-1 cast) on null/out-of-bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_is_masked(
    session: *const EmpyreanSession,
    idx: usize,
) -> u8 {
    if session.is_null() {
        return 255;
    }
    let s = unsafe { &*session };
    if idx >= s.n_observations() {
        return 255;
    }
    if s.is_masked(idx) { 1 } else { 0 }
}

// ────────────────────────────────────────────────────────────────────
// Refine + history
// ────────────────────────────────────────────────────────────────────

/// Run an OD refine using the current mask state.
///
/// On the first call, runs the full IOD → DC pipeline. On subsequent
/// calls, uses the previously-fit orbit as the IOD seed (skipping the
/// IOD step). Pushes the new fit onto the session's history.
///
/// On success populates `result_out` with the latest fit. The caller
/// must free `result_out` with [`empyrean_od_result_free`](crate::od::empyrean_od_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_refine(
    session: *mut EmpyreanSession,
    ctx: *const EmpyreanContext,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() || ctx.is_null() || result_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let s = unsafe { &mut *session };
        let c = unsafe { &*ctx };
        let od = match s.refine(c.ephemeris_data()) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&format!("session.refine failed: {e}"));
                return -2;
            }
        };
        match write_od_result(od, result_out) {
            Ok(()) => 0,
            Err(e) => {
                // Release the partial write before reporting failure,
                // by the time the joint marshal can fail, the writer has
                // already published the observation and station-bias
                // arrays onto `result_out`, and a caller told `-3` will
                // not call the free function for a result it never
                // received. Matches the determine and refine arms.
                unsafe { crate::od::free_od_result_fields(result_out) };
                set_last_error(&e);
                -3
            }
        }
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_session_refine");
            -99
        }
    }
}

/// Number of fits in the session history.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_history_len(session: *const EmpyreanSession) -> usize {
    if session.is_null() {
        return 0;
    }
    unsafe { (*session).history().len() }
}

/// Copy the i-th history entry into `result_out`. Returns 0 on
/// success, -1 on null/out-of-bounds. Caller frees `result_out` with
/// [`empyrean_od_result_free`](crate::od::empyrean_od_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_get_history(
    session: *const EmpyreanSession,
    idx: usize,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() || result_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let s = unsafe { &*session };
        let history = s.history();
        let entry = match history.get(idx) {
            Some(e) => e,
            None => {
                set_last_error(&format!(
                    "history index {idx} out of bounds (history has {})",
                    history.len()
                ));
                return -1;
            }
        };
        match write_od_result(entry, result_out) {
            Ok(()) => 0,
            Err(e) => {
                // Release the partial write before reporting failure,
                // by the time the joint marshal can fail, the writer has
                // already published the observation and station-bias
                // arrays onto `result_out`, and a caller told `-3` will
                // not call the free function for a result it never
                // received. Matches the determine and refine arms.
                unsafe { crate::od::free_od_result_fields(result_out) };
                set_last_error(&e);
                -3
            }
        }
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_session_get_history");
            -99
        }
    }
}

/// Diff the current fit against an earlier history entry. Returns 0
/// on success, -1 if there is no current fit or `prior_idx` is out
/// of bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_session_diff(
    session: *const EmpyreanSession,
    prior_idx: usize,
    diff_out: *mut EmpyreanSessionDiff,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() || diff_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let s = unsafe { &*session };
        let prior = match s.history().get(prior_idx) {
            Some(p) => p,
            None => {
                set_last_error(&format!(
                    "prior_idx {prior_idx} out of bounds (history has {})",
                    s.history().len()
                ));
                return -1;
            }
        };
        let diff = match s.diff_against(prior) {
            Some(d) => d,
            None => {
                set_last_error("session has no current fit (call empyrean_session_refine first)");
                return -1;
            }
        };
        unsafe {
            *diff_out = EmpyreanSessionDiff::from_upstream(&diff);
        }
        0
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_session_diff");
            -99
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// Helpers (local to this module)
// ────────────────────────────────────────────────────────────────────

fn write_od_result(od: &ODResult, result_out: *mut EmpyreanODResult) -> Result<(), String> {
    // A session delivers the fit's own basis (ICRF, Cartesian); a session
    // is refused at creation for any other, so this never needs the context.
    let basis = crate::od::deliver_basis(None, od, 0)?;
    unsafe {
        // Same writer as the one-shot entry points: this
        // path used to populate a subset by hand, so a session caller got
        // an all-zero `covariance`, `NaN` non-gravitational parameters, a
        // `solve_for_used` that disagreed with the fit that had actually
        // run, and `converged` read off a zeroed acceptability block. It
        // also owns the pointer surfaces (observations, station biases,
        // photometry) that `empyrean_od_result_free` frees
        // unconditionally, so nothing is left indeterminate for a caller
        // who did not zero-initialize the out-struct.
        // A session holds one object's observations, so the per-row
        // grouping key is the caller's, not the engine's: null object_id.
        crate::od::write_od_result_fields(result_out, od, &basis, None)?;
    }
    Ok(())
}

// DELETED (0.11.0 ruling): `session_joint_basis_tests`
// (`the_stored_and_degree_read_outs_of_a_border_really_differ`,
// `the_marshal_publishes_the_stored_border_not_the_degree_one`). Those
// pinned the OLD marshal (`joint_to_c`) reading a border off a
// `Coordinates` via the removed `coordinates_with_extended` /
// `coordinates_angular` / `extended_covariance` / `ExtendedCovariance`
// APIs. In 0.11.0 the covariance rides ONE packed joint and
// `orbit_uncertainty_to_c` scales the angular rows rad->deg uniformly;
// the basis-correctness contract (angular rows in degrees, radian
// stored) is the packed-joint round-trip ruling test. NOTE for the
// lead: that round trip is Cartesian; a NON-Cartesian (Keplerian)
// angular-row round trip would be the direct successor of this module.
