//! C ABI exports for the reusable pre-built force-model handle.
//!
//! Wraps [`empyrean_core::propagation::BuiltSystem`], the force model
//! (perturber set, harmonics, relativistic correction, integration frame)
//! assembled **once** for a frozen `{force_model, frame, divisor}` key and
//! reused across every forward-model call made through it. For workloads
//! dominated by short propagations (fit / predict / screen loops) the
//! per-call force-model assembly is the dominant cost; the handle amortizes
//! it away. Results are bit-identical to the one-shot
//! [`empyrean_propagate`](crate::propagate::empyrean_propagate) /
//! [`empyrean_generate_ephemeris`](crate::ephemeris::empyrean_generate_ephemeris)
//! entry points on the matching key; the handle only changes *when* the
//! assembly happens.
//!
//! **Identity guard.** Every forward-model call validates, before it runs,
//! that (a) the handle was built from the SAME ephemeris data the passed
//! context holds, (b) the per-call config matches the frozen key, and (c)
//! the source data has not been mutated since the handle was built. Any
//! mismatch returns a loud, distinct error code, never a silent rebuild,
//! never wrong physics. Rebuild the handle after any context load.
//!
//! The handle is `Send + Sync` (it holds only `Arc`-shared kernels), so a
//! single `&EmpyreanBuiltSystem` may be shared across threads concurrently.
//! A one-shot radar forward model is not exposed at this surface; it is a
//! deliberate, additive omission (the C ABI has no one-shot radar today).

use std::ffi::c_char;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use empyrean_core::Origin;
use empyrean_core::convert::frame_to_int;
use empyrean_core::coordinates::AU;
use empyrean_core::data::{KernelKind, KernelProvenance, KernelRecord};
use empyrean_core::determination::{ODConfig, UpstreamForceModelTier};
use empyrean_core::ephemeris::{
    EphemerisConfig, EphemerisGenerationError, EphemerisPropagationConfig,
};
use empyrean_core::orbits::Orbits;
use empyrean_core::propagation::{
    AdvancedIntegratorConfig, BuiltSystem, PropagationError, SystemKeyMismatch,
};
use empyrean_core::time::Epoch;

use crate::ephemeris::{
    EmpyreanEphemerisConfig, EmpyreanEphemerisResult, build_ephemeris_config_from_c,
    build_observers_from_c, build_orbits_for_ephemeris, caller_object_ids, caller_orbit_ids,
    marshal_ephemeris_result,
};
use crate::observers::EmpyreanObserver;
use crate::propagate::{
    EmpyreanOrbit, EmpyreanPropagationConfig, EmpyreanPropagationResult, batch_epochs,
    batch_orbit_id, build_orbits_for_propagation, build_propagation_config_from_c, free_c_str,
    int_to_force_model, marshal_propagation_result, to_c_str,
};
use crate::{EmpyreanContext, ErrorBatch, set_last_error};

// ────────────────────────────────────────────────────────────────────
// Return codes: split by identity-guard axis
// ────────────────────────────────────────────────────────────────────

/// Success.
pub const EMPYREAN_BUILTSYSTEM_OK: i32 = 0;
/// A required pointer argument was null.
pub const EMPYREAN_BUILTSYSTEM_NULL_POINTER: i32 = -1;
/// An input was malformed (unknown force-model tier / frame code, a bad
/// orbit row, a kernel-manifest read failure, an unresolvable config).
pub const EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT: i32 = -2;
/// The forward model ran but failed for a reason unrelated to the identity
/// guard (integration / transform / missing data). `empyrean_last_error()`
/// carries the engine message.
pub const EMPYREAN_BUILTSYSTEM_PROPAGATION: i32 = -3;
/// Heap allocation for an output buffer failed.
pub const EMPYREAN_BUILTSYSTEM_ALLOC: i32 = -5;
/// Identity guard (a): the handle was NOT built from the ephemeris data the
/// passed context holds (`Arc` identity). The handle would otherwise serve
/// physics from a foreign kernel set; rebuild it against this context.
pub const EMPYREAN_BUILTSYSTEM_DATA_MISMATCH: i32 = -20;
/// Identity guard (b): the per-call config's output frame diverges from the
/// handle's frozen frame.
pub const EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME: i32 = -21;
/// Identity guard (b): the per-call config's force-model tier diverges from
/// the handle's frozen tier.
pub const EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL: i32 = -22;
/// Identity guard (b): the per-call config's encounter floor angle
/// diverges from the handle's frozen floor (the engine derives the floor
/// from the integrator tolerance, so a different tolerance is a different
/// integration).
pub const EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR: i32 = -23;
/// Identity guard (c): the context's ephemeris data was mutated (a kernel
/// load) after the handle was built. The handle refuses to serve results
/// assembled from since-replaced kernels; rebuild it.
pub const EMPYREAN_BUILTSYSTEM_STALE: i32 = -24;
/// Guard (0): the *config*, not the handle, would move the frozen key
/// during the call, so no handle could be followed to the end of it.
/// Today this is `EmpyreanODConfig::auto_force_model`, which lets an OD
/// fit re-pick its own force-model tier part-way through. Nothing about
/// the handle is wrong; clear the setting, or drop the handle and use the
/// one-shot entry point, which is free to choose the tier.
pub const EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY: i32 = -25;
/// A panic was caught at the FFI boundary.
pub const EMPYREAN_BUILTSYSTEM_PANIC: i32 = -99;

// ── Kernel-record `kind` tag (EmpyreanKernelRecord.kind) ────────────
/// SPK ephemeris kernel (planetary / small-body / spacecraft states).
pub const EMPYREAN_KERNEL_KIND_SPK: i32 = 0;
/// Binary PCK body-orientation kernel (Earth / Moon rotation).
pub const EMPYREAN_KERNEL_KIND_BPC: i32 = 1;
/// Text PCK of gravitational parameters.
pub const EMPYREAN_KERNEL_KIND_TPC: i32 = 2;
/// Gravity-field coefficient model (spherical-harmonics file or built-in field).
pub const EMPYREAN_KERNEL_KIND_GRAVITY: i32 = 3;
/// Observatory-code registry.
pub const EMPYREAN_KERNEL_KIND_OBSCODES: i32 = 4;
/// Earth-orientation uncertainty table: the IERS 14 C04 file (`eopc04.1962-now`)
/// or the IERS Rapid Service file (`finals2000A.all`) that gives the UT1 and
/// polar-motion sigmas the orbit-determination weight reads.
pub const EMPYREAN_KERNEL_KIND_EOP_SIGMA: i32 = 5;

// ── Kernel-record `provenance` tag (EmpyreanKernelRecord.provenance) ─
/// Loaded from a file on disk; `path`, `sha256`, and `bytes` are populated.
pub const EMPYREAN_KERNEL_PROVENANCE_FILE: i32 = 0;
/// Handed over pre-loaded in memory (no path known); hash fields are null/0.
pub const EMPYREAN_KERNEL_PROVENANCE_IN_MEMORY: i32 = 1;
/// Synthesized from constants compiled into the engine; `name` is populated.
pub const EMPYREAN_KERNEL_PROVENANCE_BUILT_IN: i32 = 2;

// ────────────────────────────────────────────────────────────────────
// Opaque handle
// ────────────────────────────────────────────────────────────────────

/// Opaque handle wrapping a pre-assembled force model plus the
/// kernel-identity snapshot taken from the context at construction (so
/// [`empyrean_builtsystem_describe`] is self-contained). Construct with
/// [`empyrean_builtsystem_new`]; release with [`empyrean_builtsystem_free`].
///
/// The handle is `Send + Sync`: hand `&EmpyreanBuiltSystem` (via a `const`
/// pointer) to as many threads as you like. It borrows nothing from the
/// context after construction.
pub struct EmpyreanBuiltSystem {
    /// `Arc`-shared because the OD entry points hand the very same handle
    /// to the engine through `ODConfig::built_system`, which is typed
    /// `Option<Arc<BuiltSystem>>`, and `BuiltSystem` is not `Clone`. The
    /// struct is opaque to C, so widening the field is not a layout
    /// change at the ABI.
    system: Arc<BuiltSystem>,
    kernel_manifest: Vec<KernelRecord>,
}

// Structural canary: the handle MUST stay `Send + Sync` so the C ABI can
// share `&EmpyreanBuiltSystem` across threads. `BuiltSystem` is `Send +
// Sync` (it holds only `Arc`-shared kernels) and the manifest snapshot is a
// plain owned `Vec`; this fails to compile if a future field breaks that.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<EmpyreanBuiltSystem>();
};

// ────────────────────────────────────────────────────────────────────
// #[repr(C)] provenance structs
// ────────────────────────────────────────────────────────────────────

/// One entry of the kernel-identity manifest captured by a handle.
///
/// Names the provenance of each loaded data file, never any tuning
/// rationale. Free the owning [`EmpyreanSystemDescription`] with
/// [`empyrean_builtsystem_description_free`]; do not free these fields
/// individually.
#[repr(C)]
pub struct EmpyreanKernelRecord {
    /// Category of the entry (`EMPYREAN_KERNEL_KIND_*`).
    pub kind: i32,
    /// Where the entry came from (`EMPYREAN_KERNEL_PROVENANCE_*`).
    pub provenance: i32,
    /// Absolute path the kernel was loaded from. Non-null only for a
    /// `FILE` provenance; null otherwise. NUL-terminated UTF-8.
    pub path: *mut c_char,
    /// Lowercase-hex SHA-256 of the file's bytes (64 chars). Non-null only
    /// for a `FILE` provenance; null otherwise. NUL-terminated UTF-8.
    pub sha256: *mut c_char,
    /// Hashed file size in bytes. 0 unless `FILE` provenance.
    pub bytes: u64,
    /// Human-readable model name. Non-null only for a `BUILT_IN`
    /// provenance; null otherwise. NUL-terminated UTF-8.
    pub name: *mut c_char,
}

/// A reproducibility summary of a handle's frozen force model plus its
/// captured kernel-identity manifest.
///
/// Populated in full by [`empyrean_builtsystem_describe`], every field
/// reflects the assembled system; nothing is defaulted. Names the citable
/// menu (tier, frame, GR, perturbers, BPC, kernel hashes), never selection
/// logic or tuning rationale. Release the heap-owned arrays with
/// [`empyrean_builtsystem_description_free`].
#[repr(C)]
pub struct EmpyreanSystemDescription {
    /// Force-model tier: 0=Approximate, 1=Basic, 2=Standard.
    pub force_model: i32,
    /// Integration/output frame: 0=ICRF, 1=EclipticJ2000, 2=ITRF93.
    pub frame: i32,
    /// The frozen encounter floor angle (radians of turning per step), the
    /// value the engine derives from the integrator tolerance. Describe-only;
    /// it is no longer a construction knob.
    pub encounter_floor_angle: f64,
    /// 1 if the post-Newtonian (EIH) GR correction is enabled, else 0.
    pub relativistic: u8,
    /// 1 if the N16 asteroid perturbers are included, else 0.
    pub asteroids: u8,
    /// 1 if a BPC (body-fixed rotation) kernel is loaded, else 0.
    pub has_bpc: u8,
    /// Heap array of perturbing-body NAIF ids (length `num_perturbers`).
    /// Null when `num_perturbers == 0`.
    pub perturber_origins: *mut i32,
    /// Number of entries in [`perturber_origins`](Self::perturber_origins).
    pub num_perturbers: usize,
    /// Heap array of kernel-identity records (length `num_kernels`). Null
    /// when `num_kernels == 0`.
    pub kernels: *mut EmpyreanKernelRecord,
    /// Number of entries in [`kernels`](Self::kernels).
    pub num_kernels: usize,
}

// ────────────────────────────────────────────────────────────────────
// Construction / destruction
// ────────────────────────────────────────────────────────────────────

/// Assemble a reusable force-model handle for `(force_model, frame)` from
/// `ctx`.
///
/// - `force_model`: tier code (0=Approximate, 1=Basic, 2=Standard).
/// - `frame`: output/integration frame code (0=ICRF, 1=EclipticJ2000, 2=ITRF93).
/// - `out`: receives the heap-allocated handle on success.
///
/// The encounter floor angle is no longer a construction argument: the engine
/// derives it from the integrator tolerance and freezes it into the key.
///
/// The handle snapshots `ctx`'s kernel manifest at construction so
/// [`empyrean_builtsystem_describe`] is self-contained. After you load any
/// additional kernel into `ctx`, rebuild the handle; a stale handle is
/// rejected loudly by every forward-model call, never silently reused.
///
/// Returns [`EMPYREAN_BUILTSYSTEM_OK`] on success; on error, `out` is left
/// untouched and `empyrean_last_error()` carries the message. The caller
/// owns the returned handle and must free it with
/// [`empyrean_builtsystem_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_new(
    ctx: *const EmpyreanContext,
    force_model: i32,
    frame: i32,
    out: *mut *mut EmpyreanBuiltSystem,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return EMPYREAN_BUILTSYSTEM_NULL_POINTER;
        }
        let ctx_ref = unsafe { &*ctx };

        let fm = match int_to_force_model(force_model) {
            Ok(f) => f,
            Err(e) => {
                set_last_error(&e);
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };
        let fr = match empyrean_core::convert::int_to_frame(frame) {
            Ok(f) => f,
            Err(e) => {
                set_last_error(&e.to_string());
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };

        // Snapshot the kernel manifest first so describe() is self-contained.
        // This hashes the loaded kernels (lazy, cached on the context) and
        // surfaces any file-read failure loudly rather than dropping the
        // provenance record.
        let manifest = match ctx_ref.kernel_manifest() {
            Ok(m) => m,
            Err(e) => {
                set_last_error(&format!("kernel manifest: {e}"));
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };

        // The handle is frozen at the distribution's default GR15 tolerance,
        // the value every configuration in this ABI resolves a zero
        // `epsilon` to. The engine derives the encounter floor from the
        // tolerance and freezes it into the key, so a call whose resolved
        // tolerance differs is refused by the key check
        // (`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR`), never
        // served under a different integration.
        let system = match ctx_ref.built_system(fm.into(), fr) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e.to_string());
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };
        let system = match system.with_epsilon(crate::propagate::EMPYREAN_DEFAULT_GR15_EPSILON) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e.to_string());
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };

        let handle = Box::new(EmpyreanBuiltSystem {
            system: Arc::new(system),
            kernel_manifest: manifest,
        });
        unsafe {
            *out = Box::into_raw(handle);
        }
        EMPYREAN_BUILTSYSTEM_OK
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_new");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Assemble a handle keyed for the **orbit-determination** entry points.
///
/// Equivalent to [`empyrean_builtsystem_new`] with the frame and the
/// encounter-timescale divisor an OD fit runs under already filled in, so
/// the recipe cannot be got wrong. Only the force-model tier is yours:
/// `ODConfig` exposes no frame or divisor knob, and the fit derives both
/// from the engine defaults.
///
/// Use this, not [`empyrean_builtsystem_new`], for
/// [`empyrean_builtsystem_determine`] / `_evaluate` / `_refine`. A handle
/// built with `frame = 0` (ICRF), which every propagation example in this
/// header uses, is rejected on the OD path with
/// [`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`]: OD does not integrate in
/// ICRF, and the guard will not serve a fit under a frame the fit did not
/// ask for.
///
/// - `force_model`: tier code (0=Approximate, 1=Basic, 2=Standard). Must
///   equal the `force_model` on the `EmpyreanODConfig` you pass to the OD
///   call.
/// - `out`: receives the heap-allocated handle on success.
///
/// The handle it returns is an ordinary one; free it with
/// [`empyrean_builtsystem_free`], describe it with
/// [`empyrean_builtsystem_describe`], and use it for propagation too if a
/// matching config asks for the same frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_new_for_od(
    ctx: *const EmpyreanContext,
    force_model: i32,
    out: *mut *mut EmpyreanBuiltSystem,
) -> i32 {
    let key = od_key_config();
    unsafe { empyrean_builtsystem_new(ctx, force_model, frame_to_int(key.propagation.frame), out) }
}

/// Free a handle previously returned by [`empyrean_builtsystem_new`].
/// Passing null is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_free(handle: *mut EmpyreanBuiltSystem) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            unsafe { drop(Box::from_raw(handle)) };
        }
    }));
}

// ────────────────────────────────────────────────────────────────────
// Forward-model calls (identity-guarded)
// ────────────────────────────────────────────────────────────────────

/// Propagate `orbits` to `times` through the pre-built handle.
///
/// Signature parallels the one-shot
/// [`empyrean_propagate`](crate::propagate::empyrean_propagate) but takes
/// `(handle, ctx, ...)`. Before dispatch the identity guard runs: the handle
/// must have been built from `ctx`'s ephemeris data
/// ([`EMPYREAN_BUILTSYSTEM_DATA_MISMATCH`]); the config must match the frozen
/// key ([`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`] /
/// `_FORCE_MODEL` / `_DIVISOR`); and the data must be unmutated since build
/// ([`EMPYREAN_BUILTSYSTEM_STALE`]). On pass, the result is bit-identical to
/// the one-shot with the same config.
///
/// On success populates `result_out`; free it with
/// [`empyrean_propagation_result_free`](crate::propagate::empyrean_propagation_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_propagate(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    times_ptr: *const f64,
    num_times: usize,
    config: *const EmpyreanPropagationConfig,
    result_out: *mut EmpyreanPropagationResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || ctx.is_null()
            || orbits_ptr.is_null()
            || times_ptr.is_null()
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return EMPYREAN_BUILTSYSTEM_NULL_POINTER;
        }
        let handle = unsafe { &*handle };
        let ctx_ref = unsafe { &*ctx };
        let config_ref = unsafe { &*config };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let times_slice = unsafe { std::slice::from_raw_parts(times_ptr, num_times) };

        // Identity guard (a): data identity. A handle built from a different
        // context must never silently integrate against this ctx's kernels.
        if !handle.system.built_from(ctx_ref.ephemeris_data()) {
            set_last_error(
                "BuiltSystem was not built from this context's ephemeris data, \
                 rebuild the handle after loading a new context or any kernel",
            );
            return EMPYREAN_BUILTSYSTEM_DATA_MISMATCH;
        }

        let (orbits, input_orbit_ids, input_object_ids) =
            match build_orbits_for_propagation(orbit_slice) {
                Ok(t) => t,
                Err(e) => {
                    e.report();
                    return e.code.unwrap_or(EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT);
                }
            };
        let cfg = match build_propagation_config_from_c(config_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };
        // Same refusal as the one-shot path; a frozen force model does
        // not change what a config may ask for.
        if let Err(e) = crate::propagate::refuse_detection_off_with_ca_driven_method(
            cfg.events.detection_enabled,
            config_ref.uncertainty_method.tag,
        ) {
            set_last_error(&e);
            return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
        }
        // Same refusal as the one-shot path.
        if let Err(e) = crate::propagate::refuse_non_finite_target_times(times_slice) {
            set_last_error(&e);
            return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
        }
        let times: Vec<Epoch> = times_slice.iter().map(|&t| Epoch::from_mjd(t)).collect();

        // Identity guards (b) + (c): dispatch through the frozen system. Its
        // check_fresh + check_key run before any integration and reject a
        // stale handle or a config that diverges on frame / force model /
        // divisor, mapped here to distinct loud codes. NO silent rebuild.
        let prop_result = match handle.system.propagate(&orbits, &times, &cfg) {
            Ok(res) => res,
            Err(e) => {
                // The batch is assembled only on the failing path: it
                // exists to resolve an engine-named orbit back to a row,
                // and paying for it on every successful call would be a
                // per-call allocation for nothing.
                let epochs = batch_epochs(orbit_slice);
                let batch = ErrorBatch {
                    orbit_ids: &input_orbit_ids,
                    epochs_mjd_tdb: &epochs,
                };
                return map_prop_error_to_code(&e, Some(&batch));
            }
        };

        // A barycentric dense point is placed against its body through the
        // system's own kernels, which state ICRF: a point in another frame
        // has no distance formed here (NaN, and said so on the field).
        let spk = handle.system.spk();
        let body_position = |body: Origin, epoch: Epoch, frame: empyrean_core::Frame| {
            if frame != empyrean_core::Frame::ICRF {
                return None;
            }
            let s = spk.get_state(body.naif_id(), 0, epoch).ok()?;
            Some([
                s[0] / empyrean_core::constants::KM_PER_AU,
                s[1] / empyrean_core::constants::KM_PER_AU,
                s[2] / empyrean_core::constants::KM_PER_AU,
            ])
        };
        marshal_propagation_result(
            prop_result,
            &input_orbit_ids,
            &input_object_ids,
            &body_position,
            result_out,
        )
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_propagate");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Generate predicted ephemeris for `orbits` and `observers` through the
/// pre-built handle.
///
/// Signature parallels the one-shot
/// [`empyrean_generate_ephemeris`](crate::ephemeris::empyrean_generate_ephemeris)
/// but takes `(handle, ctx, ...)`. Runs the same identity guard as
/// [`empyrean_builtsystem_propagate`] before dispatch; on pass the result is
/// bit-identical to the one-shot. Note the C-ABI ephemeris config carries no
/// divisor knob, so a handle frozen at a non-default divisor is rejected here
/// with [`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR`] rather than served under
/// the wrong dynamics; build the handle with the default divisor for
/// ephemeris reuse.
///
/// On success populates `result_out`; free it with
/// [`empyrean_ephemeris_result_free`](crate::ephemeris::empyrean_ephemeris_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_generate_ephemeris(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    observers_ptr: *const EmpyreanObserver,
    num_observers: usize,
    config: *const EmpyreanEphemerisConfig,
    result_out: *mut EmpyreanEphemerisResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || ctx.is_null()
            || orbits_ptr.is_null()
            || observers_ptr.is_null()
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return EMPYREAN_BUILTSYSTEM_NULL_POINTER;
        }
        let handle = unsafe { &*handle };
        let ctx_ref = unsafe { &*ctx };
        let cfg_ref = unsafe { &*config };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let observer_slice = unsafe { std::slice::from_raw_parts(observers_ptr, num_observers) };

        // Identity guard (a): data identity.
        if !handle.system.built_from(ctx_ref.ephemeris_data()) {
            set_last_error(
                "BuiltSystem was not built from this context's ephemeris data, \
                 rebuild the handle after loading a new context or any kernel",
            );
            return EMPYREAN_BUILTSYSTEM_DATA_MISMATCH;
        }

        let orbits = match build_orbits_for_ephemeris(orbit_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT);
            }
        };
        let observers = match build_observers_from_c(observer_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };
        let config = match build_ephemeris_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };

        // Identity guards (b) + (c): dispatch through the frozen system's
        // optical forward model (check_fresh + check_key run inside).
        let eph_result = match handle.system.generate_optical(&orbits, &observers, &config) {
            Ok(res) => res,
            Err(e) => {
                // Assembled on the failing path only; one String per
                // orbit is not a cost a successful ephemeris call should
                // carry.
                let ids: Vec<String> = orbit_slice
                    .iter()
                    .enumerate()
                    .map(|(i, o)| batch_orbit_id(o, i))
                    .collect();
                let epochs = batch_epochs(orbit_slice);
                let batch = ErrorBatch {
                    orbit_ids: &ids,
                    epochs_mjd_tdb: &epochs,
                };
                return map_eph_error_to_code(&e, Some(&batch));
            }
        };

        marshal_ephemeris_result(
            &eph_result,
            &caller_orbit_ids(orbit_slice),
            &caller_object_ids(orbit_slice),
            result_out,
        )
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_generate_ephemeris");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// Orbit determination through the handle
// ────────────────────────────────────────────────────────────────────

/// The ephemeris config whose frozen-key triple an OD fit runs under.
///
/// The fit derives its ephemeris config from the `ODConfig`, taking the
/// integration frame and the encounter-timescale divisor from
/// `EphemerisConfig::default()`, `ODConfig` carries no knob for either,
/// and only the force-model tier from the caller. The key is exactly
/// \\((\text{force\_model}, \text{frame}, \text{divisor})\\), so this
/// reproduces the two derived members and leaves the tier to
/// [`od_key_config_for`].
fn od_key_config() -> EphemerisConfig {
    EphemerisConfig::default()
}

/// [`od_key_config`] with the tier a specific fit will run under.
fn od_key_config_for(force_model: UpstreamForceModelTier, epsilon: f64) -> EphemerisConfig {
    let base = od_key_config();
    EphemerisConfig {
        propagation: EphemerisPropagationConfig {
            force_model,
            advanced: AdvancedIntegratorConfig {
                epsilon,
                ..base.propagation.advanced
            },
            ..base.propagation
        },
        ..base
    }
}

/// Validate a caller-supplied handle against the context and the OD
/// config it is about to serve, returning the handle to inject on pass or
/// a loud C code on failure.
///
/// This runs the same three guards the propagate path documents: data
/// identity, the frozen key split by axis, and staleness, and returns
/// the same `EMPYREAN_BUILTSYSTEM_*` code space, preceded by a guard the
/// propagate path has no need for: a config that will *move* the frozen
/// key mid-fit.
///
/// **This deliberately differs from the engine's internal behaviour.**
/// scott's own adoption filter *degrades* on a mismatch: it quietly drops
/// the handle and assembles a per-solve system, which costs speed and
/// nothing else. That is defensible for a handle the engine injected for
/// itself. It is not defensible here: a caller who named this entry point
/// asked to reuse a specific frozen force model, and silently fitting
/// under a differently-assembled one, while reporting success, is
/// exactly the hidden fallback the house rules forbid. So a mismatched
/// handle refuses the fit.
fn guard_handle_for_od(
    handle: &EmpyreanBuiltSystem,
    ctx: &EmpyreanContext,
    cfg: &ODConfig,
) -> Result<Arc<BuiltSystem>, i32> {
    // Guard (0): the config must not move the tier this guard is about to
    // validate. `auto_force_model` lets the fit re-pick its own
    // force-model tier part-way through, and the engine's adoption filter
    // re-checks the handle against the *new* tier, so a handle that
    // passes every check here is dropped downstream and the caller pays a
    // per-solve assembly while the call returns success. That is precisely
    // the silent non-amortization this entry point exists to make
    // impossible, so the combination is refused rather than accepted with
    // a caveat in prose. The one-shot entry points remain available for a
    // fit that must choose its own tier.
    if cfg.auto_force_model {
        set_last_error(
            "ODConfig::auto_force_model cannot be combined with a pre-built force-model \
             handle: the fit re-picks its own force-model tier part-way through, and no \
             frozen handle can follow it, the handle would be dropped mid-fit and every \
             solve would reassemble the force model while this call reported success. \
             Clear auto_force_model and freeze the handle at the tier you want, or drop \
             the handle and call the one-shot entry point, which selects the tier freely.",
        );
        return Err(EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY);
    }
    // Guard (a): data identity. `Arc::ptr_eq` on the kernels, so a handle
    // built from a different context can never serve this one's physics.
    if !handle.system.built_from(ctx.ephemeris_data()) {
        set_last_error(
            "BuiltSystem was not built from this context's ephemeris data, \
             rebuild the handle after loading a new context or any kernel",
        );
        return Err(EMPYREAN_BUILTSYSTEM_DATA_MISMATCH);
    }
    // Guards (b) + (c): key and freshness. Both live behind the engine's
    // forward-model entry points, so the cheapest way to run exactly the
    // engine's own checks, rather than a re-implementation that can drift
    // from them, is a zero-work forward model: no orbits, no observers,
    // no integration, but `check_fresh` + `check_key` run first and reject
    // before returning.
    let probe: Orbits<AU> = Orbits::empty();
    if let Err(e) = handle.system.generate_optical(
        &probe,
        &[],
        &od_key_config_for(cfg.force_model, cfg.epsilon),
    ) {
        return Err(map_eph_error_to_code(&e, None));
    }
    Ok(Arc::clone(&handle.system))
}

/// Shared null-pointer / guard preamble for the three OD entry points.
///
/// Returns the handle to inject into `ODConfig::built_system`, or the C
/// code to hand back.
fn resolve_od_handle(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    cfg: &ODConfig,
) -> Result<Arc<BuiltSystem>, i32> {
    if handle.is_null() || ctx.is_null() {
        set_last_error("null pointer argument");
        return Err(EMPYREAN_BUILTSYSTEM_NULL_POINTER);
    }
    guard_handle_for_od(unsafe { &*handle }, unsafe { &*ctx }, cfg)
}

/// Run the full orbit-determination pipeline over every object in
/// `observations`, reusing the pre-built handle for every fit in the
/// batch.
///
/// Signature parallels the one-shot
/// [`empyrean_determine`](crate::od::empyrean_determine) but takes
/// `(handle, ctx, ...)`, exactly as
/// [`empyrean_builtsystem_propagate`] relates to `empyrean_propagate`.
/// Every other argument keeps its name, position and meaning. Results are
/// bit-identical to the one-shot with the same config and a matching
/// handle; the handle only changes *when* the force model is assembled.
///
/// # The handle must be an OD handle
///
/// Build it with [`empyrean_builtsystem_new_for_od`]. OD does not
/// integrate in ICRF, so a handle built the way the propagation examples
/// build theirs is rejected here with
/// [`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`].
///
/// The identity guard runs before any fitting and **refuses** on a
/// mismatch: data identity ([`EMPYREAN_BUILTSYSTEM_DATA_MISMATCH`]),
/// frozen key ([`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`] /
/// `_FORCE_MODEL` / `_DIVISOR`), staleness
/// ([`EMPYREAN_BUILTSYSTEM_STALE`]). It never degrades to a per-solve
/// assembly: a caller who asked to amortize and silently is not is
/// precisely the failure this entry point exists to make impossible.
///
/// # `auto_force_model` is refused, not tolerated
///
/// `EmpyreanODConfig::auto_force_model` lets the fit re-pick its own
/// force-model tier part-way through, which no frozen handle can follow:
/// the engine would drop this handle mid-fit and reassemble per solve
/// while this call still returned `0`. Passing it with a handle therefore
/// fails with [`EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY`] and a message
/// naming the field. Set `auto_force_model = 0` and freeze the handle at
/// the tier you want, or drop the handle and call
/// [`empyrean_determine`](crate::od::empyrean_determine), which is free to
/// choose the tier.
///
/// # Return codes
///
/// The one-shot's codes, plus the guard codes above. On `0` and
/// [`EMPYREAN_DETERMINE_NONE_DELIVERED`](crate::od::EMPYREAN_DETERMINE_NONE_DELIVERED)
/// release `results_out` with
/// [`empyrean_determine_results_free`](crate::od::empyrean_determine_results_free).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn empyrean_builtsystem_determine(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    observations: *const crate::od::EmpyreanObservation,
    num_observations: usize,
    radar: *const crate::od::EmpyreanRadarObservation,
    num_radar: usize,
    initial_orbits: *const EmpyreanOrbit,
    num_initial_orbits: usize,
    config: *const crate::od::EmpyreanODConfig,
    results_out: *mut crate::od::EmpyreanDetermineResults,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        crate::od::determine_with_handle(
            Some((handle, ctx)),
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
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_determine");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Evaluate residuals for a single orbit against observations, reusing
/// the pre-built handle.
///
/// Signature parallels the one-shot
/// [`empyrean_evaluate`](crate::od::empyrean_evaluate) with `handle`
/// prepended. Same identity guard, same code space, the same OD-handle
/// requirement and the same `auto_force_model` refusal as
/// [`empyrean_builtsystem_determine`]. Free `result_out` with
/// [`empyrean_evaluate_result_free`](crate::od::empyrean_evaluate_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_evaluate(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const crate::od::EmpyreanObservation,
    num_observations: usize,
    radar: *const crate::od::EmpyreanRadarObservation,
    num_radar: usize,
    config: *const crate::od::EmpyreanODConfig,
    result_out: *mut crate::od::EmpyreanEvaluateResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        crate::od::evaluate_with_handle(
            Some((handle, ctx)),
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
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_evaluate");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Refine a single orbit estimate with new observations using a Bayesian
/// prior, reusing the pre-built handle.
///
/// Signature parallels the one-shot
/// [`empyrean_refine`](crate::od::empyrean_refine) with `handle`
/// prepended. Same identity guard, same code space, the same OD-handle
/// requirement and the same `auto_force_model` refusal as
/// [`empyrean_builtsystem_determine`]. This is
/// the measure-and-extend loop's entry point: build one handle, refine
/// many times through it. Free `result_out` with
/// [`empyrean_od_result_free`](crate::od::empyrean_od_result_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_refine(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const crate::od::EmpyreanObservation,
    num_observations: usize,
    radar: *const crate::od::EmpyreanRadarObservation,
    num_radar: usize,
    config: *const crate::od::EmpyreanODConfig,
    result_out: *mut crate::od::EmpyreanODResult,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        crate::od::refine_with_handle(
            Some((handle, ctx)),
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
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_refine");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Resolve the caller's handle (if any) against an already-built
/// `ODConfig`. `None` means the one-shot path: no handle, no guard.
///
/// Kept here beside the guard it runs so the OD module has one entry
/// point into this one.
pub(crate) fn od_handle_for(
    pair: Option<(*const EmpyreanBuiltSystem, *const EmpyreanContext)>,
    cfg: &ODConfig,
) -> Result<Option<Arc<BuiltSystem>>, i32> {
    match pair {
        None => Ok(None),
        Some((handle, ctx)) => resolve_od_handle(handle, ctx, cfg).map(Some),
    }
}

// ────────────────────────────────────────────────────────────────────
// Provenance
// ────────────────────────────────────────────────────────────────────

/// Populate `out` with a full reproducibility summary of the handle's frozen
/// force model and its captured kernel manifest.
///
/// Every field is populated from the system description and the manifest
/// snapshot; no field is left defaulted. Returns
/// [`EMPYREAN_BUILTSYSTEM_OK`] on success. The caller owns the heap arrays
/// inside `out` and must release them with
/// [`empyrean_builtsystem_description_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_describe(
    handle: *const EmpyreanBuiltSystem,
    out: *mut EmpyreanSystemDescription,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return EMPYREAN_BUILTSYSTEM_NULL_POINTER;
        }
        let handle = unsafe { &*handle };
        let desc = handle.system.describe();

        let force_model = match empyrean_core::ForceModelTier::try_from(desc.force_model) {
            Ok(f) => force_model_facade_to_int(f),
            Err(e) => {
                set_last_error(&e.to_string());
                return EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT;
            }
        };
        let frame = frame_to_int(desc.frame);

        // Perturber origins → owned NAIF-id array.
        let naifs: Vec<i32> = desc.perturber_origins.iter().map(|o| o.naif_id()).collect();
        let (perturber_origins, num_perturbers) = if naifs.is_empty() {
            (std::ptr::null_mut(), 0usize)
        } else {
            let layout = std::alloc::Layout::array::<i32>(naifs.len()).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut i32;
            if ptr.is_null() {
                set_last_error("allocation failed for perturber origins");
                return EMPYREAN_BUILTSYSTEM_ALLOC;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(naifs.as_ptr(), ptr, naifs.len());
            }
            (ptr, naifs.len())
        };

        // Kernel manifest → owned record array (each with owned C strings).
        let (kernels, num_kernels) = match alloc_kernel_records(&handle.kernel_manifest) {
            Ok(pair) => pair,
            Err(()) => {
                free_i32_array(perturber_origins, num_perturbers);
                set_last_error("allocation failed for kernel manifest");
                return EMPYREAN_BUILTSYSTEM_ALLOC;
            }
        };

        unsafe {
            *out = EmpyreanSystemDescription {
                force_model,
                frame,
                encounter_floor_angle: desc.encounter_floor_angle,
                relativistic: desc.relativistic as u8,
                asteroids: desc.asteroids as u8,
                has_bpc: desc.has_bpc as u8,
                perturber_origins,
                num_perturbers,
                kernels,
                num_kernels,
            };
        }
        EMPYREAN_BUILTSYSTEM_OK
    }));
    match r {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_builtsystem_describe");
            EMPYREAN_BUILTSYSTEM_PANIC
        }
    }
}

/// Free the heap arrays inside a description populated by
/// [`empyrean_builtsystem_describe`] (the perturber-id array and the kernel
/// records with their C strings). After this returns `desc` is
/// zero-initialized, safe to drop on the caller's stack. Passing null is a
/// no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_builtsystem_description_free(
    desc: *mut EmpyreanSystemDescription,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if desc.is_null() {
            return;
        }
        let d = unsafe { &mut *desc };
        free_i32_array(d.perturber_origins, d.num_perturbers);
        if !d.kernels.is_null() && d.num_kernels > 0 {
            for i in 0..d.num_kernels {
                let rec = unsafe { &*d.kernels.add(i) };
                unsafe {
                    free_c_str(rec.path);
                    free_c_str(rec.sha256);
                    free_c_str(rec.name);
                }
            }
            let layout = std::alloc::Layout::array::<EmpyreanKernelRecord>(d.num_kernels).unwrap();
            unsafe {
                std::alloc::dealloc(d.kernels as *mut u8, layout);
            }
        }
        d.perturber_origins = std::ptr::null_mut();
        d.num_perturbers = 0;
        d.kernels = std::ptr::null_mut();
        d.num_kernels = 0;
    }));
}

// ────────────────────────────────────────────────────────────────────
// Helpers (local to this module)
// ────────────────────────────────────────────────────────────────────

/// Map a handle-dispatch [`PropagationError`] onto its identity-guard C code.
/// The `KeyMismatch` axes and staleness each get a distinct loud code; every
/// other propagation failure surfaces its message under the generic
/// propagation code, never a silent success.
fn map_prop_error_to_code(e: &PropagationError, batch: Option<&ErrorBatch<'_>>) -> i32 {
    let code = match e {
        PropagationError::KeyMismatch(SystemKeyMismatch::Frame { .. }) => {
            set_last_error(&format!("BuiltSystem key mismatch: {e}"));
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME
        }
        PropagationError::KeyMismatch(SystemKeyMismatch::ForceModel { .. }) => {
            set_last_error(&format!("BuiltSystem key mismatch: {e}"));
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL
        }
        PropagationError::KeyMismatch(SystemKeyMismatch::EncounterFloor { .. }) => {
            set_last_error(&format!("BuiltSystem key mismatch: {e}"));
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR
        }
        PropagationError::StaleEphemerisData { .. } => {
            set_last_error(&format!("BuiltSystem is stale: {e}"));
            EMPYREAN_BUILTSYSTEM_STALE
        }
        other => {
            set_last_error(&format!("BuiltSystem propagation failed: {other}"));
            EMPYREAN_BUILTSYSTEM_PROPAGATION
        }
    };
    // The message is set; attach the row it applies to, when the engine
    // named one. `set_last_error` above cleared the slot, so this order
    // is the only one that survives.
    if let Some(orbit_id) = propagation_error_orbit_id(e) {
        crate::set_error_location(match batch {
            Some(b) => b.locate(orbit_id),
            None => crate::ErrorLocation::named(orbit_id),
        });
    }
    code
}

/// The orbit an engine propagation failure names, when it names one.
///
/// This is where the distribution's positional error reporting is
/// richest, and the reason is structural: the handle path hands this
/// boundary villeneuve's own typed error, whose per-orbit variants each
/// carry the `orbit_id` the failure belongs to. The one-shot entry
/// points reach the engine through a facade that renders the same error
/// to a string first, so on that path only the variants the facade keeps
/// structured survive.
///
/// Matched by variant rather than scraped out of the message: a rendered
/// string is a presentation detail that may be rephrased, and an id
/// recovered by pattern-matching prose would name the wrong orbit the
/// first time an id contains the surrounding punctuation.
fn propagation_error_orbit_id(e: &PropagationError) -> Option<&str> {
    match e {
        PropagationError::Integration { orbit_id, .. }
        | PropagationError::KeplerDTBackPropagation { orbit_id, .. }
        | PropagationError::Transform { orbit_id, .. }
        | PropagationError::InvalidDTConfiguration { orbit_id, .. }
        | PropagationError::OutputAssembly { orbit_id, .. }
        | PropagationError::DuplicateOrbitId { orbit_id, .. }
        | PropagationError::SigmaPointConstruction { orbit_id, .. }
        | PropagationError::SampledParameterOutOfDomain { orbit_id, .. } => Some(orbit_id),
        // The remaining variants are batch-wide or body-wide (an
        // empty epoch grid, a missing GM, a thread-pool failure, the
        // identity guards) and have no single offending row. Reporting
        // none is the honest answer; naming orbit 0 would not be.
        //
        // The arm is a wildcard because the engine's error enum is
        // `#[non_exhaustive]`, which means an engine bump that adds a
        // per-orbit variant lands here silently rather than failing the
        // build. Re-audit this match against the enum whenever the
        // pinned engine moves.
        _ => None,
    }
}

/// Map a handle-dispatch [`EphemerisGenerationError`] onto its C code,
/// delegating the identity-guard axes to [`map_prop_error_to_code`].
fn map_eph_error_to_code(e: &EphemerisGenerationError, batch: Option<&ErrorBatch<'_>>) -> i32 {
    match e {
        EphemerisGenerationError::Propagation(inner) => map_prop_error_to_code(inner, batch),
        other => {
            set_last_error(&format!("BuiltSystem ephemeris generation failed: {other}"));
            EMPYREAN_BUILTSYSTEM_PROPAGATION
        }
    }
}

/// Map the facade force-model tier to its C code.
fn force_model_facade_to_int(fm: empyrean_core::ForceModelTier) -> i32 {
    use empyrean_core::ForceModelTier as F;
    match fm {
        F::Approximate => 0,
        F::Basic => 1,
        F::Standard => 2,
        // `ForceModelTier` is #[non_exhaustive]; a tier added upstream that
        // this release does not yet map surfaces as -1, not a wrong id.
        _ => -1,
    }
}

/// Map a [`KernelKind`] to its C tag. Exhaustive on purpose: a new kernel
/// kind upstream is a compile error here, forcing the tag table to grow
/// rather than silently collapsing into a wrong category.
fn kernel_kind_to_int(kind: KernelKind) -> i32 {
    match kind {
        KernelKind::SPK => EMPYREAN_KERNEL_KIND_SPK,
        KernelKind::BPC => EMPYREAN_KERNEL_KIND_BPC,
        KernelKind::TPC => EMPYREAN_KERNEL_KIND_TPC,
        KernelKind::Gravity => EMPYREAN_KERNEL_KIND_GRAVITY,
        KernelKind::ObsCodes => EMPYREAN_KERNEL_KIND_OBSCODES,
        KernelKind::EOPSigma => EMPYREAN_KERNEL_KIND_EOP_SIGMA,
    }
}

/// Allocate and populate a C array of [`EmpyreanKernelRecord`] from the
/// captured manifest. Each provenance variant populates exactly its own
/// fields (file: path/sha256/bytes; built-in: name; in-memory: none); no
/// field is fabricated. Returns `(null, 0)` for an empty manifest, or
/// `Err(())` on allocation failure.
fn alloc_kernel_records(
    manifest: &[KernelRecord],
) -> Result<(*mut EmpyreanKernelRecord, usize), ()> {
    let n = manifest.len();
    if n == 0 {
        return Ok((std::ptr::null_mut(), 0));
    }
    let layout = std::alloc::Layout::array::<EmpyreanKernelRecord>(n).map_err(|_| ())?;
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanKernelRecord;
    if ptr.is_null() {
        return Err(());
    }
    for (i, rec) in manifest.iter().enumerate() {
        let kind = kernel_kind_to_int(rec.kind);
        let (provenance, path, sha256, bytes, name) = match &rec.provenance {
            KernelProvenance::File {
                path,
                sha256,
                bytes,
            } => (
                EMPYREAN_KERNEL_PROVENANCE_FILE,
                to_c_str(&path.to_string_lossy()),
                to_c_str(sha256),
                *bytes,
                std::ptr::null_mut(),
            ),
            KernelProvenance::InMemory => (
                EMPYREAN_KERNEL_PROVENANCE_IN_MEMORY,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0u64,
                std::ptr::null_mut(),
            ),
            KernelProvenance::BuiltIn { name } => (
                EMPYREAN_KERNEL_PROVENANCE_BUILT_IN,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0u64,
                to_c_str(name),
            ),
        };
        unsafe {
            ptr.add(i).write(EmpyreanKernelRecord {
                kind,
                provenance,
                path,
                sha256,
                bytes,
                name,
            });
        }
    }
    Ok((ptr, n))
}

/// Free an `i32` array allocated by [`empyrean_builtsystem_describe`].
fn free_i32_array(ptr: *mut i32, len: usize) {
    if !ptr.is_null() && len > 0 {
        let layout = std::alloc::Layout::array::<i32>(len).unwrap();
        unsafe {
            std::alloc::dealloc(ptr as *mut u8, layout);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Structural checks (no ephemeris data required) ──────────

    /// The identity-guard axes must map to *distinct* codes: a caller that
    /// only pattern-matches numeric codes can tell data / frame / force-model
    /// / divisor / stale apart. Guards against an accidental collision if the
    /// table is edited.
    #[test]
    fn identity_guard_codes_are_distinct() {
        let codes = [
            EMPYREAN_BUILTSYSTEM_DATA_MISMATCH,
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME,
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL,
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR,
            EMPYREAN_BUILTSYSTEM_STALE,
        ];
        let mut sorted = codes.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            codes.len(),
            "identity-guard codes must be distinct"
        );
    }

    // ── Full round-trip (gated on ephemeris data) ───────────────

    fn try_context() -> Option<EmpyreanContext> {
        empyrean_core::Context::from_data_dir(None).ok()
    }

    fn last_err() -> String {
        let p = crate::empyrean_last_error();
        if p.is_null() {
            return String::new();
        }
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }

    /// A gravity-only heliocentric Cartesian orbit (au, au/day).
    fn base_orbit() -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: 0, // Cartesian
                frame: 0,          // ICRF
                origin: 10,        // Sun (NAIF)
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
            phot_system: -1,
            h_mag: f64::NAN,
            slope1: 0.0,
            slope2: 0.0,
            thrust_arcs: std::ptr::null(),
            n_thrust_arcs: 0,
            dv_corrections: std::ptr::null(),
            n_dv_corrections: 0,
            dv_frame: crate::propagate::EMPYREAN_THRUST_FRAME_UNSET,
            has_srp: 0,
            srp_amrat: 0.0,
            srp_cr: 0.0,
            covariance: crate::joint::empty_packed_joint(),
            has_phot_covariance: 0,
            phot_covariance: [[0.0; 3]; 3],
        }
    }

    /// A Standard-tier, first-order config. `zeroed` gives the right
    /// sentinels for every field except the dt_* NaN-means-auto slots.
    fn standard_first_config() -> EmpyreanPropagationConfig {
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2; // Standard
        cfg.frame = 0; // ICRF
        cfg.uncertainty_method.tag = crate::propagate::EMPYREAN_UNCERTAINTY_FIRST;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        cfg
    }

    /// A handle propagation is bit-identical to the one-shot `empyrean_propagate`
    /// for the same orbit/config; the handle only changes *when* the force
    /// model is assembled, not the numerics.
    #[test]
    fn builtsystem_propagate_matches_one_shot() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_propagate_matches_one_shot: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = standard_first_config();
        let times = [59000.0f64, 59010.0, 59030.0];
        let orbits = [base_orbit()];

        // One-shot baseline.
        let mut one_shot: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            crate::propagate::empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut one_shot,
            )
        };
        assert_eq!(rc, 0, "one-shot propagate failed: {}", last_err());

        // Through the handle.
        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(ctx_ptr, 2, 0, &mut handle) };
        assert_eq!(
            hc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle build failed: {}",
            last_err()
        );
        assert!(!handle.is_null());

        let mut via_handle: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let pc = unsafe {
            empyrean_builtsystem_propagate(
                handle,
                ctx_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut via_handle,
            )
        };
        assert_eq!(
            pc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle propagate failed: {}",
            last_err()
        );

        assert_eq!(one_shot.num_states, via_handle.num_states);
        let n = one_shot.num_states;
        assert_eq!(n, times.len());
        for i in 0..n {
            let a = unsafe { &*one_shot.states.add(i) };
            let b = unsafe { &*via_handle.states.add(i) };
            assert_eq!(a.epoch_mjd_tdb, b.epoch_mjd_tdb, "epoch[{i}]");
            assert_eq!(a.x, b.x, "x[{i}] bit-identical");
            assert_eq!(a.y, b.y, "y[{i}] bit-identical");
            assert_eq!(a.z, b.z, "z[{i}] bit-identical");
            assert_eq!(a.vx, b.vx, "vx[{i}] bit-identical");
            assert_eq!(a.vy, b.vy, "vy[{i}] bit-identical");
            assert_eq!(a.vz, b.vz, "vz[{i}] bit-identical");
        }

        unsafe {
            crate::propagate::empyrean_propagation_result_free(&mut one_shot);
            crate::propagate::empyrean_propagation_result_free(&mut via_handle);
            empyrean_builtsystem_free(handle);
        }
    }

    /// `describe()` reports the frozen force-model/frame/divisor + a
    /// non-empty kernel manifest whose SHA-256 for a FILE record matches an
    /// independent digest of that file.
    #[test]
    fn builtsystem_describe_reports_provenance() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_describe_reports_provenance: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(ctx_ptr, 2, 0, &mut handle) };
        assert_eq!(
            hc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle build failed: {}",
            last_err()
        );

        let mut desc: EmpyreanSystemDescription = unsafe { std::mem::zeroed() };
        let dc = unsafe { empyrean_builtsystem_describe(handle, &mut desc) };
        assert_eq!(
            dc,
            EMPYREAN_BUILTSYSTEM_OK,
            "describe failed: {}",
            last_err()
        );

        assert_eq!(desc.force_model, 2, "Standard tier");
        assert_eq!(desc.frame, 0, "ICRF");
        // (0.11.0 ruling) the encounter-timescale DIVISOR knob is gone; the
        // describe field is now `encounter_floor_angle`, a different quantity,
        // so the old `== 1000.0` divisor assertion is dropped rather than
        // reinterpreted.
        assert_eq!(desc.relativistic, 1, "Standard tier includes GR");
        assert_eq!(desc.asteroids, 1, "Standard tier includes N16 asteroids");
        assert_eq!(desc.has_bpc, 1, "Standard tier loads a BPC");
        assert!(desc.num_perturbers > 0, "Standard tier has perturbers");
        assert!(!desc.perturber_origins.is_null());
        assert!(desc.num_kernels > 0, "kernel manifest is non-empty");
        assert!(!desc.kernels.is_null());

        // Pick the smallest FILE-provenance record and re-digest it.
        use sha2::{Digest, Sha256};
        let mut smallest: Option<(String, String, u64)> = None;
        for i in 0..desc.num_kernels {
            let rec = unsafe { &*desc.kernels.add(i) };
            if rec.provenance != EMPYREAN_KERNEL_PROVENANCE_FILE {
                continue;
            }
            assert!(!rec.path.is_null(), "FILE record has a path");
            assert!(!rec.sha256.is_null(), "FILE record has a sha256");
            let path = unsafe { std::ffi::CStr::from_ptr(rec.path) }
                .to_str()
                .unwrap()
                .to_string();
            let sha = unsafe { std::ffi::CStr::from_ptr(rec.sha256) }
                .to_str()
                .unwrap()
                .to_string();
            assert_eq!(sha.len(), 64, "sha256 is 64 lowercase-hex chars");
            if smallest
                .as_ref()
                .map(|(_, _, b)| rec.bytes < *b)
                .unwrap_or(true)
            {
                smallest = Some((path, sha, rec.bytes));
            }
        }
        let (path, manifest_sha, manifest_bytes) =
            smallest.expect("expected at least one FILE-provenance kernel");
        let mut file = std::fs::File::open(&path).expect("open kernel file");
        let mut hasher = Sha256::new();
        let hashed_bytes = std::io::copy(&mut file, &mut hasher).expect("hash kernel file");
        let independent = format!("{:x}", hasher.finalize());
        assert_eq!(
            hashed_bytes, manifest_bytes,
            "byte count matches for {path}"
        );
        assert_eq!(
            independent, manifest_sha,
            "manifest SHA-256 matches an independent digest of {path}"
        );

        unsafe {
            empyrean_builtsystem_description_free(&mut desc);
            empyrean_builtsystem_free(handle);
        }
    }

    /// Ephemeris generation through the handle is bit-identical to the
    /// one-shot `empyrean_generate_ephemeris` for the same orbit / observer /
    /// config, exercising the second forward-model method and the shared
    /// ephemeris marshaling.
    #[test]
    fn builtsystem_generate_ephemeris_matches_one_shot() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_generate_ephemeris_matches_one_shot: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        // Standard-tier, first-order ephemeris config with diagnostics on.
        let mut cfg: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
        cfg.propagation.force_model = 2;
        cfg.propagation.frame = 0;
        cfg.propagation.uncertainty_method.tag = crate::propagate::EMPYREAN_UNCERTAINTY_FIRST;
        cfg.propagation.advanced.dt_initial = f64::NAN;
        cfg.propagation.advanced.dt_min = f64::NAN;
        cfg.compute_diagnostics = 1;

        let orbits = [base_orbit()];
        // A geocentric-ish SSB observer state (au, au/day) at the orbit epoch.
        let observers = [EmpyreanObserver {
            obs_code: [b'5', b'0', b'0', 0],
            epoch_mjd_tdb: 59000.0,
            x: 0.9,
            y: -0.42,
            z: -0.18,
            vx: 0.0075,
            vy: 0.0148,
            vz: 0.0064,
            observing_night: -1,
            // The construction basis ephemeris generation requires.
            frame: 0,  // ICRF
            origin: 0, // solar-system barycenter
            stamp_scale: 0,
            stamp_mjd: 0.0,
        }];

        // One-shot baseline.
        let mut one_shot: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            crate::ephemeris::empyrean_generate_ephemeris(
                ctx_ptr,
                orbits.as_ptr(),
                1,
                observers.as_ptr(),
                1,
                &cfg,
                &mut one_shot,
            )
        };
        assert_eq!(rc, 0, "one-shot generate_ephemeris failed: {}", last_err());

        // Through the handle.
        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(ctx_ptr, 2, 0, &mut handle) };
        assert_eq!(
            hc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle build failed: {}",
            last_err()
        );

        let mut via_handle: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let ec = unsafe {
            empyrean_builtsystem_generate_ephemeris(
                handle,
                ctx_ptr,
                orbits.as_ptr(),
                1,
                observers.as_ptr(),
                1,
                &cfg,
                &mut via_handle,
            )
        };
        assert_eq!(
            ec,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle generate_ephemeris failed: {}",
            last_err()
        );

        assert_eq!(one_shot.num_entries, via_handle.num_entries);
        assert!(one_shot.num_entries > 0, "expected at least one entry");
        for i in 0..one_shot.num_entries {
            let a = unsafe { &*one_shot.entries.add(i) };
            let b = unsafe { &*via_handle.entries.add(i) };
            assert_eq!(a.ra_deg, b.ra_deg, "ra[{i}] bit-identical");
            assert_eq!(a.dec_deg, b.dec_deg, "dec[{i}] bit-identical");
            assert_eq!(a.rho_au, b.rho_au, "rho[{i}] bit-identical");
        }

        unsafe {
            crate::ephemeris::empyrean_ephemeris_result_free(&mut one_shot);
            crate::ephemeris::empyrean_ephemeris_result_free(&mut via_handle);
            empyrean_builtsystem_free(handle);
        }
    }

    /// An ephemeris row carries, beside its bare sky 6×6, the covariance's
    /// kind tag and the self-describing packed joint: under SecondOrder the
    /// kind is SECOND_ORDER, the joint is a width-6 SKY functional, and the
    /// joint's leading state block equals the bare `covariance` field.
    ///
    /// Mutation record: hardcode `cov_kind` to LINEAR (or `covariance_kind_to_u8`
    /// → LINEAR) in `marshal_ephemeris_result`, and the `SECOND_ORDER`
    /// assertion goes red; return `empty_packed_joint()` for a covariance-
    /// bearing row and the width-6 / state-block assertions go red.
    #[test]
    fn ephemeris_row_carries_sky_kind_and_joint() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run ephemeris_row_carries_sky_kind_and_joint: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        // A covariance-bearing orbit (small diagonal state 6×6, flat path) so
        // the sky covariance is delivered; SecondOrder so its kind is tagged.
        let mut orbit = base_orbit();
        let mut cov = [[0.0f64; 6]; 6];
        cov[0][0] = 1e-12;
        cov[1][1] = 1e-12;
        cov[2][2] = 1e-12;
        cov[3][3] = 1e-16;
        cov[4][4] = 1e-16;
        cov[5][5] = 1e-16;
        orbit.state.covariance = cov;
        orbit.state.has_covariance = 1;
        let orbits = [orbit];

        let mut cfg: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
        cfg.propagation.force_model = 2;
        cfg.propagation.frame = 0;
        cfg.propagation.uncertainty_method.tag = crate::propagate::EMPYREAN_UNCERTAINTY_SECOND;
        cfg.propagation.advanced.dt_initial = f64::NAN;
        cfg.propagation.advanced.dt_min = f64::NAN;
        cfg.compute_diagnostics = 1;

        let observers = [EmpyreanObserver {
            obs_code: [b'5', b'0', b'0', 0],
            epoch_mjd_tdb: 59010.0,
            x: 0.9,
            y: -0.42,
            z: -0.18,
            vx: 0.0075,
            vy: 0.0148,
            vz: 0.0064,
            observing_night: -1,
            frame: 0,
            origin: 0,
            stamp_scale: 0,
            stamp_mjd: 0.0,
        }];

        let mut result: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            crate::ephemeris::empyrean_generate_ephemeris(
                ctx_ptr,
                orbits.as_ptr(),
                1,
                observers.as_ptr(),
                1,
                &cfg,
                &mut result,
            )
        };
        assert_eq!(rc, 0, "generate_ephemeris failed: {}", last_err());
        assert!(result.num_entries > 0, "expected an entry");
        let e = unsafe { &*result.entries };
        assert_eq!(e.has_covariance, 1, "the covariance path ran");
        assert_eq!(
            e.cov_kind,
            crate::propagate::EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
            "a SecondOrder run tags the row's sky covariance SECOND_ORDER"
        );
        assert_eq!(e.joint.width, 6, "the sky joint is width 6");
        assert_eq!(
            e.joint.functional,
            crate::joint::wire_tags::EMPYREAN_JOINT_FUNCTIONAL_SKY,
            "the joint describes the sky functional"
        );
        assert_eq!(
            e.joint.kind, e.cov_kind,
            "the joint's kind agrees with the row's cov_kind"
        );
        // The joint's leading 6×6 (packed lower triangle, mirrored) equals the
        // bare sky covariance field.
        assert!(!e.joint.tri.is_null(), "a width-6 joint carries a triangle");
        let tri = unsafe { std::slice::from_raw_parts(e.joint.tri, e.joint.tri_len) };
        for i in 0..6 {
            for j in 0..=i {
                let v = tri[i * (i + 1) / 2 + j];
                assert_eq!(v, e.covariance[i][j], "joint state block ({i},{j})");
                assert_eq!(
                    v, e.covariance[j][i],
                    "joint state block symmetric ({i},{j})"
                );
            }
        }

        unsafe { crate::ephemeris::empyrean_ephemeris_result_free(&mut result) };
    }

    /// A target time that is NaN or infinite is refused by name through the
    /// handle exactly as the one-shot refuses it: the same words, no rows.
    ///
    /// Mutation record: delete the `refuse_non_finite_target_times` call in
    /// `empyrean_builtsystem_propagate` and the handle leg goes red.
    #[test]
    fn a_non_finite_target_time_is_refused_through_the_handle_and_the_one_shot() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run the non-finite target time test: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = standard_first_config();
        let orbits = [base_orbit()];
        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(ctx_ptr, 2, 0, &mut handle) };
        assert_eq!(hc, EMPYREAN_BUILTSYSTEM_OK, "{}", last_err());

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let times = [59000.0f64, bad];
            let mut one_shot: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                crate::propagate::empyrean_propagate(
                    ctx_ptr,
                    orbits.as_ptr(),
                    1,
                    times.as_ptr(),
                    times.len(),
                    &cfg,
                    &mut one_shot,
                )
            };
            assert_ne!(rc, 0, "the one-shot must refuse a target time of {bad}");
            let one_shot_text = last_err();
            assert!(
                one_shot_text.contains("target time 1") && one_shot_text.contains("finite MJD"),
                "the one-shot refusal names the time: {one_shot_text}"
            );

            let mut via_handle: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
            let hc = unsafe {
                empyrean_builtsystem_propagate(
                    handle,
                    ctx_ptr,
                    orbits.as_ptr(),
                    1,
                    times.as_ptr(),
                    times.len(),
                    &cfg,
                    &mut via_handle,
                )
            };
            assert_eq!(
                hc, EMPYREAN_BUILTSYSTEM_INVALID_ARGUMENT,
                "the handle must refuse a target time of {bad}"
            );
            assert_eq!(
                last_err(),
                one_shot_text,
                "the handle refuses in the one-shot's own words"
            );
        }
        unsafe { empyrean_builtsystem_free(handle) };
    }

    /// The identity guard fires loudly and by-axis for a per-call config that
    /// diverges from the frozen key, never a silent rebuild under the wrong
    /// dynamics.
    #[test]
    fn builtsystem_guard_fires_on_key_mismatch() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_guard_fires_on_key_mismatch: no data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(ctx_ptr, 2, 0, &mut handle) };
        assert_eq!(
            hc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle build failed: {}",
            last_err()
        );

        let times = [59000.0f64, 59010.0];
        let orbits = [base_orbit()];

        // Force-model axis: frozen Standard, call requests Basic.
        let mut cfg_fm = standard_first_config();
        cfg_fm.force_model = 1; // Basic
        let mut out_fm: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let rc_fm = unsafe {
            empyrean_builtsystem_propagate(
                handle,
                ctx_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg_fm,
                &mut out_fm,
            )
        };
        assert_eq!(
            rc_fm,
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FORCE_MODEL,
            "force-model mismatch must fire by axis: {}",
            last_err()
        );

        // Frame axis: frozen ICRF, call requests EclipticJ2000.
        let mut cfg_fr = standard_first_config();
        cfg_fr.frame = 1; // EclipticJ2000
        let mut out_fr: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let rc_fr = unsafe {
            empyrean_builtsystem_propagate(
                handle,
                ctx_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg_fr,
                &mut out_fr,
            )
        };
        assert_eq!(
            rc_fr,
            EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME,
            "frame mismatch must fire by axis: {}",
            last_err()
        );

        // DELETED (0.11.0 ruling): the "divisor axis" key-mismatch sub-check.
        // The encounter-timescale DIVISOR knob is gone from the C advanced
        // config, so a divisor mismatch can no longer be triggered from the C
        // side. The `_ENCOUNTER_FLOOR` axis exists (renamed from `_DIVISOR`)
        // but has no C-config knob to perturb: the floor derives from the
        // integrator epsilon, so its key-mismatch successor is out of this
        // test's scope.

        unsafe { empyrean_builtsystem_free(handle) };
    }

    /// A handle used with a *different* context (distinct ephemeris-data
    /// instance) is rejected as a data mismatch, never silently rebuilt
    /// against the foreign kernels.
    #[test]
    fn builtsystem_guard_fires_on_data_mismatch() {
        let ctx_a = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_guard_fires_on_data_mismatch: no data dir");
            }
        };
        let ctx_b = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run builtsystem_guard_fires_on_data_mismatch: second context");
            }
        };
        let a_ptr: *const EmpyreanContext = &ctx_a;
        let b_ptr: *const EmpyreanContext = &ctx_b;

        let mut handle: *mut EmpyreanBuiltSystem = std::ptr::null_mut();
        let hc = unsafe { empyrean_builtsystem_new(a_ptr, 2, 0, &mut handle) };
        assert_eq!(
            hc,
            EMPYREAN_BUILTSYSTEM_OK,
            "handle build failed: {}",
            last_err()
        );

        let times = [59000.0f64, 59010.0];
        let orbits = [base_orbit()];
        let cfg = standard_first_config();

        // Wrong context → loud data mismatch.
        let mut out_bad: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let rc_bad = unsafe {
            empyrean_builtsystem_propagate(
                handle,
                b_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut out_bad,
            )
        };
        assert_eq!(
            rc_bad,
            EMPYREAN_BUILTSYSTEM_DATA_MISMATCH,
            "foreign context must be rejected: {}",
            last_err()
        );

        // Correct context → succeeds (proves the guard is specific, not
        // rejecting everything).
        let mut out_ok: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let rc_ok = unsafe {
            empyrean_builtsystem_propagate(
                handle,
                a_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut out_ok,
            )
        };
        assert_eq!(
            rc_ok,
            EMPYREAN_BUILTSYSTEM_OK,
            "correct context must pass: {}",
            last_err()
        );

        unsafe {
            crate::propagate::empyrean_propagation_result_free(&mut out_ok);
            empyrean_builtsystem_free(handle);
        }
    }
}
