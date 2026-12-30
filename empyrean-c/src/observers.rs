use std::ffi::CStr;
use std::panic::AssertUnwindSafe;

use crate::{EmpyreanContext, set_last_error};

// ── C-compatible types ──────────────────────────────────────

/// A single observer state for the C API.
///
/// The state is expressed in the `(frame, origin)` basis carried in the
/// two tail fields. Before ABI 3 the basis was an undeclared ICRF / SSB
/// assumption baked into the field docs; it is now on the struct, so a
/// consumer reading a row never has to infer which basis produced it.
#[repr(C)]
pub struct EmpyreanObserver {
    /// MPC observatory code: left-aligned and NUL-padded in a 4-byte
    /// field. A 4-character code fills all four bytes (no terminator); a
    /// shorter code is NUL-padded. Read up to the first NUL.
    pub obs_code: [u8; 4],
    /// Epoch as MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// Position in the `(frame, origin)` basis below (au).
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// Velocity in the `(frame, origin)` basis below (au/day).
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    /// Observing night as YYYYMMDD integer, or -1 if unavailable
    /// (space-based observers, or a site without a longitude). -1 means
    /// the same on input: the night is treated as absent, never as a
    /// date.
    ///
    /// The night is the local calendar date on which the observing night
    /// began: the UTC epoch is shifted by the site's east longitude to
    /// local mean solar time, and epochs before local noon stamp the
    /// previous date. MPC east-of-Greenwich longitudes in [0, 360) are
    /// wrapped to signed [-180, 180] before the fold, so a site west of
    /// Greenwich (e.g. 289 E in Chile) shifts by -71 degrees, not +19
    /// hours.
    pub observing_night: i32,
    /// Reference frame the state is expressed in: 0=ICRF,
    /// 1=EclipticJ2000 (same encoding as
    /// `EmpyreanPropagationConfig::frame`).
    ///
    /// Appended at the tail of the struct deliberately: growing a
    /// `#[repr(C)]` record at the end is the only way to extend it
    /// without moving an existing field's offset.
    pub frame: i32,
    /// NAIF id of the body the state is relative to (0 = solar-system
    /// barycenter, 399 = Earth, …), same encoding as
    /// `EmpyreanPropagatedState::origin`.
    pub origin: i32,
    /// The scale the observation time was stated in, when the observer was
    /// built from a stamp: `EMPYREAN_OBSERVER_STAMP_NONE` (0, built from a
    /// TDB epoch: no stamp), `EMPYREAN_OBSERVER_STAMP_UTC` (1) or
    /// `EMPYREAN_OBSERVER_STAMP_UT` (2). Zero is "no stamp", so a zeroed
    /// record is a TDB-built observer.
    ///
    /// Appended at the tail like `frame` and `origin`, so no earlier offset
    /// moved.
    pub stamp_scale: i32,
    /// The stamp as stated, an MJD in `stamp_scale` (UTC or UT); 0.0 when
    /// `stamp_scale` is `EMPYREAN_OBSERVER_STAMP_NONE`. `epoch_mjd_tdb` is
    /// the TDB instant the stamp's conversion defines.
    pub stamp_mjd: f64,
}

/// The observer-stamp coding: NONE (a TDB epoch) = 0, UTC = 1, UT = 2.
///
/// **Not the `EmpyreanTimeScale` coding**, which is UTC = 0, TDB = 1,
/// UT = 2. The two integer codings describe the same scales with different
/// values, and passing an `EmpyreanTimeScale` code as a stamp scale converts
/// the epoch with the wrong scale and raises no error.
///
/// No stamp: the observer was built from a TDB epoch.
pub const EMPYREAN_OBSERVER_STAMP_NONE: i32 = 0;
/// The observation time was stated in UTC (at or after 1960-01-01).
pub const EMPYREAN_OBSERVER_STAMP_UTC: i32 = 1;
/// The observation time was stated in UT (before 1960-01-01).
pub const EMPYREAN_OBSERVER_STAMP_UT: i32 = 2;

/// Result containing an array of observer states.
#[repr(C)]
pub struct EmpyreanObserverResult {
    pub observers: *mut EmpyreanObserver,
    pub num_observers: usize,
}

// ── empyrean_get_observers ──────────────────────────────────

/// Compute observer states for given observatory codes and epochs, in a
/// caller-chosen `(frame, origin)` basis.
///
/// The result is the Cartesian product `obs_codes × epochs`, **code-major**:
/// all epochs for `obs_codes[0]`, then all epochs for `obs_codes[1]`, so
/// `observers[i * num_epochs + j]` is `(obs_codes[i], epochs[j])`.
///
/// # Choosing a basis
///
/// `frame = 0` (ICRF) with `origin = 0` (solar-system barycenter) is the
/// **construction basis**, the one every consumer of an observer state
/// requires, and the one to pass when the observers are headed for
/// `empyrean_generate_ephemeris`,
/// `empyrean_builtsystem_generate_ephemeris`, or orbit determination.
/// Requesting it takes no transform at all: the observers come back
/// exactly as constructed, bit for bit. Any other basis rotates and/or
/// translates them, which is what a consumer plotting observer geometry
/// wants (e.g. heliocentric ecliptic site positions via
/// `frame = 1`, `origin = 10`).
///
/// Each returned row carries the basis it is expressed in
/// ([`EmpyreanObserver::frame`] / [`EmpyreanObserver::origin`]), so a
/// row is never ambiguous about which basis produced it.
///
/// # Returns
///
/// `0` on success; `result_out` is populated and the caller must free it
/// with `empyrean_observer_result_free()`.
///
/// Every rejection aborts the whole call; there is no partial output and
/// no silently untransformed entry. The failure codes are split by
/// **remedy**, not flattened, because a channel that collapses them tells
/// an operator to fix their input when the fix is on disk:
///
/// - `-1`: retry with different arguments: an observatory code is not in
///   the registry; `frame` is one an observer cannot be rotated into
///   (anything outside ICRF ↔ EclipticJ2000); `origin` names an MPC site
///   rather than an SPK body; a null pointer or non-UTF-8 code.
/// - `-2`: load or fetch data, the arguments are fine: the code names a
///   space telescope whose SPK is not loaded; `origin` has no SPK
///   coverage at a requested epoch; an epoch falls outside the loaded
///   BPC's window, or this context carries no BPC / no observatory
///   registry at all.
/// - `-5`: allocation failure. `-99`: a panic was caught at the boundary.
///
/// Call `empyrean_last_error()` for the message in every failing case.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_get_observers(
    ctx: *const EmpyreanContext,
    obs_codes: *const *const std::ffi::c_char,
    num_codes: usize,
    epochs_mjd_tdb: *const f64,
    num_epochs: usize,
    frame: i32,
    origin: i32,
    result_out: *mut EmpyreanObserverResult,
) -> i32 {
    unsafe {
        get_observers_common(
            ctx,
            obs_codes,
            num_codes,
            epochs_mjd_tdb,
            std::ptr::null(),
            num_epochs,
            frame,
            origin,
            result_out,
            "empyrean_get_observers",
        )
    }
}

/// Compute observer states at epochs stated in a named time scale, in a
/// caller-chosen `(frame, origin)` basis.
///
/// As `empyrean_get_observers`, except that each epoch carries its scale:
/// `epoch_scales[j]` is an observer-stamp code, NOT an `EmpyreanTimeScale`
/// value (that coding is UTC = 0, TDB = 1, UT = 2; a TDB epoch passed as `1`
/// would be read here as UTC, with no error). It is one of
/// `EMPYREAN_OBSERVER_STAMP_NONE` (0, the
/// epoch is an MJD TDB, no stamp is kept), `EMPYREAN_OBSERVER_STAMP_UTC`
/// (1, an MJD UTC at or after 1960-01-01) or `EMPYREAN_OBSERVER_STAMP_UT`
/// (2, an MJD UT before 1960-01-01). A null `epoch_scales` means every
/// epoch is TDB, which makes this call the same as `empyrean_get_observers`.
///
/// A stamp is converted to TDB once by the engine; the row keeps the stamp
/// as stated (`stamp_scale`, `stamp_mjd`) beside the TDB instant
/// (`epoch_mjd_tdb`), and the Earth's rotation reads a UT stamp as UT1. A
/// scale code outside 0..=2, a non-finite stamp, a UTC stamp before 1960 and
/// a UT stamp at or after it are refused by name (`-1`); every other code is
/// as `empyrean_get_observers`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_get_observers_at(
    ctx: *const EmpyreanContext,
    obs_codes: *const *const std::ffi::c_char,
    num_codes: usize,
    epochs_mjd: *const f64,
    epoch_scales: *const i32,
    num_epochs: usize,
    frame: i32,
    origin: i32,
    result_out: *mut EmpyreanObserverResult,
) -> i32 {
    unsafe {
        get_observers_common(
            ctx,
            obs_codes,
            num_codes,
            epochs_mjd,
            epoch_scales,
            num_epochs,
            frame,
            origin,
            result_out,
            "empyrean_get_observers_at",
        )
    }
}

/// One epoch of the request as the engine takes it: a TDB instant, or a UTC
/// or UT stamp as stated.
pub(crate) fn observer_epoch_from_c(
    mjd: f64,
    scale: i32,
) -> Result<empyrean_core::observers::ObserverEpoch, String> {
    use empyrean_core::time::{Epoch, UT, UTC};
    match scale {
        EMPYREAN_OBSERVER_STAMP_NONE => Ok(Epoch::from_mjd(mjd).into()),
        EMPYREAN_OBSERVER_STAMP_UTC => Epoch::<UTC>::try_from_mjd(mjd)
            .map(Into::into)
            .map_err(|e| format!("UTC stamp {mjd}: {e}")),
        EMPYREAN_OBSERVER_STAMP_UT => Epoch::<UT>::try_from_mjd(mjd)
            .map(Into::into)
            .map_err(|e| format!("UT stamp {mjd}: {e}")),
        other => Err(format!(
            "unknown observer epoch scale {other}: expected 0 (TDB), 1 (UTC) or 2 (UT)"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn get_observers_common(
    ctx: *const EmpyreanContext,
    obs_codes: *const *const std::ffi::c_char,
    num_codes: usize,
    epochs_mjd: *const f64,
    epoch_scales: *const i32,
    num_epochs: usize,
    frame: i32,
    origin: i32,
    result_out: *mut EmpyreanObserverResult,
    entry: &str,
) -> i32 {
    let epochs_mjd_tdb = epochs_mjd;
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // Null-pointer checks
        if ctx.is_null() {
            set_last_error("null context pointer");
            return -1;
        }
        if obs_codes.is_null() {
            set_last_error("null obs_codes pointer");
            return -1;
        }
        if epochs_mjd_tdb.is_null() {
            set_last_error("null epochs pointer");
            return -1;
        }
        if result_out.is_null() {
            set_last_error("null result_out pointer");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let codes_ptrs = unsafe { std::slice::from_raw_parts(obs_codes, num_codes) };
        let epochs_raw = unsafe { std::slice::from_raw_parts(epochs_mjd_tdb, num_epochs) };

        // Convert C strings to &str
        let mut code_strs: Vec<&str> = Vec::with_capacity(num_codes);
        for &ptr in codes_ptrs {
            if ptr.is_null() {
                set_last_error("null observatory code string");
                return -1;
            }
            let c_str = unsafe { CStr::from_ptr(ptr) };
            match c_str.to_str() {
                Ok(s) => code_strs.push(s),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in observatory code: {e}"));
                    return -1;
                }
            }
        }

        let mut epochs: Vec<empyrean_core::observers::ObserverEpoch> =
            Vec::with_capacity(num_epochs);
        for (j, &t) in epochs_raw.iter().enumerate() {
            let scale = if epoch_scales.is_null() {
                EMPYREAN_OBSERVER_STAMP_NONE
            } else {
                unsafe { *epoch_scales.add(j) }
            };
            match observer_epoch_from_c(t, scale) {
                Ok(e) => epochs.push(e),
                Err(msg) => {
                    set_last_error(&format!("epoch {j}: {msg}"));
                    return -1;
                }
            }
        }

        let frame_enum = match empyrean_core::convert::int_to_frame(frame) {
            Ok(f) => f,
            Err(e) => {
                set_last_error(&e.to_string());
                return -1;
            }
        };
        let origin_enum = match empyrean_core::Origin::from_naif_id(origin) {
            Some(o) => o,
            None => {
                set_last_error(&format!("unknown NAIF id for observer origin: {origin}"));
                return -1;
            }
        };

        let observers = match ctx_ref.get_observers(&code_strs, &epochs, frame_enum, origin_enum) {
            Ok(obs) => obs,
            // The engine splits its rejections across two axes by remedy
            // (bad argument vs absent data) and carries the split in the
            // error's own category code. Forward that code instead of
            // flattening every failure onto -1; the two have different
            // fixes, and a caller told "invalid argument" for an
            // unfetched spacecraft kernel goes looking in the wrong place.
            Err(e) => {
                set_last_error(&e.to_string());
                return e.error_code();
            }
        };

        let n = observers.len();

        let out_ptr = if n > 0 {
            let layout = std::alloc::Layout::array::<EmpyreanObserver>(n)
                .unwrap_or(std::alloc::Layout::new::<EmpyreanObserver>());
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObserver;
            if ptr.is_null() {
                set_last_error("allocation failed for observers array");
                return -5;
            }
            ptr
        } else {
            std::ptr::null_mut()
        };

        for (i, obs) in observers.iter().enumerate() {
            // Observer.code is an ObservatoryCode of one to four characters;
            // its padded form is the 4-byte NUL-padded buffer this FFI field
            // holds, copied across without re-padding or clipping a prefix.
            let obs_code = obs.code.to_padded_bytes();

            let observing_night = obs.observing_night.map(|n| n as i32).unwrap_or(-1);
            let (stamp_scale, stamp_mjd) = match obs.observation_epoch() {
                None => (EMPYREAN_OBSERVER_STAMP_NONE, 0.0),
                Some(empyrean_core::time::ObservationEpoch::UTC(e)) => {
                    (EMPYREAN_OBSERVER_STAMP_UTC, e.mjd_utc())
                }
                Some(empyrean_core::time::ObservationEpoch::UT(e)) => {
                    (EMPYREAN_OBSERVER_STAMP_UT, e.mjd_ut())
                }
            };

            // Read the components straight off the state, NOT through
            // `Observer::position` / `Observer::velocity`. Those two
            // accessors are documented to *panic* on anything that is not
            // ICRF / SSB; they exist for the ephemeris pipeline, which
            // requires the construction basis. This entry point is
            // basis-taking by definition, so any non-default request
            // would abort inside the accessor and surface as a -99 panic.
            // The state's own fields carry the same numbers in whatever
            // basis the engine produced, and the tags below say which.
            //
            // The basis is read off the returned state, not echoed from
            // the request: the row reports the basis it is actually
            // expressed in, so a future engine-side deviation surfaces as
            // a mismatched tag rather than a correct-looking label on the
            // wrong numbers.
            let entry = EmpyreanObserver {
                obs_code,
                epoch_mjd_tdb: obs.epoch().mjd_tdb(),
                x: obs.state.x,
                y: obs.state.y,
                z: obs.state.z,
                vx: obs.state.vx,
                vy: obs.state.vy,
                vz: obs.state.vz,
                observing_night,
                frame: empyrean_core::convert::frame_to_int(obs.state.frame),
                stamp_scale,
                stamp_mjd,
                origin: match obs.state.origin.try_naif_id() {
                    Some(id) => id,
                    None => {
                        set_last_error(&format!(
                            "observer {} came back on an origin with no NAIF id \
                             (an MPC site code), which cannot be marshaled",
                            obs.code.as_str()
                        ));
                        // The array is raw-allocated and partially
                        // written; release it rather than leak, then fail.
                        unsafe {
                            std::alloc::dealloc(
                                out_ptr as *mut u8,
                                std::alloc::Layout::array::<EmpyreanObserver>(n).unwrap(),
                            );
                        }
                        return -1;
                    }
                },
            };

            unsafe {
                out_ptr.add(i).write(entry);
            }
        }

        unsafe {
            (*result_out).observers = out_ptr;
            (*result_out).num_observers = n;
        }

        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error(&format!("panic in {entry}"));
            -99
        }
    }
}

/// Free an observer result previously returned by `empyrean_get_observers()`.
///
/// Passing a zeroed/null result is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_observer_result_free(result: *mut EmpyreanObserverResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }

        let res = unsafe { &*result };
        let n = res.num_observers;

        if !res.observers.is_null() && n > 0 {
            let layout = std::alloc::Layout::array::<EmpyreanObserver>(n).unwrap();
            unsafe {
                std::alloc::dealloc(res.observers as *mut u8, layout);
            }
        }

        unsafe {
            (*result).observers = std::ptr::null_mut();
            (*result).num_observers = 0;
        }
    }));
}

#[cfg(test)]
mod observer_basis_tests {
    use super::*;
    use std::ffi::CString;

    /// One marshaled row, reduced to what these tests compare.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Row {
        position: [f64; 3],
        velocity: [f64; 3],
        frame: i32,
        origin: i32,
    }

    /// Drive the real C entry point end to end, returning its code and
    /// whatever rows it produced. The result buffer is always freed.
    fn call(
        ctx: &EmpyreanContext,
        codes: &[&str],
        epochs: &[f64],
        frame: i32,
        origin: i32,
    ) -> (i32, Vec<Row>) {
        let cstrings: Vec<CString> = codes.iter().map(|c| CString::new(*c).unwrap()).collect();
        let ptrs: Vec<*const std::ffi::c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let mut result = EmpyreanObserverResult {
            observers: std::ptr::null_mut(),
            num_observers: 0,
        };
        let code = unsafe {
            empyrean_get_observers(
                ctx,
                ptrs.as_ptr(),
                ptrs.len(),
                epochs.as_ptr(),
                epochs.len(),
                frame,
                origin,
                &mut result,
            )
        };
        let rows = if code == 0 && !result.observers.is_null() {
            unsafe { std::slice::from_raw_parts(result.observers, result.num_observers) }
                .iter()
                .map(|o| Row {
                    position: [o.x, o.y, o.z],
                    velocity: [o.vx, o.vy, o.vz],
                    frame: o.frame,
                    origin: o.origin,
                })
                .collect()
        } else {
            Vec::new()
        };
        unsafe { empyrean_observer_result_free(&mut result) };
        (code, rows)
    }

    fn rows(
        ctx: &EmpyreanContext,
        codes: &[&str],
        epochs: &[f64],
        frame: i32,
        origin: i32,
    ) -> Vec<Row> {
        let (code, rows) = call(ctx, codes, epochs, frame, origin);
        assert_eq!(code, 0, "empyrean_get_observers failed: {code}");
        rows
    }

    /// A non-default basis must come back as numbers, not a panic.
    ///
    /// Regression: the first cut of the widened entry point marshaled
    /// through `Observer::position` / `Observer::velocity`, which are
    /// documented to **panic** on anything that is not ICRF / SSB. Every
    /// non-default request therefore unwound into the boundary's
    /// `catch_unwind` and came back as `-99`, making the widening
    /// unusable for the one thing it was widened for.
    #[test]
    fn a_non_default_basis_returns_states_not_a_panic() {
        let Ok(ctx) = empyrean_core::Context::from_data_dir(None) else {
            panic!("cannot run a_non_default_basis_returns_states_not_a_panic: no data dir");
        };
        // EclipticJ2000 (frame 1) about the Sun (NAIF 10): both axes move.
        let (code, rows) = call(&ctx, &["500"], &[60000.0], 1, 10);
        assert_eq!(
            code, 0,
            "a heliocentric-ecliptic request must succeed; -99 means the \
             marshaling went through an ICRF-asserting accessor"
        );
        assert_eq!(rows.len(), 1);
        assert!(rows[0].position.iter().all(|v| v.is_finite()));
        assert!(rows[0].velocity.iter().all(|v| v.is_finite()));
    }

    /// The construction basis is returned untouched, and any other basis
    /// genuinely moves the state; the request is honoured, not ignored.
    #[test]
    fn the_requested_basis_is_honoured_and_tagged() {
        let Ok(ctx) = empyrean_core::Context::from_data_dir(None) else {
            panic!("cannot run the_requested_basis_is_honoured_and_tagged: no data dir");
        };
        let icrf_ssb = rows(&ctx, &["500", "W84"], &[60000.0, 60001.0], 0, 0);
        let ecl_sun = rows(&ctx, &["500", "W84"], &[60000.0, 60001.0], 1, 10);
        assert_eq!(icrf_ssb.len(), 4);
        assert_eq!(ecl_sun.len(), 4);

        for (i, r) in icrf_ssb.iter().enumerate() {
            assert_eq!(
                (r.frame, r.origin),
                (0, 0),
                "row {i}: ICRF/SSB must be tagged 0/0"
            );
        }
        for (i, r) in ecl_sun.iter().enumerate() {
            assert_eq!(
                (r.frame, r.origin),
                (1, 10),
                "row {i}: the row must report the basis it is expressed in"
            );
        }
        for (i, (a, b)) in icrf_ssb.iter().zip(ecl_sun.iter()).enumerate() {
            assert_ne!(
                a.position, b.position,
                "row {i}: a heliocentric-ecliptic request that returns the \
                 barycentric-ICRF numbers means the basis was ignored"
            );
        }
    }
}

#[cfg(test)]
mod observer_stamp_tests {
    use super::*;
    use empyrean_core::observers::{ObserverEpoch, from_code};
    use empyrean_core::time::{Epoch, ObservationEpoch, UT, UTC};
    use std::ffi::CString;

    const CODES: [&str; 2] = ["500", "W84"];

    fn call_at(
        ctx: &EmpyreanContext,
        epochs: &[f64],
        scales: Option<&[i32]>,
        frame: i32,
        origin: i32,
    ) -> (i32, Vec<EmpyreanObserver>, String) {
        let cstrings: Vec<CString> = CODES.iter().map(|c| CString::new(*c).unwrap()).collect();
        let ptrs: Vec<*const std::ffi::c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let mut result = EmpyreanObserverResult {
            observers: std::ptr::null_mut(),
            num_observers: 0,
        };
        let code = unsafe {
            empyrean_get_observers_at(
                ctx,
                ptrs.as_ptr(),
                ptrs.len(),
                epochs.as_ptr(),
                scales.map_or(std::ptr::null(), |s| s.as_ptr()),
                epochs.len(),
                frame,
                origin,
                &mut result,
            )
        };
        let rows = if code == 0 && !result.observers.is_null() {
            unsafe { std::slice::from_raw_parts(result.observers, result.num_observers) }
                .iter()
                .map(|o| EmpyreanObserver {
                    obs_code: o.obs_code,
                    epoch_mjd_tdb: o.epoch_mjd_tdb,
                    x: o.x,
                    y: o.y,
                    z: o.z,
                    vx: o.vx,
                    vy: o.vy,
                    vz: o.vz,
                    observing_night: o.observing_night,
                    frame: o.frame,
                    origin: o.origin,
                    stamp_scale: o.stamp_scale,
                    stamp_mjd: o.stamp_mjd,
                })
                .collect()
        } else {
            Vec::new()
        };
        let message = unsafe { std::ffi::CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();
        unsafe { empyrean_observer_result_free(&mut result) };
        (code, rows, message)
    }

    /// A UTC and a UT stamp reach the engine as stated: each row equals the
    /// core observer built from the same stamp bit for bit, keeps the stamp,
    /// and a TDB epoch in the same call keeps none.
    #[test]
    fn a_stamped_epoch_is_the_observer_core_builds_from_the_stamp() {
        let ctx = empyrean_core::Context::from_data_dir(None)
            .expect("the registered data directory carries the Standard tier");
        let epochs = [60000.5, 35000.25, 60001.0];
        let scales = [
            EMPYREAN_OBSERVER_STAMP_UTC,
            EMPYREAN_OBSERVER_STAMP_UT,
            EMPYREAN_OBSERVER_STAMP_NONE,
        ];
        let (code, rows, msg) = call_at(&ctx, &epochs, Some(&scales), 0, 0);
        assert_eq!(code, 0, "{msg}");
        assert_eq!(rows.len(), CODES.len() * epochs.len());
        let inputs: [ObserverEpoch; 3] = [
            Epoch::<UTC>::try_from_mjd(60000.5).unwrap().into(),
            Epoch::<UT>::try_from_mjd(35000.25).unwrap().into(),
            Epoch::from_mjd(60001.0).into(),
        ];
        for (i, code_str) in CODES.iter().enumerate() {
            for (j, input) in inputs.iter().enumerate() {
                let row = &rows[i * inputs.len() + j];
                let want = from_code(code_str, *input, &ctx).expect("core observer");
                assert_eq!(
                    row.epoch_mjd_tdb.to_bits(),
                    want.epoch().mjd_tdb().to_bits()
                );
                assert_eq!(row.x.to_bits(), want.state.x.to_bits(), "{code_str} {j}");
                assert_eq!(row.vz.to_bits(), want.state.vz.to_bits(), "{code_str} {j}");
                assert_eq!(
                    row.observing_night,
                    want.observing_night.map_or(-1, |n| n as i32)
                );
                let (scale, mjd) = match want.observation_epoch() {
                    None => (EMPYREAN_OBSERVER_STAMP_NONE, 0.0),
                    Some(ObservationEpoch::UTC(e)) => (EMPYREAN_OBSERVER_STAMP_UTC, e.mjd_utc()),
                    Some(ObservationEpoch::UT(e)) => (EMPYREAN_OBSERVER_STAMP_UT, e.mjd_ut()),
                };
                assert_eq!(
                    (row.stamp_scale, row.stamp_mjd.to_bits()),
                    (scale, mjd.to_bits())
                );
            }
        }
        // The digest the other channels pin: every field of every row, as bits.
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |v: u64| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        for r in &rows {
            for v in [
                r.epoch_mjd_tdb,
                r.x,
                r.y,
                r.z,
                r.vx,
                r.vy,
                r.vz,
                r.stamp_mjd,
            ] {
                eat(v.to_bits());
            }
            eat(r.observing_night as i64 as u64);
            eat(r.stamp_scale as i64 as u64);
        }
        if std::env::var("EMPYREAN_PRINT_DIGESTS").is_ok() {
            println!("OBSERVER_STAMP_DIGEST {h:#018x}");
        }
        // A null scales array is a TDB request: the same rows `empyrean_get_observers` returns.
        let (code, tdb_rows, _) = call_at(&ctx, &[60001.0], None, 0, 0);
        assert_eq!(code, 0);
        assert!(
            tdb_rows
                .iter()
                .all(|r| r.stamp_scale == EMPYREAN_OBSERVER_STAMP_NONE)
        );
        assert_eq!(tdb_rows[0].x.to_bits(), rows[2].x.to_bits());
    }

    /// Every refusal is named, and the state of the call is `-1`.
    #[test]
    fn an_unfit_stamp_is_refused_by_name() {
        let ctx = empyrean_core::Context::from_data_dir(None)
            .expect("the registered data directory carries the Standard tier");
        for (mjd, scale, needle) in [
            (35000.0, EMPYREAN_OBSERVER_STAMP_UTC, "UTC stamp"),
            (60000.0, EMPYREAN_OBSERVER_STAMP_UT, "UT stamp"),
            (f64::NAN, EMPYREAN_OBSERVER_STAMP_UTC, "UTC stamp"),
            (60000.0, 7, "unknown observer epoch scale 7"),
        ] {
            let (code, rows, msg) = call_at(&ctx, &[mjd], Some(&[scale]), 0, 0);
            assert_eq!(code, -1, "{mjd} {scale}");
            assert!(rows.is_empty());
            assert!(msg.contains(needle), "{msg:?} should contain {needle:?}");
        }
    }

    /// A stamp that is not the stamp of the row's TDB instant is refused when
    /// the row is handed back to the ephemeris path; the stamp that is its own
    /// is kept on the observer built from it.
    #[test]
    fn a_row_with_a_stamp_that_disagrees_with_its_epoch_is_refused() {
        let ctx = empyrean_core::Context::from_data_dir(None)
            .expect("the registered data directory carries the Standard tier");
        let (code, mut rows, msg) =
            call_at(&ctx, &[60000.5], Some(&[EMPYREAN_OBSERVER_STAMP_UTC]), 0, 0);
        assert_eq!(code, 0, "{msg}");
        let built = crate::ephemeris::build_observers_from_c(&rows).expect("the stamp is its own");
        assert!(matches!(
            built[0].observation_epoch(),
            Some(ObservationEpoch::UTC(e)) if e.mjd_utc() == 60000.5
        ));
        rows[0].stamp_mjd += 1.0;
        let err = crate::ephemeris::build_observers_from_c(&rows).unwrap_err();
        assert!(err.contains("converts to TDB mjd"), "{err}");
    }
}
