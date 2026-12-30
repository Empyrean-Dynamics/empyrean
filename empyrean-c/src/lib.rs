// This crate is the C ABI: every entry point is `unsafe extern "C"` taking
// caller-provided pointers whose validity is the documented contract of the C
// header (`include/empyrean.h`), not a per-fn `# Safety` section. The C->Rust
// config translators also build their structs by reassigning fields on a
// `Default` value (sentinel-aware), which is intentional, not a missed
// struct-update.
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::field_reassign_with_default)]
// Astronomy acronyms are spelled in all caps.
#![allow(clippy::upper_case_acronyms)]

mod auto;
mod built_system;
#[cfg(test)]
mod contract_tests;
mod defaults;
#[cfg(test)]
mod defaults_parity;
mod encounter;
mod encounter_points;
mod ephemeris;
mod expansion_wire;
mod impact;
mod io;
mod joint;
mod math;
mod observers;
mod od;
mod plan_survival;
mod planning;
mod propagate;
mod query;
#[cfg(test)]
mod row_certificate_tests;
mod session;
mod states;
mod time;
mod transform;
mod warnings;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::Mutex;

/// Serializes native context CONSTRUCTION across the C ABI.
///
/// The engine's first-init kernel provisioning does writable-cache file I/O
/// that is not safe to run concurrently; building several contexts at once
/// raced and surfaced as a path-less `I/O error: ... (os error 2)`. Guarding
/// the constructors here (rather than in a higher-level wrapper) makes the C ABI
/// itself thread-safe, so every consumer (the Rust wrapper, the Python package,
/// and direct C SDK users) is protected. It guards construction / in-place
/// kernel loading ONLY; propagation, ephemeris, and OD on a built context are
/// concurrency-safe and never take this lock.
static CONSTRUCT_LOCK: Mutex<()> = Mutex::new(());

/// Acquire the construction lock, recovering from a poisoned mutex (a panic in
/// one constructor must not wedge all future construction).
fn construct_lock() -> std::sync::MutexGuard<'static, ()> {
    CONSTRUCT_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// C FFI opaque handle. Internally an [`empyrean_core::Context`]; the
/// C header forward-declares `struct EmpyreanContext`; callers only
/// see the pointer.
///
/// # Thread safety
///
/// A built `EmpyreanContext` is **read-only and safe to share across
/// threads**: one pointer may be handed to any number of concurrent
/// `empyrean_propagate` / `empyrean_generate_ephemeris` /
/// `empyrean_determine` calls without external locking. Build it once
/// and share it; construction is the expensive part (it loads the whole
/// kernel set), and every constructor here is serialized internally
/// through this module's private `CONSTRUCT_LOCK` because the engine's
/// first-init kernel provisioning does writable-cache file I/O that is
/// not concurrency safe.
///
/// The two `&mut`-shaped entry points, [`empyrean_context_with_spk`] and
/// [`empyrean_context_free`], are the exceptions: they mutate or destroy
/// the context, so the caller must guarantee no other thread is using the
/// pointer for the duration of the call. `with_spk` takes the same
/// construction lock; `free` cannot.
pub type EmpyreanContext = empyrean_core::Context;

/// Compile-time canary for the thread-safety claim in
/// [`EmpyreanContext`]'s docs and in `include/empyrean.h`.
///
/// Mirrors the identical assertion on `EmpyreanBuiltSystem`. The C header
/// promises callers they may share one context pointer across threads;
/// the promise is only as good as the underlying type staying `Send +
/// Sync`, and nothing else in this crate would notice if an engine-side
/// change (an interior-mutability cache, a non-atomic memo) took that
/// away; the C ABI has no borrow checker to catch it at the boundary.
/// This fails the build instead.
#[allow(dead_code)]
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<EmpyreanContext>();
};

/// Flat C-ABI compatible coordinate state.
///
/// Carries [`empyrean_core::convert::CoordinateState`]'s fields plus the
/// state↔Marsden border; the duplicate definition exists so cbindgen
/// (which has `parse_deps = false`) can emit the matching C struct in
/// `empyrean.h` without traversing into the empyrean-core crate.
///
/// `Copy` is a Rust-side convenience only (the batched transform writes
/// whole rows into a caller-owned array); the C layout is unaffected.
///
/// Carries only the state: epoch, elements and the bare \\(6 \times 6\\)
/// state covariance. An orbit's solved-parameter cross terms (the border,
/// the non-grav / thrust blocks) ride the orbit's one packed joint
/// (`EmpyreanPackedJoint`), not this
/// struct, so `empyrean_transform_coordinates`, which takes a bare
/// `CoordinateState`, rotates the state covariance alone, never a joint.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordinateState {
    pub epoch_mjd_tdb: f64,
    pub elements: [f64; 6],
    pub covariance: [[f64; 6]; 6],
    pub has_covariance: u8,
    pub representation: i32,
    pub frame: i32,
    pub origin: i32,
}

impl CoordinateState {
    /// Convert this C-ABI state to an [`empyrean_core::convert::CoordinateState`].
    ///
    /// Field-by-field copy of the fields the core type has. The border
    /// is **not** among them: the core conversion produces a bare
    /// `Coordinates`, and the border is re-seated onto that coordinate
    /// by the joint-marshaling helper so it converts to radians together
    /// with the 6×6 it borders.
    pub fn to_empyrean(&self) -> empyrean_core::convert::CoordinateState {
        empyrean_core::convert::CoordinateState {
            epoch_mjd_tdb: self.epoch_mjd_tdb,
            elements: self.elements,
            covariance: self.covariance,
            has_covariance: self.has_covariance,
            representation: self.representation,
            frame: self.frame,
            origin: self.origin,
        }
    }

    /// Build a C-ABI state from an [`empyrean_core::convert::CoordinateState`].
    ///
    /// A field-by-field copy: both types carry only the state (epoch,
    /// elements, the bare \\(6 \times 6\\)). Solved-parameter cross terms
    /// ride the orbit's packed joint, never this struct.
    pub fn from_empyrean(s: &empyrean_core::convert::CoordinateState) -> Self {
        Self {
            epoch_mjd_tdb: s.epoch_mjd_tdb,
            elements: s.elements,
            covariance: s.covariance,
            has_covariance: s.has_covariance,
            representation: s.representation,
            frame: s.frame,
            origin: s.origin,
        }
    }
}

/// Test-only helpers shared across this crate's `#[cfg(test)]` modules.
#[cfg(test)]
pub(crate) mod testing {
    /// Build a context for a data-gated test. A context that cannot be built
    /// fails the test, naming the cause: a test that returns early when the
    /// kernels are missing passes without asserting anything, and in the run
    /// summary that is indistinguishable from a test that exercised the
    /// engine. The `Option` is kept for the callers' `let Some(..) = .. else`
    /// shape; `None` is never returned.
    pub fn context_or_skip(what: &str) -> Option<empyrean_core::Context> {
        // Take the same lock the C ABI's own constructors take: this builds a
        // native context directly, and an unlocked build can race a concurrent
        // one on first-init cache I/O (see [`CONSTRUCT_LOCK`]).
        let _guard = crate::construct_lock();
        Some(context_or_fail(
            what,
            empyrean_core::Context::from_data_dir(None),
        ))
    }

    /// The outcome of a context construction: the context, or a failure
    /// naming `what` and the cause.
    pub fn context_or_fail<E: std::fmt::Display>(
        what: &str,
        built: Result<empyrean_core::Context, E>,
    ) -> empyrean_core::Context {
        match built {
            Ok(ctx) => ctx,
            Err(e) => panic!("{what}: the data directory is required and could not be used: {e}"),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::context_or_fail;

        #[test]
        #[should_panic(expected = "the data directory is required")]
        fn a_context_that_cannot_be_built_fails_the_test() {
            let _ = context_or_fail("probe", Err::<empyrean_core::Context, _>("no kernels"));
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
    /// File names carried by the most recent
    /// [`EmpyreanError::MissingDataFiles`](empyrean_core::Error::MissingDataFiles),
    /// drained by [`empyrean_missing_data_files`]. Empty whenever the
    /// last error was anything else; [`set_last_error`] clears it, so a
    /// stale list can never be read against an unrelated failure.
    static LAST_MISSING_DATA_FILES: RefCell<Vec<CString>> = const { RefCell::new(Vec::new()) };
    /// Where in the caller's batch the most recent failure happened,
    /// drained by [`empyrean_error_location`]. Absent whenever the last
    /// error had no positional anchor; [`set_last_error`] clears it, so
    /// a stale position can never be read against an unrelated failure.
    static LAST_ERROR_LOCATION: RefCell<Option<ErrorLocation>> = const { RefCell::new(None) };
    /// The typed cause of the most recent observation-file refusal,
    /// drained by [`empyrean_last_ades_error`]. Absent whenever the last
    /// error was anything else; [`set_last_error`] clears it.
    static LAST_ADES_ERROR: RefCell<Option<AdesErrorRecord>> = const { RefCell::new(None) };
}

/// Where in the caller's batch a failure happened.
///
/// A batch call takes \\(N\\) orbits × \\(M\\) epochs and fails as a
/// whole, so a caller told only *that* it failed has to re-run the batch
/// one orbit at a time to find the offending member. This is the payload
/// that removes the bisection: the message stays prose, and the position
/// travels beside it as numbers.
///
/// Every field is independently optional and every one of them is
/// populated only from something the boundary actually knows. A failure
/// raised while marshaling the caller's own input knows all three; an
/// engine error that names an orbit by id knows the other two once the
/// batch resolves that id; a failure with no positional anchor reports
/// nothing rather than guessing. There is no inference from message text.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct ErrorLocation {
    /// Zero-based index of the offending orbit in the caller's batch.
    pub orbit_index: Option<usize>,
    /// The caller's `orbit_id` for that orbit, or the positional
    /// `"orbit_{i}"` the boundary substitutes when the caller left the
    /// field unset.
    pub orbit_id: Option<String>,
    /// The epoch that identifies the failure, MJD TDB, the requested
    /// output epoch when the failure is tied to one, otherwise the
    /// offending orbit's own epoch.
    pub epoch_mjd_tdb: Option<f64>,
}

impl ErrorLocation {
    /// The offending orbit, addressed by its index in the caller's batch.
    pub(crate) fn at_orbit(index: usize, orbit_id: &str, epoch_mjd_tdb: f64) -> Self {
        Self {
            orbit_index: Some(index),
            orbit_id: Some(orbit_id.to_string()),
            epoch_mjd_tdb: Some(epoch_mjd_tdb),
        }
    }

    /// The offending orbit index alone, for the accessors that are
    /// handed an index and nothing else.
    pub(crate) fn at_orbit_index(index: usize) -> Self {
        Self {
            orbit_index: Some(index),
            ..Self::default()
        }
    }

    /// The offending orbit id alone, for a failure that names an orbit
    /// on a path with no batch to resolve the id against.
    pub(crate) fn named(orbit_id: &str) -> Self {
        Self {
            orbit_id: Some(orbit_id.to_string()),
            ..Self::default()
        }
    }
}

/// The caller's batch, so an engine error that names an orbit by id can
/// be resolved back to the index and epoch the caller indexes by.
///
/// The id is the only handle the engine hands back; the index is what a
/// caller slices its own inputs with. Resolution is an exact match
/// against the ids this boundary pushed into the batch, and an id that
/// matches nothing (or matches more than one row, which a caller
/// supplying duplicate ids can produce) resolves to the id alone,
/// naming a wrong index would be worse than naming none.
pub(crate) struct ErrorBatch<'a> {
    /// Per-orbit ids, positional with the caller's orbit array.
    pub orbit_ids: &'a [String],
    /// Per-orbit input epochs (MJD TDB), positional with `orbit_ids`.
    pub epochs_mjd_tdb: &'a [f64],
}

impl ErrorBatch<'_> {
    /// Resolve an engine-reported `orbit_id` to a full position.
    pub(crate) fn locate(&self, orbit_id: &str) -> ErrorLocation {
        let mut matches = self
            .orbit_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| id.as_str() == orbit_id);
        match (matches.next(), matches.next()) {
            (Some((i, _)), None) => ErrorLocation {
                orbit_index: Some(i),
                orbit_id: Some(orbit_id.to_string()),
                epoch_mjd_tdb: self.epochs_mjd_tdb.get(i).copied(),
            },
            _ => ErrorLocation {
                orbit_id: Some(orbit_id.to_string()),
                ..ErrorLocation::default()
            },
        }
    }
}

pub(crate) fn set_last_error(msg: &str) {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() =
            CString::new(msg).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    });
    LAST_MISSING_DATA_FILES.with(|f| f.borrow_mut().clear());
    LAST_ERROR_LOCATION.with(|l| *l.borrow_mut() = None);
    LAST_ADES_ERROR.with(|a| *a.borrow_mut() = None);
}

/// Attach the position of the failure the caller is about to be told
/// about, for [`empyrean_error_location`] to hand back.
///
/// The companion of [`set_last_error`], never a replacement for it: the
/// message setter clears this slot, so this is called **after** the
/// message, on the same thread, and the pair reads as two adjacent lines
/// at every site. That ordering is what makes a stale position
/// unreadable: an error recorded with no call to this function leaves
/// the slot empty rather than carrying the previous failure's index.
pub(crate) fn set_error_location(at: ErrorLocation) {
    LAST_ERROR_LOCATION.with(|slot| *slot.borrow_mut() = Some(at));
}

/// Record an engine error, keeping the structured payloads the message
/// only renders as text.
///
/// Two variants carry something actionable rather than prose, and both
/// are stashed beside the message instead of being left for a caller to
/// parse back out of it:
///
/// * `MissingDataFiles` names files the caller can fetch. Splitting them
///   back out of `"Missing data files: a, b, c"` would be a
///   comma-in-a-filename bug waiting to happen, so the list goes to
///   [`empyrean_missing_data_files`].
/// * `EphemerisOverlap` names the orbit whose initial state landed on a
///   perturber: the engine knows which body it dropped, and this is
///   what makes the message say so positionally. `batch` is the caller's
///   orbit array, which turns that id into the index and epoch the
///   caller slices by; pass `None` from any path that has no batch, and
///   the id travels alone.
///
/// Every other variant behaves exactly like [`set_last_error`].
pub(crate) fn set_last_error_from(e: &empyrean_core::Error, batch: Option<&ErrorBatch<'_>>) -> i32 {
    set_last_error(&e.to_string());
    match e {
        empyrean_core::Error::MissingDataFiles(files) => {
            LAST_MISSING_DATA_FILES.with(|slot| {
                *slot.borrow_mut() = files
                    .iter()
                    .map(|f| {
                        CString::new(f.as_str()).unwrap_or_else(|_| CString::new("?").unwrap())
                    })
                    .collect();
            });
        }
        empyrean_core::Error::EphemerisOverlap { orbit_id, .. } => {
            set_error_location(match batch {
                Some(b) => b.locate(orbit_id),
                None => ErrorLocation {
                    orbit_id: Some(orbit_id.clone()),
                    ..ErrorLocation::default()
                },
            });
        }
        _ => {}
    }
    e.error_code()
}

/// Return a pointer to the last error message (thread-local, null-terminated).
///
/// The pointer is valid until the next call that sets an error on the same
/// thread.
#[unsafe(no_mangle)]
pub extern "C" fn empyrean_last_error() -> *const c_char {
    std::panic::catch_unwind(|| LAST_ERROR.with(|e| e.borrow().as_ptr()))
        .unwrap_or(std::ptr::null())
}

/// Create a **minimal** `EmpyreanContext` from a DE440 SPK file and a
/// GM TPC file.
///
/// Loads ONLY the planetary ephemeris and gravitational parameters,
/// no Earth/Moon BPC kernels, no SB441-N16 asteroid perturbers, no
/// MPC observatory codes, no Earth gravity field. This is sufficient
/// for coordinate transforms and basic propagation under the
/// `Approximate` force model, but is **not** enough for production
/// orbit propagation, orbit determination, or topocentric ephemeris
/// generation. Most callers should use
/// [`empyrean_context_from_data_dir`] instead, which loads the full
/// Standard-tier kernel set (downloading any missing files).
///
/// Use [`empyrean_context_with_spk`] to chain additional SPK kernels
/// (e.g. SB441-N16) onto a context built by this function.
///
/// Returns a heap-allocated pointer on success, or null on error.
/// Call `empyrean_last_error()` to retrieve the error message when null is
/// returned.  The caller owns the returned pointer and must free it with
/// `empyrean_context_free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_context_new_minimal(
    de440_path: *const c_char,
    gm_path: *const c_char,
) -> *mut EmpyreanContext {
    let result = std::panic::catch_unwind(|| {
        if de440_path.is_null() || gm_path.is_null() {
            set_last_error("null path argument");
            return std::ptr::null_mut();
        }

        let de440 = unsafe { CStr::from_ptr(de440_path) };
        let gm = unsafe { CStr::from_ptr(gm_path) };

        let de440_str = match de440.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in de440_path: {e}"));
                return std::ptr::null_mut();
            }
        };
        let gm_str = match gm.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in gm_path: {e}"));
                return std::ptr::null_mut();
            }
        };

        let outcome = {
            let _guard = construct_lock();
            empyrean_core::Context::new(Path::new(de440_str), Path::new(gm_str))
        };
        match outcome {
            Ok(ctx) => Box::into_raw(Box::new(ctx)),
            Err(e) => {
                set_last_error(&e.to_string());
                std::ptr::null_mut()
            }
        }
    });

    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic in empyrean_context_new_minimal");
            std::ptr::null_mut()
        }
    }
}

/// Load an additional SPK kernel into an existing context, in place.
///
/// Useful for layering SB441-N16 asteroid perturbers or spacecraft
/// SPK kernels (JWST, Gaia, custom probes) on top of a context built
/// by [`empyrean_context_new_minimal`] or [`empyrean_context_from_data_dir`].
/// The merged context picks up the new kernel's body coverage on top
/// of what was already loaded.
///
/// Returns 0 on success; negative error code on failure. The context
/// pointer remains valid and unchanged when this function returns
/// non-zero; failure does not invalidate `ctx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_context_with_spk(
    ctx: *mut EmpyreanContext,
    spk_path: *const c_char,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.is_null() || spk_path.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let path_str = match unsafe { CStr::from_ptr(spk_path) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in spk_path: {e}"));
                return -1;
            }
        };
        let ctx_ref = unsafe { &mut *ctx };
        let outcome = {
            // In-place kernel loading mutates the shared native pool; serialize
            // it with the other constructors.
            let _guard = construct_lock();
            ctx_ref.load_spk(Path::new(path_str))
        };
        match outcome {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(&format!("load_spk failed: {e}"));
                -2
            }
        }
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_context_with_spk");
            -99
        }
    }
}

/// Create a new `EmpyreanContext` from a data directory.
///
/// Loads the full Standard-tier kernel set (DE440, SB441-N16, Earth/Moon
/// BPCs, GM, MPC observatory codes) from `data_dir`, downloading any
/// missing files. Pass null for `data_dir` to use the platform data
/// directory (`~/.local/share/empyrean/data` on Linux,
/// `~/Library/Application Support/empyrean/data` on macOS).
///
/// Returns a heap-allocated pointer on success, or null on error.
/// Call `empyrean_last_error()` to retrieve the error message when null is
/// returned. The caller owns the returned pointer and must free it with
/// `empyrean_context_free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_context_from_data_dir(
    data_dir: *const c_char,
) -> *mut EmpyreanContext {
    let result = std::panic::catch_unwind(|| {
        let dir_buf;
        let dir_opt: Option<&Path> = if data_dir.is_null() {
            None
        } else {
            let cstr = unsafe { CStr::from_ptr(data_dir) };
            match cstr.to_str() {
                Ok(s) => {
                    dir_buf = std::path::PathBuf::from(s);
                    Some(dir_buf.as_path())
                }
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in data_dir: {e}"));
                    return std::ptr::null_mut();
                }
            }
        };

        let outcome = {
            let _guard = construct_lock();
            empyrean_core::Context::from_data_dir(dir_opt)
        };
        match outcome {
            Ok(ctx) => Box::into_raw(Box::new(ctx)),
            Err(e) => {
                // Same recorder as `empyrean_context_from_data_dir_with`:
                // a bare `set_last_error` drops the structured
                // `MissingDataFiles` payload, so the same failure reached
                // through the older constructor arrived with no file list
                // for `empyrean_missing_data_files` to hand back.
                set_last_error_from(&e, None);
                std::ptr::null_mut()
            }
        }
    });

    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic in empyrean_context_from_data_dir");
            std::ptr::null_mut()
        }
    }
}

// ── Data-directory options (empyrean_context_from_data_dir_with) ─────
//
// Both fields follow the ABI's shared sentinel rule: **0 means "the
// upstream default"**, so a `memset(0)` options struct is byte-for-byte
// equivalent to passing `NULL`, which in turn is equivalent to calling
// `empyrean_context_from_data_dir`. That equivalence is the whole point
// of the encoding: an options struct whose zero value differed from
// `NULL` would be a trap for exactly the callers who zero their structs
// because the header told them to.

/// Acquire kernels as `empyrean_context_from_data_dir` always has:
/// download anything the tier requires and is missing, and re-download
/// anything whose upstream copy moved. The `memset(0)` default.
pub const EMPYREAN_DATA_REFRESH_DEFAULT: u8 = 0;
/// Same as [`EMPYREAN_DATA_REFRESH_DEFAULT`], spelled explicitly.
pub const EMPYREAN_DATA_REFRESH_ON: u8 = 1;
/// **Strict offline.** Resolve the tier's kernels from the data
/// directory alone, no HTTP HEAD, no download, no staleness check, and
/// fail with `-2` (missing data), naming every absent file through
/// [`empyrean_missing_data_files`], if any is not there.
///
/// Nothing is degraded to make an incomplete directory work: there is no
/// try-the-network-and-tolerate path, no fall back to a lower tier, and
/// no partially-loaded context. The call either produces a context
/// carrying the whole requested tier or it fails naming what is absent.
pub const EMPYREAN_DATA_REFRESH_OFF: u8 = 2;

/// Acquire and load the default tier (Standard). The `memset(0)` default.
///
/// # Why these are not the `force_model` integers
///
/// `EmpyreanPropagationConfig::force_model`
/// encodes Approximate as `0`, because a propagation config has no
/// "unset tier" state; it always propagates under some tier. A data
/// directory does: `NULL` options must mean "what `from_data_dir` does",
/// and a zeroed struct must agree with `NULL`. So this field spends `0`
/// on DEFAULT and shifts the ladder by one rather than making
/// `memset(0)` silently select the Approximate kernel set.
pub const EMPYREAN_DATA_TIER_DEFAULT: i32 = 0;
/// Point-mass planets, Moon and Pluto, and the Sun's relativistic term.
pub const EMPYREAN_DATA_TIER_APPROXIMATE: i32 = 1;
/// Approximate + EIH general relativity + Sun J2.
pub const EMPYREAN_DATA_TIER_BASIC: i32 = 2;
/// Production tier: Basic + the 16 SB441-N16 asteroid perturbers +
/// Earth J2-J4. Same as [`EMPYREAN_DATA_TIER_DEFAULT`], spelled explicitly.
/// (Every tier applies non-gravitational forces, radiation pressure and
/// thrust when the orbit carries them.)
pub const EMPYREAN_DATA_TIER_STANDARD: i32 = 3;
/// Standard + planetary spherical harmonics (~290 MB of extra kernels).
///
/// **Reserved, not accepted.** The propagation surface exposes no Full
/// tier in this release, so acquiring its kernels would buy a kernel set
/// nothing at this ABI can integrate under. Passing it is a `-1` naming
/// the reason rather than a silent downgrade to Standard.
pub const EMPYREAN_DATA_TIER_FULL: i32 = 4;

/// Options for [`empyrean_context_from_data_dir_with`].
///
/// `memset(0)`, or passing a `NULL` pointer instead of the struct,
/// selects exactly what [`empyrean_context_from_data_dir`] does. Set only
/// the fields you are changing.
#[repr(C)]
pub struct EmpyreanDataDirOptions {
    /// Whether the constructor may reach the network: one of the
    /// `EMPYREAN_DATA_REFRESH_*` constants. `0` = DEFAULT (on).
    pub refresh: u8,
    /// Force-model tier whose kernel set is acquired and loaded: one of
    /// the `EMPYREAN_DATA_TIER_*` constants. `0` = DEFAULT (Standard).
    ///
    /// Note the deliberate offset from
    /// `EmpyreanPropagationConfig::force_model`; see
    /// [`EMPYREAN_DATA_TIER_DEFAULT`].
    pub tier: i32,
}

/// Resolve an [`EmpyreanDataDirOptions`] (or the `NULL` stand-in) into
/// the engine's own options bag.
fn build_data_dir_options(
    options: *const EmpyreanDataDirOptions,
) -> Result<empyrean_core::data::DataDirOptions, String> {
    use empyrean_core::data::{DataDirOptions, UpstreamForceModelTier as Tier};

    // NULL == memset(0) == today's behaviour. Written as one early
    // return rather than a defaulted struct so the two spellings cannot
    // drift apart.
    if options.is_null() {
        return Ok(DataDirOptions::default());
    }
    let o = unsafe { &*options };

    let refresh = match o.refresh {
        EMPYREAN_DATA_REFRESH_DEFAULT | EMPYREAN_DATA_REFRESH_ON => true,
        EMPYREAN_DATA_REFRESH_OFF => false,
        other => {
            return Err(format!(
                "unknown data-dir refresh mode: {other} (expected \
                 {EMPYREAN_DATA_REFRESH_DEFAULT} = DEFAULT, \
                 {EMPYREAN_DATA_REFRESH_ON} = ON, or \
                 {EMPYREAN_DATA_REFRESH_OFF} = OFF / strict offline)"
            ));
        }
    };

    let tier = match o.tier {
        EMPYREAN_DATA_TIER_DEFAULT | EMPYREAN_DATA_TIER_STANDARD => Tier::Standard,
        EMPYREAN_DATA_TIER_APPROXIMATE => Tier::Approximate,
        EMPYREAN_DATA_TIER_BASIC => Tier::Basic,
        EMPYREAN_DATA_TIER_FULL => {
            return Err(
                "data-dir tier FULL is not exposed at this ABI: the propagation surface \
                 has no Full force-model tier in this release, so its ~290 MB of \
                 spherical-harmonics kernels could be acquired but never integrated \
                 under. Pass EMPYREAN_DATA_TIER_STANDARD (or 0 for the default)."
                    .to_string(),
            );
        }
        other => {
            return Err(format!(
                "unknown data-dir tier: {other} (expected {EMPYREAN_DATA_TIER_DEFAULT} = \
                 DEFAULT, {EMPYREAN_DATA_TIER_APPROXIMATE} = APPROXIMATE, \
                 {EMPYREAN_DATA_TIER_BASIC} = BASIC, or \
                 {EMPYREAN_DATA_TIER_STANDARD} = STANDARD)"
            ));
        }
    };

    Ok(DataDirOptions { refresh, tier })
}

/// Create a new `EmpyreanContext` from a data directory under explicit
/// options, the superset of [`empyrean_context_from_data_dir`].
///
/// Pass `options = NULL` (or a `memset(0)` struct) for exactly the
/// behaviour of [`empyrean_context_from_data_dir`]: acquire and load the
/// full Standard-tier kernel set, downloading anything missing.
///
/// # Strict offline
///
/// `options->refresh = EMPYREAN_DATA_REFRESH_OFF` is the reason this
/// entry point exists. It resolves the tier's kernels from `data_dir`
/// alone and fails if any is absent, naming **every** missing file
/// through [`empyrean_missing_data_files`] (villeneuve's kernels plus
/// the catalog-debiasing table), so an offline context can never come up
/// silently missing part of its data. No lower-tier fallback, no
/// download-just-this-one, no partially-loaded context.
///
/// The engine's data manager reads two environment variables here.
/// `EMPYREAN_OFFLINE=1` is a floor: it switches the network off whatever
/// `refresh` says, and nothing switches it back on, so `refresh` can turn
/// the network off but not on under the variable. A null `data_dir`
/// resolves through `EMPYREAN_DATA_DIR`, then the platform data directory.
///
/// Returns a heap-allocated pointer on success, or null on error. Call
/// `empyrean_last_error()` for the message, and
/// [`empyrean_missing_data_files`] for the structured file list when the
/// failure was a strict-offline shortfall. The caller owns the returned
/// pointer and must free it with `empyrean_context_free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_context_from_data_dir_with(
    data_dir: *const c_char,
    options: *const EmpyreanDataDirOptions,
) -> *mut EmpyreanContext {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let dir_buf;
        let dir_opt: Option<&Path> = if data_dir.is_null() {
            None
        } else {
            let cstr = unsafe { CStr::from_ptr(data_dir) };
            match cstr.to_str() {
                Ok(s) => {
                    dir_buf = std::path::PathBuf::from(s);
                    Some(dir_buf.as_path())
                }
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in data_dir: {e}"));
                    return std::ptr::null_mut();
                }
            }
        };

        let opts = match build_data_dir_options(options) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return std::ptr::null_mut();
            }
        };

        let outcome = {
            let _guard = construct_lock();
            empyrean_core::Context::from_data_dir_with(dir_opt, opts)
        };
        match outcome {
            Ok(ctx) => Box::into_raw(Box::new(ctx)),
            Err(e) => {
                // Keeps the missing-file list, not just its rendering.
                set_last_error_from(&e, None);
                std::ptr::null_mut()
            }
        }
    }));

    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic in empyrean_context_from_data_dir_with");
            std::ptr::null_mut()
        }
    }
}

/// Provision the complete Standard-tier kernel set into `data_dir`
/// **without building a context**.
///
/// Runs the same download-and-cache pass
/// [`empyrean_context_from_data_dir`] performs, but stops at the resolved
/// kernel paths: nothing is loaded or parsed, and no `EmpyreanContext` is
/// allocated. This is the cheap provisioning primitive behind the
/// wrapper's `download_data`; it exists so a caller that only wants to
/// warm a data directory does not pay for a full Standard-tier context
/// build (and discard). After it returns `0`, a later
/// [`empyrean_context_from_data_dir`] over the same directory loads with
/// no further downloads.
///
/// Pass `NULL` for `data_dir` to provision the platform data directory
/// (`~/.local/share/empyrean/data` on Linux, `~/Library/Application
/// Support/empyrean/data` on macOS).
///
/// Always reaches the network when a kernel is missing or its upstream
/// copy moved (the refreshing path); on a warm, complete directory it
/// issues only the staleness checks and downloads nothing.
///
/// Returns `0` on success. On failure returns the engine error code:
/// `-1` for a non-UTF-8 `data_dir` or another invalid argument, `-99` on
/// a caught panic, and `-2` when a required resource could not be
/// obtained. Call `empyrean_last_error()` for the message on any
/// non-zero return.
///
/// # Reading a `-2`
///
/// `-2` is the missing-data **category**, and two of its shapes carry a
/// signature this entry point's callers can key on:
///
/// * **Files absent, no fetch attempted**: `num_files > 0` from
///   [`empyrean_missing_data_files`] names every file, and the message
///   reads `"Missing data files: <names>"`. The
///   remedy is to fetch or stage exactly those names.
/// * **A fetch was attempted and failed**: `num_files == 0` (the list
///   is empty, which is not itself an error), and the message starts
///   `"Data download failed: "`, naming the failing
///   kernel by its URL. The remedy is connectivity, or, when the URL
///   404s because an upstream rotated or withdrew a pinned kernel,
///   staging that file by hand or moving to an engine whose pin is
///   still served. Never local file repair.
///
/// The implications hold in one direction only: a populated list always
/// means the named-files shape, and the download prefix always means a
/// failed acquisition. A `-2` with an empty list and any other message
/// is one of the category's other residents (a kernel that read but
/// would not parse, a coverage gap); the message states its own
/// remedy. An empty list after a `-2` therefore does **not** mean
/// "nothing was missing": read `empyrean_last_error()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_download_data(data_dir: *const c_char) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let dir_buf;
        let dir_opt: Option<&Path> = if data_dir.is_null() {
            None
        } else {
            let cstr = unsafe { CStr::from_ptr(data_dir) };
            match cstr.to_str() {
                Ok(s) => {
                    dir_buf = std::path::PathBuf::from(s);
                    Some(dir_buf.as_path())
                }
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in data_dir: {e}"));
                    return -1;
                }
            }
        };

        let outcome = {
            let _guard = construct_lock();
            empyrean_core::Context::provision_data(
                dir_opt,
                empyrean_core::data::UpstreamForceModelTier::Standard,
            )
        };
        match outcome {
            Ok(()) => 0,
            // Keeps the missing-file list, not just its rendering, and
            // returns the engine's own error code, same contract as
            // `empyrean_context_from_data_dir_with`.
            Err(e) => set_last_error_from(&e, None),
        }
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_download_data");
            -99
        }
    }
}

/// The data files a strict-offline construction found absent.
///
/// Populated by [`empyrean_missing_data_files`]; release it with
/// [`empyrean_missing_data_files_free`].
#[repr(C)]
pub struct EmpyreanMissingDataFiles {
    /// Heap array of `num_files` NUL-terminated UTF-8 file names, or
    /// null when `num_files == 0`.
    pub files: *mut *mut c_char,
    /// Number of missing files. `0` when the last error on this thread
    /// was not a missing-data-files failure.
    pub num_files: usize,
}

/// Retrieve the structured file list from the most recent
/// missing-data-files failure on this thread.
///
/// The companion to `empyrean_last_error()`: that returns the rendered
/// message, this returns the list the message was rendered from, so a
/// caller can fetch or report exactly those names instead of splitting a
/// string (file names may contain the separator).
///
/// Returns 0 and fills `out` on success. `out->num_files == 0`, with
/// `out->files` null, means the last error on this thread was not a
/// missing-data-files failure; it is not itself an error. Returns `-1`
/// for a null `out`, `-5` on allocation failure, `-99` on a caught panic.
///
/// The list is thread-local and is cleared by the next call that records
/// an error on this thread, so read it immediately after the failing
/// call. **The caller owns `out` and must release it with
/// [`empyrean_missing_data_files_free`].**
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_missing_data_files(out: *mut EmpyreanMissingDataFiles) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return -1;
        }
        let files: Vec<CString> =
            LAST_MISSING_DATA_FILES.with(|slot| slot.borrow().iter().cloned().collect());
        if files.is_empty() {
            unsafe {
                (*out).files = std::ptr::null_mut();
                (*out).num_files = 0;
            }
            return 0;
        }
        let n = files.len();
        let layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut *mut c_char;
        if ptr.is_null() {
            return -5;
        }
        for (i, f) in files.into_iter().enumerate() {
            unsafe { ptr.add(i).write(f.into_raw()) };
        }
        unsafe {
            (*out).files = ptr;
            (*out).num_files = n;
        }
        0
    }));
    // A panic here leaves the thread-local list untouched and `out`
    // whatever the caller passed in; nothing was handed over, so there
    // is nothing to free.
    result.unwrap_or(-99)
}

/// Free an [`EmpyreanMissingDataFiles`] populated by
/// [`empyrean_missing_data_files`]. Passing a null or zeroed struct is a
/// no-op; the struct is left zeroed so a double free is safe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_missing_data_files_free(out: *mut EmpyreanMissingDataFiles) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return;
        }
        let res = unsafe { &*out };
        if !res.files.is_null() && res.num_files > 0 {
            for i in 0..res.num_files {
                let p = unsafe { *res.files.add(i) };
                if !p.is_null() {
                    drop(unsafe { CString::from_raw(p) });
                }
            }
            let layout = std::alloc::Layout::array::<*mut c_char>(res.num_files).unwrap();
            unsafe { std::alloc::dealloc(res.files as *mut u8, layout) };
        }
        unsafe {
            (*out).files = std::ptr::null_mut();
            (*out).num_files = 0;
        }
    }));
}

/// Which of the three Earth-orientation kernels a coverage check concerns,
/// for [`empyrean_earth_orientation_kernel_coverage`]. The historical and
/// high-precision kernels must cover a band (both a floor and a horizon);
/// the long-term predict kernel is the only one that must reach the 2125
/// mandate horizon and is checked on its end alone.
pub const EMPYREAN_EARTH_KERNEL_ROLE_HISTORICAL: i32 = 0;
/// See [`EMPYREAN_EARTH_KERNEL_ROLE_HISTORICAL`].
pub const EMPYREAN_EARTH_KERNEL_ROLE_HIGH_PRECISION: i32 = 1;
/// See [`EMPYREAN_EARTH_KERNEL_ROLE_HISTORICAL`].
pub const EMPYREAN_EARTH_KERNEL_ROLE_PREDICT: i32 = 2;

/// One Earth-orientation (ITRF93) BPC file's coverage, read and checked
/// against one kernel role's mandate by
/// [`empyrean_earth_orientation_kernel_coverage`].
///
/// The window is the aggregate ITRF93 coverage read from the file with the
/// engine's own BPC reader; the required bounds and `satisfied` are the
/// engine's own per-kernel mandate. A provisioner verifies the file it
/// links into a slot against the slot's role here, naming exactly what was
/// short, rather than discovering the shortfall when a context is built.
#[repr(C)]
pub struct EmpyreanEarthOrientationCoverage {
    /// Start of the file's Earth ITRF93 coverage (MJD TDB). NaN when the
    /// file carries no Earth ITRF93 segments.
    pub start_mjd_tdb: f64,
    /// End of the file's Earth ITRF93 coverage (MJD TDB). NaN when absent.
    pub end_mjd_tdb: f64,
    /// Latest start the role allows: coverage must begin at or before this
    /// (MJD TDB). NaN for a role with no start-floor requirement (predict).
    pub required_floor_mjd_tdb: f64,
    /// Earliest end the role allows: coverage must reach at or beyond this
    /// (MJD TDB).
    pub required_horizon_mjd_tdb: f64,
    /// `1` when the file's coverage satisfies the role, `0` otherwise.
    pub satisfied: u8,
}

/// Read one BPC file's Earth-orientation (ITRF93) coverage and check it
/// against a kernel role's mandate, without building a context.
///
/// Reuses the engine's own BPC reader and its per-kernel Earth-orientation
/// mandate: the same reader and the same requirement the three-Earth-kernel
/// mandate applies when a context loads, so a slot verified here and a
/// context built from the same files later agree by construction. It never
/// parses a BPC a second way.
///
/// `role` is one of the `EMPYREAN_EARTH_KERNEL_ROLE_*` constants. On success
/// the call writes `*out` and returns `0`; `out.satisfied` says whether the
/// file passed, and the window and required bounds name exactly what was
/// short. Returns `-1` for a null `path` / `out` or an unknown `role`, `-2`
/// when the file could not be read as a BPC, `-3` when the file carries no
/// Earth ITRF93 segments (`*out` is still written, with NaN bounds and
/// `satisfied == 0`), and `-99` on a caught panic. Call
/// `empyrean_last_error()` for the message on any non-zero return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_earth_orientation_kernel_coverage(
    path: *const c_char,
    role: i32,
    out: *mut EmpyreanEarthOrientationCoverage,
) -> i32 {
    use empyrean_core::data::{
        BPCSet, EARTH_HIGH_PREC_REQUIRED_FLOOR_MJD_TDB, EARTH_HIGH_PREC_REQUIRED_HORIZON_MJD_TDB,
        EarthKernelRole, MANDATE_EARTH_ORIENTATION_FLOOR_MJD_TDB,
        MANDATE_EARTH_ORIENTATION_HORIZON_MJD_TDB,
    };

    // NAIF Earth ITRF93 body / reference-frame ids the engine keys its
    // Earth-orientation segments on
    // (villeneuve::development_ephemeris::bpc::{EARTH_ITRF93_BODY,
    // ITRF93_REF_FRAME} at the pinned rev). empyrean-core does not re-export
    // them; mirrored here as the NAIF ids they are, not re-derived.
    const EARTH_ITRF93_BODY: i32 = 3000;
    const ITRF93_REF_FRAME: i32 = 17;

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            set_last_error("empyrean_earth_orientation_kernel_coverage: out is null");
            return -1;
        }
        if path.is_null() {
            set_last_error("empyrean_earth_orientation_kernel_coverage: path is null");
            return -1;
        }
        let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in path: {e}"));
                return -1;
            }
        };

        // Map the role to the engine enum and the bounds it checks against,
        // the floor it must begin at or before and the horizon it must reach.
        // `satisfied` below comes from the engine's own `is_satisfied_by`, so
        // these bounds are for naming the shortfall, never the verdict.
        let (role_enum, required_floor, required_horizon) = match role {
            EMPYREAN_EARTH_KERNEL_ROLE_HISTORICAL => (
                EarthKernelRole::Historical,
                MANDATE_EARTH_ORIENTATION_FLOOR_MJD_TDB,
                EARTH_HIGH_PREC_REQUIRED_FLOOR_MJD_TDB,
            ),
            EMPYREAN_EARTH_KERNEL_ROLE_HIGH_PRECISION => (
                EarthKernelRole::HighPrecision,
                EARTH_HIGH_PREC_REQUIRED_FLOOR_MJD_TDB,
                EARTH_HIGH_PREC_REQUIRED_HORIZON_MJD_TDB,
            ),
            EMPYREAN_EARTH_KERNEL_ROLE_PREDICT => (
                EarthKernelRole::Predict,
                f64::NAN,
                MANDATE_EARTH_ORIENTATION_HORIZON_MJD_TDB,
            ),
            other => {
                set_last_error(&format!(
                    "unknown Earth kernel role {other} (expected one of \
                     EMPYREAN_EARTH_KERNEL_ROLE_HISTORICAL / _HIGH_PRECISION / _PREDICT)"
                ));
                return -1;
            }
        };

        // Read the file's Earth-orientation coverage with the engine's own
        // BPC reader, never a second parser.
        let mut set = BPCSet::empty();
        if let Err(e) = set.load_file(path_str) {
            set_last_error(&format!("could not read BPC '{path_str}': {e}"));
            return -2;
        }
        let window = set.coverage_range_mjd_tdb(EARTH_ITRF93_BODY, ITRF93_REF_FRAME);
        let satisfied = role_enum.is_satisfied_by(window);
        let (start, end) = window.unwrap_or((f64::NAN, f64::NAN));

        unsafe {
            *out = EmpyreanEarthOrientationCoverage {
                start_mjd_tdb: start,
                end_mjd_tdb: end,
                required_floor_mjd_tdb: required_floor,
                required_horizon_mjd_tdb: required_horizon,
                satisfied: u8::from(satisfied),
            };
        }

        if window.is_none() {
            set_last_error(&format!(
                "'{path_str}' carries no Earth ITRF93 (body {EARTH_ITRF93_BODY}, \
                 frame {ITRF93_REF_FRAME}) segments"
            ));
            return -3;
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_earth_orientation_kernel_coverage");
            -99
        }
    }
}

/// Where in the caller's batch the most recent failure happened.
///
/// Populated by [`empyrean_error_location`]; release it with
/// [`empyrean_error_location_free`].
///
/// Each of the three positions carries its own presence flag rather than
/// a sentinel, because every value they can hold is a legitimate one: a
/// zeroed struct reads as "nothing known", `orbit_index` `0` is the first
/// orbit and not a null, and `epoch_mjd_tdb` has no unused double.
#[repr(C)]
pub struct EmpyreanErrorLocation {
    /// The caller's `orbit_id` for the offending orbit, or null when the
    /// failure named no orbit. Heap-allocated, NUL-terminated UTF-8.
    pub orbit_id: *mut c_char,
    /// Zero-based index of the offending orbit in the caller's batch.
    /// Read only when `has_orbit_index` is non-zero.
    pub orbit_index: usize,
    /// The epoch that identifies the failure, MJD TDB, the requested
    /// output epoch when the failure is tied to one, otherwise the
    /// offending orbit's own epoch. Read only when `has_epoch` is
    /// non-zero.
    pub epoch_mjd_tdb: f64,
    /// Whether `orbit_index` carries a value.
    pub has_orbit_index: u8,
    /// Whether `epoch_mjd_tdb` carries a value.
    pub has_epoch: u8,
}

/// Retrieve the position of the most recent failure on this thread.
///
/// The companion to `empyrean_last_error()`: that returns the prose,
/// this returns where in the caller's batch the prose applies. A batch
/// call fails as a whole, so without this the only way from "the call
/// failed" to "orbit 2317 failed" is to re-run the batch one orbit at a
/// time.
///
/// Returns 0 and fills `out` on success. An `out` with `orbit_id` null,
/// `has_orbit_index == 0` and `has_epoch == 0` means the last error on
/// this thread carried no position; it is not itself an error.
///
/// Returns `-1` for a null `out`, `-5` when the recorded `orbit_id`
/// contains an interior NUL and so cannot be handed back as a C string,
/// and `-99` on a caught panic. **On any non-zero return `out` is left
/// exactly as the caller passed it**; nothing was handed over, so do
/// not call [`empyrean_error_location_free`] unless this returned 0.
///
/// Nothing here is inferred from the message text. A field is filled
/// only when the boundary or the engine supplied that value directly, so
/// an absent field means "not known", never "not applicable".
///
/// The position is thread-local and is cleared by the next call that
/// records an error on this thread, so read it immediately after the
/// failing call. **The caller owns `out` and must release it with
/// [`empyrean_error_location_free`].**
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_error_location(out: *mut EmpyreanErrorLocation) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return -1;
        }
        let located = LAST_ERROR_LOCATION.with(|slot| slot.borrow().clone());
        let Some(at) = located else {
            unsafe {
                (*out).orbit_id = std::ptr::null_mut();
                (*out).orbit_index = 0;
                (*out).epoch_mjd_tdb = 0.0;
                (*out).has_orbit_index = 0;
                (*out).has_epoch = 0;
            }
            return 0;
        };
        let id = match at.orbit_id {
            Some(id) => match CString::new(id) {
                Ok(c) => c.into_raw(),
                Err(_) => return -5,
            },
            None => std::ptr::null_mut(),
        };
        unsafe {
            (*out).orbit_id = id;
            (*out).orbit_index = at.orbit_index.unwrap_or(0);
            (*out).epoch_mjd_tdb = at.epoch_mjd_tdb.unwrap_or(0.0);
            (*out).has_orbit_index = u8::from(at.orbit_index.is_some());
            (*out).has_epoch = u8::from(at.epoch_mjd_tdb.is_some());
        }
        0
    }));
    // A panic here leaves the thread-local position untouched and `out`
    // whatever the caller passed in; nothing was handed over, so there
    // is nothing to free.
    result.unwrap_or(-99)
}

/// Free an [`EmpyreanErrorLocation`] populated by
/// [`empyrean_error_location`]. Passing a null or zeroed struct is a
/// no-op; the struct is left zeroed so a double free is safe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_error_location_free(out: *mut EmpyreanErrorLocation) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return;
        }
        let id = unsafe { (*out).orbit_id };
        if !id.is_null() {
            drop(unsafe { CString::from_raw(id) });
        }
        unsafe {
            (*out).orbit_id = std::ptr::null_mut();
            (*out).orbit_index = 0;
            (*out).epoch_mjd_tdb = 0.0;
            (*out).has_orbit_index = 0;
            (*out).has_epoch = 0;
        }
    }));
}

// ── Observation-file refusals ───────────────────────────────

/// No observation-file refusal on this thread: the last error was not
/// one. Never a value of [`EmpyreanAdesError::code`] on a refusal.
pub const EMPYREAN_ADES_ERROR_NONE: i32 = 0;
/// The file could not be read (ADES PSV reader).
pub const EMPYREAN_ADES_ERROR_IO: i32 = 1;
/// A data row lacks a required field. `line`, `column` (the field).
pub const EMPYREAN_ADES_ERROR_MISSING_REQUIRED_FIELD: i32 = 2;
/// A field is not a number. `line`, `column` (the field), `value`.
pub const EMPYREAN_ADES_ERROR_PARSE_FLOAT: i32 = 3;
/// A field is not an integer. `line`, `column` (the field), `value`.
pub const EMPYREAN_ADES_ERROR_PARSE_INT: i32 = 4;
/// The file holds no data table header.
pub const EMPYREAN_ADES_ERROR_NO_HEADER: i32 = 5;
/// A radar record carries both a delay and a Doppler value. `line`.
pub const EMPYREAN_ADES_ERROR_CONFLICTING_RADAR_MEASUREMENT: i32 = 6;
/// A radar record carries neither a delay nor a Doppler value. `line`.
pub const EMPYREAN_ADES_ERROR_MISSING_RADAR_MEASUREMENT: i32 = 7;
/// A header record names a column that is not an ADES element. `line`,
/// `column` (the name the header states).
pub const EMPYREAN_ADES_ERROR_UNKNOWN_COLUMN: i32 = 8;
/// A data record precedes every header record. `line`.
pub const EMPYREAN_ADES_ERROR_DATA_ROW_WITHOUT_HEADER: i32 = 9;
/// An optical record's `deprecated` field holds a value other than `X`.
/// `line`, `value`.
pub const EMPYREAN_ADES_ERROR_INVALID_DEPRECATED_MARK: i32 = 10;
/// The file could not be read (80-column reader).
pub const EMPYREAN_ADES_ERROR_MPC80_IO: i32 = 21;
/// An 80-column line could not be parsed. `line`; `message` carries the
/// reader's own text.
pub const EMPYREAN_ADES_ERROR_MPC80_PARSE_ERROR: i32 = 22;
/// A satellite observation line has no position line after it. `line`.
pub const EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISSING: i32 = 23;
/// A satellite position line follows no satellite observation line.
/// `line`.
pub const EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_WITHOUT_OBSERVATION: i32 = 24;
/// A radar record's first line has no second line after it. `line`.
pub const EMPYREAN_ADES_ERROR_MPC80_RADAR_SECOND_LINE_MISSING: i32 = 25;
/// A radar record's second line follows no first line. `line`.
pub const EMPYREAN_ADES_ERROR_MPC80_RADAR_LINE_WITHOUT_FIRST_LINE: i32 = 26;
/// A satellite position line repeats a field of its observation line with
/// a different value. `line`, `column` (the field).
pub const EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISMATCH: i32 = 27;

/// The typed cause of an observation-file refusal, as read from the
/// engine's own error.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AdesErrorRecord {
    pub(crate) code: i32,
    pub(crate) line: Option<u64>,
    pub(crate) column: Option<String>,
    pub(crate) value: Option<String>,
    pub(crate) message: String,
}

impl AdesErrorRecord {
    /// Read the typed cause off a core error; `None` for every error that
    /// is not an observation-file refusal.
    pub(crate) fn from_core(e: &empyrean_core::Error) -> Option<Self> {
        use empyrean_core::Error;
        use empyrean_core::io::ades::{ADESError as A, MPC80Error as M};
        let message = e.to_string();
        let rec = |code: i32, line: Option<usize>, column: Option<&str>, value: Option<&str>| {
            Some(Self {
                code,
                line: line.map(|l| l as u64),
                column: column.map(str::to_string),
                value: value.map(str::to_string),
                message: message.clone(),
            })
        };
        match e {
            Error::AdesParse(a) => match a {
                A::Io(_) => rec(EMPYREAN_ADES_ERROR_IO, None, None, None),
                A::MissingRequiredField { line, field } => rec(
                    EMPYREAN_ADES_ERROR_MISSING_REQUIRED_FIELD,
                    Some(*line),
                    Some(field),
                    None,
                ),
                A::ParseFloat { line, field, value } => rec(
                    EMPYREAN_ADES_ERROR_PARSE_FLOAT,
                    Some(*line),
                    Some(field),
                    Some(value),
                ),
                A::ParseInt { line, field, value } => rec(
                    EMPYREAN_ADES_ERROR_PARSE_INT,
                    Some(*line),
                    Some(field),
                    Some(value),
                ),
                A::NoHeader => rec(EMPYREAN_ADES_ERROR_NO_HEADER, None, None, None),
                A::ConflictingRadarMeasurement { line } => rec(
                    EMPYREAN_ADES_ERROR_CONFLICTING_RADAR_MEASUREMENT,
                    Some(*line),
                    None,
                    None,
                ),
                A::MissingRadarMeasurement { line } => rec(
                    EMPYREAN_ADES_ERROR_MISSING_RADAR_MEASUREMENT,
                    Some(*line),
                    None,
                    None,
                ),
                A::UnknownColumn { line, column } => rec(
                    EMPYREAN_ADES_ERROR_UNKNOWN_COLUMN,
                    Some(*line),
                    Some(column),
                    None,
                ),
                A::DataRowWithoutHeader { line } => rec(
                    EMPYREAN_ADES_ERROR_DATA_ROW_WITHOUT_HEADER,
                    Some(*line),
                    None,
                    None,
                ),
                A::InvalidDeprecatedMark { line, value } => rec(
                    EMPYREAN_ADES_ERROR_INVALID_DEPRECATED_MARK,
                    Some(*line),
                    None,
                    Some(value),
                ),
            },
            Error::Mpc80Parse(m) => match m {
                M::Io(_) => rec(EMPYREAN_ADES_ERROR_MPC80_IO, None, None, None),
                M::ParseError { line_num, .. } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_PARSE_ERROR,
                    Some(*line_num),
                    None,
                    None,
                ),
                M::SatellitePositionMissing { line_num } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISSING,
                    Some(*line_num),
                    None,
                    None,
                ),
                M::SatellitePositionWithoutObservation { line_num } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_WITHOUT_OBSERVATION,
                    Some(*line_num),
                    None,
                    None,
                ),
                M::RadarSecondLineMissing { line_num } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_RADAR_SECOND_LINE_MISSING,
                    Some(*line_num),
                    None,
                    None,
                ),
                M::RadarLineWithoutFirstLine { line_num } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_RADAR_LINE_WITHOUT_FIRST_LINE,
                    Some(*line_num),
                    None,
                    None,
                ),
                M::SatellitePositionMismatch { line_num, field } => rec(
                    EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISMATCH,
                    Some(*line_num),
                    Some(field),
                    None,
                ),
            },
            _ => None,
        }
    }
}

/// Record the typed cause of an observation-file refusal beside the
/// message [`set_last_error`] just wrote. Called after it, on the same
/// thread, like [`set_error_location`].
pub(crate) fn set_ades_error(rec: AdesErrorRecord) {
    LAST_ADES_ERROR.with(|slot| *slot.borrow_mut() = Some(rec));
}

/// The typed cause of the most recent observation-file refusal.
///
/// Filled by [`empyrean_last_ades_error`]; release it with
/// [`empyrean_ades_error_free`]. `line` is one-based and read only when
/// `has_line` is non-zero. `column` is the ADES column the refusal names
/// (the field of a bad value, the name an unknown header states), null
/// when it names none; `value` is the text that could not be read, null
/// when there is none. A cause that does not apply reads as absent, never
/// as zero.
#[repr(C)]
pub struct EmpyreanAdesError {
    /// `EMPYREAN_ADES_ERROR_*`; [`EMPYREAN_ADES_ERROR_NONE`] when the last
    /// error on this thread was not an observation-file refusal.
    pub code: i32,
    /// Whether `line` carries a value.
    pub has_line: u8,
    /// One-based line of the refused record.
    pub line: u64,
    /// The column the refusal names, or null.
    pub column: *mut c_char,
    /// The text that could not be read, or null.
    pub value: *mut c_char,
    /// The reader's whole message.
    pub message: *mut c_char,
}

fn ades_cstring(s: &Option<String>) -> *mut c_char {
    match s {
        Some(t) => CString::new(t.replace('\0', "")).map_or(std::ptr::null_mut(), |c| c.into_raw()),
        None => std::ptr::null_mut(),
    }
}

/// Retrieve the typed cause of the most recent observation-file refusal
/// on this thread.
///
/// The companion to `empyrean_last_error()`: `empyrean_read_ades`
/// returns the engine's category and the prose names the line; this
/// returns the line, the column, the offending value and which refusal it
/// was, as fields. Read it immediately after the failing call: the next
/// call that records an error clears it.
///
/// Returns 0 and fills `out`. `out->code == EMPYREAN_ADES_ERROR_NONE`
/// means the last error was not an observation-file refusal; it is not
/// itself an error. Returns `-1` for a null `out` and `-99` on a caught
/// panic; on a non-zero return `out` is left as the caller passed it.
/// **The caller owns the filled struct and releases it with
/// [`empyrean_ades_error_free`].**
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_last_ades_error(out: *mut EmpyreanAdesError) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return -1;
        }
        let rec = LAST_ADES_ERROR.with(|slot| slot.borrow().clone());
        let filled = match rec {
            None => EmpyreanAdesError {
                code: EMPYREAN_ADES_ERROR_NONE,
                has_line: 0,
                line: 0,
                column: std::ptr::null_mut(),
                value: std::ptr::null_mut(),
                message: std::ptr::null_mut(),
            },
            Some(r) => EmpyreanAdesError {
                code: r.code,
                has_line: u8::from(r.line.is_some()),
                line: r.line.unwrap_or(0),
                column: ades_cstring(&r.column),
                value: ades_cstring(&r.value),
                message: ades_cstring(&Some(r.message)),
            },
        };
        unsafe { *out = filled };
        0
    }));
    result.unwrap_or(-99)
}

/// Free an [`EmpyreanAdesError`] filled by [`empyrean_last_ades_error`].
/// Null or a zeroed struct is a no-op; the struct is left zeroed so a
/// double free is safe.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ades_error_free(out: *mut EmpyreanAdesError) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            return;
        }
        for p in unsafe { [(*out).column, (*out).value, (*out).message] } {
            if !p.is_null() {
                drop(unsafe { CString::from_raw(p) });
            }
        }
        unsafe {
            (*out).code = EMPYREAN_ADES_ERROR_NONE;
            (*out).has_line = 0;
            (*out).line = 0;
            (*out).column = std::ptr::null_mut();
            (*out).value = std::ptr::null_mut();
            (*out).message = std::ptr::null_mut();
        }
    }));
}

/// Free an `EmpyreanContext` previously returned by
/// `empyrean_context_from_data_dir`, `empyrean_context_from_data_dir_with`
/// or `empyrean_context_new_minimal`.
///
/// Passing null is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_context_free(ctx: *mut EmpyreanContext) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !ctx.is_null() {
            unsafe {
                drop(Box::from_raw(ctx));
            }
        }
    }));
}

/// Return the platform XDG-compliant default data directory as a
/// heap-allocated, NUL-terminated UTF-8 string.
///
/// Mirrors the engine's `DataManager::new` resolution: honors
/// `EMPYREAN_DATA_DIR` first, then falls back to `dirs::data_dir()`,
/// `~/.local/share/empyrean/data/` on Linux, `~/Library/Application
/// Support/empyrean/data/` on macOS, `%APPDATA%\empyrean\data\` on
/// Windows. Cheap (no filesystem I/O).
///
/// Returns null on failure (non-UTF-8 path, NUL byte in path, panic).
/// Call `empyrean_last_error()` for details.
///
/// **The caller owns the returned pointer and must release it with
/// [`empyrean_string_free`].**
#[unsafe(no_mangle)]
pub extern "C" fn empyrean_default_data_dir() -> *mut c_char {
    let result = std::panic::catch_unwind(|| {
        let path = empyrean_core::data::default_data_dir();
        let path_str = match path.to_str() {
            Some(s) => s,
            None => {
                set_last_error("default data dir contains non-UTF-8 bytes");
                return std::ptr::null_mut();
            }
        };
        match CString::new(path_str) {
            Ok(c) => c.into_raw(),
            Err(_) => {
                set_last_error("default data dir contains an embedded NUL byte");
                std::ptr::null_mut()
            }
        }
    });
    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic in empyrean_default_data_dir");
            std::ptr::null_mut()
        }
    }
}

/// Free a string returned by an empyrean C API function (e.g.,
/// [`empyrean_default_data_dir`], [`empyrean_version_string`]).
///
/// Passing null is a no-op. Passing any pointer not obtained from an
/// empyrean string-returning function is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_string_free(s: *mut c_char) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !s.is_null() {
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

/// Multi-line version report: `empyrean-core <ver>\nvilleneuve <ver>\n…`.
///
/// Mirrors [`empyrean_core::version_string`]. Useful for `--version`-style
/// output and for verifying the build provenance of a deployed cdylib.
/// Returns null on allocation failure (extremely unlikely; the strings
/// are short and `&'static` underneath); call `empyrean_last_error()` if
/// it does.
///
/// **The caller owns the returned pointer and must release it with
/// [`empyrean_string_free`].**
#[unsafe(no_mangle)]
pub extern "C" fn empyrean_version_string() -> *mut c_char {
    let result = std::panic::catch_unwind(|| {
        let s = empyrean_core::version_string();
        match CString::new(s) {
            Ok(c) => c.into_raw(),
            Err(_) => {
                set_last_error("version string contains an embedded NUL byte");
                std::ptr::null_mut()
            }
        }
    });
    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic in empyrean_version_string");
            std::ptr::null_mut()
        }
    }
}

/// Per-crate version strings reported by the empyrean stack.
///
/// Mirrors [`empyrean_core::Versions`]. Each pointer is a heap-allocated
/// NUL-terminated UTF-8 string owned by [`EmpyreanVersions`]; release
/// the whole struct with [`empyrean_versions_free`] (do not free the
/// individual fields with [`empyrean_string_free`]).
#[repr(C)]
pub struct EmpyreanVersions {
    /// `empyrean-core` crate version (semver string from `Cargo.toml`).
    pub empyrean_core: *mut c_char,
    /// `villeneuve` crate version (`<tag>+<sha>` git-populated).
    pub villeneuve: *mut c_char,
    /// `scott` crate version (`<tag>+<sha>` git-populated).
    pub scott: *mut c_char,
    /// `nolan` crate version (`<tag>+<sha>` git-populated).
    pub nolan: *mut c_char,
}

/// Populate `out` with the per-crate versions of the empyrean stack.
///
/// Returns 0 on success, non-zero on failure (`empyrean_last_error()`
/// has the details). On failure `out` is left zero-initialized; no
/// allocation needs freeing.
///
/// **The caller owns the strings inside `out` and must release the
/// whole struct with [`empyrean_versions_free`] when done.**
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_versions(out: *mut EmpyreanVersions) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out.is_null() {
            set_last_error("empyrean_versions: `out` is null");
            return -1;
        }
        let v = empyrean_core::versions();
        let make = |s: &str| -> Result<*mut c_char, ()> {
            CString::new(s).map(|c| c.into_raw()).map_err(|_| ())
        };
        let core = match make(v.empyrean_core) {
            Ok(p) => p,
            Err(_) => {
                set_last_error("empyrean_versions: empyrean-core version contains NUL");
                return -1;
            }
        };
        let villeneuve = match make(v.villeneuve) {
            Ok(p) => p,
            Err(_) => {
                unsafe { drop(CString::from_raw(core)) };
                set_last_error("empyrean_versions: villeneuve version contains NUL");
                return -1;
            }
        };
        let scott = match make(v.scott) {
            Ok(p) => p,
            Err(_) => {
                unsafe {
                    drop(CString::from_raw(core));
                    drop(CString::from_raw(villeneuve));
                }
                set_last_error("empyrean_versions: scott version contains NUL");
                return -1;
            }
        };
        let nolan = match make(v.nolan) {
            Ok(p) => p,
            Err(_) => {
                unsafe {
                    drop(CString::from_raw(core));
                    drop(CString::from_raw(villeneuve));
                    drop(CString::from_raw(scott));
                }
                set_last_error("empyrean_versions: nolan version contains NUL");
                return -1;
            }
        };
        unsafe {
            (*out).empyrean_core = core;
            (*out).villeneuve = villeneuve;
            (*out).scott = scott;
            (*out).nolan = nolan;
        }
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_versions");
            -1
        }
    }
}

/// Free the version strings inside `versions` (each was heap-allocated
/// by a previous successful [`empyrean_versions`] call). After this
/// returns, `versions` itself is zero-initialized, safe to drop on
/// the caller's stack.
///
/// Passing null is a no-op. Calling this twice on the same struct, or
/// passing a struct that wasn't populated by [`empyrean_versions`], is
/// undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_versions_free(versions: *mut EmpyreanVersions) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if versions.is_null() {
            return;
        }
        unsafe {
            let v = &mut *versions;
            for slot in [
                &mut v.empyrean_core,
                &mut v.villeneuve,
                &mut v.scott,
                &mut v.nolan,
            ] {
                if !slot.is_null() {
                    drop(CString::from_raw(*slot));
                    *slot = std::ptr::null_mut();
                }
            }
        }
    }));
}

/// The `EmpyreanDataDirOptions` sentinel contract.
///
/// The whole encoding exists to make three spellings of "do what
/// `empyrean_context_from_data_dir` does" identical: a `NULL` options
/// pointer, a `memset(0)` struct, and the explicit constants. An options
/// struct whose zero value differed from `NULL` would be a trap for
/// exactly the callers who zero their structs because the header told
/// them to, so that equivalence is pinned here rather than left to the
/// prose.
#[cfg(test)]
mod data_dir_options_tests {
    use super::*;
    use empyrean_core::data::{DataDirOptions, UpstreamForceModelTier as Tier};

    fn opts(refresh: u8, tier: i32) -> EmpyreanDataDirOptions {
        EmpyreanDataDirOptions { refresh, tier }
    }

    fn resolve(o: &EmpyreanDataDirOptions) -> Result<DataDirOptions, String> {
        build_data_dir_options(o as *const _)
    }

    /// NULL == memset(0) == the engine's own default.
    #[test]
    fn null_and_zeroed_both_mean_the_default() {
        let from_null = build_data_dir_options(std::ptr::null()).expect("NULL resolves");
        assert_eq!(from_null, DataDirOptions::default());

        let zeroed: EmpyreanDataDirOptions = unsafe { std::mem::zeroed() };
        let from_zero = resolve(&zeroed).expect("memset(0) resolves");
        assert_eq!(
            from_zero,
            DataDirOptions::default(),
            "a zeroed options struct must be indistinguishable from NULL"
        );
        assert!(
            from_zero.refresh,
            "the default acquires kernels, as from_data_dir always has"
        );
    }

    /// The explicit spellings of the default agree with the zero one.
    #[test]
    fn the_explicit_default_spellings_agree() {
        let explicit = resolve(&opts(EMPYREAN_DATA_REFRESH_ON, EMPYREAN_DATA_TIER_STANDARD))
            .expect("explicit defaults resolve");
        assert_eq!(explicit, DataDirOptions::default());
    }

    /// OFF is the reason the entry point exists: it must actually turn
    /// the network off, not merely be accepted.
    #[test]
    fn refresh_off_is_strict_offline() {
        let o = resolve(&opts(EMPYREAN_DATA_REFRESH_OFF, EMPYREAN_DATA_TIER_DEFAULT))
            .expect("OFF resolves");
        assert!(!o.refresh, "REFRESH_OFF must reach the engine as offline");
        assert_eq!(o.tier, Tier::Standard, "the tier default is unaffected");
    }

    /// Every tier constant maps to the tier it names, one step up from
    /// the `force_model` numbering.
    #[test]
    fn the_tier_ladder_maps_as_documented() {
        for (c, want) in [
            (EMPYREAN_DATA_TIER_DEFAULT, Tier::Standard),
            (EMPYREAN_DATA_TIER_APPROXIMATE, Tier::Approximate),
            (EMPYREAN_DATA_TIER_BASIC, Tier::Basic),
            (EMPYREAN_DATA_TIER_STANDARD, Tier::Standard),
        ] {
            let o = resolve(&opts(EMPYREAN_DATA_REFRESH_DEFAULT, c)).expect("tier resolves");
            assert_eq!(o.tier, want, "tier constant {c}");
        }
    }

    /// FULL is reserved, and reserved means refused by name: a silent
    /// downgrade to Standard would hand back a context that quietly is
    /// not the one that was asked for.
    #[test]
    fn the_full_tier_is_refused_by_name() {
        let err = resolve(&opts(
            EMPYREAN_DATA_REFRESH_DEFAULT,
            EMPYREAN_DATA_TIER_FULL,
        ))
        .expect_err("FULL must not resolve");
        assert!(err.contains("FULL"), "error names the tier: {err}");
        assert!(
            err.contains("STANDARD"),
            "error names what to pass instead: {err}"
        );
    }

    /// Unknown values on either field are refused by value rather than
    /// resolved to the default.
    #[test]
    fn unknown_values_are_refused_by_value() {
        let err = resolve(&opts(9, EMPYREAN_DATA_TIER_DEFAULT))
            .expect_err("an unknown refresh mode must not resolve");
        assert!(err.contains('9'), "error names the value: {err}");

        let err = resolve(&opts(EMPYREAN_DATA_REFRESH_DEFAULT, 42))
            .expect_err("an unknown tier must not resolve");
        assert!(err.contains("42"), "error names the value: {err}");
    }
}

/// The structured missing-data-files channel.
///
/// `empyrean_last_error()` renders `MissingDataFiles` as
/// `"Missing data files: a, b, c"`. A caller that wants to *act* on the
/// names, fetch exactly those, must not have to split that string, so
/// the list is carried separately. These pin the two halves of that
/// contract: the list is there after a missing-files failure, and it is
/// gone after anything else (a stale list read against an unrelated
/// error would send an operator after files that are not the problem).
#[cfg(test)]
mod missing_data_files_tests {
    use super::*;

    fn drain() -> Vec<String> {
        let mut out = EmpyreanMissingDataFiles {
            files: std::ptr::null_mut(),
            num_files: 0,
        };
        assert_eq!(unsafe { empyrean_missing_data_files(&mut out) }, 0);
        let names = (0..out.num_files)
            .map(|i| unsafe {
                CStr::from_ptr(*out.files.add(i))
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        unsafe { empyrean_missing_data_files_free(&mut out) };
        assert!(out.files.is_null(), "free must zero the struct");
        assert_eq!(out.num_files, 0);
        names
    }

    #[test]
    fn a_missing_files_error_carries_its_list_and_its_code() {
        let e = empyrean_core::Error::MissingDataFiles(vec![
            "de440.bsp".to_string(),
            "bias.dat".to_string(),
        ]);
        let code = set_last_error_from(&e, None);
        assert_eq!(code, -2, "missing data is the -2 axis");
        assert_eq!(drain(), vec!["de440.bsp", "bias.dat"]);
    }

    /// Reading the list twice returns it twice; draining it is the
    /// caller's copy, not a move, but any later error clears it.
    #[test]
    fn any_other_error_clears_the_list() {
        set_last_error_from(
            &empyrean_core::Error::MissingDataFiles(vec!["de440.bsp".to_string()]),
            None,
        );
        assert_eq!(drain().len(), 1);
        assert_eq!(drain().len(), 1, "reading does not consume the list");

        set_last_error("something else went wrong");
        assert!(
            drain().is_empty(),
            "an unrelated error must not leave a stale file list behind"
        );

        set_last_error_from(
            &empyrean_core::Error::MissingDataFiles(vec!["gm_de440.tpc".to_string()]),
            None,
        );
        assert_eq!(drain(), vec!["gm_de440.tpc"]);
        set_last_error_from(&empyrean_core::Error::InvalidArgument("nope".into()), None);
        assert!(
            drain().is_empty(),
            "a non-missing-files engine error must also clear it"
        );
    }

    /// A null `out` is refused, not dereferenced.
    #[test]
    fn a_null_out_is_refused() {
        assert_eq!(
            unsafe { empyrean_missing_data_files(std::ptr::null_mut()) },
            -1
        );
        unsafe { empyrean_missing_data_files_free(std::ptr::null_mut()) };
    }
}

#[cfg(test)]
mod error_location_tests {
    use super::*;

    /// Read the thread's error position back through the C accessor, in
    /// the shape a C caller sees it.
    fn drain() -> (Option<usize>, Option<String>, Option<f64>) {
        let mut out = EmpyreanErrorLocation {
            orbit_id: std::ptr::null_mut(),
            orbit_index: 0,
            epoch_mjd_tdb: 0.0,
            has_orbit_index: 0,
            has_epoch: 0,
        };
        assert_eq!(unsafe { empyrean_error_location(&mut out) }, 0);
        let id = (!out.orbit_id.is_null()).then(|| {
            unsafe { CStr::from_ptr(out.orbit_id) }
                .to_string_lossy()
                .into_owned()
        });
        let index = (out.has_orbit_index != 0).then_some(out.orbit_index);
        let epoch = (out.has_epoch != 0).then_some(out.epoch_mjd_tdb);
        unsafe { empyrean_error_location_free(&mut out) };
        (index, id, epoch)
    }

    /// A position recorded beside a message comes back whole.
    #[test]
    fn a_recorded_position_round_trips() {
        set_last_error("orbit 2317 (2024 YR4): elements[3] is NaN");
        set_error_location(ErrorLocation::at_orbit(2317, "2024 YR4", 60800.5));
        assert_eq!(
            drain(),
            (Some(2317), Some("2024 YR4".to_string()), Some(60800.5))
        );
        // Reading it does not consume it; the caller gets its own copy.
        assert_eq!(
            drain(),
            (Some(2317), Some("2024 YR4".to_string()), Some(60800.5))
        );
    }

    /// The positive control for the pairing rule: recording a *new*
    /// message clears the previous position, so a caller can never read
    /// one failure's index against another failure's prose.
    #[test]
    fn a_later_error_clears_the_position() {
        set_last_error("orbit 4 (x): bad");
        set_error_location(ErrorLocation::at_orbit(4, "x", 60000.0));
        assert_eq!(drain().0, Some(4));

        set_last_error("something else went wrong");
        assert_eq!(
            drain(),
            (None, None, None),
            "an unrelated error must not leave a stale position behind"
        );
    }

    /// Index zero is a position, not an absence. The flags exist so that
    /// the first orbit in a batch is distinguishable from "no orbit".
    #[test]
    fn orbit_zero_is_reported_as_present() {
        set_last_error("orbit 0 (a): bad");
        set_error_location(ErrorLocation::at_orbit(0, "a", 0.0));
        let (index, _, epoch) = drain();
        assert_eq!(index, Some(0), "index 0 must read as present, not absent");
        assert_eq!(epoch, Some(0.0), "epoch 0.0 must read as present too");
    }

    /// Partial positions are honest: an accessor that knows only the
    /// index reports only the index, and an engine error that names only
    /// an id reports only the id.
    #[test]
    fn partial_positions_report_only_what_is_known() {
        set_last_error("orbit index out of range");
        set_error_location(ErrorLocation::at_orbit_index(7));
        assert_eq!(drain(), (Some(7), None, None));

        set_last_error("ephemeris overlap");
        set_error_location(ErrorLocation::named("2024 YR4"));
        assert_eq!(drain(), (None, Some("2024 YR4".to_string()), None));
    }

    /// An engine error that names an orbit resolves to the index and
    /// epoch of the batch row carrying that id.
    #[test]
    fn a_batch_resolves_an_engine_named_orbit_to_its_row() {
        let ids = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let epochs = vec![60000.0, 60001.0, 60002.0];
        let batch = ErrorBatch {
            orbit_ids: &ids,
            epochs_mjd_tdb: &epochs,
        };
        assert_eq!(
            batch.locate("b"),
            ErrorLocation {
                orbit_index: Some(1),
                orbit_id: Some("b".to_string()),
                epoch_mjd_tdb: Some(60001.0),
            }
        );
    }

    /// Resolution refuses to guess. An id that matches nothing, and an
    /// id that matches more than one row (which a caller supplying
    /// duplicate ids produces), both come back as the id alone, naming
    /// a wrong row would be worse than naming none.
    #[test]
    fn an_ambiguous_or_unknown_id_resolves_to_the_id_alone() {
        let ids = vec!["a".to_string(), "dup".to_string(), "dup".to_string()];
        let epochs = vec![60000.0, 60001.0, 60002.0];
        let batch = ErrorBatch {
            orbit_ids: &ids,
            epochs_mjd_tdb: &epochs,
        };
        for id in ["dup", "absent"] {
            let at = batch.locate(id);
            assert_eq!(at.orbit_id.as_deref(), Some(id));
            assert_eq!(at.orbit_index, None, "{id} must not resolve to a row");
            assert_eq!(at.epoch_mjd_tdb, None);
        }
    }

    /// A null `out` is refused, not dereferenced.
    #[test]
    fn a_null_out_is_refused() {
        assert_eq!(unsafe { empyrean_error_location(std::ptr::null_mut()) }, -1);
    }

    /// Freeing a zeroed struct is a no-op, and freeing twice is safe:
    /// the free zeroes what it released.
    #[test]
    fn freeing_is_idempotent() {
        set_last_error("orbit 1 (z): bad");
        set_error_location(ErrorLocation::at_orbit(1, "z", 60000.0));
        let mut out = EmpyreanErrorLocation {
            orbit_id: std::ptr::null_mut(),
            orbit_index: 0,
            epoch_mjd_tdb: 0.0,
            has_orbit_index: 0,
            has_epoch: 0,
        };
        assert_eq!(unsafe { empyrean_error_location(&mut out) }, 0);
        assert!(!out.orbit_id.is_null());
        unsafe { empyrean_error_location_free(&mut out) };
        assert!(out.orbit_id.is_null());
        unsafe { empyrean_error_location_free(&mut out) };
        unsafe { empyrean_error_location_free(std::ptr::null_mut()) };
    }
}
