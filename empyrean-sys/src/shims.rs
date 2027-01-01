//! Free-function shims over the dynamically loaded engine, so callers use
//! `empyrean_sys::empyrean_*` exactly as with a statically linked library.
//!
//! GENERATED: every item here is derived mechanically from the
//! `impl EmpyreanLib` block in `bindings.rs` (same doc text, same signature
//! minus the receiver), so the two cannot drift. Regenerate alongside
//! `bindings.rs`; do not hand-edit.
use crate::{lib, *};
/** Return a pointer to the last error message (thread-local, null-terminated).

The pointer is valid until the next call that sets an error on the same
thread.*/
#[inline]
pub unsafe fn empyrean_last_error() -> *const ::std::os::raw::c_char {
    unsafe { lib().empyrean_last_error() }
}
/** Create a **minimal** `EmpyreanContext` from a DE440 SPK file and a
GM TPC file.

Loads ONLY the planetary ephemeris and gravitational parameters,
no Earth/Moon BPC kernels, no SB441-N16 asteroid perturbers, no
MPC observatory codes, no Earth gravity field. This is sufficient
for coordinate transforms and basic propagation under the
`Approximate` force model, but is **not** enough for production
orbit propagation, orbit determination, or topocentric ephemeris
generation. Most callers should use
[`empyrean_context_from_data_dir`] instead, which loads the full
Standard-tier kernel set (downloading any missing files).

Use [`empyrean_context_with_spk`] to chain additional SPK kernels
(e.g. SB441-N16) onto a context built by this function.

Returns a heap-allocated pointer on success, or null on error.
Call `empyrean_last_error()` to retrieve the error message when null is
returned.  The caller owns the returned pointer and must free it with
`empyrean_context_free()`.*/
#[inline]
pub unsafe fn empyrean_context_new_minimal(
    de440_path: *const ::std::os::raw::c_char,
    gm_path: *const ::std::os::raw::c_char,
) -> *mut EmpyreanContext {
    unsafe { lib().empyrean_context_new_minimal(de440_path, gm_path) }
}
/** Load an additional SPK kernel into an existing context, in place.

Useful for layering SB441-N16 asteroid perturbers or spacecraft
SPK kernels (JWST, Gaia, custom probes) on top of a context built
by [`empyrean_context_new_minimal`] or [`empyrean_context_from_data_dir`].
The merged context picks up the new kernel's body coverage on top
of what was already loaded.

Returns 0 on success; negative error code on failure. The context
pointer remains valid and unchanged when this function returns
non-zero; failure does not invalidate `ctx`.*/
#[inline]
pub unsafe fn empyrean_context_with_spk(
    ctx: *mut EmpyreanContext,
    spk_path: *const ::std::os::raw::c_char,
) -> i32 {
    unsafe { lib().empyrean_context_with_spk(ctx, spk_path) }
}
/** Create a new `EmpyreanContext` from a data directory.

Loads the full Standard-tier kernel set (DE440, SB441-N16, Earth/Moon
BPCs, GM, MPC observatory codes) from `data_dir`, downloading any
missing files. Pass null for `data_dir` to use the platform data
directory (`~/.local/share/empyrean/data` on Linux,
`~/Library/Application Support/empyrean/data` on macOS).

Returns a heap-allocated pointer on success, or null on error.
Call `empyrean_last_error()` to retrieve the error message when null is
returned. The caller owns the returned pointer and must free it with
`empyrean_context_free()`.*/
#[inline]
pub unsafe fn empyrean_context_from_data_dir(
    data_dir: *const ::std::os::raw::c_char,
) -> *mut EmpyreanContext {
    unsafe { lib().empyrean_context_from_data_dir(data_dir) }
}
/** Create a new `EmpyreanContext` from a data directory under explicit
options, the superset of [`empyrean_context_from_data_dir`].

Pass `options = NULL` (or a `memset(0)` struct) for exactly the
behaviour of [`empyrean_context_from_data_dir`]: acquire and load the
full Standard-tier kernel set, downloading anything missing.

# Strict offline

`options->refresh = EMPYREAN_DATA_REFRESH_OFF` is the reason this
entry point exists. It resolves the tier's kernels from `data_dir`
alone and fails if any is absent, naming **every** missing file
through [`empyrean_missing_data_files`] (villeneuve's kernels plus
the catalog-debiasing table), so an offline context can never come up
silently missing part of its data. No lower-tier fallback, no
download-just-this-one, no partially-loaded context.

The engine's data manager reads two environment variables here.
`EMPYREAN_OFFLINE=1` is a floor: it switches the network off whatever
`refresh` says, and nothing switches it back on, so `refresh` can turn
the network off but not on under the variable. A null `data_dir`
resolves through `EMPYREAN_DATA_DIR`, then the platform data directory.

Returns a heap-allocated pointer on success, or null on error. Call
`empyrean_last_error()` for the message, and
[`empyrean_missing_data_files`] for the structured file list when the
failure was a strict-offline shortfall. The caller owns the returned
pointer and must free it with `empyrean_context_free()`.*/
#[inline]
pub unsafe fn empyrean_context_from_data_dir_with(
    data_dir: *const ::std::os::raw::c_char,
    options: *const EmpyreanDataDirOptions,
) -> *mut EmpyreanContext {
    unsafe { lib().empyrean_context_from_data_dir_with(data_dir, options) }
}
/** Provision the complete Standard-tier kernel set into `data_dir`
**without building a context**.

Runs the same download-and-cache pass
[`empyrean_context_from_data_dir`] performs, but stops at the resolved
kernel paths: nothing is loaded or parsed, and no `EmpyreanContext` is
allocated. This is the cheap provisioning primitive behind the
wrapper's `download_data`; it exists so a caller that only wants to
warm a data directory does not pay for a full Standard-tier context
build (and discard). After it returns `0`, a later
[`empyrean_context_from_data_dir`] over the same directory loads with
no further downloads.

Pass `NULL` for `data_dir` to provision the platform data directory
(`~/.local/share/empyrean/data` on Linux, `~/Library/Application
Support/empyrean/data` on macOS).

Always reaches the network when a kernel is missing or its upstream
copy moved (the refreshing path); on a warm, complete directory it
issues only the staleness checks and downloads nothing.

Returns `0` on success. On failure returns the engine error code:
`-1` for a non-UTF-8 `data_dir` or another invalid argument, `-99` on
a caught panic, and `-2` when a required resource could not be
obtained. Call `empyrean_last_error()` for the message on any
non-zero return.

# Reading a `-2`

`-2` is the missing-data **category**, and two of its shapes carry a
signature this entry point's callers can key on:

* **Files absent, no fetch attempted**: `num_files > 0` from
  [`empyrean_missing_data_files`] names every file, and the message
  reads `"Missing data files: <names>"`. The
  remedy is to fetch or stage exactly those names.
* **A fetch was attempted and failed**: `num_files == 0` (the list
  is empty, which is not itself an error), and the message starts
  `"Data download failed: "`, naming the failing
  kernel by its URL. The remedy is connectivity, or, when the URL
  404s because an upstream rotated or withdrew a pinned kernel,
  staging that file by hand or moving to an engine whose pin is
  still served. Never local file repair.

The implications hold in one direction only: a populated list always
means the named-files shape, and the download prefix always means a
failed acquisition. A `-2` with an empty list and any other message
is one of the category's other residents (a kernel that read but
would not parse, a coverage gap); the message states its own
remedy. An empty list after a `-2` therefore does **not** mean
"nothing was missing": read `empyrean_last_error()`.*/
#[inline]
pub unsafe fn empyrean_download_data(data_dir: *const ::std::os::raw::c_char) -> i32 {
    unsafe { lib().empyrean_download_data(data_dir) }
}
/** Retrieve the structured file list from the most recent
missing-data-files failure on this thread.

The companion to `empyrean_last_error()`: that returns the rendered
message, this returns the list the message was rendered from, so a
caller can fetch or report exactly those names instead of splitting a
string (file names may contain the separator).

Returns 0 and fills `out` on success. `out->num_files == 0`, with
`out->files` null, means the last error on this thread was not a
missing-data-files failure; it is not itself an error. Returns `-1`
for a null `out`, `-5` on allocation failure, `-99` on a caught panic.

The list is thread-local and is cleared by the next call that records
an error on this thread, so read it immediately after the failing
call. **The caller owns `out` and must release it with
[`empyrean_missing_data_files_free`].***/
#[inline]
pub unsafe fn empyrean_missing_data_files(out: *mut EmpyreanMissingDataFiles) -> i32 {
    unsafe { lib().empyrean_missing_data_files(out) }
}
/** Free an [`EmpyreanMissingDataFiles`] populated by
[`empyrean_missing_data_files`]. Passing a null or zeroed struct is a
no-op; the struct is left zeroed so a double free is safe.*/
#[inline]
pub unsafe fn empyrean_missing_data_files_free(out: *mut EmpyreanMissingDataFiles) {
    unsafe { lib().empyrean_missing_data_files_free(out) }
}
/** Read one BPC file's Earth-orientation (ITRF93) coverage and check it
against a kernel role's mandate, without building a context.

Reuses the engine's own BPC reader and its per-kernel Earth-orientation
mandate: the same reader and the same requirement the three-Earth-kernel
mandate applies when a context loads, so a slot verified here and a
context built from the same files later agree by construction. It never
parses a BPC a second way.

`role` is one of the `EMPYREAN_EARTH_KERNEL_ROLE_*` constants. On success
the call writes `*out` and returns `0`; `out.satisfied` says whether the
file passed, and the window and required bounds name exactly what was
short. Returns `-1` for a null `path` / `out` or an unknown `role`, `-2`
when the file could not be read as a BPC, `-3` when the file carries no
Earth ITRF93 segments (`*out` is still written, with NaN bounds and
`satisfied == 0`), and `-99` on a caught panic. Call
`empyrean_last_error()` for the message on any non-zero return.*/
#[inline]
pub unsafe fn empyrean_earth_orientation_kernel_coverage(
    path: *const ::std::os::raw::c_char,
    role: i32,
    out: *mut EmpyreanEarthOrientationCoverage,
) -> i32 {
    unsafe { lib().empyrean_earth_orientation_kernel_coverage(path, role, out) }
}
/** Retrieve the position of the most recent failure on this thread.

The companion to `empyrean_last_error()`: that returns the prose,
this returns where in the caller's batch the prose applies. A batch
call fails as a whole, so without this the only way from "the call
failed" to "orbit 2317 failed" is to re-run the batch one orbit at a
time.

Returns 0 and fills `out` on success. An `out` with `orbit_id` null,
`has_orbit_index == 0` and `has_epoch == 0` means the last error on
this thread carried no position; it is not itself an error.

Returns `-1` for a null `out`, `-5` when the recorded `orbit_id`
contains an interior NUL and so cannot be handed back as a C string,
and `-99` on a caught panic. **On any non-zero return `out` is left
exactly as the caller passed it**; nothing was handed over, so do
not call [`empyrean_error_location_free`] unless this returned 0.

Nothing here is inferred from the message text. A field is filled
only when the boundary or the engine supplied that value directly, so
an absent field means "not known", never "not applicable".

The position is thread-local and is cleared by the next call that
records an error on this thread, so read it immediately after the
failing call. **The caller owns `out` and must release it with
[`empyrean_error_location_free`].***/
#[inline]
pub unsafe fn empyrean_error_location(out: *mut EmpyreanErrorLocation) -> i32 {
    unsafe { lib().empyrean_error_location(out) }
}
/** Free an [`EmpyreanErrorLocation`] populated by
[`empyrean_error_location`]. Passing a null or zeroed struct is a
no-op; the struct is left zeroed so a double free is safe.*/
#[inline]
pub unsafe fn empyrean_error_location_free(out: *mut EmpyreanErrorLocation) {
    unsafe { lib().empyrean_error_location_free(out) }
}
/** Retrieve the typed cause of the most recent observation-file refusal
on this thread.

The companion to `empyrean_last_error()`: `empyrean_read_ades`
returns the engine's category and the prose names the line; this
returns the line, the column, the offending value and which refusal it
was, as fields. Read it immediately after the failing call: the next
call that records an error clears it.

Returns 0 and fills `out`. `out->code == EMPYREAN_ADES_ERROR_NONE`
means the last error was not an observation-file refusal; it is not
itself an error. Returns `-1` for a null `out` and `-99` on a caught
panic; on a non-zero return `out` is left as the caller passed it.
**The caller owns the filled struct and releases it with
[`empyrean_ades_error_free`].***/
#[inline]
pub unsafe fn empyrean_last_ades_error(out: *mut EmpyreanAdesError) -> i32 {
    unsafe { lib().empyrean_last_ades_error(out) }
}
/** Free an [`EmpyreanAdesError`] filled by [`empyrean_last_ades_error`].
Null or a zeroed struct is a no-op; the struct is left zeroed so a
double free is safe.*/
#[inline]
pub unsafe fn empyrean_ades_error_free(out: *mut EmpyreanAdesError) {
    unsafe { lib().empyrean_ades_error_free(out) }
}
/** Free an `EmpyreanContext` previously returned by
`empyrean_context_from_data_dir`, `empyrean_context_from_data_dir_with`
or `empyrean_context_new_minimal`.

Passing null is a no-op.*/
#[inline]
pub unsafe fn empyrean_context_free(ctx: *mut EmpyreanContext) {
    unsafe { lib().empyrean_context_free(ctx) }
}
/** Return the platform XDG-compliant default data directory as a
heap-allocated, NUL-terminated UTF-8 string.

Mirrors the engine's `DataManager::new` resolution: honors
`EMPYREAN_DATA_DIR` first, then falls back to `dirs::data_dir()`,
`~/.local/share/empyrean/data/` on Linux, `~/Library/Application
Support/empyrean/data/` on macOS, `%APPDATA%\empyrean\data\` on
Windows. Cheap (no filesystem I/O).

Returns null on failure (non-UTF-8 path, NUL byte in path, panic).
Call `empyrean_last_error()` for details.

**The caller owns the returned pointer and must release it with
[`empyrean_string_free`].***/
#[inline]
pub unsafe fn empyrean_default_data_dir() -> *mut ::std::os::raw::c_char {
    unsafe { lib().empyrean_default_data_dir() }
}
/** Free a string returned by an empyrean C API function (e.g.,
[`empyrean_default_data_dir`], [`empyrean_version_string`]).

Passing null is a no-op. Passing any pointer not obtained from an
empyrean string-returning function is undefined behavior.*/
#[inline]
pub unsafe fn empyrean_string_free(s: *mut ::std::os::raw::c_char) {
    unsafe { lib().empyrean_string_free(s) }
}
/** Multi-line version report: `empyrean-core <ver>\nvilleneuve <ver>\n…`.

Mirrors [`empyrean_core::version_string`]. Useful for `--version`-style
output and for verifying the build provenance of a deployed cdylib.
Returns null on allocation failure (extremely unlikely; the strings
are short and `&'static` underneath); call `empyrean_last_error()` if
it does.

**The caller owns the returned pointer and must release it with
[`empyrean_string_free`].***/
#[inline]
pub unsafe fn empyrean_version_string() -> *mut ::std::os::raw::c_char {
    unsafe { lib().empyrean_version_string() }
}
/** Populate `out` with the per-crate versions of the empyrean stack.

Returns 0 on success, non-zero on failure (`empyrean_last_error()`
has the details). On failure `out` is left zero-initialized; no
allocation needs freeing.

**The caller owns the strings inside `out` and must release the
whole struct with [`empyrean_versions_free`] when done.***/
#[inline]
pub unsafe fn empyrean_versions(out: *mut EmpyreanVersions) -> i32 {
    unsafe { lib().empyrean_versions(out) }
}
/** Free the version strings inside `versions` (each was heap-allocated
by a previous successful [`empyrean_versions`] call). After this
returns, `versions` itself is zero-initialized, safe to drop on
the caller's stack.

Passing null is a no-op. Calling this twice on the same struct, or
passing a struct that wasn't populated by [`empyrean_versions`], is
undefined behavior.*/
#[inline]
pub unsafe fn empyrean_versions_free(versions: *mut EmpyreanVersions) {
    unsafe { lib().empyrean_versions_free(versions) }
}
/** Assemble a reusable force-model handle for `(force_model, frame)` from
`ctx`.

- `force_model`: tier code (0=Approximate, 1=Basic, 2=Standard).
- `frame`: output/integration frame code (0=ICRF, 1=EclipticJ2000, 2=ITRF93).
- `out`: receives the heap-allocated handle on success.

The encounter floor angle is no longer a construction argument: the engine
derives it from the integrator tolerance and freezes it into the key.

The handle snapshots `ctx`'s kernel manifest at construction so
[`empyrean_builtsystem_describe`] is self-contained. After you load any
additional kernel into `ctx`, rebuild the handle; a stale handle is
rejected loudly by every forward-model call, never silently reused.

Returns [`EMPYREAN_BUILTSYSTEM_OK`] on success; on error, `out` is left
untouched and `empyrean_last_error()` carries the message. The caller
owns the returned handle and must free it with
[`empyrean_builtsystem_free`].*/
#[inline]
pub unsafe fn empyrean_builtsystem_new(
    ctx: *const EmpyreanContext,
    force_model: i32,
    frame: i32,
    out: *mut *mut EmpyreanBuiltSystem,
) -> i32 {
    unsafe { lib().empyrean_builtsystem_new(ctx, force_model, frame, out) }
}
/** Assemble a handle keyed for the **orbit-determination** entry points.

Equivalent to [`empyrean_builtsystem_new`] with the frame and the
encounter-timescale divisor an OD fit runs under already filled in, so
the recipe cannot be got wrong. Only the force-model tier is yours:
`ODConfig` exposes no frame or divisor knob, and the fit derives both
from the engine defaults.

Use this, not [`empyrean_builtsystem_new`], for
[`empyrean_builtsystem_determine`] / `_evaluate` / `_refine`. A handle
built with `frame = 0` (ICRF), which every propagation example in this
header uses, is rejected on the OD path with
[`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`]: OD does not integrate in
ICRF, and the guard will not serve a fit under a frame the fit did not
ask for.

- `force_model`: tier code (0=Approximate, 1=Basic, 2=Standard). Must
  equal the `force_model` on the `EmpyreanODConfig` you pass to the OD
  call.
- `out`: receives the heap-allocated handle on success.

The handle it returns is an ordinary one; free it with
[`empyrean_builtsystem_free`], describe it with
[`empyrean_builtsystem_describe`], and use it for propagation too if a
matching config asks for the same frame.*/
#[inline]
pub unsafe fn empyrean_builtsystem_new_for_od(
    ctx: *const EmpyreanContext,
    force_model: i32,
    out: *mut *mut EmpyreanBuiltSystem,
) -> i32 {
    unsafe { lib().empyrean_builtsystem_new_for_od(ctx, force_model, out) }
}
/** Free a handle previously returned by [`empyrean_builtsystem_new`].
Passing null is a no-op.*/
#[inline]
pub unsafe fn empyrean_builtsystem_free(handle: *mut EmpyreanBuiltSystem) {
    unsafe { lib().empyrean_builtsystem_free(handle) }
}
/** Propagate `orbits` to `times` through the pre-built handle.

Signature parallels the one-shot
[`empyrean_propagate`](crate::propagate::empyrean_propagate) but takes
`(handle, ctx, ...)`. Before dispatch the identity guard runs: the handle
must have been built from `ctx`'s ephemeris data
([`EMPYREAN_BUILTSYSTEM_DATA_MISMATCH`]); the config must match the frozen
key ([`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`] /
`_FORCE_MODEL` / `_DIVISOR`); and the data must be unmutated since build
([`EMPYREAN_BUILTSYSTEM_STALE`]). On pass, the result is bit-identical to
the one-shot with the same config.

On success populates `result_out`; free it with
[`empyrean_propagation_result_free`](crate::propagate::empyrean_propagation_result_free).*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_builtsystem_propagate(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    times_ptr: *const f64,
    num_times: usize,
    config: *const EmpyreanPropagationConfig,
    result_out: *mut EmpyreanPropagationResult,
) -> i32 {
    unsafe {
        lib().empyrean_builtsystem_propagate(
            handle, ctx, orbits_ptr, num_orbits, times_ptr, num_times, config, result_out,
        )
    }
}
/** Generate predicted ephemeris for `orbits` and `observers` through the
pre-built handle.

Signature parallels the one-shot
[`empyrean_generate_ephemeris`](crate::ephemeris::empyrean_generate_ephemeris)
but takes `(handle, ctx, ...)`. Runs the same identity guard as
[`empyrean_builtsystem_propagate`] before dispatch; on pass the result is
bit-identical to the one-shot. Note the C-ABI ephemeris config carries no
divisor knob, so a handle frozen at a non-default divisor is rejected here
with [`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_ENCOUNTER_FLOOR`] rather than served under
the wrong dynamics; build the handle with the default divisor for
ephemeris reuse.

On success populates `result_out`; free it with
[`empyrean_ephemeris_result_free`](crate::ephemeris::empyrean_ephemeris_result_free).*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_builtsystem_generate_ephemeris(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    observers_ptr: *const EmpyreanObserver,
    num_observers: usize,
    config: *const EmpyreanEphemerisConfig,
    result_out: *mut EmpyreanEphemerisResult,
) -> i32 {
    unsafe {
        lib().empyrean_builtsystem_generate_ephemeris(
            handle,
            ctx,
            orbits_ptr,
            num_orbits,
            observers_ptr,
            num_observers,
            config,
            result_out,
        )
    }
}
/** Run the full orbit-determination pipeline over every object in
`observations`, reusing the pre-built handle for every fit in the
batch.

Signature parallels the one-shot
[`empyrean_determine`](crate::od::empyrean_determine) but takes
`(handle, ctx, ...)`, exactly as
[`empyrean_builtsystem_propagate`] relates to `empyrean_propagate`.
Every other argument keeps its name, position and meaning. Results are
bit-identical to the one-shot with the same config and a matching
handle; the handle only changes *when* the force model is assembled.

# The handle must be an OD handle

Build it with [`empyrean_builtsystem_new_for_od`]. OD does not
integrate in ICRF, so a handle built the way the propagation examples
build theirs is rejected here with
[`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`].

The identity guard runs before any fitting and **refuses** on a
mismatch: data identity ([`EMPYREAN_BUILTSYSTEM_DATA_MISMATCH`]),
frozen key ([`EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`] /
`_FORCE_MODEL` / `_DIVISOR`), staleness
([`EMPYREAN_BUILTSYSTEM_STALE`]). It never degrades to a per-solve
assembly: a caller who asked to amortize and silently is not is
precisely the failure this entry point exists to make impossible.

# `auto_force_model` is refused, not tolerated

`EmpyreanODConfig::auto_force_model` lets the fit re-pick its own
force-model tier part-way through, which no frozen handle can follow:
the engine would drop this handle mid-fit and reassemble per solve
while this call still returned `0`. Passing it with a handle therefore
fails with [`EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY`] and a message
naming the field. Set `auto_force_model = 0` and freeze the handle at
the tier you want, or drop the handle and call
[`empyrean_determine`](crate::od::empyrean_determine), which is free to
choose the tier.

# Return codes

The one-shot's codes, plus the guard codes above. On `0` and
[`EMPYREAN_DETERMINE_NONE_DELIVERED`](crate::od::EMPYREAN_DETERMINE_NONE_DELIVERED)
release `results_out` with
[`empyrean_determine_results_free`](crate::od::empyrean_determine_results_free).*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_builtsystem_determine(
    handle: *const EmpyreanBuiltSystem,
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
    unsafe {
        lib().empyrean_builtsystem_determine(
            handle,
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
    }
}
/** Evaluate residuals for a single orbit against observations, reusing
the pre-built handle.

Signature parallels the one-shot
[`empyrean_evaluate`](crate::od::empyrean_evaluate) with `handle`
prepended. Same identity guard, same code space, the same OD-handle
requirement and the same `auto_force_model` refusal as
[`empyrean_builtsystem_determine`]. Free `result_out` with
[`empyrean_evaluate_result_free`](crate::od::empyrean_evaluate_result_free).*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_builtsystem_evaluate(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanEvaluateResult,
) -> i32 {
    unsafe {
        lib().empyrean_builtsystem_evaluate(
            handle,
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }
}
/** Refine a single orbit estimate with new observations using a Bayesian
prior, reusing the pre-built handle.

Signature parallels the one-shot
[`empyrean_refine`](crate::od::empyrean_refine) with `handle`
prepended. Same identity guard, same code space, the same OD-handle
requirement and the same `auto_force_model` refusal as
[`empyrean_builtsystem_determine`]. This is
the measure-and-extend loop's entry point: build one handle, refine
many times through it. Free `result_out` with
[`empyrean_od_result_free`](crate::od::empyrean_od_result_free).*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_builtsystem_refine(
    handle: *const EmpyreanBuiltSystem,
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    unsafe {
        lib().empyrean_builtsystem_refine(
            handle,
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }
}
/** Populate `out` with a full reproducibility summary of the handle's frozen
force model and its captured kernel manifest.

Every field is populated from the system description and the manifest
snapshot; no field is left defaulted. Returns
[`EMPYREAN_BUILTSYSTEM_OK`] on success. The caller owns the heap arrays
inside `out` and must release them with
[`empyrean_builtsystem_description_free`].*/
#[inline]
pub unsafe fn empyrean_builtsystem_describe(
    handle: *const EmpyreanBuiltSystem,
    out: *mut EmpyreanSystemDescription,
) -> i32 {
    unsafe { lib().empyrean_builtsystem_describe(handle, out) }
}
/** Free the heap arrays inside a description populated by
[`empyrean_builtsystem_describe`] (the perturber-id array and the kernel
records with their C strings). After this returns `desc` is
zero-initialized, safe to drop on the caller's stack. Passing null is a
no-op.*/
#[inline]
pub unsafe fn empyrean_builtsystem_description_free(desc: *mut EmpyreanSystemDescription) {
    unsafe { lib().empyrean_builtsystem_description_free(desc) }
}
/** Fill `out` with the orbit-determination defaults of every channel.

Returns 0, or -1 (with the last error set) if `out` is null.

# Safety
`out` must be null or point to writable memory for one
`EmpyreanODConfig`.*/
#[inline]
pub unsafe fn empyrean_od_config_default(out: *mut EmpyreanODConfig) -> i32 {
    unsafe { lib().empyrean_od_config_default(out) }
}
/** Fill `out` with the propagation defaults of every channel: the standard
force model, the J2000 ecliptic frame, every event kind on, the engine's
own step choice and no diagnostic thresholds.

Returns 0, or -1 (with the last error set) if `out` is null.

# Safety
`out` must be null or point to writable memory for one
`EmpyreanPropagationConfig`.*/
#[inline]
pub unsafe fn empyrean_propagation_config_default(out: *mut EmpyreanPropagationConfig) -> i32 {
    unsafe { lib().empyrean_propagation_config_default(out) }
}
/** Fill `out` with the ephemeris defaults of every channel: the propagation
defaults without events (an ephemeris reads states, not events) and the
diagnostics on.

Returns 0, or -1 (with the last error set) if `out` is null.

# Safety
`out` must be null or point to writable memory for one
`EmpyreanEphemerisConfig`.*/
#[inline]
pub unsafe fn empyrean_ephemeris_config_default(out: *mut EmpyreanEphemerisConfig) -> i32 {
    unsafe { lib().empyrean_ephemeris_config_default(out) }
}
/** Fill `out` with the planning defaults of every channel: the standard force
model, every available core, and no observatory (the caller states the
survey's limits, which have no default).

Returns 0, or -1 (with the last error set) if `out` is null.

# Safety
`out` must be null or point to writable memory for one
`EmpyreanPlanningConfig`.*/
#[inline]
pub unsafe fn empyrean_planning_config_default(out: *mut EmpyreanPlanningConfig) -> i32 {
    unsafe { lib().empyrean_planning_config_default(out) }
}
/** Generate predicted ephemeris for orbits and observers.

Returns 0 on success, negative error code on failure. A refusal of the
call itself takes the engine's category: `-1` for a refused input (a
repeated orbit id, an empty time grid, a frame or a handle's key that does
not match), `-2` for data the context does not carry (a kernel), `-4` for
a flight that did not converge.
On success, `result_out` is populated with ephemeris entries:
`num_orbits * num_observers` rows, orbit-major, and within each orbit
in **observer-input order** (sensitivity rows follow the same order).
Each observer carries its own epoch, so positional pairing against
the input observers is safe within an orbit block.
The caller must free the result with `empyrean_ephemeris_result_free()`.*/
#[inline]
pub unsafe fn empyrean_generate_ephemeris(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    observers_ptr: *const EmpyreanObserver,
    num_observers: usize,
    config: *const EmpyreanEphemerisConfig,
    result_out: *mut EmpyreanEphemerisResult,
) -> i32 {
    unsafe {
        lib().empyrean_generate_ephemeris(
            ctx,
            orbits_ptr,
            num_orbits,
            observers_ptr,
            num_observers,
            config,
            result_out,
        )
    }
}
/** Free an ephemeris result previously returned by `empyrean_generate_ephemeris()`.*/
#[inline]
pub unsafe fn empyrean_ephemeris_result_free(result: *mut EmpyreanEphemerisResult) {
    unsafe { lib().empyrean_ephemeris_result_free(result) }
}
/** Run [`empyrean_core::impact::compute_impact_probabilities`] over a
caller-supplied set of [`UncertaintyMethod`] variants and return
the flattened IP records tagged by method.

Caller is responsible for freeing the result via
[`empyrean_compute_impact_probabilities_result_free`].

# Typed warnings
The engine's run of each method raises typed warnings, and the result
carries every one beside the records, as `empyrean_propagate` delivers
them: a withheld or conditioned covariance, a Monte Carlo run below its
ensemble floor, a destruction probability a moment method's uncertainty
states at an encounter. `warning_method_tags[i]` is the method that raised
`warnings[i]`. Orbit ids are the caller's.

# Returns
`0` on success, negative on failure (see [`crate::set_last_error`]).

# A failed orbit refuses the call
The engine carries one outcome per orbit, and an orbit it refuses or
cannot fly has no events, so its missing records would read as "no
impact risk". Every method's run is read before any record: when any
orbit of a run failed, the call returns no record, the message names
every failed orbit by the caller's `orbit_id` with the engine's reason,
and `empyrean_error_location` places the first of them. The code is the
failure's category: `-1` for a refused input (an orbit whose state sits
on a perturber's own ephemeris and declares a covariance the SPK
substitution cannot transport, a malformed declared joint), `-4` for a
flight that could not be carried through. An orbit that propagated and
met no encounter is not a failure: the call returns `0` with no record
for it, and that absence means no qualifying close approach.

# An orbit with no covariance refuses the call
An impact probability is the share of an orbit's uncertainty that meets
the body, so an orbit whose `has_covariance` is `0` has none, and its
absence of records would read as "no impact risk". A batch holding any
such orbit is refused before anything flies, under every method: code `-1`,
no record, a message naming every such orbit by the caller's `orbit_id`,
and `empyrean_error_location` placing the first of them.
`empyrean_compute_b_planes` answers for such an orbit with its nominal
close approach.

# An encounter without its record refuses the call
A close approach or an impact of any orbit that the run formed no record
for would read as "no close approach", so the call returns no record, the
message names every such encounter by the caller's `orbit_id`, body, epoch
and event, and `empyrean_error_location` places the first. Under Monte
Carlo an orbit whose declared covariance the engine refuses as the source
of its draws (a coordinate declared exactly known, say) has no member and
no record: the call refuses it first, naming every such orbit with the
engine's reason, even when the orbit meets no body. The code is the cause's
category: `-1` for a covariance the engine refused as an input or an impact
stated under a capture (`empyrean_propagate` delivers that one), `-4` when
the flight or the ensemble failed.

# Whole-call failures
A failure of the call itself takes its own category: `-1` for a refused
input (an empty or malformed request), `-2` for data the context does not
carry (a kernel), `-4` for a flight that did not converge.

# Tolerance
The call takes no integrator settings: it flies the engine's own tolerance,
`1e-9`, not the `1e-7` an unset `epsilon` means in `empyrean_propagate`.

# What `Auto` decided
For every method of the call that was `Auto`, the result carries the
decision of each input orbit (`auto_decisions`) and the basis of each
orbit's row (`auto_row_bases`), the same records `empyrean_propagate`
delivers, with the method tag of each (`auto_decision_method_tags`,
`auto_row_basis_method_tags`). Both arrays run method by method in the
order of `methods`, skipping methods that were not `Auto`, and within a
method in input order, one entry per input orbit: entry `k` belongs to
input orbit `k % num_orbits`. Where `Auto` states the destruction
probability, it is in these records and not among the warnings. All four
are null with length 0 when no method was `Auto`.

# Safety
All non-null pointer arguments must point to valid arrays of the
indicated length for the duration of the call. The output struct
is allocated by the caller; pointer fields inside it are allocated
here and owned by the result.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_compute_impact_probabilities(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    end_mjd_tdb: f64,
    methods_ptr: *const EmpyreanUncertaintyMethod,
    num_methods: usize,
    body_filter_naif: *const i32,
    num_body_filter: usize,
    result_out: *mut EmpyreanImpactProbabilitiesResult,
) -> i32 {
    unsafe {
        lib().empyrean_compute_impact_probabilities(
            ctx,
            orbits_ptr,
            num_orbits,
            end_mjd_tdb,
            methods_ptr,
            num_methods,
            body_filter_naif,
            num_body_filter,
            result_out,
        )
    }
}
/** Free the records array allocated by
[`empyrean_compute_impact_probabilities`]. After calling, the
struct's `records` is reset to null and `num_records` to 0.*/
#[inline]
pub unsafe fn empyrean_compute_impact_probabilities_result_free(
    result: *mut EmpyreanImpactProbabilitiesResult,
) {
    unsafe { lib().empyrean_compute_impact_probabilities_result_free(result) }
}
/** Run [`empyrean_core::impact::compute_b_planes`] over a caller-
supplied set of [`UncertaintyMethod`] variants and return the
flattened B-plane records tagged by method.

Caller is responsible for freeing the result via
[`empyrean_compute_b_planes_result_free`].

# Typed warnings
The engine's run of each method raises typed warnings, and the result
carries every one beside the records, as `empyrean_propagate` delivers
them: a withheld or conditioned covariance, a Monte Carlo run below its
ensemble floor, a destruction probability a moment method's uncertainty
states at an encounter. `warning_method_tags[i]` is the method that raised
`warnings[i]`. Orbit ids are the caller's.

# A failed orbit refuses the call
Exactly as [`empyrean_compute_impact_probabilities`]: a run with any
failed orbit returns no record, the message names every failed orbit
by the caller's `orbit_id` with the engine's reason, and the code is
`-1` for a refused input or `-4` for a flight that could not be carried
through. An orbit that propagated and met no close approach is not a
failure: it has no record, and that absence means no close approach.
An orbit with no covariance is not refused here: its record is the
nominal close approach, with the covariance fields NaN. A close approach
whose record withholds its B-plane refuses the call (the code is the
engine's refusal's category) rather than returning a row without a plane.
A periapsis or an impact the run formed no record for refuses it too, naming
every such encounter by the caller's `orbit_id`, body, epoch and event, with
`empyrean_error_location` placing the first; the code is `-1` where the
engine refused the orbit's declared covariance as an input, `-4` where the
flight or the ensemble failed.
A failure of the call itself takes its own category: `-1` for a refused
input, `-2` for data the context does not carry, `-4` for a flight that did
not converge.

# Tolerance
The call takes no integrator settings: it flies the engine's own tolerance,
`1e-9`, not the `1e-7` an unset `epsilon` means in `empyrean_propagate`.

# What `Auto` decided
As for [`empyrean_compute_impact_probabilities`]: `auto_decisions` and
`auto_row_bases`, with `auto_decision_method_tags` and
`auto_row_basis_method_tags`, in the same order.

# Safety
Same contract as
[`empyrean_compute_impact_probabilities`].*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_compute_b_planes(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    end_mjd_tdb: f64,
    methods_ptr: *const EmpyreanUncertaintyMethod,
    num_methods: usize,
    body_filter_naif: *const i32,
    num_body_filter: usize,
    result_out: *mut EmpyreanBPlanesResult,
) -> i32 {
    unsafe {
        lib().empyrean_compute_b_planes(
            ctx,
            orbits_ptr,
            num_orbits,
            end_mjd_tdb,
            methods_ptr,
            num_methods,
            body_filter_naif,
            num_body_filter,
            result_out,
        )
    }
}
/** Free the records array allocated by [`empyrean_compute_b_planes`].*/
#[inline]
pub unsafe fn empyrean_compute_b_planes_result_free(result: *mut EmpyreanBPlanesResult) {
    unsafe { lib().empyrean_compute_b_planes_result_free(result) }
}
/** Free a batch previously returned by an `empyrean_orbits_read_*`
function. Passing null is a no-op.*/
#[inline]
pub unsafe fn empyrean_orbits_batch_free(batch: *mut EmpyreanOrbitBatch) {
    unsafe { lib().empyrean_orbits_batch_free(batch) }
}
/** Read an orbits parquet file. Caller frees the result with
[`empyrean_orbits_batch_free`].*/
#[inline]
pub unsafe fn empyrean_orbits_read_parquet(
    path: *const ::std::os::raw::c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_read_parquet(path, out) }
}
/** Write an orbit batch to a parquet file.

A batch holding a joint whose kind is not linear is written as an orbit
record (see [`empyrean_orbits_write_csv`]); the file carries a metadata key
that [`empyrean_orbits_read_parquet`] reads it back by.*/
#[inline]
pub unsafe fn empyrean_orbits_write_parquet(
    path: *const ::std::os::raw::c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_write_parquet(path, batch) }
}
/** Read an orbits JSON file (array of orbit-row objects). Caller frees
with [`empyrean_orbits_batch_free`].*/
#[inline]
pub unsafe fn empyrean_orbits_read_json(
    path: *const ::std::os::raw::c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_read_json(path, out) }
}
/** Write an orbit batch to JSON.

This is **not** the engine's orbit schema; it is this crate's own
flat row shape (`OrbitRow`). It carries the state, the full packed
joint covariance, and the Marsden coefficients with their g(r)
exponents.

0.11.0: the covariance is the **full packed joint** at every width,
the same value parquet stores, in the same `cov_*` field names (the
packed lower triangle `cov_tri` plus the scalar tags). A joint carrying
solved-parameter axes is written, not refused; the flat 6×6 is the
joint's leading block, derived on read, never stored twice. (CSV still
refuses a wider-than-state joint by name; see
[`empyrean_orbits_write_csv`].)

The row carries what the parquet row carries of the orbit: the state, the
whole joint, the Marsden coefficients with their g(r) exponents, the non-grav
delay, the SRP slot, the photometric block with its covariance, and the
joint's expansion index in the engine's `cov_nonlin_*` / `cov_expansion_*`
columns. A value the orbit does not carry is absent from the row and reads
back as not carried; a file written before any of these fields reads as an
orbit that carries none. The non-grav model's name is not written: the
exponents are its definition.*/
#[inline]
pub unsafe fn empyrean_orbits_write_json(
    path: *const ::std::os::raw::c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_write_json(path, batch) }
}
/** Read an orbits CSV file.

Uses the engine's own CSV reader, so the file is the same schema the
parquet path round-trips, covariance included. The
`_with_non_grav` reader is the one used: the plain reader drops the
Marsden A1/A2/A3 block, and an orbit that loses its non-gravitational
parameters on a round trip is silently a different orbit.*/
#[inline]
pub unsafe fn empyrean_orbits_read_csv(
    path: *const ::std::os::raw::c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_read_csv(path, out) }
}
/** Write an orbit batch to CSV.

Routed through the engine's writer, the same orbit batch the
parquet path writes, so CSV carries the full column set (state,
covariance as the packed joint, non-grav including `dt`, photometry,
SRP) rather than a flattened projection of it. A batch whose joint is
wider than the state-only row schema can express is refused by name
before the file is created rather than written short.

A batch holding a joint whose kind is not linear (a propagated second
order, sigma-point, Monte Carlo or mixture result) is written as an orbit
record instead: the state, the model values and the whole packed joint
with its kind, width, axes and every tag, read back with the same bits by
[`empyrean_orbits_read_csv`]. Using such a joint as an input prior is
refused by the engine, by name, where it is used.*/
#[inline]
pub unsafe fn empyrean_orbits_write_csv(
    path: *const ::std::os::raw::c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_orbits_write_csv(path, batch) }
}
/** Write ephemeris entries to parquet using the villeneuve schema.*/
#[inline]
pub unsafe fn empyrean_ephemeris_write_parquet(
    path: *const ::std::os::raw::c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    unsafe { lib().empyrean_ephemeris_write_parquet(path, entries_ptr, num_entries) }
}
/** Write ephemeris entries to JSON.*/
#[inline]
pub unsafe fn empyrean_ephemeris_write_json(
    path: *const ::std::os::raw::c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    unsafe { lib().empyrean_ephemeris_write_json(path, entries_ptr, num_entries) }
}
/** Write ephemeris entries to CSV.*/
#[inline]
pub unsafe fn empyrean_ephemeris_write_csv(
    path: *const ::std::os::raw::c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    unsafe { lib().empyrean_ephemeris_write_csv(path, entries_ptr, num_entries) }
}
/** Write events to parquet.*/
#[inline]
pub unsafe fn empyrean_events_write_parquet(
    path: *const ::std::os::raw::c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    unsafe { lib().empyrean_events_write_parquet(path, events_ptr, num_events) }
}
/** Write events to JSON.*/
#[inline]
pub unsafe fn empyrean_events_write_json(
    path: *const ::std::os::raw::c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    unsafe { lib().empyrean_events_write_json(path, events_ptr, num_events) }
}
/** Write events to CSV.*/
#[inline]
pub unsafe fn empyrean_events_write_csv(
    path: *const ::std::os::raw::c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    unsafe { lib().empyrean_events_write_csv(path, events_ptr, num_events) }
}
/** Write OD residuals to parquet.*/
#[inline]
pub unsafe fn empyrean_residuals_write_parquet(
    path: *const ::std::os::raw::c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    unsafe { lib().empyrean_residuals_write_parquet(path, obs_ptr, num_obs) }
}
/** Write OD residuals to JSON.*/
#[inline]
pub unsafe fn empyrean_residuals_write_json(
    path: *const ::std::os::raw::c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    unsafe { lib().empyrean_residuals_write_json(path, obs_ptr, num_obs) }
}
/** Write OD residuals to CSV.*/
#[inline]
pub unsafe fn empyrean_residuals_write_csv(
    path: *const ::std::os::raw::c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    unsafe { lib().empyrean_residuals_write_csv(path, obs_ptr, num_obs) }
}
/** Write the per-object fit summary to parquet.*/
#[inline]
pub unsafe fn empyrean_fit_summary_write_parquet(
    path: *const ::std::os::raw::c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    unsafe { lib().empyrean_fit_summary_write_parquet(path, summaries_ptr, num_summaries) }
}
/** Write the per-object fit summary to JSON.*/
#[inline]
pub unsafe fn empyrean_fit_summary_write_json(
    path: *const ::std::os::raw::c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    unsafe { lib().empyrean_fit_summary_write_json(path, summaries_ptr, num_summaries) }
}
/** Write the per-object fit summary to CSV.*/
#[inline]
pub unsafe fn empyrean_fit_summary_write_csv(
    path: *const ::std::os::raw::c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    unsafe { lib().empyrean_fit_summary_write_csv(path, summaries_ptr, num_summaries) }
}
/** Write the nuisance covariance of the fits to parquet.*/
#[inline]
pub unsafe fn empyrean_nuisance_covariance_write_parquet(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_nuisance_covariance_write_parquet(path, rows_ptr, num_rows) }
}
/** Write the nuisance covariance of the fits to JSON.*/
#[inline]
pub unsafe fn empyrean_nuisance_covariance_write_json(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_nuisance_covariance_write_json(path, rows_ptr, num_rows) }
}
/** Write the nuisance covariance of the fits to CSV (the two list columns
as JSON arrays).*/
#[inline]
pub unsafe fn empyrean_nuisance_covariance_write_csv(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_nuisance_covariance_write_csv(path, rows_ptr, num_rows) }
}
/** Write the TT minus UT1 window offsets of the fits to parquet.*/
#[inline]
pub unsafe fn empyrean_tt_minus_ut1_offsets_write_parquet(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_tt_minus_ut1_offsets_write_parquet(path, rows_ptr, num_rows) }
}
/** Write the TT minus UT1 window offsets of the fits to JSON.*/
#[inline]
pub unsafe fn empyrean_tt_minus_ut1_offsets_write_json(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_tt_minus_ut1_offsets_write_json(path, rows_ptr, num_rows) }
}
/** Write the TT minus UT1 window offsets of the fits to CSV.*/
#[inline]
pub unsafe fn empyrean_tt_minus_ut1_offsets_write_csv(
    path: *const ::std::os::raw::c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    unsafe { lib().empyrean_tt_minus_ut1_offsets_write_csv(path, rows_ptr, num_rows) }
}
/** The typed refusal of the most recent `empyrean_split_gaussian` call on
this thread: its kind, and `k` and `max` for a `k` above the library.

Cleared at the start of every `empyrean_split_gaussian` call, so a read
after a call that succeeded reports `EMPYREAN_SPLIT_ERROR_NONE`. The call
itself returns `-1` for a refusal, with the engine's message on
`empyrean_last_error()`. Returns 0, or `-1` for a null `out`.*/
#[inline]
pub unsafe fn empyrean_split_gaussian_error(out: *mut EmpyreanSplitError) -> i32 {
    unsafe { lib().empyrean_split_gaussian_error(out) }
}
/** Find the dominant eigenvalue and eigenvector of a 6x6 symmetric matrix.

Returns 0 on success. `eigenvalue_out` receives the eigenvalue,
`eigenvector_out` receives the 6-element eigenvector.*/
#[inline]
pub unsafe fn empyrean_eigenvector_max_6x6(
    matrix: *const [[f64; 6usize]; 6usize],
    eigenvalue_out: *mut f64,
    eigenvector_out: *mut [f64; 6usize],
) -> i32 {
    unsafe { lib().empyrean_eigenvector_max_6x6(matrix, eigenvalue_out, eigenvector_out) }
}
/** Split a 6D Gaussian into K weighted components along the dominant
eigenvector of the covariance.

`weights_out`, `means_out`, `covariances_out` must point to arrays
of size K, K×6, and K×6×6 respectively. Returns 0 on success; `-1` for a
null pointer and for a refusal of the input, which
`empyrean_split_gaussian_error` names (a `k` of zero or above the library,
a non-finite input, a covariance with no usable variance along the split
direction).*/
#[inline]
pub unsafe fn empyrean_split_gaussian(
    mean: *const [f64; 6usize],
    covariance: *const [[f64; 6usize]; 6usize],
    k: usize,
    weights_out: *mut f64,
    means_out: *mut [f64; 6usize],
    covariances_out: *mut [[f64; 6usize]; 6usize],
) -> i32 {
    unsafe {
        lib().empyrean_split_gaussian(mean, covariance, k, weights_out, means_out, covariances_out)
    }
}
/** Compute observer states for given observatory codes and epochs, in a
caller-chosen `(frame, origin)` basis.

The result is the Cartesian product `obs_codes × epochs`, **code-major**:
all epochs for `obs_codes[0]`, then all epochs for `obs_codes[1]`, so
`observers[i * num_epochs + j]` is `(obs_codes[i], epochs[j])`.

# Choosing a basis

`frame = 0` (ICRF) with `origin = 0` (solar-system barycenter) is the
**construction basis**, the one every consumer of an observer state
requires, and the one to pass when the observers are headed for
`empyrean_generate_ephemeris`,
`empyrean_builtsystem_generate_ephemeris`, or orbit determination.
Requesting it takes no transform at all: the observers come back
exactly as constructed, bit for bit. Any other basis rotates and/or
translates them, which is what a consumer plotting observer geometry
wants (e.g. heliocentric ecliptic site positions via
`frame = 1`, `origin = 10`).

Each returned row carries the basis it is expressed in
([`EmpyreanObserver::frame`] / [`EmpyreanObserver::origin`]), so a
row is never ambiguous about which basis produced it.

# Returns

`0` on success; `result_out` is populated and the caller must free it
with `empyrean_observer_result_free()`.

Every rejection aborts the whole call; there is no partial output and
no silently untransformed entry. The failure codes are split by
**remedy**, not flattened, because a channel that collapses them tells
an operator to fix their input when the fix is on disk:

- `-1`: retry with different arguments: an observatory code is not in
  the registry; `frame` is one an observer cannot be rotated into
  (anything outside ICRF ↔ EclipticJ2000); `origin` names an MPC site
  rather than an SPK body; a null pointer or non-UTF-8 code.
- `-2`: load or fetch data, the arguments are fine: the code names a
  space telescope whose SPK is not loaded; `origin` has no SPK
  coverage at a requested epoch; an epoch falls outside the loaded
  BPC's window, or this context carries no BPC / no observatory
  registry at all.
- `-5`: allocation failure. `-99`: a panic was caught at the boundary.

Call `empyrean_last_error()` for the message in every failing case.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_get_observers(
    ctx: *const EmpyreanContext,
    obs_codes: *const *const ::std::os::raw::c_char,
    num_codes: usize,
    epochs_mjd_tdb: *const f64,
    num_epochs: usize,
    frame: i32,
    origin: i32,
    result_out: *mut EmpyreanObserverResult,
) -> i32 {
    unsafe {
        lib().empyrean_get_observers(
            ctx,
            obs_codes,
            num_codes,
            epochs_mjd_tdb,
            num_epochs,
            frame,
            origin,
            result_out,
        )
    }
}
/** Compute observer states at epochs stated in a named time scale, in a
caller-chosen `(frame, origin)` basis.

As `empyrean_get_observers`, except that each epoch carries its scale:
`epoch_scales[j]` is an observer-stamp code, NOT an `EmpyreanTimeScale`
value (that coding is UTC = 0, TDB = 1, UT = 2; a TDB epoch passed as `1`
would be read here as UTC, with no error). It is one of
`EMPYREAN_OBSERVER_STAMP_NONE` (0, the
epoch is an MJD TDB, no stamp is kept), `EMPYREAN_OBSERVER_STAMP_UTC`
(1, an MJD UTC at or after 1960-01-01) or `EMPYREAN_OBSERVER_STAMP_UT`
(2, an MJD UT before 1960-01-01). A null `epoch_scales` means every
epoch is TDB, which makes this call the same as `empyrean_get_observers`.

A stamp is converted to TDB once by the engine; the row keeps the stamp
as stated (`stamp_scale`, `stamp_mjd`) beside the TDB instant
(`epoch_mjd_tdb`), and the Earth's rotation reads a UT stamp as UT1. A
scale code outside 0..=2, a non-finite stamp, a UTC stamp before 1960 and
a UT stamp at or after it are refused by name (`-1`); every other code is
as `empyrean_get_observers`.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_get_observers_at(
    ctx: *const EmpyreanContext,
    obs_codes: *const *const ::std::os::raw::c_char,
    num_codes: usize,
    epochs_mjd: *const f64,
    epoch_scales: *const i32,
    num_epochs: usize,
    frame: i32,
    origin: i32,
    result_out: *mut EmpyreanObserverResult,
) -> i32 {
    unsafe {
        lib().empyrean_get_observers_at(
            ctx,
            obs_codes,
            num_codes,
            epochs_mjd,
            epoch_scales,
            num_epochs,
            frame,
            origin,
            result_out,
        )
    }
}
/** Free an observer result previously returned by `empyrean_get_observers()`.

Passing a zeroed/null result is a no-op.*/
#[inline]
pub unsafe fn empyrean_observer_result_free(result: *mut EmpyreanObserverResult) {
    unsafe { lib().empyrean_observer_result_free(result) }
}
/** Runtime accessor for [`EMPYREAN_ABI_VERSION`]: lets a dynamically
linked consumer confirm the loaded library's frozen-shape contract
matches what it compiled against.*/
#[inline]
pub unsafe fn empyrean_abi_version() -> u32 {
    unsafe { lib().empyrean_abi_version() }
}
/** Read ADES PSV / MPC80 data from a string and pack into the C array.

`path_or_content` is a null-terminated UTF-8 string with the ADES
content directly (not a file path).

Returns 0 on success, `-1` for a null pointer or content that is not valid
UTF-8 and for a record the reader refuses (an unknown header column, a data
record before any header, a deprecated mark other than `X`, an unparsable
field, a radar record with both or neither of delay and Doppler): the
remedy is a different file, and `empyrean_last_error()` names the line and
the refusal. Before 0.12.0 a refused record was `-2`. After a refusal,
`empyrean_last_ades_error()` returns the line, the column, the value and
which refusal it was as fields.*/
#[inline]
pub unsafe fn empyrean_read_ades(
    content: *const ::std::os::raw::c_char,
    observations_out: *mut *mut EmpyreanObservation,
    num_observations_out: *mut usize,
    radar_out: *mut *mut EmpyreanRadarObservation,
    num_radar_out: *mut usize,
) -> i32 {
    unsafe {
        lib().empyrean_read_ades(
            content,
            observations_out,
            num_observations_out,
            radar_out,
            num_radar_out,
        )
    }
}
/** Free an observation array previously returned by `empyrean_read_ades()`.
Copy a caller-owned array of [`EmpyreanObservation`] into a fresh
allocation that matches the layout produced by
[`empyrean_read_ades`].

The strings on the input observations (`perm_id` / `prov_id` /
`obs_time`) are duplicated into freshly-allocated `CString`s so the
returned array owns its own memory independent of the input.

On success populates `*out_ptr` with the new array and `*out_num`
with its length, both freeable with [`empyrean_observations_free`].

Returns 0 on success; negative error code on failure.*/
#[inline]
pub unsafe fn empyrean_observations_from_array(
    input: *const EmpyreanObservation,
    num: usize,
    out_ptr: *mut *mut EmpyreanObservation,
    out_num: *mut usize,
) -> i32 {
    unsafe { lib().empyrean_observations_from_array(input, num, out_ptr, out_num) }
}
#[inline]
pub unsafe fn empyrean_observations_free(observations: *mut EmpyreanObservation, num: usize) {
    unsafe { lib().empyrean_observations_free(observations, num) }
}
/** Copy a caller-owned array of [`EmpyreanRadarObservation`] into a fresh
allocation matching the layout produced by [`empyrean_read_ades`].

The nullable `*mut c_char` fields (`perm_id` / `prov_id` / `trk_sub` /
`obs_time` / `remarks`) are duplicated into freshly-allocated
`CString`s so the returned array owns its own memory independent of the
input. All scalar fields (including the ADES-native delay/Doppler
values) are copied verbatim: no unit conversion, nothing zeroed.

On success populates `*out_ptr` with the new array and `*out_num` with
its length, both freeable with [`empyrean_radar_observations_free`].

Returns 0 on success; negative error code on failure.*/
#[inline]
pub unsafe fn empyrean_radar_observations_from_array(
    input: *const EmpyreanRadarObservation,
    num: usize,
    out_ptr: *mut *mut EmpyreanRadarObservation,
    out_num: *mut usize,
) -> i32 {
    unsafe { lib().empyrean_radar_observations_from_array(input, num, out_ptr, out_num) }
}
/** Free a radar observation array previously returned by
[`empyrean_read_ades`] or [`empyrean_radar_observations_from_array`].*/
#[inline]
pub unsafe fn empyrean_radar_observations_free(
    observations: *mut EmpyreanRadarObservation,
    num: usize,
) {
    unsafe { lib().empyrean_radar_observations_free(observations, num) }
}
/** Run the full orbit determination pipeline over every object in
`observations`.

The observations are grouped by ADES object identifier (permID /
provID / trkSub) and each group is fitted independently, so one call
determines a whole batch. `results_out` receives one
[`EmpyreanODObjectResult`] per group, ordered by `object_id`.

When `num_initial_orbits > 0`, the supplied orbits are used as DC
seeds (one per ADES object_id encountered in `observations`,
matched by orbit index). Pass `null, 0` to let the IOD pipeline
produce its own seeds. A seed that matches no group is reported in
[`EmpyreanDetermineResults::unmatched_orbit_ids`], never dropped.

# Return codes

- `0`: the batch ran and **at least one** object delivered a fit.
  Individual failures do not abort the batch; check each slot's
  `delivered` flag. `results_out` is populated.
- [`EMPYREAN_DETERMINE_NONE_DELIVERED`] (`-4`): the batch ran but
  every object failed. `results_out` IS populated with the per-object
  errors and must still be freed.
- `-1`: null pointer or malformed input; nothing is written.
- `-3`: a batch-level failure (an unparseable weighting config, an
  observation row with no identifier at all) aborted the run before
  any object was fitted; nothing is written.

A single-object input is not a special case: it produces a
one-row table.

# Ownership

On `0` and `-4`, release `results_out` with
[`empyrean_determine_results_free`]. On `-1` / `-3` there is nothing
to free.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_determine(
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
    unsafe {
        lib().empyrean_determine(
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
    }
}
/** Free a batch result table previously written by
`empyrean_determine()`.

Releases every per-object slot (including the fits inside the
delivered ones), the per-object identifier / error strings, and the
unmatched-seed list. Safe to call on a table returned with
[`EMPYREAN_DETERMINE_NONE_DELIVERED`], and idempotent: the table is
left empty.*/
#[inline]
pub unsafe fn empyrean_determine_results_free(results: *mut EmpyreanDetermineResults) {
    unsafe { lib().empyrean_determine_results_free(results) }
}
/** Free an OD result previously returned by `empyrean_refine()`.

Batch `empyrean_determine()` results are released with
[`empyrean_determine_results_free`] instead.*/
#[inline]
pub unsafe fn empyrean_od_result_free(result: *mut EmpyreanODResult) {
    unsafe { lib().empyrean_od_result_free(result) }
}
/** Evaluate residuals for a single orbit against observations.

# A supplied joint covariance changes nothing here

Evaluation measures how well a FIXED orbit predicts observations; it
forms no prior and performs no estimation, so an orbit carrying a
state↔Marsden border or a wide carrier scores exactly as the same
orbit without one. Nothing is dropped: there is simply nothing for
the joint to affect, and this result type carries no orbit to echo
one back on. The nine other orbit-reading entry points consume it.

# Radar rows

`radar` and `num_radar` carry the radar (delay and Doppler) rows of the
orbit's own object, fitted or scored with the optical rows exactly as
`empyrean_determine` takes them. `null` with `0` is none; `null` with a
count is refused, as are radar rows with no optical row and a radar row
whose object is not the orbit's `object_id` (an orbit that names none takes
the rows as given). Every radar result reaches the caller: the rows carry
residual, influence, test and minimal detectable bias, and the summary,
the warnings and the acceptability numbers are joint over both families.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_evaluate(
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanEvaluateResult,
) -> i32 {
    unsafe {
        lib().empyrean_evaluate(
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }
}
/** Free an evaluate result previously returned by `empyrean_evaluate()`.*/
#[inline]
pub unsafe fn empyrean_evaluate_result_free(result: *mut EmpyreanEvaluateResult) {
    unsafe { lib().empyrean_evaluate_result_free(result) }
}
/** Refine a single orbit estimate with new observations using a
Bayesian prior.

# Radar rows

`radar` and `num_radar` carry the radar (delay and Doppler) rows of the
orbit's own object, fitted or scored with the optical rows exactly as
`empyrean_determine` takes them. `null` with `0` is none; `null` with a
count is refused, as are radar rows with no optical row and a radar row
whose object is not the orbit's `object_id` (an orbit that names none takes
the rows as given). Every radar result reaches the caller: the rows carry
residual, influence, test and minimal detectable bias, and the summary,
the warnings and the acceptability numbers are joint over both families.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_refine(
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    unsafe {
        lib().empyrean_refine(
            ctx,
            orbit,
            observations,
            num_observations,
            radar,
            num_radar,
            config,
            result_out,
        )
    }
}
/** Evaluate an observation plan: how much each candidate observation would
tighten the prior orbit covariance.

`orbit` must carry a covariance (e.g. a `determine` result), in any
representation, frame and origin: the planner restates it as Cartesian
about the Solar System barycentre, in its own frame, with the engine's orbit
transform that `empyrean_transform_orbits` runs, the joint covariance
included, and delivers any warning that transform raised with the plan's.
`planned` is an array of `num_planned` candidate observations. `orbit_id`
may be null (defaults to `"orbit_0"`). On success populates `*result_out`
(caller-allocated); free with [`empyrean_plan_result_free`].

Returns 0 on success; -1 for a null/invalid argument or a refusal of the
caller's own input (an empty plan, a prior without a covariance or with a
singular one, a custom station's code, a radar spec, the uncertainty
method's settings); -2 when the context lacks data the plan needs (an
observer epoch the loaded kernels do not reach); the engine's own category
for any other planning failure (an infeasible candidate, an
ephemeris-generation error); -99 on an internal panic. Before 0.12.0 every
planning failure was -3. The error message is retrievable via
`empyrean_last_error()`.*/
#[inline]
pub unsafe fn empyrean_evaluate_plan(
    ctx: *const EmpyreanContext,
    orbit: *const EmpyreanOrbit,
    orbit_id: *const ::std::os::raw::c_char,
    planned: *const EmpyreanPlannedObservation,
    num_planned: usize,
    config: *const EmpyreanPlanningConfig,
    result_out: *mut EmpyreanPlanResult,
) -> i32 {
    unsafe {
        lib().empyrean_evaluate_plan(
            ctx,
            orbit,
            orbit_id,
            planned,
            num_planned,
            config,
            result_out,
        )
    }
}
/** Free the heap allocations inside a plan result populated by
[`empyrean_evaluate_plan`]. Does not free the caller-allocated struct.*/
#[inline]
pub unsafe fn empyrean_plan_result_free(result: *mut EmpyreanPlanResult) {
    unsafe { lib().empyrean_plan_result_free(result) }
}
/** Survey the observability of one or more orbits over a time window from a
set of observatories: the per-epoch gates, the observable windows, and
the local-night product (twilight epochs, local solar midnight, observable
intervals, and the anchors with their Moon-aware circumstances).

`orbits` is an array of `n_orbits` orbits (each carrying its own id; a null
or empty id becomes `"orbit_{i}"`). `start` / `end` are MJD TDB and
`step_days` the survey grid step. `config.observatories` carries the
per-site gates and the night-product twilight thresholds. On success
populates `*out` (caller-allocated) with one result per input orbit, in
input order; free with [`empyrean_visibility_result_free`].

Returns 0 on success (per-orbit failures ride each result's `error_code`
/ `error_message`, NOT the call status), -1 for a null/invalid argument,
-3 if the survey setup fails, -99 on an internal panic. The error message
is retrievable via `empyrean_last_error()`.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_compute_visibility(
    ctx: *const EmpyreanContext,
    orbits: *const EmpyreanOrbit,
    n_orbits: usize,
    start: f64,
    end: f64,
    step_days: f64,
    config: *const EmpyreanPlanningConfig,
    out: *mut EmpyreanVisibilityBatch,
) -> i32 {
    unsafe {
        lib().empyrean_compute_visibility(ctx, orbits, n_orbits, start, end, step_days, config, out)
    }
}
/** Free the heap allocations inside a visibility batch populated by
[`empyrean_compute_visibility`]. Does not free the caller-allocated
`EmpyreanVisibilityBatch` struct itself.*/
#[inline]
pub unsafe fn empyrean_visibility_result_free(result: *mut EmpyreanVisibilityBatch) {
    unsafe { lib().empyrean_visibility_result_free(result) }
}
/** Propagate orbits to the requested target times.

Returns 0 on success, negative error code on failure. A refusal of the
call itself takes the engine's category: `-1` for a refused input (a
repeated orbit id, an empty time grid, a frame or a handle's key that does
not match), `-2` for data the context does not carry (a kernel), `-4` for
a flight that did not converge. (A failed orbit does not fail the call: see
`EmpyreanPropagationResult::outcomes`.)
On success, `result_out` is populated with the propagated states.
The caller must free the result with `empyrean_propagation_result_free()`.

States are flat in orbit-major order; within each orbit, rows are in
**ascending epoch order, always** (engine guarantee since villeneuve
v1.18.0), regardless of request order. Positional pairing against an
ascending, duplicate-free request grid is exact; for any other
request shape, join on `epoch_mjd_tdb`.*/
#[inline]
pub unsafe fn empyrean_propagate(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    times_ptr: *const f64,
    num_times: usize,
    config: *const EmpyreanPropagationConfig,
    result_out: *mut EmpyreanPropagationResult,
) -> i32 {
    unsafe {
        lib().empyrean_propagate(
            ctx, orbits_ptr, num_orbits, times_ptr, num_times, config, result_out,
        )
    }
}
/** Free a propagation result previously returned by `empyrean_propagate()`.*/
#[inline]
pub unsafe fn empyrean_propagation_result_free(result: *mut EmpyreanPropagationResult) {
    unsafe { lib().empyrean_propagation_result_free(result) }
}
/** Resolved-kind tagged covariance at every output epoch for one orbit,
Cartesian basis. On success `out_series` owns the array; free with
[`empyrean_tagged_covariance_series_free`]. On error `out_series` is
left null and the detail is on `empyrean_last_error()`.

# An orbit the propagation failed

An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
carries its id, its index and the engine's own reason, and the error
location its id and index), and the return code is the failure's core
category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
`outcomes[orbit_index].status` first to tell the two apart.

# Safety
`result` must be a valid pointer returned by `empyrean_propagate`;
`out_series` must be a valid pointer to write the result into.*/
#[inline]
pub unsafe fn empyrean_propagation_covariance_series_cartesian(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    out_series: *mut *mut EmpyreanTaggedCovarianceSeries,
) -> i32 {
    unsafe {
        lib().empyrean_propagation_covariance_series_cartesian(result, orbit_index, out_series)
    }
}
/** The full WIDE joint (the state block together with the state↔parameter
border and carrier) at a single `(orbit_index, epoch_index)`, as one
packed joint.

# Why this is a separate call

The inline `orbit_cov` on each [`EmpyreanPropagatedState`] is the
STATE-ONLY resolved covariance; the wide off-diagonal blocks ride the
covariance series instead. This accessor hands back the wide joint for a
single epoch so a caller need not walk the whole series.

# Absence is reported, never fabricated

The wide joint lives on the covariance series, which is a SUBSEQUENCE of
the output epochs (a sigma row the cloud was short at, or a withheld
orbit, carries none). The requested epoch is matched in the series by
value; an epoch the series does not carry is refused BY NAME, never
returned as an empty joint.

# Ownership

On success `out` owns the joint's heap triangle; release it with
[`empyrean_orbit_covariance_free`]. On any non-zero return `out` is
untouched and there is nothing to free.

# Returns

The same `EMPYREAN_TAGGED_COV_*` codes as the covariance-series
accessors, so a caller branches on one set.

# An orbit the propagation failed

An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
carries its id, its index and the engine's own reason, and the error
location its id and index), and the return code is the failure's core
category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
`outcomes[orbit_index].status` first to tell the two apart.

# Safety
`result` and `out` must be valid pointers; `result` from
`empyrean_propagate`.*/
#[inline]
pub unsafe fn empyrean_propagation_joint_at(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    epoch_index: usize,
    out: *mut EmpyreanPackedJoint,
) -> i32 {
    unsafe { lib().empyrean_propagation_joint_at(result, orbit_index, epoch_index, out) }
}
/** Release the heap triangle owned by an
[`EmpyreanPackedJoint`](crate::joint::EmpyreanPackedJoint) written by
[`empyrean_propagation_joint_at`].

Idempotent: the pointer is nulled and the length zeroed, and a null
argument is a no-op. Do **not** call it on the `orbit_cov` of an OD
result or a propagated state: those are owned by their parent and
released by the parent's own free function.

# Safety
`cov` must be null or a joint written by
[`empyrean_propagation_joint_at`] and not already freed.*/
#[inline]
pub unsafe fn empyrean_orbit_covariance_free(cov: *mut EmpyreanPackedJoint) {
    unsafe { lib().empyrean_orbit_covariance_free(cov) }
}
/** Resolved-kind tagged covariance at a single `(orbit_index,
epoch_index)`, Cartesian basis (the gm-free point query). `out` is
written on success.

The covariance is the engine's own for that row, the one the propagated
state publishes and `empyrean_propagation_joint_at` returns, with the
expansion index the engine attached to it. A row the engine holds none for
is refused (`EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING`, with the
engine's reason in the last error where it names one) and never rebuilt from
the sensitivity chain. Free `out->joint` with
`empyrean_orbit_covariance_free`.

# An orbit the propagation failed

An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
carries its id, its index and the engine's own reason, and the error
location its id and index), and the return code is the failure's core
category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
`outcomes[orbit_index].status` first to tell the two apart.

# Safety
`result` and `out` must be valid pointers; `result` from `empyrean_propagate`.*/
#[inline]
pub unsafe fn empyrean_propagation_covariance_at_cartesian(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    epoch_index: usize,
    out: *mut EmpyreanTaggedCovariance,
) -> i32 {
    unsafe {
        lib().empyrean_propagation_covariance_at_cartesian(result, orbit_index, epoch_index, out)
    }
}
/** Free a series returned by
[`empyrean_propagation_covariance_series_cartesian`].

# Safety
`series` must be null or a pointer returned by that accessor, freed once.*/
#[inline]
pub unsafe fn empyrean_tagged_covariance_series_free(series: *mut EmpyreanTaggedCovarianceSeries) {
    unsafe { lib().empyrean_tagged_covariance_series_free(series) }
}
/** Query the JPL Small-Body Database for one or more orbits.

`object_ids` is an array of `num_object_ids` null-terminated UTF-8
designations / names / SPK IDs (e.g. `"apophis"`, `"99942"`,
`"2024 YR4"`, `"67P"`). `cache_dir` may be null to skip caching, or
a directory path where SBDB JSON responses are cached on disk.

On success the populated [`EmpyreanOrbitBatch`] must be released with
[`empyrean_orbits_batch_free`](crate::io::empyrean_orbits_batch_free).*/
#[inline]
pub unsafe fn empyrean_query_sbdb(
    object_ids: *const *const ::std::os::raw::c_char,
    num_object_ids: usize,
    cache_dir: *const ::std::os::raw::c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    unsafe { lib().empyrean_query_sbdb(object_ids, num_object_ids, cache_dir, out) }
}
/** Query JPL Horizons for predicted ephemeris records.

`object_ids` is an array of `num_object_ids` null-terminated UTF-8
designations / names / SPK IDs. `obs_code` is the MPC observatory
code as a null-terminated string. `times_mjd_tdb` carries
`num_times` epochs in MJD TDB.

On success populates an [`EmpyreanEphemerisResult`] with one entry
per `(object_id × epoch)`. Free with
[`empyrean_ephemeris_result_free`](crate::ephemeris::empyrean_ephemeris_result_free).

All angular values are converted to **degrees** at the FFI boundary
(Horizons natively returns radians).*/
#[inline]
pub unsafe fn empyrean_query_horizons(
    object_ids: *const *const ::std::os::raw::c_char,
    num_object_ids: usize,
    obs_code: *const ::std::os::raw::c_char,
    times_mjd_tdb: *const f64,
    num_times: usize,
    cache_dir: *const ::std::os::raw::c_char,
    out: *mut EmpyreanEphemerisResult,
) -> i32 {
    unsafe {
        lib().empyrean_query_horizons(
            object_ids,
            num_object_ids,
            obs_code,
            times_mjd_tdb,
            num_times,
            cache_dir,
            out,
        )
    }
}
/** Query JPL Horizons for a Cartesian state vector at a single epoch.

`command` is the Horizons COMMAND string as a null-terminated UTF-8
string (e.g. `"99942;"`, `"DES=C/2019 Q4;"`). `epoch_mjd_tdb` is
the epoch in MJD TDB. `cache_dir` may be null to skip caching, or
a directory path where Horizons JSON responses are cached on disk.

On success writes the position (au) to `out_pos` (length 3) and the
velocity (au/day) to `out_vel` (length 3), both solar-system
barycenter (SSB) centered, ICRF.*/
#[inline]
pub unsafe fn empyrean_query_horizons_vectors(
    command: *const ::std::os::raw::c_char,
    epoch_mjd_tdb: f64,
    cache_dir: *const ::std::os::raw::c_char,
    out_pos: *mut f64,
    out_vel: *mut f64,
) -> i32 {
    unsafe {
        lib().empyrean_query_horizons_vectors(command, epoch_mjd_tdb, cache_dir, out_pos, out_vel)
    }
}
/** Query the MPC observations API for ADES records of one or more
designations.

`designations` is an array of `num_designations` null-terminated
UTF-8 designations (e.g. `"99942"`, `"2024 YR4"`, `"67P"`). The
MPC API returns ADES_DF JSON; this function parses each row into
the C-ABI [`EmpyreanObservation`] struct, filling the full ADES
schema (perm_id / prov_id / trk_sub / mode / sys / ctr / pos1-3 /
rms_corr / rms_time_s / prec_time_microday / mag / rms_mag / band /
ast_cat / phot_cat / phot_ap /
log_snr / seeing / exp / rms_fit / n_stars / notes / remarks) when
present in the JSON.

On success `*out_ptr` carries a heap-allocated array of length
`*out_num`. Free with
[`empyrean_observations_free`](crate::od::empyrean_observations_free).*/
#[inline]
pub unsafe fn empyrean_query_observations(
    designations: *const *const ::std::os::raw::c_char,
    num_designations: usize,
    cache_dir: *const ::std::os::raw::c_char,
    out_ptr: *mut *mut EmpyreanObservation,
    out_num: *mut usize,
) -> i32 {
    unsafe {
        lib().empyrean_query_observations(
            designations,
            num_designations,
            cache_dir,
            out_ptr,
            out_num,
        )
    }
}
/** Query the JPL `sb_radar` API for delay/Doppler radar astrometry of one
or more designations.

`designations` is an array of `num_designations` null-terminated UTF-8
designations (e.g. `"99942"`, `"2024 YR4"`). Asteroid radar astrometry
is a JPL SSD product; it is **not** served by the MPC observations API
(`empyrean_query_observations` returns only optical / occultation
records), so radar ships as its own live-query entry point. JPL
`sb_radar` JSON records are converted to ADES-native scott
`RadarObservation`s and packed into the C-ABI
[`EmpyreanRadarObservation`] struct (the same layout
[`empyrean_read_ades`](crate::od::empyrean_read_ades) emits): the delay
value is in seconds, its σ in microseconds, Doppler in Hz, frequency in
MHz, and the `com` flag is a tri-state i8. `cache_dir` may be null to
skip caching, or a directory path where `sb_radar` JSON responses are
cached on disk.

An object with no radar astrometry contributes no records (it is not an
error). A JPL record that fails to parse (missing required field, or an
unrecognised DSN station code) is rejected loudly rather than silently
dropped: the whole call fails so no radar quietly goes missing.

On success `*out_ptr` carries a heap-allocated array of length
`*out_num`. Free with
[`empyrean_radar_observations_free`](crate::od::empyrean_radar_observations_free).*/
#[inline]
pub unsafe fn empyrean_query_radar(
    designations: *const *const ::std::os::raw::c_char,
    num_designations: usize,
    cache_dir: *const ::std::os::raw::c_char,
    out_ptr: *mut *mut EmpyreanRadarObservation,
    out_num: *mut usize,
) -> i32 {
    unsafe {
        lib().empyrean_query_radar(designations, num_designations, cache_dir, out_ptr, out_num)
    }
}
/** Construct a new orbit-determination session over a fixed
observation set: the optical rows and, beside them, the radar rows (`null`
with 0 is none; `null` with a count is refused). Radar rows with no optical
row are refused. The masking, history and diff index the optical rows
first and the radar rows after them, as one list of
`num_observations + num_radar`.

`config` is parsed by the same builder the one-shot
`empyrean_determine` / `empyrean_evaluate` / `empyrean_refine`
entry points use, so every field, weighting preset and additional
layers, debiasing, rejection, solve-for, origin and output-epoch
policy, resolves identically on both surfaces. A malformed
weighting layer is rejected here, before any fitting: the call
returns null with the reason in `empyrean_last_error`.

Returns a heap-allocated handle on success, or null on error.
The caller owns the returned pointer and must free it with
[`empyrean_session_free`].*/
#[inline]
pub unsafe fn empyrean_session_new(
    observations: *const EmpyreanObservation,
    num_observations: usize,
    radar: *const EmpyreanRadarObservation,
    num_radar: usize,
    config: *const EmpyreanODConfig,
) -> *mut EmpyreanSession {
    unsafe { lib().empyrean_session_new(observations, num_observations, radar, num_radar, config) }
}
/** Free a session previously returned by [`empyrean_session_new`].
Passing null is a no-op.*/
#[inline]
pub unsafe fn empyrean_session_free(session: *mut EmpyreanSession) {
    unsafe { lib().empyrean_session_free(session) }
}
/** Total number of observations in the session (masked or not).
Returns 0 if `session` is null.*/
#[inline]
pub unsafe fn empyrean_session_n_observations(session: *const EmpyreanSession) -> usize {
    unsafe { lib().empyrean_session_n_observations(session) }
}
/** Number of observations currently masked.*/
#[inline]
pub unsafe fn empyrean_session_n_masked(session: *const EmpyreanSession) -> usize {
    unsafe { lib().empyrean_session_n_masked(session) }
}
/** Number of observations active (not masked) in the next refine.*/
#[inline]
pub unsafe fn empyrean_session_n_active(session: *const EmpyreanSession) -> usize {
    unsafe { lib().empyrean_session_n_active(session) }
}
/** Mask the observation at `idx`. Returns 0 on success, -1 on null
or out-of-bounds.*/
#[inline]
pub unsafe fn empyrean_session_mask(session: *mut EmpyreanSession, idx: usize) -> i32 {
    unsafe { lib().empyrean_session_mask(session, idx) }
}
/** Unmask the observation at `idx`. Returns 0 on success, -1 on null
or out-of-bounds.*/
#[inline]
pub unsafe fn empyrean_session_unmask(session: *mut EmpyreanSession, idx: usize) -> i32 {
    unsafe { lib().empyrean_session_unmask(session, idx) }
}
/** Clear all masks. Returns 0 on success, -1 on null.*/
#[inline]
pub unsafe fn empyrean_session_unmask_all(session: *mut EmpyreanSession) -> i32 {
    unsafe { lib().empyrean_session_unmask_all(session) }
}
/** Whether the observation at `idx` is masked. Returns 1 = masked,
0 = active, 255 (-1 cast) on null/out-of-bounds.*/
#[inline]
pub unsafe fn empyrean_session_is_masked(session: *const EmpyreanSession, idx: usize) -> u8 {
    unsafe { lib().empyrean_session_is_masked(session, idx) }
}
/** Run an OD refine using the current mask state.

On the first call, runs the full IOD → DC pipeline. On subsequent
calls, uses the previously-fit orbit as the IOD seed (skipping the
IOD step). Pushes the new fit onto the session's history.

On success populates `result_out` with the latest fit. The caller
must free `result_out` with [`empyrean_od_result_free`](crate::od::empyrean_od_result_free).*/
#[inline]
pub unsafe fn empyrean_session_refine(
    session: *mut EmpyreanSession,
    ctx: *const EmpyreanContext,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    unsafe { lib().empyrean_session_refine(session, ctx, result_out) }
}
/** Number of fits in the session history.*/
#[inline]
pub unsafe fn empyrean_session_history_len(session: *const EmpyreanSession) -> usize {
    unsafe { lib().empyrean_session_history_len(session) }
}
/** Copy the i-th history entry into `result_out`. Returns 0 on
success, -1 on null/out-of-bounds. Caller frees `result_out` with
[`empyrean_od_result_free`](crate::od::empyrean_od_result_free).*/
#[inline]
pub unsafe fn empyrean_session_get_history(
    session: *const EmpyreanSession,
    idx: usize,
    result_out: *mut EmpyreanODResult,
) -> i32 {
    unsafe { lib().empyrean_session_get_history(session, idx, result_out) }
}
/** Diff the current fit against an earlier history entry. Returns 0
on success, -1 if there is no current fit or `prior_idx` is out
of bounds.*/
#[inline]
pub unsafe fn empyrean_session_diff(
    session: *const EmpyreanSession,
    prior_idx: usize,
    diff_out: *mut EmpyreanSessionDiff,
) -> i32 {
    unsafe { lib().empyrean_session_diff(session, prior_idx, diff_out) }
}
/** Query body states relative to a center body at given epochs.

Returns 0 on success, negative error code on failure.
On success, `result_out` is populated with body states.
The caller must free the result with `empyrean_state_result_free()`.*/
#[inline]
pub unsafe fn empyrean_get_states(
    ctx: *const EmpyreanContext,
    target_naif_id: i32,
    center_naif_id: i32,
    epochs_mjd_tdb: *const f64,
    num_epochs: usize,
    frame: i32,
    result_out: *mut EmpyreanStateResult,
) -> i32 {
    unsafe {
        lib().empyrean_get_states(
            ctx,
            target_naif_id,
            center_naif_id,
            epochs_mjd_tdb,
            num_epochs,
            frame,
            result_out,
        )
    }
}
/** Free a state result previously returned by `empyrean_get_states()`.

Passing a zeroed/null result is a no-op.*/
#[inline]
pub unsafe fn empyrean_state_result_free(result: *mut EmpyreanStateResult) {
    unsafe { lib().empyrean_state_result_free(result) }
}
/** Parse an ISO 8601 UTC string (e.g. ``"2024-08-01T00:00:00.000Z"``)
to MJD in the requested target scale.

`scale` is an [`EmpyreanTimeScale`] value: `0` UTC, `1` TDB, `2` UT.

On success writes the MJD value to `*out_mjd` and returns 0.
On failure returns a negative code; consult
[`empyrean_last_error`](crate::empyrean_last_error).*/
#[inline]
pub unsafe fn empyrean_iso_to_mjd(
    iso: *const ::std::os::raw::c_char,
    scale: i32,
    out_mjd: *mut f64,
) -> i32 {
    unsafe { lib().empyrean_iso_to_mjd(iso, scale, out_mjd) }
}
/** Format an MJD value (in the given scale) as an ISO 8601 UTC string.

`scale` is an [`EmpyreanTimeScale`] value: `0` UTC, `1` TDB, `2` UT. Writes a null-terminated
string of length ≤ `buf_len-1` into `out_buf`. A 32-byte buffer is
always sufficient (typical output is 24 bytes:
``"2024-08-01T00:00:00.000Z"``).

Returns 0 on success; negative on failure.*/
#[inline]
pub unsafe fn empyrean_mjd_to_iso(
    mjd: f64,
    scale: i32,
    out_buf: *mut ::std::os::raw::c_char,
    buf_len: usize,
) -> i32 {
    unsafe { lib().empyrean_mjd_to_iso(mjd, scale, out_buf, buf_len) }
}
/** Convert an MJD value from one time scale to another, numerically.

`from` and `to` are [`EmpyreanTimeScale`] values (`0` UTC, `1` TDB,
`2` UT). No text is formed on the way: the two stamps are numbers
end to end. Same-scale pairs validate the stamp (finite, and in
range for UT) and return it unchanged.

On success writes the converted MJD to `*out` and returns 0.
Returns `-1` for a null pointer or an unknown scale and `-3` when
the conversion is refused (a non-finite stamp, a stamp outside the
range of the scale); consult
[`empyrean_last_error`](crate::empyrean_last_error).*/
#[inline]
pub unsafe fn empyrean_mjd_to_mjd(mjd: f64, from: i32, to: i32, out: *mut f64) -> i32 {
    unsafe { lib().empyrean_mjd_to_mjd(mjd, from, to, out) }
}
/** Parse a time scale name (`"UTC"`, `"TDB"` or `"UT"`, exactly as
[`empyrean_time_scale_name`] writes them) to its [`EmpyreanTimeScale`]
value.

Returns 0 and writes the value to `*out` on success; `-1` for a null
pointer, invalid UTF-8 or a name that is not one of the three.*/
#[inline]
pub unsafe fn empyrean_time_scale_parse(name: *const ::std::os::raw::c_char, out: *mut i32) -> i32 {
    unsafe { lib().empyrean_time_scale_parse(name, out) }
}
/** Write the name of a time scale (`"UTC"`, `"TDB"` or `"UT"`) as a
null-terminated string into `buf` (at most `len` bytes including the
terminator; 4 always suffices).

Returns 0 on success; `-1` for a null buffer, a zero length or an
unknown scale; `-2` when the buffer is too small.*/
#[inline]
pub unsafe fn empyrean_time_scale_name(
    scale: i32,
    buf: *mut ::std::os::raw::c_char,
    len: usize,
) -> i32 {
    unsafe { lib().empyrean_time_scale_name(scale, buf, len) }
}
/** Transform a **batch** of coordinate states to a new representation,
frame, and/or origin.

The batched form carries the main name; the unit of work is
[`empyrean_transform_coordinates_single`]. Element `i` of `states_out`
is **bit-identical** to that function applied to `states[i]` with the
same target arguments, so batching is a scheduling choice and never a
numerical one.

`states` and `states_out` are both caller-owned arrays of exactly
`num_states` elements. They may not overlap. `num_states == 0` is a valid
no-op call (both pointers are then ignored and may be null).

The engine's typed warnings for the batch come back through
`warnings_out` and `num_warnings_out`: on success `*warnings_out` is an
owned array of `*num_warnings_out` records (null and 0 when the transform
raised none), freed with `empyrean_propagation_warnings_free`. Both are
set to null and 0 on every path, failures included. Passing null for
either declines the channel; a transform that then raises a warning fails
with `-2` naming it, so a warning is never dropped. The carrier-less batch
raises none today.

# What the batch does and does not buy

Two costs in the transform pipeline do not depend on the individual
state and the engine pays each once per distinct key rather than once
per state: gravitational-parameter resolution (keyed on the origin)
and the origin shift (keyed on `(from, to, epoch)`). States sharing an
epoch (a catalogue snapshot, a sigma-point cloud) reuse one shift.

Note what that does **not** buy: those memos are scoped to the
context, not to the call, so a loop over
[`empyrean_transform_coordinates_single`] on the same context hits
them too. Measured against such a loop the batch is ~17% faster from a
thousand states up and indistinguishable at one; what it saves is the
per-call boundary crossing, not the shift. Reach for it for the shape
(one call, one error, one index) rather than for a large speedup. A
batch that reuses nothing costs the same as the equivalent
single-state loop rather than more.

# Returns

`0` on success. `-1` for a null pointer or an unresolvable target
basis: an argument-shaped failure of the call as a whole; `-2` when
an individual element fails, whether the input state is malformed,
the engine refuses it, or its result cannot be marshaled back out.
**Fail-fast, with the index**: the first failing element aborts the
batch, `states_out` is left untouched, and `empyrean_last_error()`
names the zero-based index of the element that failed along with its
underlying cause. No partial output is ever written: a batch either
transforms completely or not at all.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_transform_coordinates(
    ctx: *const EmpyreanContext,
    states: *const CoordinateState,
    num_states: usize,
    target_representation: i32,
    target_frame: i32,
    target_origin: i32,
    states_out: *mut CoordinateState,
    warnings_out: *mut *mut EmpyreanPropagationWarning,
    num_warnings_out: *mut usize,
) -> i32 {
    unsafe {
        lib().empyrean_transform_coordinates(
            ctx,
            states,
            num_states,
            target_representation,
            target_frame,
            target_origin,
            states_out,
            warnings_out,
            num_warnings_out,
        )
    }
}
/** Transform **one** coordinate state to a new representation, frame,
and/or origin.

The single-state unit of work; [`empyrean_transform_coordinates`] is
the batched form that transforms a whole array in one call. Reach for
the batch when a whole table is going to the same target basis, for
the call shape (one call, one error, one index), not for a large
speedup: the engine's memos are scoped to the context, so a loop over
this function on the same context amortizes them just as well. See
that function's docs for the measurement.

The transform carries the **state only** at this engine revision: a
state with a covariance (`has_covariance = 1`) is refused rather than
transformed, because the engine's coordinate transform does not
propagate a covariance through a representation / frame / origin change
and silently dropping it is forbidden. Propagate the covariance through
a propagate or orbit-determination path instead.

Returns 0 on success or a negative error code on failure.
Call `empyrean_last_error()` to retrieve the error message on failure.*/
#[inline]
pub unsafe fn empyrean_transform_coordinates_single(
    ctx: *const EmpyreanContext,
    input: *const CoordinateState,
    target_representation: i32,
    target_frame: i32,
    target_origin: i32,
    output: *mut CoordinateState,
) -> i32 {
    unsafe {
        lib().empyrean_transform_coordinates_single(
            ctx,
            input,
            target_representation,
            target_frame,
            target_origin,
            output,
        )
    }
}
/** Transform a batch of **orbits** (state AND its full packed-joint
covariance) to a new representation, frame, and/or origin.

The orbit-level dual of [`empyrean_transform_coordinates`]: where that
transforms a bare [`CoordinateState`] and **refuses** a covariance-bearing
input ([`EMPYREAN_TRANSFORM_COVARIANCE_UNSUPPORTED`]), this transports each
orbit's whole \\((6+P)\\)-wide joint under the first-order element Jacobian,
alongside its state; every force-model parameter (non-grav / SRP / thrust /
photometry) and the ids ride through unchanged.

`orbits` is a caller-owned array of `num_orbits` [`EmpyreanOrbit`]; `out` is
a caller-allocated [`EmpyreanOrbitBatch`] the library fills and the caller
releases with [`empyrean_orbits_batch_free`]; each output joint's triangle
is library-owned, the same ownership the orbit readers use. Each output
orbit's covariance is the transported joint, marshaled through the one
packed-joint wire (angular state rows in degrees); the flat
`CoordinateState.covariance` is its state block, derived from the joint.

The engine's typed warnings for the transform (a covariance carried
through a singular map, say) come back through `warnings_out` and
`num_warnings_out`: on success `*warnings_out` is an owned array of
`*num_warnings_out` records (null and 0 when the transform raised none),
freed with `empyrean_propagation_warnings_free`. Both are set to null and 0
on every path, failures included. Passing null for either declines the
channel; a transform that then raises a warning fails with `-2` naming it,
so a warning is never dropped.

**Ids.** Every orbit comes back under the ids it went in with, row for row,
in `out`'s `orbit_ids` and `object_ids` arrays (the output orbit's own
`orbit_id` and `object_id` pointers stay null, as on every batch the library
hands out). An orbit whose `orbit_id` is null or empty is named by its
position, `orbit_<row>`, and an `object_id` that was null comes back null.
No positional name is ever put over an `orbit_id` the caller supplied.

# Returns

`0` on success. `-1` for a null pointer or an unresolvable target basis. A
per-orbit input refusal keeps its packed-joint code (−40…−49, e.g. a
malformed wire joint). `-2` when the engine refuses the transform: the
failing orbit's index is named in `empyrean_last_error` (the engine's
`TransformError::Element`), or when the result cannot be marshaled back
out. `num_orbits == 0` is a valid no-op leaving `out` empty.*/
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn empyrean_transform_orbits(
    ctx: *const EmpyreanContext,
    orbits: *const EmpyreanOrbit,
    num_orbits: usize,
    target_representation: i32,
    target_frame: i32,
    target_origin: i32,
    out: *mut EmpyreanOrbitBatch,
    warnings_out: *mut *mut EmpyreanPropagationWarning,
    num_warnings_out: *mut usize,
) -> i32 {
    unsafe {
        lib().empyrean_transform_orbits(
            ctx,
            orbits,
            num_orbits,
            target_representation,
            target_frame,
            target_origin,
            out,
            warnings_out,
            num_warnings_out,
        )
    }
}
/** Free an array of warning records returned by a call that hands one out
directly (the coordinate and orbit transforms). A result that owns its
warnings frees them with itself; passing those here is a double free.
Null or a zero count is a no-op.*/
#[inline]
pub unsafe fn empyrean_propagation_warnings_free(
    warnings: *mut EmpyreanPropagationWarning,
    num_warnings: usize,
) {
    unsafe { lib().empyrean_propagation_warnings_free(warnings, num_warnings) }
}
