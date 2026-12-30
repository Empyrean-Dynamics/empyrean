//! C ABI for the multi-method impact-probability and B-plane wrappers
//! exposed by [`empyrean_core::impact::compute_impact_probabilities`]
//! and [`empyrean_core::impact::compute_b_planes`].
//!
//! Both entry points take an array of orbits, an end epoch, and a
//! caller-supplied list of [`UncertaintyMethod`](crate::propagate::EmpyreanUncertaintyMethod)
//! variants. They run one full propagation per method (the "easy
//! path"; a single-pass refactor is planned) and emit
//! flat result arrays tagged with the method that produced each row.
//!
//! Memory ownership: the result-out struct is allocated by the
//! caller; pointer fields inside it are allocated by Rust and must be
//! freed via the matching `*_result_free` entry points after use.

use std::ffi::CString;
use std::panic::AssertUnwindSafe;

use empyrean_core::Origin;
use empyrean_core::convert::coordinate_state_to_coordinates;
use empyrean_core::impact::{compute_b_planes, compute_impact_probabilities};
use empyrean_core::orbits::Orbits;
use empyrean_core::propagation::Nonlinearity;
use empyrean_core::time::Epoch;

use crate::propagate::{EmpyreanOrbit, EmpyreanUncertaintyMethod, flat_to_uncertainty_method};
use crate::{EmpyreanContext, set_last_error};

/// The scalar the record's `nonlinearity` column carries: the
/// periapsis-distance curvature index \\(\\kappa_d\\), the one kind the
/// engine publishes on an impact record under that name. `None` is NaN
/// (not evaluated); any other kind is refused by name rather than read
/// as \\(\\kappa_d\\).
fn periapsis_distance_curvature(n: Option<&Nonlinearity>) -> Result<f64, String> {
    let kind = match n {
        None => return Ok(f64::NAN),
        Some(Nonlinearity::PeriapsisDistanceCurvature { value }) => return Ok(*value),
        Some(Nonlinearity::StateExpansionWhitened { .. }) => "StateExpansionWhitened",
        Some(Nonlinearity::TargetPlaneCurvature { .. }) => "TargetPlaneCurvature",
        Some(Nonlinearity::SkyCurvature { .. }) => "SkyCurvature",
        Some(Nonlinearity::DelayDopplerCurvature { .. }) => "DelayDopplerCurvature",
        Some(Nonlinearity::TargetPlaneEntropyGain { .. }) => "TargetPlaneEntropyGain",
        Some(Nonlinearity::TargetPlaneCurvatureSummed { .. }) => "TargetPlaneCurvatureSummed",
        Some(Nonlinearity::PositionTraceGrowth { .. }) => "PositionTraceGrowth",
        Some(Nonlinearity::EventTimeExpansion { .. }) => "EventTimeExpansion",
    };
    Err(format!(
        "an impact record carries a {kind} nonlinearity where the periapsis-distance \
         curvature index is published"
    ))
}

// ── C-compatible result types ──────────────────────────────

/// One impact-probability record emitted by
/// [`empyrean_compute_impact_probabilities`]. Mirrors
/// [`empyrean_core::impact::ImpactProbability`] flattened to primitives;
/// nullable fields use NaN sentinels (Option<f64>) or 0 / null
/// (Option<usize>).
///
/// `method_tag` matches the `EMPYREAN_UNCERTAINTY_*` constants in
/// `propagate.rs` and identifies which propagation produced this row.
#[repr(C)]
pub struct EmpyreanImpactProbability {
    /// Variant tag of the [`UncertaintyMethod`] that produced this row.
    pub method_tag: u8,
    /// Owning C string; caller frees via `*_result_free`.
    pub orbit_id: *mut std::ffi::c_char,
    pub object_id: *mut std::ffi::c_char,
    pub body: *mut std::ffi::c_char,
    pub body_naif_id: i32,
    pub epoch_mjd_tdb: f64,
    pub miss_distance_au: f64,
    pub miss_distance_km: f64,
    /// The body's physical radius (au / km), not the gravitationally focused
    /// radius. The impact probability is computed against the focused
    /// radius, which `empyrean_compute_b_planes` reports as
    /// `effective_radius_km`.
    pub effective_radius_au: f64,
    pub effective_radius_km: f64,
    pub sigma_distance_au: f64,
    pub sigma_distance_km: f64,
    /// The linear impact probability, on every row; a sigma-point row's own
    /// probability is `ip_sigma_point`.
    pub ip_linear: f64,
    pub relative_velocity_au_day: f64,
    /// `ip_second_order`, NaN when not available.
    pub ip_second_order: f64,
    /// Jet2 nonlinearity κ, NaN when not available.
    pub nonlinearity: f64,
    /// AGM-mixed IP, NaN when not available.
    pub ip_agm: f64,
    /// MC-sampled IP, NaN when not available.
    pub ip_mc: f64,
    /// Number of MC samples drawn (0 when MC was not used).
    pub mc_n_samples: u64,
    /// Number of MC samples that impacted (0 when MC was not used).
    pub mc_n_impacts: u64,
    /// Geodetic latitude of the closest-approach surface point on the
    /// body's reference ellipsoid (degrees, north positive). NaN when no
    /// surface projection is available for this encounter (no
    /// body-orientation coverage, unmatched close approach, or the body
    /// has no registered ellipsoid).
    pub impact_latitude_deg: f64,
    /// Geodetic longitude of the closest-approach surface point
    /// (degrees, east positive, \\([-180, 180]\\)). NaN when unavailable.
    pub impact_longitude_deg: f64,
    /// Altitude of the closest-approach point above the reference
    /// ellipsoid (km). NaN when unavailable.
    pub impact_altitude_km: f64,
    /// Lower bound of the engine's two-sided 95% confidence interval on
    /// the probability of impact given a resolved draw, the quantity
    /// `ip_mc` estimates. It covers sampling error only and is not
    /// symmetric about `ip_mc`: it is exactly `0` when no draw impacted.
    /// NaN when the producing method was not Monte Carlo.
    pub mc_interval_lo: f64,
    /// Upper bound of the interval whose lower bound is
    /// `mc_interval_lo`: exactly `1` when every resolved draw impacted.
    /// NaN when the producing method was not Monte Carlo.
    pub mc_interval_hi: f64,
    /// Second-order corrected mean miss distance (au),
    /// \\(\mu_d = d_0 + \tfrac{1}{2}\mathrm{Tr}(H_d \Sigma_0)\\). On
    /// Monte-Carlo rows carries the sample-mean miss distance instead.
    /// NaN when the producing method computed neither.
    pub mean_distance_second_order_au: f64,
    /// Second-order corrected 1σ miss-distance uncertainty (au). NaN
    /// when the producing method carried no second-order derivatives.
    pub sigma_distance_second_order_au: f64,
    /// Skewness \\(\gamma_1\\) of the miss-distance distribution under
    /// the second-order expansion (dimensionless). NaN when not
    /// computed.
    pub skewness: f64,
    /// Gradient \\(\partial d / \partial x_0\\) of the closest-approach
    /// distance with respect to the initial Cartesian state (position
    /// components dimensionless, velocity components in days). All-zero
    /// on Monte-Carlo rows and on degenerate zero-miss encounters.
    pub gradient: [f64; 6],
    /// Second derivatives \\(\partial^2 d / \partial x_{0i} \partial
    /// x_{0j}\\) of the closest-approach distance (6×6 symmetric, same
    /// initial-state units as `gradient`). Every entry NaN when the
    /// producing method carried no second-order derivatives.
    pub distance_hessian: [[f64; 6]; 6],
    /// Number of mixture components used by the adaptive
    /// Gaussian-mixture IP refinement. 0 when the refinement did not run
    /// (matches `ip_agm` = NaN).
    pub agm_components: u64,
    /// The sigma-point method's own impact probability: the bivariate normal
    /// over the focused disc under the sigma-point moment on the b-plane.
    /// NaN on every row of another method, and on a sigma-point row the engine
    /// refused one for (`ip_linear` is then the only probability the row
    /// states, and it is the linear one). `ip_linear` is never the
    /// sigma-point probability.
    pub ip_sigma_point: f64,
}

/// B-plane row uncertainty status: the plane's covariance is delivered
/// (`cov_b_plane` and the ellipse fields are finite).
pub const EMPYREAN_BPLANE_UNCERTAINTY_DELIVERED: u8 = 0;
/// B-plane row uncertainty status: the orbit declared no covariance, so the
/// row carries the nominal encounter only (the engine's nominal plane): the
/// covariance, ellipse and linear-probability fields are NaN and
/// `plane_refusal` is `EMPYREAN_PLANE_REFUSAL_NO_COVARIANCE_DECLARED`.
pub const EMPYREAN_BPLANE_UNCERTAINTY_NO_COVARIANCE_DECLARED: u8 = 1;
/// B-plane row uncertainty status: the orbit carries a covariance but the
/// engine delivered no plane uncertainty for this row (it withheld it); the
/// covariance and ellipse fields are NaN, never a fabricated zero.
pub const EMPYREAN_BPLANE_UNCERTAINTY_WITHHELD: u8 = 2;

/// One B-plane breakdown emitted by [`empyrean_compute_b_planes`].
/// Mirrors [`empyrean_core::impact::BPlaneData`] flattened to primitives.
/// Nullable f64 fields use NaN sentinels.
///
/// The plane is the Kizner plane: \\(\hat T\\) in the ecliptic J2000 plane
/// toward decreasing celestial longitude, \\(\hat R\\) toward decreasing
/// celestial latitude (south), \\(\hat S\\) along the incoming asymptote.
#[repr(C)]
pub struct EmpyreanBPlane {
    /// Variant tag of the [`UncertaintyMethod`] that produced this row.
    pub method_tag: u8,
    /// Whether the row's uncertainty is delivered: one of the
    /// `EMPYREAN_BPLANE_UNCERTAINTY_*` codes.
    pub uncertainty_status: u8,
    /// Identifier of the orbit this row belongs to, exactly as passed in
    /// `EmpyreanOrbit.orbit_id`. Owning C string; freed by
    /// `empyrean_compute_b_planes_result_free`.
    pub orbit_id: *mut std::ffi::c_char,
    /// Owning C string; caller frees via `*_result_free`.
    pub body: *mut std::ffi::c_char,
    pub epoch_mjd_tdb: f64,
    pub b_dot_t_km: f64,
    pub b_dot_r_km: f64,
    pub b_mag_km: f64,
    pub v_inf_km_s: f64,
    /// The radius `|B|` is compared against (km): on the asymptotic plane
    /// the gravitationally focused radius
    /// `R_eff^2 = R^2 (1 + v_esc^2 / v_inf^2)`, on a periapsis plane the
    /// physical radius.
    pub effective_radius_km: f64,
    pub body_radius_km: f64,
    /// `[σ_TT, σ_TR, σ_RR]` covariance elements (km²); NaN when no
    /// projected covariance is available.
    pub cov_b_plane: [f64; 3],
    pub semi_major_3sig_km: f64,
    pub semi_minor_3sig_km: f64,
    pub ellipse_angle_rad: f64,
    pub ip_linear: f64,
    /// Why the plane carries no uncertainty: one of the
    /// `EMPYREAN_PLANE_REFUSAL_*` codes, `EMPYREAN_PLANE_REFUSAL_NONE` (0)
    /// when the uncertainty is delivered.
    pub plane_refusal: i32,
    /// The disc refusal a `plane_refusal` of plane unavailable, second-order
    /// refused or nominal plane nests: an `EMPYREAN_DISC_REFUSAL_*` code, else
    /// `EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE` (-1).
    pub plane_disc_refusal: i32,
    /// The engine's text of the refusal; null when `plane_refusal` is 0.
    /// Owning C string; freed by `empyrean_compute_b_planes_result_free`.
    pub plane_refusal_message: *mut std::ffi::c_char,
}

#[repr(C)]
pub struct EmpyreanImpactProbabilitiesResult {
    pub records: *mut EmpyreanImpactProbability,
    pub num_records: usize,
    /// Every typed warning the methods' runs raised, as `empyrean_propagate`
    /// delivers them (a record per warning, the orbit named as the caller
    /// named it). Owned by the result; freed with it. Null with
    /// `num_warnings == 0` when none.
    pub warnings: *mut crate::warnings::EmpyreanPropagationWarning,
    /// Length of `warnings`.
    pub num_warnings: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method whose run raised each
    /// warning, parallel to `warnings` (same length). Null when there are
    /// none.
    pub warning_method_tags: *mut u8,
}

#[repr(C)]
pub struct EmpyreanBPlanesResult {
    pub records: *mut EmpyreanBPlane,
    pub num_records: usize,
    /// Every typed warning the methods' runs raised, as `empyrean_propagate`
    /// delivers them. Owned by the result; freed with it.
    pub warnings: *mut crate::warnings::EmpyreanPropagationWarning,
    /// Length of `warnings`.
    pub num_warnings: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method whose run raised each
    /// warning, parallel to `warnings` (same length). Null when there are
    /// none.
    pub warning_method_tags: *mut u8,
}

// ── Helpers ────────────────────────────────────────────────

fn to_c_str(s: &str) -> *mut std::ffi::c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("?").unwrap())
        .into_raw()
}

unsafe fn free_c_str(ptr: *mut std::ffi::c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

/// Build [`Orbits<AU>`] from a slice of [`EmpyreanOrbit`], mirroring
/// the logic in [`crate::propagate::empyrean_propagate`]. Lifted out
/// into a helper so both impact and propagate paths share one
/// implementation.
fn build_orbits_from_c(
    orbit_slice: &[EmpyreanOrbit],
) -> Result<Orbits<empyrean_core::coordinates::AU>, crate::joint::AbiError> {
    let mut orbits: Orbits<empyrean_core::coordinates::AU> = Orbits::empty();
    for (i, orbit) in orbit_slice.iter().enumerate() {
        let state = orbit.state.to_empyrean();
        let (coords, state_cov) =
            coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit {i}: {e}"))?;
        let id = format!("orbit_{i}");
        crate::joint::push_orbit_with_joint(&mut orbits, id, coords, state_cov, orbit)
            .map_err(|e| e.prefixed(&format!("orbit {i}")))?;
        // Routed through the shared helper rather than the inline copy
        // this path used to carry. That copy dropped two things: the
        // Marsden 3×3 (`covariance: None`) and, the sharper bug, the
        // DT *value* (`dt: None`) while carrying the DT *variance* eleven
        // lines below it. Impact probability and B-plane geometry were
        // therefore evaluating a DT comet's g(r) at zero delay while
        // opening a DT column priored on the caller's variance: the two
        // entry points where an understated joint does the most damage.
        if let Some(params) = crate::propagate::empyrean_orbit_non_grav_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            orbits.set_non_grav_params(i, Some(params));
        }
        crate::propagate::refuse_thrust_axes_without_record(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?;
        if let Some(tp) = crate::propagate::empyrean_orbit_thrust_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            orbits.set_thrust_params(i, Some(tp));
        }
        if let Some(srp) = crate::propagate::empyrean_orbit_srp_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            orbits.set_srp_params(i, Some(srp));
        }
    }
    Ok(orbits)
}

fn build_body_filter(
    body_filter_naif: *const i32,
    num_body_filter: usize,
) -> Result<Option<Vec<Origin>>, String> {
    if num_body_filter == 0 || body_filter_naif.is_null() {
        return Ok(None);
    }
    let slice = unsafe { std::slice::from_raw_parts(body_filter_naif, num_body_filter) };
    let mut filter = Vec::with_capacity(slice.len());
    for &naif in slice {
        let origin = Origin::from_naif_id(naif)
            .ok_or_else(|| format!("unknown NAIF id in body_filter: {naif}"))?;
        filter.push(origin);
    }
    Ok(Some(filter))
}

/// The caller's id for an engine orbit id: the engine saw the batch under
/// positional `"orbit_{i}"` ids, so an id of that form inside the batch is
/// the positional one; any other id is left as it is.
fn caller_orbit_id(engine_id: &str, caller_ids: &[String]) -> String {
    engine_id
        .strip_prefix("orbit_")
        .and_then(|t| t.parse::<usize>().ok())
        .filter(|i| format!("orbit_{i}") == engine_id)
        .and_then(|i| caller_ids.get(i))
        .cloned()
        .unwrap_or_else(|| engine_id.to_string())
}

/// The warnings of every method's run as C records with their method tags,
/// the orbit ids the caller's.
fn warnings_to_c(
    per_method: &[(u8, &[empyrean_core::propagation::PropagationWarning])],
    caller_ids: &[String],
) -> (
    *mut crate::warnings::EmpyreanPropagationWarning,
    usize,
    *mut u8,
) {
    let mut records = Vec::new();
    let mut tags = Vec::new();
    for (tag, ws) in per_method {
        for w in ws.iter() {
            records.push(crate::warnings::propagation_warning_to_c(w));
            tags.push(*tag);
        }
    }
    let n = records.len();
    let (ptr, n_ptr) = crate::warnings::boxed_slice(records);
    debug_assert_eq!(n, n_ptr);
    crate::warnings::remap_positional_orbit_ids(ptr, n_ptr, caller_ids);
    let tag_ptr = if tags.is_empty() {
        std::ptr::null_mut()
    } else {
        Box::into_raw(tags.into_boxed_slice()) as *mut u8
    };
    (ptr, n_ptr, tag_ptr)
}

/// Free what [`warnings_to_c`] allocated.
unsafe fn free_warnings(
    warnings: *mut crate::warnings::EmpyreanPropagationWarning,
    n: usize,
    tags: *mut u8,
) {
    unsafe { crate::warnings::free_warning_records(warnings, n) };
    if !tags.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(tags, n)) });
    }
}

/// Record a refusal of either entry point and return its C code.
///
/// The batch reached the engine under positional `"orbit_{i}"` ids, so the
/// engine's text names those; the message is rewritten to the caller's ids
/// (`caller_ids`, positional with the caller's array) before it is set, and
/// the code is the error's category ([`empyrean_core::Error::error_code`]):
/// `-1` for a refused input such as an orbit on a perturber's own ephemeris,
/// `-4` for a flight that could not be carried through.
///
/// An [`OrbitsNotDelivered`](empyrean_core::Error::OrbitsNotDelivered)
/// refusal names every orbit the run did not deliver in the message, and
/// places the first of them for [`crate::empyrean_error_location`]: its
/// index, the caller's id and its input epoch. An
/// [`EphemerisOverlap`](empyrean_core::Error::EphemerisOverlap) refusal
/// places its orbit the same way.
fn refuse(e: &empyrean_core::Error, orbit_slice: &[EmpyreanOrbit], caller_ids: &[String]) -> i32 {
    set_last_error(&crate::warnings::rename_positional_tokens(
        &e.to_string(),
        caller_ids,
    ));
    let at = |index: usize| {
        crate::ErrorLocation::at_orbit(
            index,
            &caller_ids[index],
            orbit_slice[index].state.epoch_mjd_tdb,
        )
    };
    let positional = |engine_id: &str| {
        engine_id
            .strip_prefix("orbit_")
            .and_then(|t| t.parse::<usize>().ok())
            .filter(|i| format!("orbit_{i}") == engine_id && *i < caller_ids.len())
    };
    match e {
        empyrean_core::Error::OrbitsNotDelivered { orbits, .. } => {
            if let Some(first) = orbits.first().filter(|o| o.index < caller_ids.len()) {
                crate::set_error_location(at(first.index));
            }
        }
        empyrean_core::Error::EphemerisOverlap { orbit_id, .. } => {
            if let Some(i) = positional(orbit_id) {
                crate::set_error_location(at(i));
            }
        }
        _ => {}
    }
    e.error_code()
}

// ── Entry points ───────────────────────────────────────────

/// Run [`empyrean_core::impact::compute_impact_probabilities`] over a
/// caller-supplied set of [`UncertaintyMethod`] variants and return
/// the flattened IP records tagged by method.
///
/// Caller is responsible for freeing the result via
/// [`empyrean_compute_impact_probabilities_result_free`].
///
/// # Typed warnings
/// The engine's run of each method raises typed warnings, and the result
/// carries every one beside the records, as `empyrean_propagate` delivers
/// them: a withheld or conditioned covariance, a Monte Carlo run below its
/// ensemble floor, a destruction probability a moment method's uncertainty
/// states at an encounter. `warning_method_tags[i]` is the method that raised
/// `warnings[i]`. Orbit ids are the caller's.
///
/// # Returns
/// `0` on success, negative on failure (see [`crate::set_last_error`]).
///
/// # A failed orbit refuses the call
/// The engine carries one outcome per orbit, and an orbit it refuses or
/// cannot fly has no events, so its missing records would read as "no
/// impact risk". Every method's run is read before any record: when any
/// orbit of a run failed, the call returns no record, the message names
/// every failed orbit by the caller's `orbit_id` with the engine's reason,
/// and `empyrean_error_location` places the first of them. The code is the
/// failure's category: `-1` for a refused input (an orbit whose state sits
/// on a perturber's own ephemeris and declares a covariance the SPK
/// substitution cannot transport, a malformed declared joint), `-4` for a
/// flight that could not be carried through. An orbit that propagated and
/// met no encounter is not a failure: the call returns `0` with no record
/// for it.
///
/// # Safety
/// All non-null pointer arguments must point to valid arrays of the
/// indicated length for the duration of the call. The output struct
/// is allocated by the caller; pointer fields inside it are allocated
/// here and owned by the result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_compute_impact_probabilities(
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
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || orbits_ptr.is_null() || methods_ptr.is_null() || result_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_methods == 0 {
            set_last_error("methods array must be non-empty");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let methods_slice = unsafe { std::slice::from_raw_parts(methods_ptr, num_methods) };

        let orbits = match build_orbits_from_c(orbit_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(-1);
            }
        };
        let body_filter = match build_body_filter(body_filter_naif, num_body_filter) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let mut methods = Vec::with_capacity(num_methods);
        for m in methods_slice {
            match flat_to_uncertainty_method(m) {
                Ok(um) => methods.push(um),
                Err(e) => {
                    set_last_error(&e);
                    return -1;
                }
            }
        }

        let caller_ids: Vec<String> = orbit_slice
            .iter()
            .enumerate()
            .map(|(i, o)| crate::propagate::batch_orbit_id(o, i))
            .collect();
        let end_epoch = Epoch::from_mjd(end_mjd_tdb);
        let by_method = match compute_impact_probabilities(
            ctx_ref,
            &orbits,
            end_epoch,
            &methods,
            body_filter,
        ) {
            Ok(v) => v,
            Err(e) => return refuse(&e, orbit_slice, &caller_ids),
        };

        // Flatten into a single tagged array.
        let mut records: Vec<EmpyreanImpactProbability> = Vec::new();
        for (entry, m) in by_method.iter().zip(methods_slice.iter()) {
            for ip in &entry.impact_probabilities {
                let nonlinearity = match periapsis_distance_curvature(ip.nonlinearity.as_ref()) {
                    Ok(v) => v,
                    Err(e) => {
                        set_last_error(&e);
                        return -2;
                    }
                };
                records.push(EmpyreanImpactProbability {
                    method_tag: m.tag,
                    orbit_id: to_c_str(&caller_orbit_id(&ip.orbit_id, &caller_ids)),
                    object_id: to_c_str(ip.object_id.as_deref().unwrap_or("")),
                    body: to_c_str(&ip.body_name),
                    body_naif_id: ip.body_origin.naif_id(),
                    epoch_mjd_tdb: ip.epoch.mjd_tdb(),
                    miss_distance_au: ip.miss_distance_au,
                    miss_distance_km: ip.miss_distance_km,
                    effective_radius_au: ip.effective_radius_au.unwrap_or(f64::NAN),
                    effective_radius_km: ip.effective_radius_km.unwrap_or(f64::NAN),
                    sigma_distance_au: ip.sigma_distance_au,
                    sigma_distance_km: ip.sigma_distance_km,
                    ip_linear: ip.ip_linear.unwrap_or(f64::NAN),
                    relative_velocity_au_day: ip.relative_velocity_au_day,
                    ip_second_order: ip.ip_second_order.unwrap_or(f64::NAN),
                    nonlinearity,
                    ip_agm: ip.ip_agm.unwrap_or(f64::NAN),
                    ip_mc: ip.ip_mc.unwrap_or(f64::NAN),
                    mc_n_samples: ip.sampled_tally.as_ref().map_or(0, |t| t.drawn as u64),
                    mc_n_impacts: ip.sampled_tally.as_ref().map_or(0, |t| t.impactors as u64),
                    impact_latitude_deg: ip
                        .impact_planetodetic
                        .as_ref()
                        .map(|s| s.latitude)
                        .unwrap_or(f64::NAN),
                    impact_longitude_deg: ip
                        .impact_planetodetic
                        .as_ref()
                        .map(|s| s.longitude)
                        .unwrap_or(f64::NAN),
                    impact_altitude_km: ip
                        .impact_planetodetic
                        .as_ref()
                        .map(|s| s.altitude_km)
                        .unwrap_or(f64::NAN),
                    mc_interval_lo: ip.mc_interval.map_or(f64::NAN, |i| i.lo),
                    mc_interval_hi: ip.mc_interval.map_or(f64::NAN, |i| i.hi),
                    mean_distance_second_order_au: ip
                        .mean_distance_second_order_au
                        .unwrap_or(f64::NAN),
                    sigma_distance_second_order_au: ip
                        .sigma_distance_second_order_au
                        .unwrap_or(f64::NAN),
                    skewness: ip.skewness.unwrap_or(f64::NAN),
                    gradient: ip.gradient,
                    distance_hessian: ip.distance_hessian.unwrap_or([[f64::NAN; 6]; 6]),
                    agm_components: ip.agm_components.map(u64::from).unwrap_or(0),
                    ip_sigma_point: ip.ip_sigma_point.unwrap_or(f64::NAN),
                });
            }
        }

        let n = records.len();
        let records_ptr = if n > 0 {
            let layout = std::alloc::Layout::array::<EmpyreanImpactProbability>(n).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanImpactProbability;
            if ptr.is_null() {
                set_last_error("allocation failed for IP records");
                return -5;
            }
            for (i, rec) in records.into_iter().enumerate() {
                unsafe { ptr.add(i).write(rec) };
            }
            ptr
        } else {
            std::ptr::null_mut()
        };

        let per_method: Vec<(u8, &[empyrean_core::propagation::PropagationWarning])> = by_method
            .iter()
            .zip(methods_slice.iter())
            .map(|(entry, m)| (m.tag, entry.warnings.as_slice()))
            .collect();
        let (warnings, num_warnings, warning_method_tags) = warnings_to_c(&per_method, &caller_ids);

        unsafe {
            (*result_out).records = records_ptr;
            (*result_out).num_records = n;
            (*result_out).warnings = warnings;
            (*result_out).num_warnings = num_warnings;
            (*result_out).warning_method_tags = warning_method_tags;
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in compute_impact_probabilities");
            -3
        }
    }
}

/// Free the records array allocated by
/// [`empyrean_compute_impact_probabilities`]. After calling, the
/// struct's `records` is reset to null and `num_records` to 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_compute_impact_probabilities_result_free(
    result: *mut EmpyreanImpactProbabilitiesResult,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }
        let res = unsafe { &mut *result };
        if !res.records.is_null() && res.num_records > 0 {
            for i in 0..res.num_records {
                let rec = unsafe { &*res.records.add(i) };
                unsafe {
                    free_c_str(rec.orbit_id);
                    free_c_str(rec.object_id);
                    free_c_str(rec.body);
                }
            }
            let layout =
                std::alloc::Layout::array::<EmpyreanImpactProbability>(res.num_records).unwrap();
            unsafe { std::alloc::dealloc(res.records as *mut u8, layout) };
        }
        res.records = std::ptr::null_mut();
        res.num_records = 0;
        unsafe { free_warnings(res.warnings, res.num_warnings, res.warning_method_tags) };
        res.warnings = std::ptr::null_mut();
        res.num_warnings = 0;
        res.warning_method_tags = std::ptr::null_mut();
    }));
}

/// Run [`empyrean_core::impact::compute_b_planes`] over a caller-
/// supplied set of [`UncertaintyMethod`] variants and return the
/// flattened B-plane records tagged by method.
///
/// Caller is responsible for freeing the result via
/// [`empyrean_compute_b_planes_result_free`].
///
/// # Typed warnings
/// The engine's run of each method raises typed warnings, and the result
/// carries every one beside the records, as `empyrean_propagate` delivers
/// them: a withheld or conditioned covariance, a Monte Carlo run below its
/// ensemble floor, a destruction probability a moment method's uncertainty
/// states at an encounter. `warning_method_tags[i]` is the method that raised
/// `warnings[i]`. Orbit ids are the caller's.
///
/// # A failed orbit refuses the call
/// Exactly as [`empyrean_compute_impact_probabilities`]: a run with any
/// failed orbit returns no record, the message names every failed orbit
/// by the caller's `orbit_id` with the engine's reason, and the code is
/// `-1` for a refused input or `-4` for a flight that could not be carried
/// through. An orbit that propagated and met no close approach is not a
/// failure: it has no record.
///
/// # Safety
/// Same contract as
/// [`empyrean_compute_impact_probabilities`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_compute_b_planes(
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
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || orbits_ptr.is_null() || methods_ptr.is_null() || result_out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_methods == 0 {
            set_last_error("methods array must be non-empty");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let methods_slice = unsafe { std::slice::from_raw_parts(methods_ptr, num_methods) };

        let body_filter = match build_body_filter(body_filter_naif, num_body_filter) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let mut methods = Vec::with_capacity(num_methods);
        for m in methods_slice {
            match flat_to_uncertainty_method(m) {
                Ok(um) => methods.push(um),
                Err(e) => {
                    set_last_error(&e);
                    return -1;
                }
            }
        }

        let caller_ids: Vec<String> = orbit_slice
            .iter()
            .enumerate()
            .map(|(i, o)| crate::propagate::batch_orbit_id(o, i))
            .collect();
        let orbits = match build_orbits_from_c(orbit_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(-1);
            }
        };
        let end_epoch = Epoch::from_mjd(end_mjd_tdb);
        // One batch call: every engine row names its orbit, so the orbits of
        // a batch are flown in parallel and read apart by that name.
        let by_method = match compute_b_planes(ctx_ref, &orbits, end_epoch, &methods, body_filter) {
            Ok(v) => v,
            Err(e) => return refuse(&e, orbit_slice, &caller_ids),
        };

        let mut records: Vec<EmpyreanBPlane> = Vec::new();
        for (entry, m) in by_method.iter().zip(methods_slice.iter()) {
            for row in &entry.b_planes {
                let bp = &row.plane;
                let (plane_refusal, plane_disc_refusal, message) = match &bp.plane_refusal {
                    None => (
                        crate::encounter::EMPYREAN_PLANE_REFUSAL_NONE,
                        crate::encounter::EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE,
                        std::ptr::null_mut(),
                    ),
                    Some(r) => {
                        let (code, disc) = crate::encounter::plane_refusal_codes(r);
                        (code, disc, to_c_str(&r.to_string()))
                    }
                };
                let uncertainty_status = if bp.cov_b_plane.is_some() {
                    EMPYREAN_BPLANE_UNCERTAINTY_DELIVERED
                } else if plane_refusal
                    == crate::encounter::EMPYREAN_PLANE_REFUSAL_NO_COVARIANCE_DECLARED
                {
                    EMPYREAN_BPLANE_UNCERTAINTY_NO_COVARIANCE_DECLARED
                } else {
                    EMPYREAN_BPLANE_UNCERTAINTY_WITHHELD
                };
                records.push(EmpyreanBPlane {
                    method_tag: m.tag,
                    uncertainty_status,
                    orbit_id: to_c_str(&caller_orbit_id(&row.orbit_id, &caller_ids)),
                    body: to_c_str(&bp.body),
                    epoch_mjd_tdb: bp.epoch.mjd_tdb(),
                    b_dot_t_km: bp.b_dot_t,
                    b_dot_r_km: bp.b_dot_r,
                    b_mag_km: bp.b_mag,
                    v_inf_km_s: bp.v_inf_km_s,
                    effective_radius_km: bp.effective_radius_km,
                    body_radius_km: bp.body_radius_km,
                    cov_b_plane: bp.cov_b_plane.unwrap_or([f64::NAN; 3]),
                    semi_major_3sig_km: bp.semi_major_3sig_km.unwrap_or(f64::NAN),
                    semi_minor_3sig_km: bp.semi_minor_3sig_km.unwrap_or(f64::NAN),
                    ellipse_angle_rad: bp.ellipse_angle.unwrap_or(f64::NAN),
                    ip_linear: bp.ip_linear.unwrap_or(f64::NAN),
                    plane_refusal,
                    plane_disc_refusal,
                    plane_refusal_message: message,
                });
            }
        }

        let n = records.len();
        let records_ptr = if n > 0 {
            let layout = std::alloc::Layout::array::<EmpyreanBPlane>(n).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanBPlane;
            if ptr.is_null() {
                set_last_error("allocation failed for B-plane records");
                return -5;
            }
            for (i, rec) in records.into_iter().enumerate() {
                unsafe { ptr.add(i).write(rec) };
            }
            ptr
        } else {
            std::ptr::null_mut()
        };

        let per_method: Vec<(u8, &[empyrean_core::propagation::PropagationWarning])> = by_method
            .iter()
            .zip(methods_slice.iter())
            .map(|(entry, m)| (m.tag, entry.warnings.as_slice()))
            .collect();
        let (warnings, num_warnings, warning_method_tags) = warnings_to_c(&per_method, &caller_ids);

        unsafe {
            (*result_out).records = records_ptr;
            (*result_out).num_records = n;
            (*result_out).warnings = warnings;
            (*result_out).num_warnings = num_warnings;
            (*result_out).warning_method_tags = warning_method_tags;
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in compute_b_planes");
            -3
        }
    }
}

/// Free the records array allocated by [`empyrean_compute_b_planes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_compute_b_planes_result_free(result: *mut EmpyreanBPlanesResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }
        let res = unsafe { &mut *result };
        if !res.records.is_null() && res.num_records > 0 {
            for i in 0..res.num_records {
                let rec = unsafe { &*res.records.add(i) };
                unsafe {
                    free_c_str(rec.orbit_id);
                    free_c_str(rec.body);
                    free_c_str(rec.plane_refusal_message);
                }
            }
            let layout = std::alloc::Layout::array::<EmpyreanBPlane>(res.num_records).unwrap();
            unsafe { std::alloc::dealloc(res.records as *mut u8, layout) };
        }
        res.records = std::ptr::null_mut();
        res.num_records = 0;
        unsafe { free_warnings(res.warnings, res.num_warnings, res.warning_method_tags) };
        res.warnings = std::ptr::null_mut();
        res.num_warnings = 0;
        res.warning_method_tags = std::ptr::null_mut();
    }));
}

/// A failed orbit refuses both entry points at the C ABI: its code is the
/// refusal's category, its message and error location name the caller's
/// `orbit_id`, never the positional id the batch reached the engine under.
///
/// The failed orbit is 7 Iris at MJD 61200 TDB, 61.8 km from SB441's own
/// Iris, declaring a covariance: under the default `SubstituteSPK` policy the
/// engine refuses it per orbit before anything propagates. Needs the
/// registered kernel set (`EMPYREAN_DATA_DIR`); fails without it.
#[cfg(test)]
mod failed_orbit_tests {
    use std::ffi::{CStr, CString};

    use super::*;
    use crate::propagate::EMPYREAN_UNCERTAINTY_FIRST;

    const IRIS_STATE: [f64; 6] = [
        -2.697910721214458,
        0.05264595002583251,
        -0.2552675151382049,
        -0.001661172111518197,
        -0.0087881941251227,
        -0.00379894945463465,
    ];
    const IRIS_EPOCH: f64 = 61200.0;
    const END_EPOCH: f64 = 61230.0;

    fn context() -> empyrean_core::Context {
        crate::testing::context_or_skip("impact refusal at the C ABI")
            .expect("the registered kernel set")
    }

    fn last_err() -> String {
        let p = crate::empyrean_last_error();
        assert!(!p.is_null());
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// Iris' state moved `dx` au, ICRF barycentric, with a state covariance.
    fn orbit(id: &CString, dx: f64) -> EmpyreanOrbit {
        let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        let mut covariance = [[0.0; 6]; 6];
        for k in 0..3 {
            covariance[k][k] = 1e-12;
            covariance[k + 3][k + 3] = 1e-16;
        }
        let mut elements = IRIS_STATE;
        elements[0] += dx;
        o.state = crate::CoordinateState {
            epoch_mjd_tdb: IRIS_EPOCH,
            elements,
            covariance,
            has_covariance: 1,
            representation: 0,
            frame: 0,
            origin: 0,
        };
        o.orbit_id = id.as_ptr();
        o.non_grav_dt = f64::NAN;
        o.phot_system = -1;
        o.h_mag = f64::NAN;
        o
    }

    fn first_order() -> EmpyreanUncertaintyMethod {
        let mut m: EmpyreanUncertaintyMethod = unsafe { std::mem::zeroed() };
        m.tag = EMPYREAN_UNCERTAINTY_FIRST;
        m
    }

    /// One entry point's answer: its code, message, the error location it
    /// left (index, id), and its record count on success.
    type Answer = (i32, String, Option<(usize, String)>, usize);

    /// Both entry points over `orbits`, impact probabilities first.
    fn both(ctx: &empyrean_core::Context, orbits: &[EmpyreanOrbit]) -> Vec<Answer> {
        let methods = [first_order()];
        let mut out = Vec::new();
        for which in 0..2 {
            let (code, n) = if which == 0 {
                let mut r: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
                let code = unsafe {
                    empyrean_compute_impact_probabilities(
                        ctx,
                        orbits.as_ptr(),
                        orbits.len(),
                        END_EPOCH,
                        methods.as_ptr(),
                        methods.len(),
                        std::ptr::null(),
                        0,
                        &mut r,
                    )
                };
                let n = r.num_records;
                if code == 0 {
                    unsafe { empyrean_compute_impact_probabilities_result_free(&mut r) };
                }
                (code, n)
            } else {
                let mut r: EmpyreanBPlanesResult = unsafe { std::mem::zeroed() };
                let code = unsafe {
                    empyrean_compute_b_planes(
                        ctx,
                        orbits.as_ptr(),
                        orbits.len(),
                        END_EPOCH,
                        methods.as_ptr(),
                        methods.len(),
                        std::ptr::null(),
                        0,
                        &mut r,
                    )
                };
                let n = r.num_records;
                if code == 0 {
                    unsafe { empyrean_compute_b_planes_result_free(&mut r) };
                }
                (code, n)
            };
            if code == 0 {
                out.push((code, String::new(), None, n));
                continue;
            }
            let message = last_err();
            let mut at: crate::EmpyreanErrorLocation = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { crate::empyrean_error_location(&mut at) }, 0);
            let located = (at.has_orbit_index != 0).then(|| {
                let id = if at.orbit_id.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(at.orbit_id) }
                        .to_string_lossy()
                        .into_owned()
                };
                (at.orbit_index, id)
            });
            unsafe { crate::empyrean_error_location_free(&mut at) };
            out.push((code, message, located, n));
        }
        out
    }

    #[test]
    fn a_failed_orbit_refuses_both_entry_points_by_the_callers_id() {
        let ctx = context();
        let iris = CString::new("7 Iris").unwrap();
        for (code, message, located, _) in both(&ctx, &[orbit(&iris, 0.0)]) {
            assert_eq!(code, -1, "a refused input: {message}");
            assert!(message.contains("\"7 Iris\""), "{message}");
            assert!(
                message.contains("EphemerisOverlapCovarianceUntransportable"),
                "{message}"
            );
            assert!(!message.contains("orbit_0"), "no positional id: {message}");
            assert_eq!(located, Some((0, "7 Iris".to_string())));
        }
    }

    #[test]
    fn a_batch_of_a_good_and_a_failed_orbit_names_only_the_failed_one() {
        let ctx = context();
        let (good, bad) = (
            CString::new("near Iris").unwrap(),
            CString::new("7 Iris").unwrap(),
        );
        for (code, message, located, _) in both(&ctx, &[orbit(&good, 0.05), orbit(&bad, 0.0)]) {
            assert_eq!(code, -1, "{message}");
            assert!(
                message.contains("did not deliver 1 of 2 orbits"),
                "{message}"
            );
            assert!(message.contains("\"7 Iris\""), "{message}");
            assert!(
                !message.contains("near Iris"),
                "the delivered orbit is not named: {message}"
            );
            assert!(!message.contains("orbit_1"), "no positional id: {message}");
            assert_eq!(located, Some((1, "7 Iris".to_string())));
        }
    }

    #[test]
    fn a_good_orbit_with_no_encounter_returns_zero_with_no_record() {
        let ctx = context();
        let good = CString::new("near Iris").unwrap();
        for (code, message, _, n) in both(&ctx, &[orbit(&good, 0.05)]) {
            assert_eq!(code, 0, "{message}");
            assert_eq!(n, 0);
        }
    }
}
