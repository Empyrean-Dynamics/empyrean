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
    /// What `Auto` decided, one record per input orbit for each method whose
    /// run was `Auto`, as `empyrean_propagate` delivers it in
    /// `auto_decisions` (the same record, with its windows). The records run
    /// method by method in the order of the call's `methods`, skipping every
    /// method that was not `Auto`, and within one method in input order:
    /// record `k` is the decision for input orbit `k % num_orbits`, and
    /// `auto_decision_method_tags[k]` is the method that made it.
    /// `num_auto_decisions` is `num_orbits` times the number of `Auto`
    /// methods. Null and 0 when no method was `Auto`. Owned by the result;
    /// freed with it.
    pub auto_decisions: *mut crate::auto::EmpyreanAutoDecision,
    /// Length of `auto_decisions`.
    pub num_auto_decisions: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method behind each decision,
    /// parallel to `auto_decisions` (same length). Null when there are none.
    pub auto_decision_method_tags: *mut u8,
    /// Why the rows of each `Auto` run carry the rung they do: one
    /// [`EmpyreanAutoRowBasis`](crate::auto::EmpyreanAutoRowBasis) per input
    /// orbit for each `Auto` method (the call asks one epoch, so an orbit has
    /// one row), in exactly the order of `auto_decisions`: basis `k` is the
    /// row basis of decision `k`, so of input orbit `k % num_orbits` under
    /// `auto_row_basis_method_tags[k]`. `num_auto_row_bases` equals
    /// `num_auto_decisions`. Null and 0 when no method was `Auto`. Owned by
    /// the result; freed with it.
    pub auto_row_bases: *mut crate::auto::EmpyreanAutoRowBasis,
    /// Length of `auto_row_bases`.
    pub num_auto_row_bases: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method behind each basis,
    /// parallel to `auto_row_bases` (same length). Null when there are none.
    pub auto_row_basis_method_tags: *mut u8,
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
    /// What `Auto` decided, one record per input orbit for each method whose
    /// run was `Auto`, as `empyrean_propagate` delivers it in
    /// `auto_decisions` (the same record, with its windows). The records run
    /// method by method in the order of the call's `methods`, skipping every
    /// method that was not `Auto`, and within one method in input order:
    /// record `k` is the decision for input orbit `k % num_orbits`, and
    /// `auto_decision_method_tags[k]` is the method that made it.
    /// `num_auto_decisions` is `num_orbits` times the number of `Auto`
    /// methods. Null and 0 when no method was `Auto`. Owned by the result;
    /// freed with it.
    pub auto_decisions: *mut crate::auto::EmpyreanAutoDecision,
    /// Length of `auto_decisions`.
    pub num_auto_decisions: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method behind each decision,
    /// parallel to `auto_decisions` (same length). Null when there are none.
    pub auto_decision_method_tags: *mut u8,
    /// Why the rows of each `Auto` run carry the rung they do: one
    /// [`EmpyreanAutoRowBasis`](crate::auto::EmpyreanAutoRowBasis) per input
    /// orbit for each `Auto` method (the call asks one epoch, so an orbit has
    /// one row), in exactly the order of `auto_decisions`: basis `k` is the
    /// row basis of decision `k`, so of input orbit `k % num_orbits` under
    /// `auto_row_basis_method_tags[k]`. `num_auto_row_bases` equals
    /// `num_auto_decisions`. Null and 0 when no method was `Auto`. Owned by
    /// the result; freed with it.
    pub auto_row_bases: *mut crate::auto::EmpyreanAutoRowBasis,
    /// Length of `auto_row_bases`.
    pub num_auto_row_bases: usize,
    /// The `EMPYREAN_UNCERTAINTY_*` tag of the method behind each basis,
    /// parallel to `auto_row_bases` (same length). Null when there are none.
    pub auto_row_basis_method_tags: *mut u8,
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

/// What `Auto` decided across the methods of one call, as C arrays with their
/// method tags (see the result structs for the order).
struct AutoStatementC {
    decisions: *mut crate::auto::EmpyreanAutoDecision,
    num_decisions: usize,
    decision_tags: *mut u8,
    bases: *mut crate::auto::EmpyreanAutoRowBasis,
    num_bases: usize,
    basis_tags: *mut u8,
}

/// One method's `Auto` statement as core delivers it.
type AutoOfMethod<'a> = (
    u8,
    &'a [Option<empyrean_core::propagation::AutoDecision>],
    &'a [Vec<empyrean_core::propagation::AutoRowBasis>],
);

fn tags_to_c(tags: Vec<u8>) -> *mut u8 {
    crate::auto::boxed(tags).0
}

/// The decisions and row bases of every `Auto` method, method by method in
/// call order, orbit by orbit in input order within a method: decision `k` and
/// basis `k` belong to input orbit `k % num_orbits` and the method of tag `k`.
///
/// A method is `Auto` when its run delivered a decision for any orbit. An
/// `Auto` run states one row per orbit (the call asks one epoch); an orbit
/// whose chain does not is refused by name rather than guessed at.
fn auto_statement_to_c(per_method: &[AutoOfMethod<'_>]) -> Result<AutoStatementC, String> {
    // Check every method's shape before anything is allocated.
    for (tag, ds, bs) in per_method {
        if !ds.iter().any(Option::is_some) {
            continue;
        }
        if ds.len() != bs.len() {
            return Err(format!(
                "the Auto run of method {tag} delivered {} decisions and {} row bases",
                ds.len(),
                bs.len()
            ));
        }
        if let Some((i, b)) = bs.iter().enumerate().find(|(_, b)| b.len() != 1) {
            return Err(format!(
                "the Auto run of method {tag} delivered {} row bases for input orbit {i}, not one",
                b.len()
            ));
        }
    }
    let mut decisions = Vec::new();
    let mut decision_tags = Vec::new();
    let mut bases = Vec::new();
    let mut basis_tags = Vec::new();
    for (tag, ds, bs) in per_method {
        if !ds.iter().any(Option::is_some) {
            continue;
        }
        for (d, b) in ds.iter().zip(bs.iter()) {
            decisions.push(crate::auto::auto_decision_to_c(d.as_ref()));
            decision_tags.push(*tag);
            bases.push(crate::auto::auto_row_basis_to_c(&b[0]));
            basis_tags.push(*tag);
        }
    }
    let (decisions, num_decisions) = crate::auto::boxed(decisions);
    let (bases, num_bases) = crate::auto::boxed(bases);
    Ok(AutoStatementC {
        decisions,
        num_decisions,
        decision_tags: tags_to_c(decision_tags),
        bases,
        num_bases,
        basis_tags: tags_to_c(basis_tags),
    })
}

/// Free what [`auto_statement_to_c`] allocated.
unsafe fn free_auto_statement(
    decisions: *mut crate::auto::EmpyreanAutoDecision,
    num_decisions: usize,
    decision_tags: *mut u8,
    bases: *mut crate::auto::EmpyreanAutoRowBasis,
    num_bases: usize,
    basis_tags: *mut u8,
) {
    unsafe {
        crate::auto::free_auto_decisions(decisions, num_decisions);
        crate::auto::free_boxed(decision_tags, num_decisions);
        crate::auto::free_auto_row_bases(bases, num_bases);
        crate::auto::free_boxed(basis_tags, num_bases);
    }
}

/// The input index of the first orbit a refusal names, for
/// [`crate::empyrean_error_location`]: the one place every variant that
/// names orbits is routed, so a variant that names several (or a new one)
/// is added here and nowhere else. `positional` maps the engine's positional
/// id (`orbit_{i}`) to its index.
fn first_refused_orbit(
    e: &empyrean_core::Error,
    positional: impl Fn(&str) -> Option<usize>,
) -> Option<usize> {
    use empyrean_core::Error as E;
    match e {
        E::OrbitsNotDelivered { orbits, .. } => orbits.first().map(|o| o.index),
        E::OrbitsWithoutCovariance { orbits, .. } => orbits.first().map(|o| o.index),
        E::EphemerisOverlap { orbit_id, .. } => positional(orbit_id),
        // Every encounter without its record and every orbit no draw
        // assessed is named in the message; the first places the error.
        E::EncountersWithoutRecord { encounters, .. } => encounters.first().map(|e| e.index),
        E::OrbitsNotAssessed { orbits, .. } => orbits.first().map(|o| o.index),
        _ => None,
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
    if let Some(index) = first_refused_orbit(e, positional)
        && index < caller_ids.len()
    {
        crate::set_error_location(at(index));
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
/// for it, and that absence means no qualifying close approach.
///
/// # An orbit with no covariance refuses the call
/// An impact probability is the share of an orbit's uncertainty that meets
/// the body, so an orbit whose `has_covariance` is `0` has none, and its
/// absence of records would read as "no impact risk". A batch holding any
/// such orbit is refused before anything flies, under every method: code `-1`,
/// no record, a message naming every such orbit by the caller's `orbit_id`,
/// and `empyrean_error_location` placing the first of them.
/// `empyrean_compute_b_planes` answers for such an orbit with its nominal
/// close approach.
///
/// # An encounter without its record refuses the call
/// A close approach or an impact of any orbit that the run formed no record
/// for would read as "no close approach", so the call returns no record, the
/// message names every such encounter by the caller's `orbit_id`, body, epoch
/// and event, and `empyrean_error_location` places the first. Under Monte
/// Carlo an orbit whose declared covariance the engine refuses as the source
/// of its draws (a coordinate declared exactly known, say) has no member and
/// no record: the call refuses it first, naming every such orbit with the
/// engine's reason, even when the orbit meets no body. The code is the cause's
/// category: `-1` for a covariance the engine refused as an input or an impact
/// stated under a capture (`empyrean_propagate` delivers that one), `-4` when
/// the flight or the ensemble failed.
///
/// # Whole-call failures
/// A failure of the call itself takes its own category: `-1` for a refused
/// input (an empty or malformed request), `-2` for data the context does not
/// carry (a kernel), `-4` for a flight that did not converge.
///
/// # Tolerance
/// The call takes no integrator settings: it flies the engine's own tolerance,
/// `1e-9`, not the `1e-7` an unset `epsilon` means in `empyrean_propagate`.
///
/// # What `Auto` decided
/// For every method of the call that was `Auto`, the result carries the
/// decision of each input orbit (`auto_decisions`) and the basis of each
/// orbit's row (`auto_row_bases`), the same records `empyrean_propagate`
/// delivers, with the method tag of each (`auto_decision_method_tags`,
/// `auto_row_basis_method_tags`). Both arrays run method by method in the
/// order of `methods`, skipping methods that were not `Auto`, and within a
/// method in input order, one entry per input orbit: entry `k` belongs to
/// input orbit `k % num_orbits`. Where `Auto` states the destruction
/// probability, it is in these records and not among the warnings. All four
/// are null with length 0 when no method was `Auto`.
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
        let per_auto: Vec<AutoOfMethod<'_>> = by_method
            .iter()
            .zip(methods_slice.iter())
            .map(|(entry, m)| {
                (
                    m.tag,
                    entry.auto_decisions.as_slice(),
                    entry.auto_row_bases.as_slice(),
                )
            })
            .collect();
        let auto = match auto_statement_to_c(&per_auto) {
            Ok(a) => a,
            Err(e) => {
                unsafe { free_warnings(warnings, num_warnings, warning_method_tags) };
                set_last_error(&e);
                return -4;
            }
        };

        unsafe {
            (*result_out).records = records_ptr;
            (*result_out).num_records = n;
            (*result_out).warnings = warnings;
            (*result_out).num_warnings = num_warnings;
            (*result_out).warning_method_tags = warning_method_tags;
            (*result_out).auto_decisions = auto.decisions;
            (*result_out).num_auto_decisions = auto.num_decisions;
            (*result_out).auto_decision_method_tags = auto.decision_tags;
            (*result_out).auto_row_bases = auto.bases;
            (*result_out).num_auto_row_bases = auto.num_bases;
            (*result_out).auto_row_basis_method_tags = auto.basis_tags;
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
        unsafe {
            free_auto_statement(
                res.auto_decisions,
                res.num_auto_decisions,
                res.auto_decision_method_tags,
                res.auto_row_bases,
                res.num_auto_row_bases,
                res.auto_row_basis_method_tags,
            )
        };
        res.auto_decisions = std::ptr::null_mut();
        res.num_auto_decisions = 0;
        res.auto_decision_method_tags = std::ptr::null_mut();
        res.auto_row_bases = std::ptr::null_mut();
        res.num_auto_row_bases = 0;
        res.auto_row_basis_method_tags = std::ptr::null_mut();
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
/// failure: it has no record, and that absence means no close approach.
/// An orbit with no covariance is not refused here: its record is the
/// nominal close approach, with the covariance fields NaN. A close approach
/// whose record withholds its B-plane refuses the call (the code is the
/// engine's refusal's category) rather than returning a row without a plane.
/// A periapsis or an impact the run formed no record for refuses it too, naming
/// every such encounter by the caller's `orbit_id`, body, epoch and event, with
/// `empyrean_error_location` placing the first; the code is `-1` where the
/// engine refused the orbit's declared covariance as an input, `-4` where the
/// flight or the ensemble failed.
/// A failure of the call itself takes its own category: `-1` for a refused
/// input, `-2` for data the context does not carry, `-4` for a flight that did
/// not converge.
///
/// # Tolerance
/// The call takes no integrator settings: it flies the engine's own tolerance,
/// `1e-9`, not the `1e-7` an unset `epsilon` means in `empyrean_propagate`.
///
/// # What `Auto` decided
/// As for [`empyrean_compute_impact_probabilities`]: `auto_decisions` and
/// `auto_row_bases`, with `auto_decision_method_tags` and
/// `auto_row_basis_method_tags`, in the same order.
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
        let per_auto: Vec<AutoOfMethod<'_>> = by_method
            .iter()
            .zip(methods_slice.iter())
            .map(|(entry, m)| {
                (
                    m.tag,
                    entry.auto_decisions.as_slice(),
                    entry.auto_row_bases.as_slice(),
                )
            })
            .collect();
        let auto = match auto_statement_to_c(&per_auto) {
            Ok(a) => a,
            Err(e) => {
                unsafe { free_warnings(warnings, num_warnings, warning_method_tags) };
                set_last_error(&e);
                return -4;
            }
        };

        unsafe {
            (*result_out).records = records_ptr;
            (*result_out).num_records = n;
            (*result_out).warnings = warnings;
            (*result_out).num_warnings = num_warnings;
            (*result_out).warning_method_tags = warning_method_tags;
            (*result_out).auto_decisions = auto.decisions;
            (*result_out).num_auto_decisions = auto.num_decisions;
            (*result_out).auto_decision_method_tags = auto.decision_tags;
            (*result_out).auto_row_bases = auto.bases;
            (*result_out).num_auto_row_bases = auto.num_bases;
            (*result_out).auto_row_basis_method_tags = auto.basis_tags;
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
        unsafe {
            free_auto_statement(
                res.auto_decisions,
                res.num_auto_decisions,
                res.auto_decision_method_tags,
                res.auto_row_bases,
                res.num_auto_row_bases,
                res.auto_row_basis_method_tags,
            )
        };
        res.auto_decisions = std::ptr::null_mut();
        res.num_auto_decisions = 0;
        res.auto_decision_method_tags = std::ptr::null_mut();
        res.auto_row_bases = std::ptr::null_mut();
        res.num_auto_row_bases = 0;
        res.auto_row_basis_method_tags = std::ptr::null_mut();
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

    // ── An orbit with no covariance, and what `Auto` decided ──────────────

    const KM_PER_AU: f64 = 149_597_870.7;
    const S_PER_DAY: f64 = 86_400.0;
    /// The grazer's closest approach (MJD TDB).
    const T_CA: f64 = 60010.0;
    const OBLIQUITY_RAD: f64 = 84381.448 / 3600.0 * std::f64::consts::PI / 180.0;

    fn ecl(v: [f64; 3]) -> [f64; 3] {
        let (s, c) = OBLIQUITY_RAD.sin_cos();
        [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]
    }

    /// The Earth flyby at 30 km/s with a 6803.5 km impact parameter, one day
    /// before closest approach, geocentric ecliptic; with a 100 km isotropic
    /// position sigma and 5 m/s along the velocity when `covered`.
    fn grazer(id: &CString, covered: bool) -> EmpyreanOrbit {
        let v = 30.0 * S_PER_DAY / KM_PER_AU;
        let r = ecl([-v, 6803.5 / KM_PER_AU, 0.0]);
        let w = ecl([v, 0.0, 0.0]);
        let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        let mut covariance = [[0.0; 6]; 6];
        if covered {
            let s_pos = 100.0 / KM_PER_AU;
            let s_vel = 5.0e-3 * S_PER_DAY / KM_PER_AU;
            let u = [w[0] / v, w[1] / v, w[2] / v];
            for i in 0..3 {
                covariance[i][i] = s_pos * s_pos;
                covariance[i + 3][i + 3] = 1e-20;
                for j in 0..3 {
                    covariance[i + 3][j + 3] += s_vel * s_vel * u[i] * u[j];
                }
            }
        }
        o.state = crate::CoordinateState {
            epoch_mjd_tdb: T_CA - 1.0,
            elements: [r[0], r[1], r[2], w[0], w[1], w[2]],
            covariance,
            has_covariance: u8::from(covered),
            representation: 0,
            frame: 1,
            origin: 399,
        };
        o.orbit_id = id.as_ptr();
        o.non_grav_dt = f64::NAN;
        o.phot_system = -1;
        o.h_mag = f64::NAN;
        o
    }

    fn method(tag: u8) -> EmpyreanUncertaintyMethod {
        let mut m: EmpyreanUncertaintyMethod = unsafe { std::mem::zeroed() };
        m.tag = tag;
        m
    }

    /// The location a refusal left: its orbit index and id.
    fn located() -> Option<(usize, String)> {
        let mut at: crate::EmpyreanErrorLocation = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { crate::empyrean_error_location(&mut at) }, 0);
        let out = (at.has_orbit_index != 0).then(|| {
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
        out
    }

    const EARTH: [i32; 1] = [399];

    fn impact_call(
        ctx: &empyrean_core::Context,
        orbits: &[EmpyreanOrbit],
        methods: &[EmpyreanUncertaintyMethod],
        r: &mut EmpyreanImpactProbabilitiesResult,
    ) -> i32 {
        unsafe {
            empyrean_compute_impact_probabilities(
                ctx,
                orbits.as_ptr(),
                orbits.len(),
                T_CA + 1.0,
                methods.as_ptr(),
                methods.len(),
                EARTH.as_ptr(),
                1,
                r,
            )
        }
    }

    fn b_plane_call(
        ctx: &empyrean_core::Context,
        orbits: &[EmpyreanOrbit],
        methods: &[EmpyreanUncertaintyMethod],
        r: &mut EmpyreanBPlanesResult,
    ) -> i32 {
        unsafe {
            empyrean_compute_b_planes(
                ctx,
                orbits.as_ptr(),
                orbits.len(),
                T_CA + 1.0,
                methods.as_ptr(),
                methods.len(),
                EARTH.as_ptr(),
                1,
                r,
            )
        }
    }

    #[test]
    fn a_bare_orbit_refuses_the_impact_call_by_name_and_the_b_plane_call_answers() {
        let ctx = context();
        let (covered, bare) = (
            CString::new("covered").unwrap(),
            CString::new("bare").unwrap(),
        );
        let orbits = [grazer(&covered, true), grazer(&bare, false)];
        let methods = [method(EMPYREAN_UNCERTAINTY_FIRST)];
        let mut r: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
        let code = impact_call(&ctx, &orbits, &methods, &mut r);
        let message = last_err();
        assert_eq!(code, -1, "{message}");
        assert!(message.contains("\"bare\""), "{message}");
        assert!(!message.contains("covered"), "{message}");
        assert!(!message.contains("orbit_1"), "no positional id: {message}");
        assert_eq!(located(), Some((1, "bare".to_string())));
        assert!(r.records.is_null() && r.num_records == 0, "no record");

        let mut b: EmpyreanBPlanesResult = unsafe { std::mem::zeroed() };
        let code = b_plane_call(&ctx, &orbits, &methods, &mut b);
        assert_eq!(code, 0, "{}", last_err());
        let ids: Vec<String> = (0..b.num_records)
            .map(|i| {
                unsafe { CStr::from_ptr((*b.records.add(i)).orbit_id) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(ids.iter().filter(|i| *i == "bare").count(), 1, "{ids:?}");
        let rec = (0..b.num_records)
            .map(|i| unsafe { &*b.records.add(i) })
            .find(|r| unsafe { CStr::from_ptr(r.orbit_id) }.to_bytes() == b"bare")
            .unwrap();
        assert_eq!(
            rec.uncertainty_status,
            EMPYREAN_BPLANE_UNCERTAINTY_NO_COVARIANCE_DECLARED
        );
        unsafe { empyrean_compute_b_planes_result_free(&mut b) };
    }

    /// Every field of a decision, its windows included, bit for bit.
    fn decision_text(d: &crate::auto::EmpyreanAutoDecision) -> String {
        let windows = if d.windows.is_null() {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(d.windows, d.num_windows) }
        };
        let ws: Vec<String> = windows
            .iter()
            .map(|w| {
                format!(
                    "{} {} {:x} {:x} {:x} {:x} {} {}",
                    w.body,
                    w.kappa_source,
                    w.start_mjd_tdb.to_bits(),
                    w.end_mjd_tdb.to_bits(),
                    w.max_ip_linear.to_bits(),
                    w.kappa_d.to_bits(),
                    w.resolved,
                    w.delivered
                )
            })
            .collect();
        format!(
            "{} {} {} {} {} {} {} {} {:x} {:x} {} {} {} {} {} {} {} {:x} {:x} {:?}",
            d.present,
            d.has_gate,
            d.gate_opened,
            d.has_monte_carlo,
            d.mc_converged,
            d.pass2,
            d.whole_arc_reason,
            d.mc_legs,
            d.gate_threshold.to_bits(),
            d.gate_max_ip_linear.to_bits(),
            d.gate_n_withheld_ip,
            d.n_rows_condemned,
            d.mc_seed,
            d.mc_n,
            d.mc_n_runs,
            d.mc_member_flights,
            d.num_windows,
            d.mc_achieved.to_bits(),
            d.mc_tolerance.to_bits(),
            ws
        )
    }

    /// Every field of a row basis, bit for bit.
    fn basis_text(b: &crate::auto::EmpyreanAutoRowBasis) -> String {
        format!(
            "{} {} {} {} {} {:?} {:x} {} {:x} {:x}",
            b.present,
            b.base,
            b.climb,
            b.window,
            b.climb_component,
            (
                b.climb_index.verdict,
                b.climb_index.kind,
                b.climb_index.first.to_bits(),
                b.climb_index.second.to_bits()
            ),
            b.climb_encounter_epoch_mjd_tdb.to_bits(),
            b.climb_body,
            b.climb_destruction_probability.to_bits(),
            b.climb_destruction_probability_upper.to_bits()
        )
    }

    /// What `empyrean_propagate` delivers for the grazer under `tag`, with the
    /// events and body filter the impact and B-plane calls fly: its decision
    /// and its row's basis, as text.
    fn propagated(ctx: &empyrean_core::Context, tag: u8) -> (Vec<String>, Vec<String>) {
        let id = CString::new("grazer").unwrap();
        let orbit = grazer(&id, true);
        let mut cfg: crate::propagate::EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { crate::defaults::empyrean_propagation_config_default(&mut cfg) },
            0
        );
        cfg.uncertainty_method.tag = tag;
        // The impact and B-plane calls fly the engine's own tolerance (1e-9);
        // `propagate`'s default is 1e-7, so the runs are matched here.
        cfg.advanced.epsilon = 1e-9;
        cfg.events.num_body_filter = 1;
        cfg.events.body_filter_naif = EARTH.as_ptr();
        let times = [T_CA + 1.0];
        let mut r: crate::propagate::EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            crate::propagate::empyrean_propagate(ctx, &orbit, 1, times.as_ptr(), 1, &cfg, &mut r)
        };
        assert_eq!(code, 0, "{}", last_err());
        let decisions = if r.auto_decisions.is_null() {
            vec![]
        } else {
            unsafe { std::slice::from_raw_parts(r.auto_decisions, r.num_auto_decisions) }
                .iter()
                .map(decision_text)
                .collect()
        };
        let bases = if r.auto_row_bases.is_null() {
            vec![]
        } else {
            unsafe { std::slice::from_raw_parts(r.auto_row_bases, r.num_auto_row_bases) }
                .iter()
                .map(basis_text)
                .collect()
        };
        unsafe { crate::propagate::empyrean_propagation_result_free(&mut r) };
        (decisions, bases)
    }

    /// The decisions and bases an impact result carries, as text, with their
    /// method tags.
    fn impact_auto(
        r: &EmpyreanImpactProbabilitiesResult,
    ) -> (Vec<String>, Vec<u8>, Vec<String>, Vec<u8>) {
        read_auto(
            r.auto_decisions,
            r.num_auto_decisions,
            r.auto_decision_method_tags,
            r.auto_row_bases,
            r.num_auto_row_bases,
            r.auto_row_basis_method_tags,
        )
    }

    fn read_auto(
        d: *mut crate::auto::EmpyreanAutoDecision,
        nd: usize,
        dt: *mut u8,
        b: *mut crate::auto::EmpyreanAutoRowBasis,
        nb: usize,
        bt: *mut u8,
    ) -> (Vec<String>, Vec<u8>, Vec<String>, Vec<u8>) {
        if d.is_null() {
            assert!(nd == 0 && nb == 0 && dt.is_null() && b.is_null() && bt.is_null());
            return (vec![], vec![], vec![], vec![]);
        }
        unsafe {
            (
                std::slice::from_raw_parts(d, nd)
                    .iter()
                    .map(decision_text)
                    .collect(),
                std::slice::from_raw_parts(dt, nd).to_vec(),
                std::slice::from_raw_parts(b, nb)
                    .iter()
                    .map(basis_text)
                    .collect(),
                std::slice::from_raw_parts(bt, nb).to_vec(),
            )
        }
    }

    #[test]
    fn auto_delivers_on_both_calls_what_propagate_delivers_and_an_explicit_method_none() {
        let ctx = context();
        let id = CString::new("grazer").unwrap();
        let orbits = [grazer(&id, true)];
        for tag in [
            crate::propagate::EMPYREAN_UNCERTAINTY_FIRST,
            crate::propagate::EMPYREAN_UNCERTAINTY_AUTO,
        ] {
            let methods = [method(tag)];
            let (want_decisions, want_bases) = propagated(&ctx, tag);

            let mut ip: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
            assert_eq!(
                impact_call(&ctx, &orbits, &methods, &mut ip),
                0,
                "{}",
                last_err()
            );
            let mut bp: EmpyreanBPlanesResult = unsafe { std::mem::zeroed() };
            assert_eq!(
                b_plane_call(&ctx, &orbits, &methods, &mut bp),
                0,
                "{}",
                last_err()
            );
            let got = [
                impact_auto(&ip),
                read_auto(
                    bp.auto_decisions,
                    bp.num_auto_decisions,
                    bp.auto_decision_method_tags,
                    bp.auto_row_bases,
                    bp.num_auto_row_bases,
                    bp.auto_row_basis_method_tags,
                ),
            ];
            for (decisions, d_tags, bases, b_tags) in got {
                if tag == crate::propagate::EMPYREAN_UNCERTAINTY_FIRST {
                    assert!(want_decisions.is_empty() && want_bases.is_empty());
                    assert!(
                        decisions.is_empty() && bases.is_empty(),
                        "none under an explicit method"
                    );
                    assert!(d_tags.is_empty() && b_tags.is_empty());
                } else {
                    assert_eq!(want_decisions.len(), 1);
                    assert_eq!(decisions, want_decisions);
                    assert_eq!(bases, want_bases);
                    assert_eq!(d_tags, vec![tag]);
                    assert_eq!(b_tags, vec![tag]);
                }
            }
            if tag == crate::propagate::EMPYREAN_UNCERTAINTY_AUTO {
                let basis = unsafe { &*ip.auto_row_bases };
                assert_eq!(
                    basis.climb,
                    crate::auto::EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION
                );
                assert!(
                    (0.28..0.34).contains(&basis.climb_destruction_probability),
                    "destruction probability {}",
                    basis.climb_destruction_probability
                );
            }
            unsafe { empyrean_compute_impact_probabilities_result_free(&mut ip) };
            unsafe { empyrean_compute_b_planes_result_free(&mut bp) };
            assert!(ip.auto_decisions.is_null() && ip.num_auto_decisions == 0);
            assert!(bp.auto_row_bases.is_null() && bp.num_auto_row_bases == 0);
        }
    }

    /// Method by method in call order, orbit by orbit in input order within a
    /// method, every method that was not `Auto` skipped: entry `k` is input
    /// orbit `k % num_orbits` under tag `k`.
    #[test]
    fn a_mixed_call_orders_the_auto_blocks_by_method_then_input_orbit() {
        let ctx = context();
        let (a, b) = (CString::new("a").unwrap(), CString::new("b").unwrap());
        let orbits = [grazer(&a, true), grazer(&b, true)];
        let methods = [
            method(crate::propagate::EMPYREAN_UNCERTAINTY_FIRST),
            method(crate::propagate::EMPYREAN_UNCERTAINTY_AUTO),
            method(crate::propagate::EMPYREAN_UNCERTAINTY_SECOND),
        ];
        let mut ip: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
        assert_eq!(
            impact_call(&ctx, &orbits, &methods, &mut ip),
            0,
            "{}",
            last_err()
        );
        let (decisions, d_tags, bases, b_tags) = impact_auto(&ip);
        assert_eq!(ip.num_auto_decisions, 2, "one Auto method times two orbits");
        assert_eq!(decisions.len(), 2);
        assert_eq!(bases.len(), 2);
        assert_eq!(d_tags, vec![crate::propagate::EMPYREAN_UNCERTAINTY_AUTO; 2]);
        assert_eq!(b_tags, d_tags);
        // Entry 1 is orbit 1: what that orbit alone gets.
        let alone = [grazer(&b, true)];
        let mut one: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
        let auto_only = [method(crate::propagate::EMPYREAN_UNCERTAINTY_AUTO)];
        assert_eq!(
            impact_call(&ctx, &alone, &auto_only, &mut one),
            0,
            "{}",
            last_err()
        );
        let (d1, _, b1, _) = impact_auto(&one);
        assert_eq!(decisions[1], d1[0]);
        assert_eq!(bases[1], b1[0]);
        unsafe { empyrean_compute_impact_probabilities_result_free(&mut ip) };
        unsafe { empyrean_compute_impact_probabilities_result_free(&mut one) };
    }

    // ── An encounter without its record, and a whole-call refusal ──────────

    /// The grazer's flyby with a 3000 km impact parameter, so it strikes the
    /// Earth, with a covariance that declares the z position exactly known
    /// when `flat` (a state coordinate Monte Carlo cannot draw from).
    fn impactor(id: &CString, flat: bool) -> EmpyreanOrbit {
        let mut o = grazer(id, false);
        let v = 30.0 * S_PER_DAY / KM_PER_AU;
        let r = ecl([-v, 3000.0 / KM_PER_AU, 0.0]);
        o.state.elements[..3].copy_from_slice(&r);
        let sigma = 1.0 / KM_PER_AU;
        for i in 0..3 {
            o.state.covariance[i][i] = if flat && i == 2 { 0.0 } else { sigma * sigma };
            o.state.covariance[i + 3][i + 3] = 1e-20;
        }
        o.state.has_covariance = 1;
        o
    }

    fn monte_carlo() -> EmpyreanUncertaintyMethod {
        let mut m = method(crate::propagate::EMPYREAN_UNCERTAINTY_MONTE_CARLO);
        m.mc_n_samples = 64;
        m.mc_seed_some = 1;
        m.mc_seed = 7;
        m
    }

    #[test]
    fn a_repeated_orbit_id_is_a_refused_input_through_propagate() {
        let ctx = context();
        let id = CString::new("twice").unwrap();
        let orbits = [impactor(&id, false), impactor(&id, false)];
        let mut cfg: crate::propagate::EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { crate::defaults::empyrean_propagation_config_default(&mut cfg) },
            0
        );
        let times = [T_CA + 1.0];
        let mut r: crate::propagate::EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            crate::propagate::empyrean_propagate(
                &ctx,
                orbits.as_ptr(),
                2,
                times.as_ptr(),
                1,
                &cfg,
                &mut r,
            )
        };
        assert_eq!(code, -1, "{}", last_err());
        assert!(last_err().contains("twice"), "{}", last_err());
    }

    #[test]
    fn a_zero_variance_impactor_is_refused_by_both_calls_under_monte_carlo_and_answers_first_order()
    {
        let ctx = context();
        let id = CString::new("flat impactor").unwrap();
        let orbits = [impactor(&id, true)];

        let mut ip: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
        let code = impact_call(&ctx, &orbits, &[monte_carlo()], &mut ip);
        let message = last_err();
        assert_eq!(code, -1, "the caller's input: {message}");
        assert!(message.contains("\"flat impactor\""), "{message}");
        assert!(!message.contains("orbit_0"), "no positional id: {message}");
        assert_eq!(located(), Some((0, "flat impactor".to_string())));
        assert!(ip.records.is_null() && ip.num_records == 0, "no record");

        let mut bp: EmpyreanBPlanesResult = unsafe { std::mem::zeroed() };
        let code = b_plane_call(&ctx, &orbits, &[monte_carlo()], &mut bp);
        let message = last_err();
        assert_eq!(code, -1, "{message}");
        assert!(message.contains("\"flat impactor\""), "{message}");
        assert!(!message.contains("orbit_0"), "no positional id: {message}");
        assert_eq!(located(), Some((0, "flat impactor".to_string())));
        assert!(bp.records.is_null() && bp.num_records == 0, "no record");

        let first = [method(EMPYREAN_UNCERTAINTY_FIRST)];
        let mut ip: EmpyreanImpactProbabilitiesResult = unsafe { std::mem::zeroed() };
        let code = impact_call(&ctx, &orbits, &first, &mut ip);
        assert_eq!(code, 0, "{}", last_err());
        assert_eq!(ip.num_records, 1, "first order answers with its record");
        unsafe { empyrean_compute_impact_probabilities_result_free(&mut ip) };
        let mut bp: EmpyreanBPlanesResult = unsafe { std::mem::zeroed() };
        let code = b_plane_call(&ctx, &orbits, &first, &mut bp);
        assert_eq!(code, 0, "{}", last_err());
        assert_eq!(bp.num_records, 1);
        unsafe { empyrean_compute_b_planes_result_free(&mut bp) };
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    use empyrean_core::Error as E;

    fn positional(id: &str) -> Option<usize> {
        id.strip_prefix("orbit_").and_then(|t| t.parse().ok())
    }

    /// Every refusal that names orbits, as (error, index it places). Add a
    /// variant here and in `first_refused_orbit`. The structs these name are
    /// `#[non_exhaustive]`, so a case here names none (and places none); the
    /// placement of a named orbit is asserted end to end by
    /// `a_bare_orbit_refuses_the_impact_call_by_name_and_the_b_plane_call_answers`
    /// and `a_zero_variance_orbit_is_refused_by_both_calls_under_monte_carlo`.
    fn cases() -> Vec<(E, Option<usize>)> {
        vec![
            (
                E::EncountersWithoutRecord {
                    entry_point: "compute_b_planes",
                    method: empyrean_core::propagation::UncertaintyMethod::First,
                    requested: 2,
                    encounters: vec![],
                },
                None,
            ),
            (
                E::OrbitsNotAssessed {
                    entry_point: "compute_impact_probabilities",
                    method: empyrean_core::propagation::UncertaintyMethod::First,
                    requested: 2,
                    orbits: vec![],
                },
                None,
            ),
            (
                E::OrbitsWithoutCovariance {
                    entry_point: "compute_impact_probabilities",
                    requested: 4,
                    orbits: vec![],
                },
                None,
            ),
        ]
    }

    #[test]
    fn a_refusal_that_names_an_orbit_places_it() {
        for (e, want) in cases() {
            assert_eq!(first_refused_orbit(&e, positional), want, "{e}");
        }
    }
}
