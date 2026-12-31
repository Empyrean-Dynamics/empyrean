//! Close-approach impact probability and B-plane geometry.
//!
//! Two entry points on [`Context`] live here:
//! [`Context::compute_impact_probabilities`] and
//! [`Context::compute_b_planes`]. Both run one full propagation per
//! supplied [`UncertaintyMethod`] and return tagged result rows so a
//! consumer can compare linear, second-order, and Monte-Carlo
//! breakdowns on the same encounter.
//!
//! # Example: Apophis 2029 with three methods
//!
//! ```no_run
//! use empyrean::{Context, Epoch, Origin, UncertaintyMethod};
//!
//! let ctx = Context::from_data_dir(None)?;
//! let batch = empyrean::query_sbdb(&["99942"], None)?;
//!
//! // 2031-07, well past the 2029-04 deep flyby.
//! let end_epoch = Epoch::from_mjd_tdb(63000.0);
//! let methods = vec![
//!     UncertaintyMethod::FirstOrder,
//!     UncertaintyMethod::SecondOrder,
//!     UncertaintyMethod::monte_carlo(100_000),
//! ];
//! let body_filter = vec![Origin::EARTH, Origin::MOON];
//!
//! let ips = ctx.compute_impact_probabilities(
//!     &batch.orbits, end_epoch, &methods, &body_filter,
//! )?;
//! for r in &ips {
//!     println!(
//!         "{:?} on {:?}: linear={:.3e}, 2nd-order={:.3e}, MC={:.3e}",
//!         r.method, r.body, r.ip_linear, r.ip_second_order, r.ip_mc,
//!     );
//! }
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! # Sanity-checking the IP estimates
//!
//! On a screened-in object, compare the per-method values:
//!
//! - All three within an order of magnitude → the linear gate is
//!   trustworthy.
//! - `ip_second_order` ≪ `ip_linear` → the linear approximation
//!   over-estimates; the second-order correction shrinks the encounter
//!   ellipse.
//! - Monte-Carlo diverges from both → tail probabilities matter;
//!   report the MC value.
//!
//! For close-encounter geometry interpretation (the Kizner
//! \\((B\\cdot T, B\\cdot R)\\) axes, gravitational focusing, the impact criterion
//! \\(|B| < R_\\mathrm{eff}\\)), see [`BPlane`].

use crate::context::Context;
use crate::coordinate::Origin;
use crate::encounter::PlaneRefusal;
use crate::error::{Error, Result};
use crate::orbit::Orbit;
use crate::propagate::UncertaintyMethod;
use std::ffi::CStr;

/// One impact-probability record produced by a single
/// [`UncertaintyMethod`] propagation.
///
/// All distances are denominated in both au and km as the field
/// names indicate. Method-specific fields (`ip_second_order`,
/// `ip_agm`, `ip_mc`, `mc_n_samples`, `mc_n_impacts`) carry
/// `f64::NAN` / 0 sentinels for rows where the producing method
/// didn't compute them, e.g. Monte-Carlo sample counts are 0 on a
/// linear-method row.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactProbability {
    /// Method that produced this record.
    pub method: UncertaintyMethod,
    /// Orbit-hypothesis identifier (matches the input `Orbit.orbit_id`).
    pub orbit_id: String,
    /// Physical-object identifier (empty when the input had no `object_id`).
    pub object_id: String,
    /// Body the impact probability was computed against.
    pub body: Origin,
    /// Epoch of closest approach.
    pub epoch: crate::Epoch,
    /// Closest-approach geocentric (or body-centric) distance at the
    /// nominal trajectory (au).
    pub miss_distance_au: f64,
    /// Closest-approach distance (km).
    pub miss_distance_km: f64,
    /// The body's physical radius (au), not the gravitationally focused
    /// radius. The impact probability is computed against the focused
    /// radius, which [`BPlane::effective_radius_km`] reports.
    pub effective_radius_au: f64,
    /// The body's physical radius (km); see
    /// [`effective_radius_au`](Self::effective_radius_au).
    pub effective_radius_km: f64,
    /// 1σ uncertainty along the miss-distance direction, linearised (au).
    pub sigma_distance_au: f64,
    /// 1σ uncertainty along the miss-distance direction, linearised (km).
    pub sigma_distance_km: f64,
    /// Linear (Φ Σ Φᵀ-mapped) impact probability. It is the linear
    /// probability on every row, a sigma-point row included: that method's
    /// own probability is [`ip_sigma_point`](Self::ip_sigma_point).
    pub ip_linear: f64,
    /// Encounter relative velocity (au/day).
    pub relative_velocity_au_day: f64,
    /// Park-Scheeres second-order Gaussian IP. NaN when the producing
    /// method was first-order only.
    pub ip_second_order: f64,
    /// Local nonlinearity diagnostic at the close-approach epoch.
    /// Included for completeness; do not use for method selection.
    pub nonlinearity: f64,
    /// Adaptive Gaussian Mixture impact probability. NaN when the
    /// producing method was not AGM.
    pub ip_agm: f64,
    /// Monte-Carlo impact-probability fraction
    /// (`mc_n_impacts / mc_n_samples`). NaN when the producing method
    /// was not Monte Carlo.
    pub ip_mc: f64,
    /// Total Monte-Carlo samples drawn (0 on non-MC rows).
    pub mc_n_samples: u64,
    /// Of those samples, how many impacted (0 on non-MC rows).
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
    /// The sigma-point method's own impact probability: the bivariate
    /// normal over the focused disc under the sigma-point moment on the
    /// b-plane. NaN on every row of another method, and on a sigma-point row
    /// the engine refused one for. [`ip_linear`](Self::ip_linear) is always
    /// the linear probability, never this one.
    pub ip_sigma_point: f64,
}

/// Whether a B-plane row carries its uncertainty.
///
/// Every row states it, so a consumer reading `cov_b_plane` never has to
/// infer from NaN whether the covariance is missing because the orbit
/// declared none or because the engine withheld it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BPlaneUncertaintyStatus {
    /// The plane's covariance and ellipse are delivered.
    Delivered,
    /// The orbit declared no covariance, so the row carries the nominal
    /// encounter only: [`Context::compute_b_planes`] answers for such an orbit
    /// with its nominal plane (an impact probability, which needs a
    /// covariance, is refused for it by
    /// [`Context::compute_impact_probabilities`]).
    NoCovarianceDeclared,
    /// The orbit carries a covariance but the engine delivered no plane
    /// uncertainty for this row; the covariance and ellipse fields are
    /// NaN.
    Withheld,
}

impl BPlaneUncertaintyStatus {
    pub(crate) fn from_ffi(code: u8) -> Result<Self> {
        match code {
            empyrean_sys::EMPYREAN_BPLANE_UNCERTAINTY_DELIVERED => Ok(Self::Delivered),
            empyrean_sys::EMPYREAN_BPLANE_UNCERTAINTY_NO_COVARIANCE_DECLARED => {
                Ok(Self::NoCovarianceDeclared)
            }
            empyrean_sys::EMPYREAN_BPLANE_UNCERTAINTY_WITHHELD => Ok(Self::Withheld),
            other => Err(Error::invalid_input(format!(
                "C ABI returned unknown B-plane uncertainty status {other}"
            ))),
        }
    }

    /// The stable lowercase name: `"delivered"`, `"no_covariance_declared"`
    /// or `"withheld"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Delivered => "delivered",
            Self::NoCovarianceDeclared => "no_covariance_declared",
            Self::Withheld => "withheld",
        }
    }
}

/// One B-plane breakdown for a single close approach.
///
/// The B-plane is the encounter plane perpendicular to the incoming
/// asymptote. Coordinates follow Kizner's \\((B\\cdot T, B\\cdot R)\\)
/// convention with the handedness JPL documents for Horizons: the **T axis**
/// lies in the ecliptic J2000 plane, toward decreasing celestial
/// longitude; the **R axis** points toward decreasing celestial latitude
/// (south); the **S axis** runs along the incoming asymptote, and the B
/// vector is where the asymptote pierces the plane. This is not the
/// \\((\\xi, \\zeta)\\) target-plane frame of Öpik's theory, whose axes are
/// set by the planet's heliocentric velocity. `B·T` and `B·R` are the
/// two coordinates of the miss in that frame.
///
/// # Impact criterion and gravitational focusing
///
/// An encounter impacts the body when
/// \\(|B| < R_\\mathrm{eff}\\), where the effective radius is the
/// geometric body radius inflated by the body's own gravity:
///
/// \\[
///   R_\\mathrm{eff}^2 = R^2 \\left(1 + \\frac{v_\\mathrm{esc}^2}{v_\\infty^2}\\right)
/// \\]
///
/// with \\(v_\\mathrm{esc}\\) the body's surface escape velocity
/// (Earth: 11.2 km/s) and \\(v_\\infty\\) the encounter's hyperbolic
/// excess velocity ([`v_inf_km_s`](Self::v_inf_km_s)). For a typical
/// NEA encounter at \\(v_\\infty \\sim 10\\) km/s the effective
/// radius is ≈ 1.4× the body radius; for slow encounters at
/// \\(v_\\infty \\sim 5\\) km/s it grows to ≈ 2× the body radius.
///
/// The `effective_radius_km` field carries the focused radius the
/// engine actually used; `body_radius_km` is the geometric radius for
/// reference.
///
/// # Reading the 3σ ellipse
///
/// The encounter uncertainty projects onto the B-plane as an ellipse;
/// [`semi_major_3sig_km`](Self::semi_major_3sig_km),
/// [`semi_minor_3sig_km`](Self::semi_minor_3sig_km), and
/// [`ellipse_angle_rad`](Self::ellipse_angle_rad) describe its 3σ
/// boundary (semi-axes in km, rotation in radians from +T).
/// Compare the ellipse semi-axes to `effective_radius_km`: when the
/// ellipse is small relative to \\(R_\\mathrm{eff}\\), the linear
/// impact probability is meaningful; when it spans many \\(R_\\mathrm{eff}\\),
/// reach for the second-order or sample-based methods.
#[derive(Debug, Clone, PartialEq)]
pub struct BPlane {
    /// Identifier of the orbit this plane belongs to, as passed in with
    /// the input orbits.
    pub orbit_id: String,
    /// Whether this row's uncertainty is delivered. See
    /// [`BPlaneUncertaintyStatus`].
    pub uncertainty_status: BPlaneUncertaintyStatus,
    /// Method that produced this record.
    pub method: UncertaintyMethod,
    /// Body the encounter is relative to.
    pub body: Origin,
    /// Epoch of closest approach.
    pub epoch: crate::Epoch,
    /// `B · T`: along-track encounter coordinate (km).
    pub b_dot_t_km: f64,
    /// `B · R`: cross-track encounter coordinate (km).
    pub b_dot_r_km: f64,
    /// Magnitude of the B vector (km).
    pub b_mag_km: f64,
    /// Hyperbolic-excess velocity v∞ at the encounter (km/s).
    pub v_inf_km_s: f64,
    /// The radius the miss is compared against (km). On the asymptotic
    /// plane it is the effective radius, the body radius inflated for
    /// gravitational focusing, `R_eff² = R² (1 + v_esc² / v_inf²)`; on a
    /// periapsis plane it is the physical radius.
    pub effective_radius_km: f64,
    /// Geometric body radius (km).
    pub body_radius_km: f64,
    /// Projected B-plane covariance `[σ_TT, σ_TR, σ_RR]` (km²);
    /// `[NaN, NaN, NaN]` when no projected covariance is available.
    pub cov_b_plane: [f64; 3],
    /// 3σ encounter-ellipse semi-major axis on the B-plane (km).
    pub semi_major_3sig_km: f64,
    /// 3σ encounter-ellipse semi-minor axis on the B-plane (km).
    pub semi_minor_3sig_km: f64,
    /// 3σ ellipse rotation angle (radians from the +T axis).
    pub ellipse_angle_rad: f64,
    /// Linear (Φ Σ Φᵀ-mapped) impact probability for this encounter.
    pub ip_linear: f64,
    /// Why the plane carries no uncertainty, or `None` when its uncertainty
    /// is delivered. An orbit that declares no covariance delivers its
    /// nominal plane with [`PlaneRefusalKind::NoCovarianceDeclared`] here and
    /// every uncertainty field NaN, never zero.
    ///
    /// [`PlaneRefusalKind::NoCovarianceDeclared`]: crate::PlaneRefusalKind::NoCovarianceDeclared
    pub plane_refusal: Option<PlaneRefusal>,
}

/// A typed warning and the method whose run raised it.
#[derive(Debug, Clone, PartialEq)]
pub struct MethodWarning {
    /// The method whose propagation raised the warning.
    pub method: UncertaintyMethod,
    /// The warning, exactly as [`Context::propagate`](crate::Context::propagate)
    /// delivers it.
    pub warning: crate::PropagationWarning,
}

/// What one `Auto` method of an impact or B-plane call decided, in the
/// vocabulary [`Context::propagate`](crate::Context::propagate) delivers it:
/// each orbit's [`AutoDecision`](crate::AutoDecision) and the
/// [`AutoRowBasis`](crate::AutoRowBasis) of the row the call asked.
#[derive(Debug, Clone, PartialEq)]
pub struct MethodAuto {
    /// The `Auto` method whose run this states.
    pub method: UncertaintyMethod,
    /// What `Auto` decided, one entry per input orbit in input order, exactly
    /// as [`PropagationResult::auto_decisions`](crate::PropagationResult)
    /// delivers it. Where `Auto` states the destruction probability: a row
    /// climbed to Monte Carlo past an encounter that may have destroyed the
    /// object names it in [`row_bases`](Self::row_bases).
    pub decisions: Vec<Option<crate::AutoDecision>>,
    /// Why the row of each input orbit carries the rung it does, one entry per
    /// input orbit in input order (the call asks one epoch, so each orbit has
    /// one row), exactly as
    /// [`PropagatedState::auto_basis`](crate::PropagatedState) delivers it.
    pub row_bases: Vec<Option<crate::AutoRowBasis>>,
}

macro_rules! rows_with_warnings {
    ($(#[$meta:meta])* $name:ident, $row:ty) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            /// The rows, in the engine's order (method by method).
            pub rows: Vec<$row>,
            /// Every typed warning the methods' runs raised, each with the
            /// method that raised it, in the engine's order. Empty when the
            /// runs raised none.
            pub warnings: Vec<MethodWarning>,
            /// What `Auto` decided, one entry per method of the call that was
            /// `Auto`, in the order of the call's methods. Empty when no
            /// method was `Auto`: under an explicit method the engine states
            /// no decision and no basis, and says so by delivering none.
            pub auto: Vec<MethodAuto>,
        }

        impl std::ops::Deref for $name {
            type Target = [$row];
            fn deref(&self) -> &[$row] {
                &self.rows
            }
        }

        impl IntoIterator for $name {
            type Item = $row;
            type IntoIter = std::vec::IntoIter<$row>;
            fn into_iter(self) -> Self::IntoIter {
                self.rows.into_iter()
            }
        }

        impl<'a> IntoIterator for &'a $name {
            type Item = &'a $row;
            type IntoIter = std::slice::Iter<'a, $row>;
            fn into_iter(self) -> Self::IntoIter {
                self.rows.iter()
            }
        }
    };
}

rows_with_warnings! {
    /// The impact probabilities of [`Context::compute_impact_probabilities`]
    /// beside the warnings its runs raised.
    ImpactProbabilities, ImpactProbability
}

rows_with_warnings! {
    /// The B-planes of [`Context::compute_b_planes`] beside the warnings its
    /// runs raised.
    BPlanes, BPlane
}

/// Read the warnings an impact or B-plane result owns, each with its method.
fn read_method_warnings(
    warnings: *const empyrean_sys::EmpyreanPropagationWarning,
    tags: *const u8,
    n: usize,
    request: crate::TimeScale,
) -> Result<Vec<MethodWarning>> {
    let ws = crate::warnings::read_warnings(warnings, n, request)?;
    if ws.is_empty() {
        return Ok(Vec::new());
    }
    if tags.is_null() {
        return Err(Error::invalid_input(
            "C ABI returned warnings without their method tags",
        ));
    }
    let tags = unsafe { std::slice::from_raw_parts(tags, n) };
    Ok(ws
        .into_iter()
        .zip(tags)
        .map(|(warning, tag)| MethodWarning {
            method: method_from_tag(*tag),
            warning,
        })
        .collect())
}

/// Read what `Auto` decided from an impact or B-plane result: the C arrays
/// run method by method, `num_orbits` entries to a method, in input order, so
/// entry `k` is input orbit `k % num_orbits` under the tag at `k`.
#[allow(clippy::too_many_arguments)]
fn read_method_auto(
    decisions: *const empyrean_sys::EmpyreanAutoDecision,
    n_decisions: usize,
    decision_tags: *const u8,
    bases: *const empyrean_sys::EmpyreanAutoRowBasis,
    n_bases: usize,
    basis_tags: *const u8,
    num_orbits: usize,
    request: crate::TimeScale,
) -> Result<Vec<MethodAuto>> {
    if n_decisions == 0 && n_bases == 0 {
        return Ok(Vec::new());
    }
    if decisions.is_null()
        || bases.is_null()
        || decision_tags.is_null()
        || basis_tags.is_null()
        || n_decisions != n_bases
        || num_orbits == 0
        || !n_decisions.is_multiple_of(num_orbits)
    {
        return Err(Error::invalid_input(format!(
            "C ABI returned {n_decisions} Auto decisions and {n_bases} row bases for {num_orbits} orbits"
        )));
    }
    let decisions = unsafe { std::slice::from_raw_parts(decisions, n_decisions) };
    let bases = unsafe { std::slice::from_raw_parts(bases, n_bases) };
    let decision_tags = unsafe { std::slice::from_raw_parts(decision_tags, n_decisions) };
    let basis_tags = unsafe { std::slice::from_raw_parts(basis_tags, n_bases) };
    let mut out = Vec::with_capacity(n_decisions / num_orbits);
    for block in 0..n_decisions / num_orbits {
        let range = block * num_orbits..(block + 1) * num_orbits;
        let tag = decision_tags[range.start];
        if decision_tags[range.clone()]
            .iter()
            .chain(&basis_tags[range.clone()])
            .any(|t| *t != tag)
        {
            return Err(Error::invalid_input(format!(
                "C ABI returned Auto statements whose method tags change inside the block of {num_orbits} orbits at {}",
                range.start
            )));
        }
        out.push(MethodAuto {
            method: method_from_tag(tag),
            decisions: decisions[range.clone()]
                .iter()
                .map(|d| crate::AutoDecision::from_ffi(d, request))
                .collect::<Result<_>>()?,
            row_bases: bases[range]
                .iter()
                .map(|b| crate::AutoRowBasis::from_ffi(b, request))
                .collect::<Result<_>>()?,
        });
    }
    Ok(out)
}

fn method_from_tag(tag: u8) -> UncertaintyMethod {
    match tag {
        0 => UncertaintyMethod::FirstOrder,
        1 => UncertaintyMethod::SecondOrder,
        2 => UncertaintyMethod::sigma_point(),
        3 => UncertaintyMethod::monte_carlo(1000),
        // Tag 4 = Auto (adaptive per-CA-window regime selection). Without
        // this arm, Auto IP / B-plane results were silently relabelled
        // FirstOrder on readback; the IP value was correct but the
        // reported method was wrong.
        4 => UncertaintyMethod::auto(),
        // Tag 5 = GaussianMixture (AGM). Without this arm, a mixture IP /
        // B-plane row was silently relabelled FirstOrder on readback (the
        // `ip_agm` value was correct but the reported method was wrong),
        // the same mislabel the Auto arm above fixes.
        5 => UncertaintyMethod::gaussian_mixture(),
        _ => UncertaintyMethod::FirstOrder,
    }
}

unsafe fn cstr_to_string(p: *mut std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

impl Context {
    /// Compute impact probabilities for a batch of orbits over a
    /// propagation window, one full propagation per supplied
    /// [`UncertaintyMethod`]. The flat output array carries the
    /// method tag on each row so a downstream consumer can group by
    /// `(method, body, orbit_id)`.
    ///
    /// # Body filter
    ///
    /// `body_filter` selects which bodies to test for close approach
    /// and impact. Pass an empty slice to monitor every solid body the
    /// engine ships ephemerides for: Mercury, Venus, Earth, Moon,
    /// Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto (gas-giant
    /// barycenters as a proxy for the planet, since DE440 ships only
    /// the barycenter). The Sun is intentionally excluded: IP against
    /// the Sun is not meaningful at the wrapper API level.
    ///
    /// For planetary-defense work, the typical filter is
    /// `&[Origin::EARTH, Origin::MOON]`; for spacecraft mission
    /// analysis, target the body of interest plus its primary.
    ///
    /// # Errors
    ///
    /// An orbit the engine refuses or cannot fly has no events, so its
    /// missing rows would read as "no impact risk". Each method's run is
    /// read before any row: when any orbit of it failed, the call returns
    /// an [`Error`](crate::Error) whose message names every failed orbit by
    /// its `orbit_id` with the engine's reason, whose
    /// [`orbit_index`](crate::Error::orbit_index) and
    /// [`orbit_id`](crate::Error::orbit_id) place the first of them, and
    /// whose [`code`](crate::Error::code) is `-1` for a refused input (an
    /// orbit whose state sits on a perturber's own ephemeris and declares a
    /// covariance the SPK substitution cannot transport, a malformed
    /// declared joint) and `-4` for a flight that could not be carried
    /// through. An orbit that propagated and met no encounter is not a
    /// failure: it has no row, and that absence means no qualifying close
    /// approach.
    ///
    /// An impact probability is the share of an orbit's uncertainty that
    /// meets the body, so an orbit that declares no covariance has none. A
    /// batch holding any such orbit is refused before anything flies, under
    /// every method: the error's [`code`](crate::Error::code) is `-1`, its
    /// message names every such orbit by its `orbit_id`, and its
    /// [`orbit_index`](crate::Error::orbit_index) and
    /// [`orbit_id`](crate::Error::orbit_id) place the first. Use
    /// [`Self::compute_b_planes`] for such an orbit's nominal close approach.
    ///
    /// A close approach or an impact of any orbit that the run formed no record
    /// for would read as "no close approach", so the call refuses it too, with
    /// no row: the message names every such encounter by its `orbit_id`, body,
    /// epoch and event, and the error places the first. Under Monte Carlo an
    /// orbit whose declared covariance the engine refuses as the source of its
    /// draws (a coordinate declared exactly known, say) has no member and no
    /// record, and the call refuses it first, even when it meets no body. The
    /// [`code`](crate::Error::code) is the cause's category: `-1` for a
    /// covariance the engine refused as an input or an impact stated under a
    /// capture (which [`Context::propagate`](Context::propagate)
    /// delivers), `-4` when the flight or the ensemble failed. A repeated
    /// `orbit_id` is refused with `-1`. A failure of the call itself takes its
    /// own category: `-1` for a refused input (an empty request), `-2` for data
    /// the context does not carry, `-4` for a flight that did not converge.
    ///
    /// The call takes no integrator settings: it flies the engine's own
    /// tolerance, `1e-9`, not the `1e-7` an unset `epsilon` means in
    /// [`Context::propagate`](Context::propagate).
    ///
    /// # What `Auto` decided
    ///
    /// For every method of the call that is
    /// [`UncertaintyMethod::Auto`], [`ImpactProbabilities::auto`] carries a
    /// [`MethodAuto`]: each orbit's decision and the basis of its row, as
    /// [`Context::propagate`](crate::Context::propagate) delivers them. Where
    /// `Auto` states the destruction probability, it is there and not among
    /// the warnings. The list is empty when no method was `Auto`.
    pub fn compute_impact_probabilities(
        &self,
        orbits: &[Orbit],
        end_epoch: crate::Epoch,
        methods: &[UncertaintyMethod],
        body_filter: &[Origin],
    ) -> Result<ImpactProbabilities> {
        let end_mjd_tdb = end_epoch.mjd_tdb()?;
        let mut _orbit_keep: Vec<crate::orbit::OrbitFfiKeep> = Vec::with_capacity(orbits.len());
        let ffi_orbits: Vec<_> = orbits
            .iter()
            .map(|o| {
                let (ffi, keep) = o.to_ffi_with_keep()?;
                _orbit_keep.push(keep);
                Ok(ffi)
            })
            .collect::<Result<Vec<_>>>()?;
        let ffi_methods: Vec<_> = methods.iter().map(UncertaintyMethod::to_ffi).collect();
        let body_filter_naif: Vec<i32> = body_filter.iter().map(|o| o.naif_id()).collect();
        let mut ffi_result = empyrean_sys::EmpyreanImpactProbabilitiesResult {
            records: std::ptr::null_mut(),
            num_records: 0,
            warnings: std::ptr::null_mut(),
            num_warnings: 0,
            warning_method_tags: std::ptr::null_mut(),
            auto_decisions: std::ptr::null_mut(),
            num_auto_decisions: 0,
            auto_decision_method_tags: std::ptr::null_mut(),
            auto_row_bases: std::ptr::null_mut(),
            num_auto_row_bases: 0,
            auto_row_basis_method_tags: std::ptr::null_mut(),
        };
        let code = unsafe {
            empyrean_sys::empyrean_compute_impact_probabilities(
                self.as_raw(),
                ffi_orbits.as_ptr(),
                ffi_orbits.len(),
                end_mjd_tdb,
                ffi_methods.as_ptr(),
                ffi_methods.len(),
                if body_filter_naif.is_empty() {
                    std::ptr::null()
                } else {
                    body_filter_naif.as_ptr()
                },
                body_filter_naif.len(),
                &mut ffi_result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }

        let n = ffi_result.num_records;
        let mut out = Vec::with_capacity(n);
        if !ffi_result.records.is_null() && n > 0 {
            for i in 0..n {
                let rec = unsafe { &*ffi_result.records.add(i) };
                let body = Origin::from_naif_id(rec.body_naif_id).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "C ABI returned unknown NAIF id for body: {}",
                        rec.body_naif_id
                    ))
                })?;
                out.push(ImpactProbability {
                    method: method_from_tag(rec.method_tag),
                    orbit_id: unsafe { cstr_to_string(rec.orbit_id) },
                    object_id: unsafe { cstr_to_string(rec.object_id) },
                    body,
                    // Engine-found close-approach instant, returned in the
                    // scale of the request's `end_epoch` argument.
                    epoch: crate::Epoch::from_mjd_tdb(rec.epoch_mjd_tdb)
                        .to_scale(end_epoch.scale())?,
                    miss_distance_au: rec.miss_distance_au,
                    miss_distance_km: rec.miss_distance_km,
                    effective_radius_au: rec.effective_radius_au,
                    effective_radius_km: rec.effective_radius_km,
                    sigma_distance_au: rec.sigma_distance_au,
                    sigma_distance_km: rec.sigma_distance_km,
                    ip_linear: rec.ip_linear,
                    relative_velocity_au_day: rec.relative_velocity_au_day,
                    ip_second_order: rec.ip_second_order,
                    nonlinearity: rec.nonlinearity,
                    ip_agm: rec.ip_agm,
                    ip_mc: rec.ip_mc,
                    mc_n_samples: rec.mc_n_samples,
                    mc_n_impacts: rec.mc_n_impacts,
                    impact_latitude_deg: rec.impact_latitude_deg,
                    impact_longitude_deg: rec.impact_longitude_deg,
                    impact_altitude_km: rec.impact_altitude_km,
                    mc_interval_lo: rec.mc_interval_lo,
                    mc_interval_hi: rec.mc_interval_hi,
                    mean_distance_second_order_au: rec.mean_distance_second_order_au,
                    sigma_distance_second_order_au: rec.sigma_distance_second_order_au,
                    skewness: rec.skewness,
                    gradient: rec.gradient,
                    distance_hessian: rec.distance_hessian,
                    agm_components: rec.agm_components,
                    ip_sigma_point: rec.ip_sigma_point,
                });
            }
        }
        let warnings = read_method_warnings(
            ffi_result.warnings,
            ffi_result.warning_method_tags,
            ffi_result.num_warnings,
            end_epoch.scale(),
        );
        let auto = read_method_auto(
            ffi_result.auto_decisions,
            ffi_result.num_auto_decisions,
            ffi_result.auto_decision_method_tags,
            ffi_result.auto_row_bases,
            ffi_result.num_auto_row_bases,
            ffi_result.auto_row_basis_method_tags,
            orbits.len(),
            end_epoch.scale(),
        );
        unsafe { empyrean_sys::empyrean_compute_impact_probabilities_result_free(&mut ffi_result) };
        Ok(ImpactProbabilities {
            rows: out,
            warnings: warnings?,
            auto: auto?,
        })
    }

    /// Compute the B-plane geometry breakdown for every close
    /// approach detected during one propagation per supplied
    /// [`UncertaintyMethod`].
    ///
    /// `body_filter` follows the same convention as
    /// [`Self::compute_impact_probabilities`]: pass an empty slice to
    /// monitor every solid body, or a specific subset (typically
    /// `&[Origin::EARTH]` for planetary-defense work).
    ///
    /// # Errors
    ///
    /// Exactly as [`Self::compute_impact_probabilities`]: a run with any
    /// failed orbit returns no row and an error naming every failed orbit
    /// by its `orbit_id` with the engine's reason, code `-1` for a refused
    /// input and `-4` for a flight that could not be carried through. An
    /// orbit that propagated and met no close approach is not a failure: it
    /// has no row, and that absence means no close approach. A close approach
    /// whose record withholds its plane refuses the call too, rather than
    /// returning a row without a plane, and so does a periapsis or an impact
    /// the run formed no record for (the message names every such encounter by
    /// its `orbit_id`, body, epoch and event; code `-1` where the engine
    /// refused the orbit's declared covariance as an input, `-4` where the
    /// flight or the ensemble failed). An orbit that declares no covariance is not refused: its row is
    /// the nominal close approach. The call takes no integrator settings: it
    /// flies the engine's own tolerance, `1e-9`, not the `1e-7` an unset
    /// `epsilon` means in
    /// [`Context::propagate`](Context::propagate).
    ///
    /// # What `Auto` decided
    ///
    /// As for [`Self::compute_impact_probabilities`]: [`BPlanes::auto`].
    pub fn compute_b_planes(
        &self,
        orbits: &[Orbit],
        end_epoch: crate::Epoch,
        methods: &[UncertaintyMethod],
        body_filter: &[Origin],
    ) -> Result<BPlanes> {
        let end_mjd_tdb = end_epoch.mjd_tdb()?;
        let mut _orbit_keep: Vec<crate::orbit::OrbitFfiKeep> = Vec::with_capacity(orbits.len());
        let ffi_orbits: Vec<_> = orbits
            .iter()
            .map(|o| {
                let (ffi, keep) = o.to_ffi_with_keep()?;
                _orbit_keep.push(keep);
                Ok(ffi)
            })
            .collect::<Result<Vec<_>>>()?;
        let ffi_methods: Vec<_> = methods.iter().map(UncertaintyMethod::to_ffi).collect();
        let body_filter_naif: Vec<i32> = body_filter.iter().map(|o| o.naif_id()).collect();
        let mut ffi_result = empyrean_sys::EmpyreanBPlanesResult {
            records: std::ptr::null_mut(),
            num_records: 0,
            warnings: std::ptr::null_mut(),
            num_warnings: 0,
            warning_method_tags: std::ptr::null_mut(),
            auto_decisions: std::ptr::null_mut(),
            num_auto_decisions: 0,
            auto_decision_method_tags: std::ptr::null_mut(),
            auto_row_bases: std::ptr::null_mut(),
            num_auto_row_bases: 0,
            auto_row_basis_method_tags: std::ptr::null_mut(),
        };
        let code = unsafe {
            empyrean_sys::empyrean_compute_b_planes(
                self.as_raw(),
                ffi_orbits.as_ptr(),
                ffi_orbits.len(),
                end_mjd_tdb,
                ffi_methods.as_ptr(),
                ffi_methods.len(),
                if body_filter_naif.is_empty() {
                    std::ptr::null()
                } else {
                    body_filter_naif.as_ptr()
                },
                body_filter_naif.len(),
                &mut ffi_result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }

        let n = ffi_result.num_records;
        let mut out = Vec::with_capacity(n);
        if !ffi_result.records.is_null() && n > 0 {
            for i in 0..n {
                let rec = unsafe { &*ffi_result.records.add(i) };
                let body_str = unsafe { cstr_to_string(rec.body) };
                let body: Origin = body_str.parse().map_err(|_| {
                    Error::invalid_input(format!(
                        "C ABI returned unrecognized body name: {body_str:?}"
                    ))
                })?;
                out.push(BPlane {
                    orbit_id: unsafe { cstr_to_string(rec.orbit_id) },
                    uncertainty_status: BPlaneUncertaintyStatus::from_ffi(rec.uncertainty_status)?,
                    method: method_from_tag(rec.method_tag),
                    body,
                    // Engine-found close-approach instant, returned in the
                    // scale of the request's `end_epoch` argument.
                    epoch: crate::Epoch::from_mjd_tdb(rec.epoch_mjd_tdb)
                        .to_scale(end_epoch.scale())?,
                    b_dot_t_km: rec.b_dot_t_km,
                    b_dot_r_km: rec.b_dot_r_km,
                    b_mag_km: rec.b_mag_km,
                    v_inf_km_s: rec.v_inf_km_s,
                    effective_radius_km: rec.effective_radius_km,
                    body_radius_km: rec.body_radius_km,
                    cov_b_plane: rec.cov_b_plane,
                    semi_major_3sig_km: rec.semi_major_3sig_km,
                    semi_minor_3sig_km: rec.semi_minor_3sig_km,
                    ellipse_angle_rad: rec.ellipse_angle_rad,
                    ip_linear: rec.ip_linear,
                    plane_refusal: PlaneRefusal::from_ffi(
                        rec.plane_refusal,
                        rec.plane_disc_refusal,
                        rec.plane_refusal_message,
                    )?,
                });
            }
        }
        let warnings = read_method_warnings(
            ffi_result.warnings,
            ffi_result.warning_method_tags,
            ffi_result.num_warnings,
            end_epoch.scale(),
        );
        let auto = read_method_auto(
            ffi_result.auto_decisions,
            ffi_result.num_auto_decisions,
            ffi_result.auto_decision_method_tags,
            ffi_result.auto_row_bases,
            ffi_result.num_auto_row_bases,
            ffi_result.auto_row_basis_method_tags,
            orbits.len(),
            end_epoch.scale(),
        );
        unsafe { empyrean_sys::empyrean_compute_b_planes_result_free(&mut ffi_result) };
        Ok(BPlanes {
            rows: out,
            warnings: warnings?,
            auto: auto?,
        })
    }
}
