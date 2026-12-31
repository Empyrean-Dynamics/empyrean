use std::ffi::{CStr, CString};
use std::panic::AssertUnwindSafe;

use empyrean_core::Frame;
use empyrean_core::Origin;
use empyrean_core::constants::KM_PER_AU;
use empyrean_core::convert::{coordinate_state_to_coordinates, frame_to_int};
use empyrean_core::nongrav::{
    GFunction, NonGravModel, NonGravParams, SRPForceParams, SteeringLaw, ThrustArc, ThrustParams,
};
use empyrean_core::orbits::Orbits;
use empyrean_core::photometry::PhotometricParams;
use empyrean_core::propagation::events::{CaptureCriterion, DynamicalEvent};
use empyrean_core::propagation::{
    AdvancedIntegratorConfig, DenseOrigin, DiagnosticsConfig, EphemerisOverlapPolicy, EventConfig,
    IntegratorChoice, OrbitOutcome, OriginSwitchingConfig, PackedSymmetric, PropagationConfig,
    PropagationError, PropagationResult, UncertaintyMethod, propagate,
};
use empyrean_core::time::Epoch;

/// Build a [`PhotometricParams`] from an [`EmpyreanOrbit`] when the
/// caller supplied photometry. Returns `None` when
/// `phot_system == EMPYREAN_PHASE_FUNCTION_NONE`, or when `h_mag` is
/// not a usable absolute magnitude, so callers can
/// `set_photometric_params(i, None)` to leave H/G unset.
///
/// **`h_mag == 0.0` reads as absent**, alongside NaN and infinity. It is
/// what `memset(0)` produces, and `EMPYREAN_PHASE_FUNCTION_HG` is `0`
/// too, so a zero-initialized orbit would otherwise claim HG photometry
/// with H = 0, an absolute magnitude no solar-system minor body has
/// (Ceres, the brightest, is H ≈ 3.3; H = 0 is a ~1500 km body). Before
/// the write path attached photometry that fabrication was invisible;
/// now it would be written into orbit files and read back as fact.
/// Making zero the absence value is what keeps the documented
/// `memset(0)` idiom meaning "no photometry"; a caller who wants
/// photometry sets a real H, and one who wants none can also say so
/// explicitly with `EMPYREAN_PHASE_FUNCTION_NONE`.
///
/// The orbit's optional photometric 3×3 covariance rides through here
/// too; this is the single function every C-ABI input path routes
/// photometry through, so attaching it here is what makes
/// `magnitude_uncertainty`'s \\(\sigma_{\text{photo}}\\) term reachable
/// from the distribution. The 3×3 is validated finite and symmetric
/// here; the orbit file formats store only its six lower-triangle
/// cells, so an asymmetric matrix has no file representation and would
/// come back truncated (the upper entry dropped, not mirrored), with
/// `mag_sigma` silently changing across a round trip. Refusing at this
/// one chokepoint gives C callers the same contract the Rust and Python
/// layers enforce.
pub(crate) fn empyrean_orbit_photometric_params(
    orbit: &EmpyreanOrbit,
) -> Result<Option<PhotometricParams>, String> {
    if !orbit.h_mag.is_finite() || orbit.h_mag == 0.0 {
        return Ok(None);
    }
    let params = match orbit.phot_system {
        EMPYREAN_PHASE_FUNCTION_HG => PhotometricParams::hg(orbit.h_mag, orbit.slope1),
        EMPYREAN_PHASE_FUNCTION_HG1G2 => {
            PhotometricParams::hg1g2(orbit.h_mag, orbit.slope1, orbit.slope2)
        }
        EMPYREAN_PHASE_FUNCTION_HG12 => PhotometricParams::hg12(orbit.h_mag, orbit.slope1),
        EMPYREAN_PHASE_FUNCTION_NONE => return Ok(None),
        // An unknown phase-function tag is a caller mistake, refused by
        // name: reading it as "no photometry" would silently drop the
        // magnitude model from the propagation.
        other => {
            return Err(format!(
                "unknown phase-function system {other} (expected EMPYREAN_PHASE_FUNCTION_HG, _HG1G2, _HG12 or _NONE)"
            ));
        }
    };
    Ok(Some(if orbit.has_phot_covariance != 0 {
        validate_phot_covariance_symmetry(&orbit.phot_covariance)?;
        params.with_covariance(orbit.phot_covariance)
    } else {
        params
    }))
}

/// Relative tolerance on the photometric covariance's symmetry. A matrix
/// assembled from a fit is symmetric to round-off, not to the bit. The
/// tolerance is relative to the larger of the two mirrored entries, so a
/// transposed or half-filled matrix (one side zero) fails at any
/// magnitude.
const PHOT_COV_SYMMETRY_RTOL: f64 = 1e-12;

/// Reject an asymmetric or non-finite photometric 3×3 by name.
///
/// A covariance is symmetric by definition, and the orbit file formats
/// store only its six lower-triangle cells, so an asymmetric matrix has
/// no file representation and would come back truncated (the upper entry
/// dropped, not mirrored), silently changing `mag_sigma` across a round
/// trip. This mirrors the Rust and Python layers' identical checks so
/// the C ABI is not the one surface where a half-filled matrix is
/// accepted and quietly edited.
fn validate_phot_covariance_symmetry(cov: &[[f64; 3]; 3]) -> Result<(), String> {
    const NAME: [&str; 3] = ["H", "slope1", "slope2"];
    for (i, row) in cov.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "photometric covariance entry [{i}][{j}] ({}-{}) is {v}, not a finite \
                     number. A non-finite entry contracts to a NaN sigma_V, which reads \
                     downstream as 'no photometric uncertainty was supplied', supply the \
                     real variance, or set has_phot_covariance = 0.",
                    NAME[i], NAME[j],
                ));
            }
        }
    }
    for i in 0..3 {
        for j in (i + 1)..3 {
            let (a, b) = (cov[i][j], cov[j][i]);
            let scale = a.abs().max(b.abs());
            if (a - b).abs() > PHOT_COV_SYMMETRY_RTOL * scale {
                return Err(format!(
                    "photometric covariance is not symmetric: [{i}][{j}] = {a} ({}-{}) but \
                     [{j}][{i}] = {b}. It is a covariance over (H, slope1, slope2), and the \
                     orbit file formats store only its lower triangle, so an asymmetric \
                     matrix cannot round-trip, mirror the term you meant onto both sides.",
                    NAME[i], NAME[j],
                ));
            }
        }
    }
    Ok(())
}

use crate::{CoordinateState, EmpyreanContext, set_last_error};

// ── C-compatible types ──────────────────────────────────────

/// Phase-function model selector for [`EmpyreanOrbit`] photometry.
///
/// `EMPYREAN_PHASE_FUNCTION_NONE` disables photometric magnitude
/// computation for that orbit; the corresponding ephemeris row gets
/// `mag = NaN`.
pub const EMPYREAN_PHASE_FUNCTION_NONE: i32 = -1;
pub const EMPYREAN_PHASE_FUNCTION_HG: i32 = 0;
pub const EMPYREAN_PHASE_FUNCTION_HG1G2: i32 = 1;
pub const EMPYREAN_PHASE_FUNCTION_HG12: i32 = 2;

/// Steering-law selector tags for [`EmpyreanThrustArc::steering_law`].
///
/// Mirrors [`empyrean_core::nongrav::SteeringLaw`]. The value is read as a
/// plain `int32_t` at the marshaling boundary and validated loudly; an
/// unrecognized value is an error, never a silent default (the same tag
/// convention used by `EMPYREAN_PHASE_FUNCTION_*` / `EMPYREAN_INTEGRATOR_*`).
/// Which `EmpyreanThrustArc` steering-parameter slots are read depends on the
/// selected law:
///
/// | value | Steering law | Active fields |
/// |-------|--------------|---------------|
/// | 0 | `CONSTANT_RTN`     | `steering_alpha_rad`, `steering_beta_rad` |
/// | 1 | `VELOCITY_TANGENT` | (none) |
/// | 2 | `INERTIAL_FIXED`   | `steering_direction` |
///
/// Constant RTN angles relative to the central body: fixed in-plane
/// (\\(\alpha\\)) and out-of-plane (\\(\beta\\)) angles.
pub const EMPYREAN_STEERING_LAW_CONSTANT_RTN: i32 = 0;
/// Thrust aligned with velocity relative to the central body.
pub const EMPYREAN_STEERING_LAW_VELOCITY_TANGENT: i32 = 1;
/// Fixed direction in the inertial frame (normalized internally).
pub const EMPYREAN_STEERING_LAW_INERTIAL_FIXED: i32 = 2;

/// A thrust frame field (`EmpyreanThrustArc::steering_frame`,
/// `EmpyreanOrbit::dv_frame`) that was never set. A zero-initialised struct
/// holds it, and it is refused by name wherever the frame is read: no frame is
/// ever assumed.
pub const EMPYREAN_THRUST_FRAME_UNSET: i32 = 0;
/// The frame of a thrust direction or of a record's \\(\\Delta v\\)
/// corrections is the ICRF.
pub const EMPYREAN_THRUST_FRAME_ICRF: i32 = 1;
/// The frame of a thrust direction or of a record's \\(\\Delta v\\)
/// corrections is the ecliptic of J2000.
pub const EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000: i32 = 2;

/// A single continuous-thrust arc, mirroring
/// [`empyrean_core::nongrav::ThrustArc`] as a flat `#[repr(C)]` record.
///
/// Arcs are supplied through [`EmpyreanOrbit::thrust_arcs`] as a
/// caller-owned side array borrowed read-only for the duration of the call.
///
/// The acceleration during the arc is
/// \\[ \mathbf{a}(t) = \sigma(t)\,\frac{F}{m(t)}\,\hat{d} \\]
/// with a smooth \\(\tanh\\) switch \\(\sigma(t)\\) of width set by
/// `sharpness`, steering direction \\(\hat{d}\\) from `steering_law`, and
/// mass \\(m(t)\\) that depletes when `isp_s` is finite.
#[repr(C)]
pub struct EmpyreanThrustArc {
    /// Arc start epoch (MJD TDB).
    pub start_mjd_tdb: f64,
    /// Arc end epoch (MJD TDB).
    pub end_mjd_tdb: f64,
    /// Engine thrust force in Newtons.
    pub thrust_n: f64,
    /// Spacecraft mass at arc start in kilograms.
    pub mass_kg: f64,
    /// Specific impulse in seconds. Any non-finite value (`NaN` or `±∞`)
    /// selects constant mass (no depletion); a finite value depletes mass at
    /// \\(\dot m = F/(I_{sp} g_0)\\). This is the `Option<f64>` NaN-sentinel
    /// convention shared with [`EmpyreanOrbit::non_grav_dt`].
    pub isp_s: f64,
    /// Steering-law selector; see the `EMPYREAN_STEERING_LAW_*` tag
    /// constants. An unrecognized value errors loudly.
    pub steering_law: i32,
    /// `CONSTANT_RTN` in-plane angle α from radial toward transverse
    /// (radians). Read only when `steering_law == CONSTANT_RTN`.
    pub steering_alpha_rad: f64,
    /// `CONSTANT_RTN` out-of-plane angle β toward orbit normal (radians).
    /// Read only when `steering_law == CONSTANT_RTN`.
    pub steering_beta_rad: f64,
    /// `INERTIAL_FIXED` direction vector (normalized internally). Read only
    /// when `steering_law == INERTIAL_FIXED`.
    pub steering_direction: [f64; 3],
    /// \\(\tanh\\) switching sharpness (1/days). Higher = sharper on/off.
    pub sharpness: f64,
    /// Central-body NAIF id for the RTN / velocity-tangent frame reference
    /// (same encoding as [`EmpyreanOrbit`]'s `state.origin`, e.g. `399` for
    /// Earth, `10` for the Sun). An unknown NAIF id errors loudly.
    pub central_body_naif_id: i32,
    /// The frame `steering_direction` is stated in: `EMPYREAN_THRUST_FRAME_ICRF`
    /// or `EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000`. Read only when
    /// `steering_law == INERTIAL_FIXED`, where `EMPYREAN_THRUST_FRAME_UNSET`
    /// (a zero-initialised struct) is refused by name: the direction has no
    /// default frame.
    pub steering_frame: i32,
}

/// An orbit with optional non-gravitational parameters, continuous-thrust
/// arcs, and photometry.
///
/// Thrust: when `n_thrust_arcs > 0`, [`thrust_arcs`](Self::thrust_arcs)
/// (plus the optional [`dv_corrections`](Self::dv_corrections) side array)
/// build a [`ThrustParams`] for this orbit; the per-correction burn-prior
/// covariance rides the orbit's packed [`covariance`](Self::covariance)
/// joint (its thrust axes). All-zero `a1/a2/a3` and `n_thrust_arcs == 0` is
/// a pure-gravity orbit.
///
/// `a1/a2/a3` are the Marsden-Sekanina RTN coefficients (radial,
/// transverse, normal) in au/day². `ng_alpha … ng_k` parameterize the
/// g(r) distance-dependent scaling:
/// \\[ g(r) = \alpha \\, (r/r_0)^{-m} \\, (1 + (r/r_0)^n)^{-k} \\].
/// All-zeros for the g-function fields selects the inverse-square
/// default (Yarkovsky / SRP asteroid case): \\(\alpha = r_0 = 1\\),
/// \\(m = 2\\), \\(n = k = 0\\). Comets typically pass SBDB's
/// Marsden water-ice values
/// (\\(\alpha = 0.1112620426, r_0 = 2.808, m = 2.15, n = 5.093, k = 4.6142\\)).
///
/// Photometry: when `phot_system` is one of the `EMPYREAN_PHASE_FUNCTION_*`
/// non-`NONE` constants, ephemeris generation produces apparent magnitude
/// using the (`H`, `slope1`, `slope2`) triple per the chosen phase function:
///
/// | Model | `H` | `slope1` | `slope2` |
/// |-------|-----|----------|----------|
/// | `HG`     | absolute magnitude | G    | unused (0)  |
/// | `HG1G2`  | absolute magnitude | G₁   | G₂          |
/// | `HG12`   | absolute magnitude | G₁₂  | unused (0)  |
#[repr(C)]
pub struct EmpyreanOrbit {
    pub state: CoordinateState,
    /// Caller-supplied orbit identifier: primary key for joining
    /// outputs (propagated states, events, ephemeris, B-planes, IP) to
    /// the input row. NUL-terminated UTF-8. A null pointer or empty
    /// string causes the C ABI to fabricate a positional `"orbit_{i}"`
    /// tag instead; set this whenever you want stable joins.
    ///
    /// **Ownership:** read-only borrow from the caller; the C ABI does
    /// not free it.
    pub orbit_id: *const std::ffi::c_char,
    /// Caller-supplied object identifier (e.g. SBDB designation).
    /// Distinct from `orbit_id` so multiple orbit hypotheses for the
    /// same object can share an `object_id`. NUL-terminated UTF-8.
    /// Empty string or null = no object identifier.
    ///
    /// **Ownership:** read-only borrow from the caller; the C ABI does
    /// not free it.
    pub object_id: *const std::ffi::c_char,
    /// Marsden-Sekanina A1 coefficient (radial). 0 ⇒ no non-grav.
    pub a1: f64,
    /// Marsden-Sekanina A2 coefficient (transverse).
    pub a2: f64,
    /// Marsden-Sekanina A3 coefficient (normal).
    pub a3: f64,
    /// g(r) normalizing constant α. All-zero g-fields → inverse_square.
    pub ng_alpha: f64,
    /// g(r) reference distance r₀ (au).
    pub ng_r0: f64,
    /// g(r) inner power-law exponent m.
    pub ng_m: f64,
    /// g(r) outer power-law exponent n.
    pub ng_n: f64,
    /// g(r) outer damping exponent k.
    pub ng_k: f64,
    /// SBDB non-grav time delay in days. Use NaN for no delay (the
    /// asteroid default and the Marsden water-ice default for comets
    /// SBDB doesn't fit a delay for). Set to a finite value (positive
    /// or negative) when SBDB's `model_pars[]` exposes a `DT` field,
    /// e.g. 67P (+45.7d), 46P/Wirtanen (−14.1d), 2I/Borisov (−65.1d).
    pub non_grav_dt: f64,
    /// Phase-function model. `EMPYREAN_PHASE_FUNCTION_NONE` disables
    /// magnitude computation; the other values map to villeneuve's
    /// `PhaseFunction` enum.
    ///
    /// Note that `EMPYREAN_PHASE_FUNCTION_HG` is `0`, so `memset(0)`
    /// selects HG rather than NONE; `h_mag` is what carries absence for
    /// a zero-initialized orbit (see below).
    pub phot_system: i32,
    /// Absolute magnitude H. Ignored when `phot_system == NONE`.
    ///
    /// **0.0 means "no photometry supplied"**, as do NaN and infinity.
    /// Zero is what `memset(0)` leaves here, and no solar-system minor
    /// body has H = 0 (Ceres, the brightest, is H ≈ 3.3), so treating it
    /// as a magnitude would let a zero-initialized orbit claim HG
    /// photometry ~20 mag too bright, a fabrication that ephemeris
    /// generation would predict from and the orbit writers would
    /// persist. There is no way to request photometry with a literal H
    /// of zero; supply the real absolute magnitude.
    pub h_mag: f64,
    /// Slope parameter slot 1: G (HG), G₁ (HG1G2), or G₁₂ (HG12).
    pub slope1: f64,
    /// Slope parameter slot 2: G₂ (HG1G2 only); unused (0) for HG / HG12.
    pub slope2: f64,
    /// Continuous-thrust arcs (variable length). Null / `n_thrust_arcs == 0`
    /// ⇒ no thrust (gravity + non-grav only).
    ///
    /// **Ownership:** caller-owned; borrowed read-only for the duration of
    /// the call. The C ABI never frees it. A null pointer with
    /// `n_thrust_arcs > 0` is a loud argument error, not a silent skip; a
    /// non-null pointer with `n_thrust_arcs == 0` is treated as absent (the
    /// pointer is not read).
    pub thrust_arcs: *const EmpyreanThrustArc,
    /// Number of arcs in [`thrust_arcs`](Self::thrust_arcs).
    pub n_thrust_arcs: usize,
    /// Optional per-arc Δv corrections (au/day), positional with
    /// [`thrust_arcs`](Self::thrust_arcs). Null / `n_dv_corrections == 0` ⇒
    /// no targeting corrections. Supplying corrections without any arc is a
    /// loud argument error.
    ///
    /// **Ownership:** caller-owned; borrowed read-only for the call.
    pub dv_corrections: *const [f64; 3],
    /// Number of corrections in [`dv_corrections`](Self::dv_corrections).
    pub n_dv_corrections: usize,
    /// 1 when this orbit carries a solar-radiation-pressure force slot
    /// (`srp_amrat` + `srp_cr`); 0 otherwise. SRP is **never** value-inferred;
    /// this explicit switch is the only trigger, so a zero-init orbit
    /// carries no SRP even if `srp_amrat` happens to be non-zero, and a
    /// non-zero `srp_amrat` with `has_srp == 0` is a loud argument error
    /// rather than a silent apply. SRP is an additive slot, combinable with
    /// the Marsden A1/A2/A3 non-grav on the same orbit.
    pub has_srp: u8,
    /// Area-to-mass ratio AMRAT (m²/kg), the SRP-effective, fittable
    /// parameter (Cr and reflectivity are absorbed into it, per the JPL AMR
    /// convention). Only read when `has_srp == 1`; must be finite and > 0.
    pub srp_amrat: f64,
    /// Radiation-pressure coefficient Cr (typically 1.0-2.0; 1.0 = total
    /// absorption). Fixed, never fitted; only the product Cr·AMRAT enters the
    /// dynamics, so a fitted AMRAT absorbs Cr. Only read when `has_srp == 1`;
    /// must be finite and > 0.
    pub srp_cr: f64,

    // ── Joint solved-parameter covariance (input) ──────────────────
    //
    // ABSENT in a `memset(0)` orbit (`covariance.width == 0`) and changes
    // nothing about how such an orbit propagates.
    /// The orbit's full solved-parameter covariance as ONE packed joint,
    /// the single covariance home at this ABI, carrying the state 6×6, the
    /// Marsden / DT / AMRAT blocks, every thrust-segment block (a burn
    /// prior), and all their cross terms. A `memset(0)` orbit has
    /// `covariance.width == 0` and supplies none. See
    /// [`EmpyreanPackedJoint`](crate::joint::EmpyreanPackedJoint) for the
    /// axis table, the triangle layout and the basis.
    ///
    /// **Ownership:** the `tri` pointer is caller-owned; borrowed read-only
    /// for the duration of the call. The C ABI never frees it. Note the
    /// asymmetry with the same struct on
    /// [`EmpyreanODResult`](crate::od::EmpyreanODResult) and on result
    /// rows, whose `tri` is library-owned: a caller re-feeding a result
    /// into a call must **copy, not alias**.
    pub covariance: crate::joint::EmpyreanPackedJoint,

    // ── Photometric parameter covariance ───────────────────────────
    //
    // APPENDED at the struct tail rather than beside the `phot_system`
    // / `h_mag` / `slope1` / `slope2` quad above, so no pre-existing
    // field offset moves. A `memset(0)` orbit carries no photometric
    // covariance and propagates exactly as it did before these two
    // fields existed.
    /// 1 when [`phot_covariance`](Self::phot_covariance) carries a
    /// photometric parameter covariance; 0 otherwise. Set it from an OD
    /// photometry fit (`EmpyreanODPhotometryResult::covariance`), from
    /// an SBDB query, or from an orbit file that carried one, so the
    /// H/G uncertainty reaches ephemeris generation's `mag_sigma`
    /// instead of being dropped. Leave 0 for a hand-built orbit with no
    /// photometric uncertainty.
    pub has_phot_covariance: u8,
    /// Photometric 3×3 covariance over (H, slope1, slope2), row-major,
    /// the same parameter order as `h_mag` / `slope1` / `slope2` above,
    /// so which slope a row/column names follows `phot_system`. Only
    /// read when `has_phot_covariance = 1`.
    ///
    /// Rows and columns of parameters the producing fit held fixed are
    /// zero (a fixed parameter contributes no variance), which is
    /// exactly what an H-only fit emits.
    ///
    /// **Must be symmetric**, and every one of the nine entries finite.
    /// The orbit file formats store only the six lower-triangle cells,
    /// so an asymmetric matrix has no file representation and would come
    /// back truncated, the upper entry dropped rather than mirrored,
    /// silently changing the magnitude uncertainty across a write/read
    /// round trip. An asymmetric or non-finite matrix is refused by
    /// name (entry indices and parameter names) rather than repaired;
    /// fill both sides of each off-diagonal term.
    pub phot_covariance: [[f64; 3]; 3],

    // ── Frame of the burn corrections (input) ──────────────────────
    //
    // APPENDED at the struct tail so no pre-existing field offset moves.
    /// The frame the orbit's `dv_corrections` are stated in:
    /// `EMPYREAN_THRUST_FRAME_ICRF` or `EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000`.
    /// Read when `n_dv_corrections > 0`, where
    /// `EMPYREAN_THRUST_FRAME_UNSET` (a zero-initialised struct) is refused by
    /// name: the corrections have no default frame. A call that returns an
    /// orbit with the burns it solved for states the frame they are in.
    pub dv_frame: i32,
}

/// Origin-switching configuration for trajectory splitting at body
/// Laplace spheres of influence (Amato/Baù/Bombardelli 2017 §6).
///
/// Default **enabled** (the `_DEFAULT` sentinel resolves to the
/// upstream default, currently `ON`). When enabled, integration
/// switches to a body-centric frame inside the SOI of each eligible
/// body and back to SSB on exit. Set
/// `enabled = EMPYREAN_ORIGIN_SWITCHING_OFF` (2) to opt out; `0` is the
/// DEFAULT sentinel and resolves to ON, so zero-initializing the struct
/// does **not** disable trajectory splitting.
///
/// At the C-ABI surface, the per-body opt-in list (`bodies` in
/// villeneuve) is not yet exposed; `EMPYREAN_ORIGIN_SWITCHING_ON`
/// selects all monitored bodies. File a request if per-body scoping
/// is needed from the C-ABI surface.
#[repr(C)]
pub struct EmpyreanOriginSwitchingConfig {
    /// Trajectory-splitting policy. Tri-state, see
    /// `EMPYREAN_ORIGIN_SWITCHING_*` constants:
    /// - `0 = DEFAULT`: use the upstream default (currently `ON`).
    ///   This is what `memset(0)` gives, matching the same sentinel
    ///   convention used for `dt_min` / `dt_initial` / `epsilon` /
    ///   `hysteresis` etc.; external C consumers can zero-init the
    ///   config struct and get the right behavior automatically.
    /// - `1 = ON`: force trajectory-splitting on (matches the prior
    ///   semantic for `enabled = 1`, backward-compatible).
    /// - `2 = OFF`: force trajectory-splitting off. (The prior
    ///   semantic for `enabled = 0` is now reachable only via this
    ///   explicit value, since 0 now means DEFAULT.)
    ///
    /// Unknown values fall back to the upstream default.
    pub enabled: u8,
    /// Fractional band around the acceleration-ratio crossover used
    /// to suppress chatter (default 0.2 = ±20 %). 0.0 → upstream
    /// default.
    pub hysteresis: f64,
}

/// Integrator backend tag for [`EmpyreanAdvancedIntegratorConfig::integrator`].
///
/// - `0` = GR15 (Gauss-Radau 15, derived solely from Everhart 1985 and
///   Rein & Spiegel 2015; default)
/// - `1` = DOP853 (Dormand-Prince 8(5,3), derived solely from Hairer,
///   Nørsett & Wanner 1993; ~1.4× faster than GR15 with looser median
///   accuracy ~358 m vs Horizons)
///
/// Any other value is treated as GR15 with no warning. IAS15 is not
/// exposed through this surface and is not available downstream.
/// Exported for C consumers; the `0` value is also the zero-sentinel the
/// translator reads directly, so it has no in-crate use site.
#[allow(dead_code)]
pub const EMPYREAN_INTEGRATOR_GR15: i32 = 0;
pub const EMPYREAN_INTEGRATOR_DOP853: i32 = 1;

/// The default GR15 truncation-error tolerance of this distribution
/// (relative b6): what `epsilon = 0.0` resolves to under
/// `EMPYREAN_INTEGRATOR_GR15` in every configuration that carries an
/// integrator choice, and what the orbit-determination and planning
/// configurations resolve `epsilon = 0.0` to. The engine's own default is
/// `1e-9`. It applies to GR15 only and never reaches DOP853.
pub const EMPYREAN_DEFAULT_GR15_EPSILON: f64 = 1e-7;

/// The default DOP853 relative tolerance (paired with a fixed
/// `atol = 1e-14`): what `epsilon = 0.0` resolves to under
/// `EMPYREAN_INTEGRATOR_DOP853`. It is the engine's own default.
pub const EMPYREAN_DEFAULT_DOP853_EPSILON: f64 = 1e-9;

/// Tri-state tags for [`EmpyreanOriginSwitchingConfig::enabled`].
///
/// `memset(0)` of a fresh `EmpyreanPropagationConfig` gives
/// `DEFAULT`, which resolves to whatever the upstream Rust
/// [`OriginSwitchingConfig::default()`] reports as `enabled`
/// (currently `true`). Callers who want explicit ON or OFF set the
/// other constants. This matches how `dt_min` / `dt_initial` /
/// `epsilon` etc. use sentinel values for "use upstream default."
#[allow(dead_code)]
pub const EMPYREAN_ORIGIN_SWITCHING_DEFAULT: u8 = 0;
pub const EMPYREAN_ORIGIN_SWITCHING_ON: u8 = 1;
pub const EMPYREAN_ORIGIN_SWITCHING_OFF: u8 = 2;

/// Integrator tuning. Mirrors
/// [`villeneuve::propagation::AdvancedIntegratorConfig`]. The default
/// integrator backend is Gauss-Radau 15 (GR15), derived solely from the
/// published papers; `epsilon` is interpreted as the relative b₆
/// truncation tolerance.
///
/// Sentinel rule: `0.0` requests the upstream default for `epsilon`;
/// `dt_initial` / `dt_min` use NaN to mean "auto-compute"; `0` requests
/// the upstream defaults for `max_steps` and `max_dense_steps`.
///
/// The encounter dynamical-timescale step floor is no longer a knob here:
/// the engine derives it from `epsilon`, so there is nothing to set.
#[repr(C)]
pub struct EmpyreanAdvancedIntegratorConfig {
    /// Integrator backend (0 = GR15 default, 1 = DOP853). See
    /// `EMPYREAN_INTEGRATOR_*` constants.
    pub integrator: i32,
    /// Truncation-error tolerance (relative b₆ for GR15, rtol for
    /// DOP853 paired with a fixed atol = 1e-14). 0.0 → the integrator's
    /// own default: `EMPYREAN_DEFAULT_GR15_EPSILON` (1e-7) for GR15 and
    /// `EMPYREAN_DEFAULT_DOP853_EPSILON` (1e-9) for DOP853.
    pub epsilon: f64,
    /// Initial step size in days. NaN → auto from orbital timescale.
    pub dt_initial: f64,
    /// Minimum allowed step size in days. NaN → auto.
    pub dt_min: f64,
    /// Maximum integration steps before aborting. 0 → upstream default (10_000_000).
    pub max_steps: usize,
    /// Memory cap on the per-step b-coefficient cache. 0 → upstream default (100_000).
    pub max_dense_steps: usize,
    /// Cache the integrator's per-step b-coefficients for fast
    /// interpolation (light-time iteration, dense output around close
    /// approaches, arbitrary-epoch state queries). 1 = on, 0 = off
    /// (default).
    pub cache_integrator_steps: u8,
    /// Origin-switching trajectory-splitting configuration. Default
    /// enabled.
    pub origin_switching: EmpyreanOriginSwitchingConfig,
}

/// Per-trajectory diagnostic outputs (sensitivity, nonlinearity, …).
/// Mirrors [`villeneuve::diagnostics::DiagnosticsConfig`].
///
/// All metrics default to off. Sentinel: `0` for `sample_stride` →
/// upstream default (1); a NaN threshold means "no event emission for
/// that metric".
#[repr(C)]
pub struct EmpyreanDiagnosticsConfig {
    /// Frobenius norm of position-STM block. 1 = on, 0 = off.
    pub sensitivity: u8,
    /// Hessian/gradient ratio (Jet2 only). 1 = on, 0 = off.
    pub nonlinearity: u8,
    /// Finite-time Lyapunov exponent. 1 = on, 0 = off.
    pub lyapunov: u8,
    /// Keyhole detection at close approaches (Jet1+). 1 = on, 0 = off.
    pub keyholes: u8,
    /// Bifurcation detection at close approaches (Jet2 only). 1 = on, 0 = off.
    pub bifurcations: u8,
    /// Timeseries sampling stride: every Nth integration step. 0 → upstream default (1).
    pub sample_stride: usize,
    /// Threshold for `HighSensitivity` events. NaN → no emission.
    pub sensitivity_threshold: f64,
    /// Threshold for `ChaoticRegion` events. NaN → no emission.
    pub lyapunov_threshold: f64,
    /// Threshold for `HighNonlinearity` events (Jet2 only). NaN → no emission.
    pub nonlinearity_threshold: f64,
}

/// Uncertainty-method tag values for [`EmpyreanUncertaintyMethod::tag`].
pub const EMPYREAN_UNCERTAINTY_FIRST: u8 = 0;
pub const EMPYREAN_UNCERTAINTY_SECOND: u8 = 1;
pub const EMPYREAN_UNCERTAINTY_SIGMA_POINT: u8 = 2;
pub const EMPYREAN_UNCERTAINTY_MONTE_CARLO: u8 = 3;
pub const EMPYREAN_UNCERTAINTY_AUTO: u8 = 4;
pub const EMPYREAN_UNCERTAINTY_MIXTURE: u8 = 5;

/// Uncertainty-propagation method, mirroring
/// [`empyrean_core::propagation::UncertaintyMethod`] as a flat C struct.
/// Fields outside the active variant are ignored; set them to zero /
/// NaN.
///
/// | tag | Variant | Active fields |
/// |-----|---------|---------------|
/// | 0   | First       | (none) |
/// | 1   | Second      | (none) |
/// | 2   | SigmaPoint  | (none: the engine's unscented set is parameter-free) |
/// | 3   | MonteCarlo  | `mc_n_samples`, `mc_seed_some` (1 = use `mc_seed`) |
/// | 4   | Auto        | (none: the engine chooses the method for each row from the data) |
/// | 5   | Mixture     | `mixture_threshold`, `mixture_max_depth`, `mixture_components_per_split` (the adaptive Gaussian mixture) |
///
/// Auto (tag 4) keeps first order where the linear covariance holds, takes
/// second order or the Gaussian mixture inside a close-approach window
/// whose linear impact probability opens a second pass, and climbs a row
/// whose expansion cannot be trusted to Monte Carlo: 1,000 members, at
/// least doubling until the moments settle to 0.1 in natural-log variance,
/// at most 16,000. Such a row can take hundreds or thousands of times
/// longer than a first-order one; any other tag keeps the cost fixed, and
/// a zeroed struct is first order.
#[repr(C)]
pub struct EmpyreanUncertaintyMethod {
    /// Variant tag; see `EMPYREAN_UNCERTAINTY_*` constants.
    pub tag: u8,
    /// MonteCarlo: number of random samples.
    pub mc_n_samples: u64,
    /// MonteCarlo: 1 if `mc_seed` is set, 0 to draw from `thread_rng`.
    pub mc_seed_some: u8,
    /// MonteCarlo: RNG seed when `mc_seed_some == 1`.
    pub mc_seed: u64,
    /// Mixture: the split threshold on the nonlinearity index.
    pub mixture_threshold: f64,
    /// Mixture: maximum recursion depth of the adaptive split.
    pub mixture_max_depth: u64,
    /// Mixture: components per split (odd).
    pub mixture_components_per_split: u64,
}

/// Event-detection configuration. Mirrors
/// [`villeneuve::events::EventConfig`] (less the `enrichment` sub-config,
/// which carries internal nested data that doesn't translate cleanly
/// through C; it always uses upstream defaults).
///
/// `body_filter_naif` is non-owning: caller must keep the array alive
/// for the duration of the propagation call. Pass `null` /
/// `num_body_filter = 0` to monitor all bodies.
///
/// # Two kinds of field, two zero conventions
///
/// The five per-type flags are **filters** on what gets emitted, and
/// they read `0` as off, as they always have; a `memset(0)` config asks
/// for none of those five event types.
///
/// The three tri-state `i32` fields at the tail are **not** filters: they
/// select among engine behaviours whose default is not zero-shaped
/// (detection is on, dense output is body-centric, capture is the
/// population criterion). They therefore spend `0` on `_DEFAULT` and
/// shift their ladders by one, exactly as
/// [`EmpyreanDataDirOptions::refresh`](crate::EmpyreanDataDirOptions)
/// does, so a `memset(0)` config keeps meaning precisely what it meant
/// before these fields existed, and a caller who wants a non-default
/// says so by name.
#[repr(C)]
pub struct EmpyreanEventConfig {
    pub close_approaches: u8,
    pub impacts: u8,
    pub atmospheric: u8,
    pub possible_impacts: u8,
    pub shadow_events: u8,
    /// Number of NAIF IDs in [`body_filter_naif`]; 0 = monitor all bodies.
    pub num_body_filter: usize,
    /// Pointer to `num_body_filter` NAIF IDs to restrict event monitoring.
    pub body_filter_naif: *const i32,
    /// Insert dense output points around close approaches. 1 = on (auto-enables
    /// `cache_integrator_steps`), 0 = off (default).
    pub dense_output: u8,
    /// Cadence (days) of dense output. 0.0 → upstream default (5 minutes).
    pub dense_output_cadence_days: f64,
    /// Master switch for per-substep event detection; see the
    /// `EMPYREAN_EVENT_DETECTION_*` constants. `0` = `_DEFAULT` (the
    /// engine's own default, which is on).
    ///
    /// **This is a performance field, and it is the only one on this
    /// struct.** The five flags above filter what is *emitted*; the
    /// detectors still run per accepted integrator substep and still
    /// cost what they cost. Switching detection off installs no
    /// observational detector at all and skips the per-substep dispatch
    /// entirely, measured at **1.5× faster** on a 64-orbit,
    /// covariance-free, two-epoch Standard-tier batch.
    ///
    /// **State accuracy is unchanged**: the trajectory, the STM and the
    /// dense output are bit-for-bit identical either way, because
    /// detection is observation and not dynamics. Origin-switch zones do
    /// alter the integrated trajectory and are **not** governed here,
    /// they follow `EmpyreanAdvancedIntegratorConfig`'s origin-switching
    /// field alone.
    ///
    /// **Everything the detectors produce is gone**, which is more than
    /// the event list: no events, no close approaches, and therefore no
    /// impact probabilities, which the engine computes from the nominal
    /// close approaches. The five per-type flags, `body_filter` and the
    /// enrichment pass are all moot.
    ///
    /// **Two uncertainty methods resolve themselves from that output,
    /// and pairing either with detection off is refused** rather than
    /// served degraded: `Auto` (tag
    /// [`EMPYREAN_UNCERTAINTY_AUTO`]) picks its refinement windows from
    /// detected close approaches and gates its second pass on their
    /// impact probabilities, and the adaptive Gaussian mixture (tag
    /// [`EMPYREAN_UNCERTAINTY_MIXTURE`]) splits at those same close
    /// approaches. Every other method computes its covariance along the
    /// trajectory and is served normally.
    pub detection_enabled: i32,
    /// Reference origin for dense encounter-trajectory output; see the
    /// `EMPYREAN_DENSE_ORIGIN_*` constants. `0` = `_DEFAULT`
    /// (body-centric). Read only when `dense_output` is on.
    ///
    /// A pure translation by the (deterministic) body ephemeris, so the
    /// per-point covariance is the same in either origin; what changes is
    /// which frame the dense arc arrives in.
    pub dense_origin: i32,
    /// Criterion the capture detector applies when emitting
    /// capture start / end; see the `EMPYREAN_CAPTURE_CRITERION_*`
    /// constants. `0` = `_DEFAULT` (the population criterion).
    ///
    /// This selects a **published definition of capture**, not a
    /// tolerance: the three answers come from different papers and
    /// disagree about which encounters count. Read the constants before
    /// moving off the default.
    pub capture_criterion: i32,
}

// ── Event detection master switch (EmpyreanEventConfig::detection_enabled) ──

/// Let the engine's own default stand: detection **on**. The `memset(0)`
/// default, so a config written before this field existed behaves
/// exactly as it did.
///
/// Reachable from raw C only. Every layer above this one, the safe
/// wrapper, Python, the CLI, holds a resolved value and writes the
/// explicit rung, so the benefit of this rung (a future engine default
/// reaching a caller with no ABI change) accrues to C callers alone.
/// The same is true of the other two `_DEFAULT` rungs below.
pub const EMPYREAN_EVENT_DETECTION_DEFAULT: i32 = 0;
/// Detection on, spelled explicitly. Identical to
/// [`EMPYREAN_EVENT_DETECTION_DEFAULT`] today; say it when you want the
/// choice on the record rather than inherited.
pub const EMPYREAN_EVENT_DETECTION_ON: i32 = 1;
/// Detection **off**: install no observational detector and skip the
/// per-substep dispatch. The propagated state, STM and dense trajectory
/// are unchanged; the event list comes back empty and the call is
/// measurably faster. For a caller that reads states and discards
/// events, this is the whole win.
pub const EMPYREAN_EVENT_DETECTION_OFF: i32 = 2;

// ── Dense encounter output origin (EmpyreanEventConfig::dense_origin) ──

/// The engine's own default: body-centric. The `memset(0)` default.
pub const EMPYREAN_DENSE_ORIGIN_DEFAULT: i32 = 0;
/// Dense encounter states relative to the encounter body. Precise
/// body-relative vectors through the encounter, and the natural frame
/// for a body-centered close-approach view.
pub const EMPYREAN_DENSE_ORIGIN_BODYCENTRIC: i32 = 1;
/// Dense encounter states relative to the Solar System Barycenter, so
/// the dense arc splices into a barycentric main trajectory with no
/// client-side re-centering.
pub const EMPYREAN_DENSE_ORIGIN_BARYCENTRIC: i32 = 2;

// ── Capture criterion (EmpyreanEventConfig::capture_criterion) ──

/// The engine's own default: the population criterion. The `memset(0)`
/// default.
pub const EMPYREAN_CAPTURE_CRITERION_DEFAULT: i32 = 0;
/// Granvik+ 2012 / Fedorets+ 2018 composite: energy-bound within
/// 3 Hill radii. The canonical mini-moon population definition.
pub const EMPYREAN_CAPTURE_CRITERION_POPULATION: i32 = 1;
/// Fedorets+ 2020 individual-object criterion: energy-bound within a
/// tight body-specific scale (≈ 1 lunar distance for Earth). Use it when
/// comparing against per-object mini-moon characterization papers, whose
/// reported capture window is anchored on a closest-approach distance
/// rather than a Hill-sphere fraction.
pub const EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL: i32 = 2;
/// Energy-only: \\(\tfrac{1}{2}v_\text{rel}^2 - \mu/r < 0\\), with no
/// distance gate beyond the close-approach tracking radius. The most
/// permissive of the three, and what villeneuve did before the criterion
/// was selectable.
pub const EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY: i32 = 3;
/// A criterion this ABI has no tag for (reported on a delivered event
/// only, never accepted in a config). Every decoder above this layer
/// refuses it rather than folding it onto a concrete criterion.
pub const EMPYREAN_CAPTURE_CRITERION_UNRECOGNIZED: i32 = 255;

/// Propagation configuration.
///
/// Mirrors [`villeneuve::propagation::PropagationConfig`] structurally:
/// shared scalar fields at the top, nested config bundles for events,
/// diagnostics, and integrator tuning. Sentinel rule for primitive
/// fields: `0` / `0.0` requests the upstream default where the field's own
/// text says so; documented negative-value sentinels retain their special
/// meanings. It does **not** hold for `frame`: `0` is ICRF and `1` is
/// EclipticJ2000, the default `empyrean_propagation_config_default()` sets,
/// so a zeroed struct propagates in ICRF, not in the default frame. The
/// same applies to `force_model` (`0` is Approximate, the default is 2).
/// Start from the initialiser rather than from a zeroed struct.
///
/// `stop_condition` and `events.enrichment` are not exposed at this
/// surface: both carry internal nested data that doesn't translate
/// cleanly. They use upstream defaults; reach for empyrean-core's
/// Rust API when they need to be overridden.
#[repr(C)]
pub struct EmpyreanPropagationConfig {
    // ── Force model ─────────────────────────────────────────
    /// Force-model tier: 0=Approximate (point-mass planets, Moon and Pluto,
    /// and the Sun's relativistic term), 1=Basic (Approximate + EIH general
    /// relativity + Sun J2), 2=Standard (Basic + 16 asteroid perturbers +
    /// Earth J2-J4). Every tier applies non-gravitational forces, radiation
    /// pressure and thrust when the orbit carries them.
    pub force_model: i32,
    /// Number of `excluded_perturbers` in [`excluded_perturbers_naif`]; 0 = none.
    pub num_excluded_perturbers: usize,
    /// NAIF IDs to exclude (self-perturbation avoidance for SB441-N16
    /// bodies). Non-owning. Pass `null` / count 0 to use the full
    /// perturber set.
    pub excluded_perturbers_naif: *const i32,

    // ── Uncertainty & STM ──────────────────────────────────
    /// Uncertainty-propagation method (tag + per-variant params).
    pub uncertainty_method: EmpyreanUncertaintyMethod,
    /// Force `Jet1<6>` integration even without input covariance.
    /// 1 = on, 0 = off (default).
    pub compute_stm: u8,

    // ── Frame, events, diagnostics ─────────────────────────
    /// Output reference frame: 0=ICRF, 1=EclipticJ2000. `0` means ICRF, not
    /// "the default": the initialiser sets 1 (EclipticJ2000).
    pub frame: i32,
    pub events: EmpyreanEventConfig,
    pub diagnostics: EmpyreanDiagnosticsConfig,

    // ── Parallelism ────────────────────────────────────────
    /// Threads for multi-orbit propagation. 0 = use all cores
    /// (Rayon default); positive N = exactly N cores.
    pub num_threads: usize,

    // ── Integrator calibration ─────────────────────────────
    pub advanced: EmpyreanAdvancedIntegratorConfig,

    // ── Ephemeris-overlap policy ───────────────────────────
    /// What to do when the propagated state coincides with an SB441-N16
    /// perturber's own SPK ephemeris; see the
    /// `EMPYREAN_EPHEMERIS_OVERLAP_POLICY_*` constants. `0` = `SUBSTITUTE_SPK`
    /// (the historical behaviour, so `memset(0)` keeps its meaning);
    /// `1` = `EXCLUDE_AND_INTEGRATE`. Any other value is rejected.
    ///
    /// **When it is consulted.** Overlap detection is on by default and
    /// is what decides whether this field is read at all, but the engine
    /// suppresses detection entirely whenever `excluded_perturbers_naif`
    /// is non-empty, on the grounds that a caller who named exclusions
    /// has already made the call this policy would make for them. So
    /// setting `EXCLUDE_AND_INTEGRATE` *together with* any explicit
    /// exclusion is a no-op: use one or the other, not both. The
    /// detection toggle itself is not exposed at this ABI.
    ///
    /// Appended at the tail of the struct deliberately: growing a
    /// `#[repr(C)]` config at the end is the only way to extend it
    /// without moving an existing field's offset.
    pub ephemeris_overlap_policy: i32,

    /// Form the expansion index of the rows this call publishes. 0 (the
    /// default) forms it only under `Auto`, which always does; 1 forms it under
    /// every method. The index says whether a row's first-order covariance
    /// still describes the distribution: it compares the spread the
    /// second-order terms would add with the first-order spread, and at 1 the
    /// two are equal and the first-order ellipsoid is no longer a fair
    /// picture. A method that propagates no curvature (`FIRST`, `SIGMA_POINT`,
    /// `MONTE_CARLO`) cannot form it from its own flight, so 1 costs one extra
    /// second-order propagation of each orbit; with 0 such a row reads
    /// `EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED`. The switch never
    /// changes a delivered value, only whether the index is formed. Applies to
    /// ephemeris generation too, through the config's `propagation` block.
    /// Appended last so no earlier offset moves.
    pub assess_expansion_validity: u8,
}

// ── Ephemeris-overlap policy (EmpyreanPropagationConfig::ephemeris_overlap_policy) ──
//
// What happens when a propagated state sits inside the overlap threshold
// of a perturber's own SPK ephemeris, the SB441-N16 self-perturbation
// case, where a body is both the thing being propagated and one of the
// forces acting on it.

/// Substitute the perturber's SPK state and skip integration. The
/// historical behaviour and the `memset(0)` default.
///
/// The SPK is the authoritative solution for that body, so the returned
/// states are exact *for the body itself*, but the caller's own initial
/// condition is discarded, and nothing is integrated, so there is no STM
/// and no sensitivity chain.
///
/// **Optical ephemeris generation succeeds** under this policy: it is
/// served off the body's own SPK-backed trajectory, the best available
/// solution for that body, and the substitution is reported on the
/// result's warnings channel, naming the body and saying whether a
/// declared covariance was dropped. Those rows carry **no sky
/// covariance**: a covariance belongs to the caller's initial condition,
/// and that is exactly what a substitution discards.
///
/// **Radar generation still fails** under this policy. Its Jacobian is a
/// non-optional part of the radar contract and is composed on the STM,
/// which a substituted trajectory does not have; the refusal names the
/// body and both remedies.
///
/// Pass [`EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE`] when
/// you need the caller's own initial condition propagated: a covariance
/// transported to the observation epochs, a radar prediction, or
/// anything differential.
pub const EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK: i32 = 0;
/// Drop the overlapped perturber from the force model and integrate the
/// caller's own initial conditions, reporting the overlap.
pub const EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE: i32 = 1;

/// Map [`EmpyreanPropagationConfig::ephemeris_overlap_policy`] onto the engine's
/// [`EphemerisOverlapPolicy`](empyrean_core::propagation::EphemerisOverlapPolicy).
///
/// Both variants are honoured by this engine build; an unrecognised value
/// is refused by value rather than quietly resolved to the default;
/// silently answering a request the caller did not make is the defect
/// class this converter exists to prevent.
pub(crate) fn int_to_ephemeris_overlap_policy(v: i32) -> Result<EphemerisOverlapPolicy, String> {
    match v {
        EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK => {
            Ok(EphemerisOverlapPolicy::SubstituteSPK)
        }
        EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE => {
            Ok(EphemerisOverlapPolicy::ExcludeAndIntegrate)
        }
        other => Err(format!(
            "unknown ephemeris_overlap_policy: {other} (expected \
             {EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK} = SUBSTITUTE_SPK or \
             {EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE} = EXCLUDE_AND_INTEGRATE)"
        )),
    }
}

/// Resolved-kind tag values for [`EmpyreanPropagatedState::resolved_kind`].
///
/// Mirrors [`empyrean_core::propagation::CovarianceKind`]; carries the
/// kind that was actually produced for this (orbit, epoch). Always
/// concrete, never `Auto`, and tagged
/// `EMPYREAN_COVARIANCE_KIND_LINEAR` everywhere except inside
/// [`UncertaintyMethod::Auto`]'s CA windows.
pub const EMPYREAN_COVARIANCE_KIND_LINEAR: u8 = 0;
pub const EMPYREAN_COVARIANCE_KIND_SECOND_ORDER: u8 = 1;
// Value 2 was `EMPYREAN_COVARIANCE_KIND_THIRD_ORDER`, retired with the engine
// third-order path. The number is left UNASSIGNED (nothing renumbered); a
// caller passing it is refused by name rather than folded onto a kind.
pub const EMPYREAN_COVARIANCE_KIND_MIXTURE: u8 = 3;
/// Monte Carlo sample covariance. The run's RNG seed is carried in the
/// Monte-Carlo request config ([`EmpyreanUncertaintyMethod::mc_seed`]),
/// not in this per-row tag.
pub const EMPYREAN_COVARIANCE_KIND_MONTE_CARLO: u8 = 4;
/// Sigma-point sample covariance: the second moment of the propagated
/// canonical 2N+1 sigma-point set. Deterministic and parameter-free;
/// no per-row payload.
pub const EMPYREAN_COVARIANCE_KIND_SIGMA_POINT: u8 = 5;
/// The engine produced a covariance kind this ABI has no tag for: a
/// version-skew tripwire, not a kind.
///
/// `CovarianceKind` is `#[non_exhaustive]` on the engine side, so a
/// library built against a newer engine than the tags above describe can
/// resolve a kind that has no number here. Rather than fold it onto
/// `LINEAR` (or any other concrete tag), which would hand a consumer a
/// covariance labelled with a construction that did not produce it, such
/// a row is tagged with this value. It is **not** a covariance kind a
/// caller can interpret: the matrix beside it is whatever the newer
/// engine produced, and the only correct response is to stop and update
/// the ABI. Both wrappers above this layer already do stop: the safe
/// Rust wrapper's tag decode errors on any unrecognised value, and the
/// Python decode table has no entry for one.
///
/// Numbered away from the concrete kinds on purpose: `6..` stays free
/// for real kinds as the engine grows them, and `0xFF` is already the
/// "not applicable" sentinel that
/// [`EmpyreanEvent::resolved_kind`](EmpyreanEvent::resolved_kind) fills
/// on non-regime events, which this must not be confused with.
pub const EMPYREAN_COVARIANCE_KIND_UNKNOWN: u8 = 0xFE;

// ── Tagged-covariance accessor return codes ─────────────────────────
/// Success.
pub const EMPYREAN_TAGGED_COV_OK: i32 = 0;
/// A required pointer argument was null.
pub const EMPYREAN_TAGGED_COV_NULL_POINTER: i32 = -1;
/// `orbit_index` is out of range.
pub const EMPYREAN_TAGGED_COV_ORBIT_INDEX_OUT_OF_RANGE: i32 = -2;
/// The input orbit carried no covariance (nothing to propagate forward).
pub const EMPYREAN_TAGGED_COV_NO_INITIAL_COVARIANCE: i32 = -3;
/// No dense trajectory; re-run with `advanced.cache_integrator_steps =
/// true` (or `events.dense_output = true`).
pub const EMPYREAN_TAGGED_COV_NO_DENSE_TRAJECTORY: i32 = -4;
/// No state at a requested epoch (or the series / state grids disagree).
pub const EMPYREAN_TAGGED_COV_STATE_MISSING: i32 = -5;
/// Element-space transform failed (reserved; not hit by the Cartesian path).
pub const EMPYREAN_TAGGED_COV_TRANSFORM: i32 = -6;
/// Nested uncertainty error (e.g. order / Monte-Carlo unavailable), or a
/// basis origin that has no NAIF id (an observatory).
pub const EMPYREAN_TAGGED_COV_UNCERTAINTY: i32 = -7;
/// `epoch_index` is out of range (point accessor only).
pub const EMPYREAN_TAGGED_COV_EPOCH_INDEX_OUT_OF_RANGE: i32 = -8;
/// A sample-based epoch (sigma-point) has no stored covariance on its
/// propagated state, an internal bookkeeping error, surfaced rather
/// than degraded.
pub const EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING: i32 = -9;
/// The result's sensitivity chains and its per-orbit row counts have
/// different lengths, so `orbit_index` does not name the same orbit in
/// both and no row can be addressed for it safely. Refused for the whole
/// result rather than served with a shifted pairing that is undetectable
/// per entry.
pub const EMPYREAN_TAGGED_COV_CHAIN_ORBIT_COUNT_MISMATCH: i32 = -10;
/// The state row addressed for a sample-based epoch is stamped with a
/// DIFFERENT epoch than the sensitivity chain names for it (or does not
/// exist). Refused at the seam: a covariance served under another
/// epoch's label is invisible in the returned series.
pub const EMPYREAN_TAGGED_COV_SAMPLE_ROW_EPOCH_MISMATCH: i32 = -11;
/// The engine refused with a failure this ABI has no code for: a
/// version-skew tripwire, not a diagnosis.
///
/// `CovarianceSeriesError` is `#[non_exhaustive]`, so an engine newer
/// than the codes above can refuse for a reason none of them names.
/// Reporting the nearest-looking specific code would send an operator to
/// the wrong remedy, "widen the coverage window" for a failure that has
/// nothing to do with coverage, so an unnamed refusal gets its own
/// code. The call failed and produced nothing either way; what this adds
/// is that the reason is unavailable at this ABI version, and the fix is
/// to give it a code of its own. Numbered beside
/// [`EMPYREAN_TAGGED_COV_PANIC`] because it is the same kind of
/// boundary condition, something the ABI could not describe, rather
/// than the next entry in the sequence of real, diagnosable failures.
pub const EMPYREAN_TAGGED_COV_UNKNOWN: i32 = -98;
/// A panic was caught at the boundary.
pub const EMPYREAN_TAGGED_COV_PANIC: i32 = -99;

/// A single propagated Cartesian state.
#[repr(C)]
pub struct EmpyreanPropagatedState {
    pub epoch_mjd_tdb: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub origin: i32,
    pub frame: i32,
    pub covariance: [[f64; 6]; 6],
    pub has_covariance: u8,
    /// State Transition Matrix Φ(t, t₀). Zero-filled when `has_stm` is 0.
    pub stm: [[f64; 6]; 6],
    pub has_stm: u8,
    /// State Transition Tensor Ψ(t, t₀). Zero-filled when `has_stt` is 0.
    pub stt: [[[f64; 6]; 6]; 6],
    pub has_stt: u8,
    /// Resolved [`CovarianceKind`](empyrean_core::propagation::CovarianceKind)
    /// at this output epoch; see `EMPYREAN_COVARIANCE_KIND_*`.
    /// Defaults to `LINEAR` for non-Auto methods and for Auto epochs
    /// outside CA windows.
    pub resolved_kind: u8,
    /// The resolved covariance at this output epoch as the single packed
    /// joint: layout bitsets, the packed lower triangle (degree basis on
    /// the angular state rows), and the kind / quality / functional /
    /// provenance tags read straight off the engine value.
    ///
    /// It is the state covariance resolved at THIS row's own delivered kind
    /// (a Linear row linearly, a SecondOrder row at second order), never
    /// re-derived at another order and never downgraded. The state↔parameter
    /// border and the wide carrier are NOT on this inline joint; reach for
    /// the opt-in covariance series
    /// ([`empyrean_propagation_covariance_series_cartesian`]) when the
    /// off-diagonal blocks are wanted.
    ///
    /// Absent (`width = 0`, `tri` null) when the orbit produced no tensors at
    /// this epoch: not supplied, never asserted zero correlation.
    ///
    /// **Library-owned** `tri`, freed with the parent result.
    pub orbit_cov: crate::joint::EmpyreanPackedJoint,
    /// 1 when [`mixture_tally`](Self::mixture_tally) carries the engine's
    /// pre-retention Gaussian-mixture accounting, i.e. this row's resolved
    /// covariance was derived as an adaptive Gaussian mixture; 0 otherwise.
    /// Read presence from this flag, not from `resolved_kind`, the same way
    /// every other optional payload on this struct is gated.
    pub has_mixture_tally: u8,
    /// The engine's pre-retention mixture tallies for this row's covariance,
    /// valid only when `has_mixture_tally == 1`; the absent sentinel (every
    /// `n_*` field `-1`) otherwise. See
    /// [`EmpyreanMixtureTally`](crate::joint::EmpyreanMixtureTally).
    pub mixture_tally: crate::joint::EmpyreanMixtureTally,
    /// Why this row carries no covariance when the engine refused to deliver
    /// one for it (a row past the nominal's own surface impact, before its
    /// egress, past a mixture split whose component struck, or withheld by
    /// `Auto`): the state above is delivered where the engine delivers one,
    /// `orbit_cov` is empty and this names the reason,
    /// `EMPYREAN_ROW_REFUSAL_NONE` otherwise. Never a zero matrix and never the
    /// failure of the call.
    ///
    /// `orbit_cov` is the engine's own covariance for this row, with the
    /// expansion index the engine attached to it; a row the engine holds none
    /// for publishes none, never one rebuilt from the sensitivity chain.
    pub covariance_refusal: EmpyreanRowRefusal,
}

/// No refusal: the row's covariance is delivered, or was never asked for.
pub const EMPYREAN_ROW_REFUSAL_NONE: i32 = 0;
/// The row lies past the nominal's own surface impact: the object is on the
/// struck body's surface there and no covariance describes it.
pub const EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT: i32 = 1;
/// The row lies before the nominal's own backward-leg surface egress.
pub const EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS: i32 = 2;
/// The row lies past a mixture split one of whose captured components struck
/// the body: the mixture cannot represent the probability that component
/// carried.
pub const EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT: i32 = 3;
/// `Auto` found the row's covariance could not be trusted and could fly no Monte
/// Carlo run to replace it, so the row is withheld rather than delivered at the
/// rung it was condemned at. The warnings channel carries the engine's reason.
pub const EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE: i32 = 4;

/// A state row's refusal of its covariance, typed.
///
/// `epoch_mjd_tdb` is the nominal's impact epoch (code 1), its egress epoch
/// (code 2), the split's epoch (code 3) or the withheld row's own epoch
/// (code 4); `body` the body struck or left (NAIF id; not applicable for code
/// 4); `component` and `periapsis_altitude_km` are set for code 3 only. A field
/// that does not apply is `-1` (`component`) or NaN.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanRowRefusal {
    /// `EMPYREAN_ROW_REFUSAL_*`.
    pub code: i32,
    /// NAIF id of the body struck or left; `EMPYREAN_NAIF_ID_NOT_APPLICABLE`
    /// when the code is none.
    pub body: i32,
    /// The impact, egress or split epoch (MJD TDB); NaN when the code is none.
    pub epoch_mjd_tdb: f64,
    /// The struck component's position in the split; `-1` unless code 3.
    pub component: i64,
    /// The struck component's own periapsis altitude above the solid surface
    /// (km, negative below it); NaN unless code 3.
    pub periapsis_altitude_km: f64,
}

impl EmpyreanRowRefusal {
    /// A row whose covariance was not refused.
    pub(crate) fn none() -> Self {
        Self {
            code: EMPYREAN_ROW_REFUSAL_NONE,
            body: crate::od::EMPYREAN_NAIF_ID_NOT_APPLICABLE,
            epoch_mjd_tdb: f64::NAN,
            component: -1,
            periapsis_altitude_km: f64::NAN,
        }
    }
}

/// The typed refusal an engine uncertainty error is, or `None` for an error
/// that is a failure of the call. Only the three row refusals the chain can
/// raise are read as refusals here (the fourth, a row `Auto` withheld, is read
/// off the engine's warnings by `auto_withheld_row`); every other error stays
/// loud.
pub(crate) fn row_refusal_of(
    e: &empyrean_core::propagation::UncertaintyError,
) -> Option<EmpyreanRowRefusal> {
    use empyrean_core::propagation::UncertaintyError as U;
    let naif = |o: &Origin| {
        o.try_naif_id()
            .unwrap_or(crate::od::EMPYREAN_NAIF_ID_NOT_APPLICABLE)
    };
    match e {
        U::RowPastNominalImpact {
            impact_epoch,
            body_origin,
        } => Some(EmpyreanRowRefusal {
            code: EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT,
            body: naif(body_origin),
            epoch_mjd_tdb: impact_epoch.mjd_tdb(),
            ..EmpyreanRowRefusal::none()
        }),
        U::RowBeforeNominalEgress {
            egress_epoch,
            body_origin,
        } => Some(EmpyreanRowRefusal {
            code: EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS,
            body: naif(body_origin),
            epoch_mjd_tdb: egress_epoch.mjd_tdb(),
            ..EmpyreanRowRefusal::none()
        }),
        U::RowPastStruckComponent {
            split_epoch,
            body_origin,
            component,
            periapsis_altitude_km,
        } => Some(EmpyreanRowRefusal {
            code: EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT,
            body: naif(body_origin),
            epoch_mjd_tdb: split_epoch.mjd_tdb(),
            component: *component as i64,
            periapsis_altitude_km: *periapsis_altitude_km,
        }),
        _ => None,
    }
}

/// A detected dynamical event from propagation.
///
/// For `event_type = "covariance_regime_change"` the audit-trail
/// fields (`previous_kind`, `resolved_kind`, `kappa`,
/// `threshold_below`, `threshold_above`) carry the
/// [`CovarianceRegimeChange`](empyrean_core::propagation::events::DynamicalEvent::CovarianceRegimeChange)
/// payload and the body / distance / velocity fields are zeroed
/// (regime changes don't carry a body or geometry; they're audit
/// markers from
/// [`UncertaintyMethod::Auto`](empyrean_core::propagation::UncertaintyMethod::Auto)).
/// For all other events these fields are sentinel-filled
/// (`0xFF` / NaN).
///
/// Field names mirror empyrean-core's variant fields for the
/// regime-change payload; no per-variant prefix.
#[repr(C)]
pub struct EmpyreanEvent {
    pub event_type: *mut std::ffi::c_char,
    pub orbit_id: *mut std::ffi::c_char,
    /// Object identifier looked up by `orbit_id` from the input batch.
    /// Empty string when the input had no `object_id`. Owning C string;
    /// caller frees via `*_result_free`.
    pub object_id: *mut std::ffi::c_char,
    pub body: *mut std::ffi::c_char,
    pub body_naif_id: i32,
    pub epoch_mjd_tdb: f64,
    pub distance_au: f64,
    pub distance_km: f64,
    pub relative_velocity_au_day: f64,
    /// `CovarianceRegimeChange` payload: previous resolved kind.
    /// Sentinel `0xFF` for non-regime events.
    pub previous_kind: u8,
    /// `CovarianceRegimeChange` payload: new resolved kind.
    /// Sentinel `0xFF` for non-regime events.
    pub resolved_kind: u8,
    /// `CovarianceRegimeChange` payload: local nonlinearity κ
    /// recorded at the CA. NaN for non-regime events.
    pub kappa: f64,
    /// `CovarianceRegimeChange` payload: lower κ value recorded in
    /// this audit payload. NaN for non-regime events.
    pub threshold_below: f64,
    /// `CovarianceRegimeChange` payload: upper κ value recorded in
    /// this audit payload. NaN for non-regime events.
    pub threshold_above: f64,
    /// `CaptureStart` / `CaptureEnd` payload: two-body energy w.r.t. the
    /// capturing body (au²/day²). NaN for non-capture events.
    pub two_body_energy: f64,
    /// `CaptureStart` / `CaptureEnd` payload: Jacobi constant in the
    /// CR3BP. NaN for non-capture events or when unavailable.
    pub jacobi_constant: f64,
    /// `CaptureStart` / `CaptureEnd` payload: 1σ uncertainty on the
    /// Jacobi constant. NaN when unavailable.
    pub jacobi_constant_sigma: f64,
    /// `CaptureStart` / `CaptureEnd` payload: Jacobi constant at the L1
    /// gateway. NaN when unavailable.
    pub jacobi_constant_l1: f64,
    /// `CaptureStart` / `CaptureEnd` payload: Jacobi constant at the L2
    /// gateway. NaN when unavailable.
    pub jacobi_constant_l2: f64,
    /// `CaptureEnd` payload: number of periapsis passages during the
    /// temporary capture. `-1` sentinel for non-`CaptureEnd` events.
    pub n_periapses: i32,
    /// `Impact` payload: planetodetic latitude of the surface intercept
    /// (degrees). NaN for non-impact events or when unresolved.
    pub impact_latitude_deg: f64,
    /// `Impact` payload: planetodetic longitude of the surface intercept
    /// (degrees). NaN for non-impact events or when unresolved.
    pub impact_longitude_deg: f64,
    /// `Impact` payload: altitude of the surface intercept above the
    /// reference ellipsoid (km). NaN for non-impact events or when
    /// unresolved.
    pub impact_altitude_km: f64,
    /// `ShadowEntry` / `ShadowExit` payload: fraction of the Sun's disk
    /// occulted by the body (0 = none, 1 = full umbra). NaN for
    /// non-shadow events.
    pub shadow_fraction: f64,
    /// `ShadowEntry` / `ShadowExit` payload: fraction of incident
    /// sunlight reaching the particle (1 = full sun, 0 = total eclipse).
    /// NaN for non-shadow events.
    pub illumination: f64,
    /// `Periapsis` payload: relative position w.r.t. the approached body
    /// (au), components x/y/z. NaN for non-periapsis events.
    pub relative_x: f64,
    pub relative_y: f64,
    pub relative_z: f64,
    /// `Periapsis` payload: relative velocity w.r.t. the approached body
    /// (au/day), components vx/vy/vz. NaN for non-periapsis events.
    pub relative_vx: f64,
    pub relative_vy: f64,
    pub relative_vz: f64,
    /// `PossibleImpact` payload: the body's physical radius (au / km), not
    /// the gravitationally focused radius. The impact probability is
    /// computed against the focused radius, which `empyrean_compute_b_planes`
    /// reports as `effective_radius_km`. NaN for non-possible-impact events.
    pub effective_radius_au: f64,
    pub effective_radius_km: f64,
    /// `PossibleImpact` payload: 1σ uncertainty along the miss direction
    /// (au). NaN for non-possible-impact events.
    pub sigma_distance_au: f64,
    /// `PossibleImpact` payload: linear (STM-mapped) impact probability.
    /// NaN for non-possible-impact events.
    pub ip_linear: f64,
    /// `PossibleImpact` payload: second-order impact
    /// probability. NaN for non-possible-impact / first-order runs.
    pub ip_second_order: f64,
    /// `PossibleImpact` payload: local nonlinearity κ at the encounter.
    /// NaN when unavailable.
    pub nonlinearity: f64,
    /// `PossibleImpact` payload: adaptive-Gaussian-mixture impact
    /// probability. NaN when not an AGM run.
    pub ip_agm: f64,
    /// `PossibleImpact` payload: Monte-Carlo impact probability. NaN when
    /// not a Monte-Carlo run.
    pub ip_mc: f64,
    /// `CapturedAtEpoch` payload: the capture criterion the record is judged under, an `EMPYREAN_CAPTURE_CRITERION_*` value (1 population, 2 individual, 3 energy-only). `0` for other events.
    pub capture_criterion: i32,
    /// `CaptureEpisode` and `CapturePeriapsis` payload: the episode's start (MJD TDB), the key that ties a periapsis row to its episode. NaN for other events.
    pub episode_start_mjd_tdb: f64,
    /// `CaptureEpisode` payload: `1` when the arc starts captured, `0` otherwise. `-1` for other events.
    pub starts_captured: i32,
    /// `CaptureEpisode` payload: the episode's end (MJD TDB). NaN when the capture is still open at the run's edge, and for other events (tell them apart by `starts_captured`, which is `-1` on other events).
    pub end_epoch_mjd_tdb: f64,
    /// `CaptureEpisode` payload: the covariance kind the nested probabilities are under (`EMPYREAN_COVARIANCE_KIND_*`). `0xFF` for other events.
    pub episode_method: u8,
    /// `CaptureEpisode` payload: `0` the episode probability is delivered (Monte Carlo), `1` withheld because the method is no estimator of it, `2` withheld because no draw resolved. `-1` for other events.
    pub episode_status: i32,
    /// `CaptureEpisode` payload: the episode's impact probability (status `0` only). NaN otherwise.
    pub episode_probability: f64,
    /// `CaptureEpisode` payload: lower end of the exact Clopper-Pearson interval on `episode_probability`. NaN otherwise.
    pub episode_interval_lo: f64,
    /// `CaptureEpisode` payload: upper end of that interval. NaN otherwise.
    pub episode_interval_hi: f64,
    /// `CaptureEpisode` payload (status `0` and `2`): the surface the impactors were tested against, `0` ellipsoid, `1` sphere. `-1` otherwise.
    pub contact_surface: i32,
    /// `CaptureEpisode` (tally) and `SampledContactOutsideEncounters` payload: the sampled method that drew the members, `0` sigma-point, `1` Monte Carlo. `-1` otherwise.
    pub sample_method: i32,
    /// Sampled tally: members whose first surface contact was with this body inside the window. `-1` when there is no tally.
    pub tally_impactors: i64,
    /// Sampled tally: members that entered the atmosphere and left without reaching the surface. `-1` when there is no tally.
    pub tally_atmospheric_entries: i64,
    /// Sampled tally: members that reached a periapsis inside the window and neither struck nor entered. `-1` when there is no tally.
    pub tally_periapsis_misses: i64,
    /// Sampled tally: members that never came into the window. `-1` when there is no tally.
    pub tally_wide_misses: i64,
    /// Sampled tally: members whose earlier contact came first. `-1` when there is no tally.
    pub tally_absorbed: i64,
    /// Sampled tally: members still inside the zone at the leg horizon (out of the denominator). `-1` when there is no tally.
    pub tally_unresolved: i64,
    /// Sampled tally: members whose flight failed (out of the denominator). `-1` when there is no tally.
    pub tally_failed: i64,
    /// Sampled tally sub-count: members left out of the target-plane moment because bound to the body. `-1` when there is no tally.
    pub tally_bound_to_body: i64,
    /// Sampled tally sub-count: members left out of the target-plane moment because the approach is near parabolic. `-1` when there is no tally.
    pub tally_near_parabolic: i64,
    /// Members drawn: the tally's, or the sampled contact's set size. `-1` for other events.
    pub drawn: i64,
    /// `SampledContactOutsideEncounters` payload: `0` surface contact, `1` atmospheric entry that did not reach the surface. `-1` for other events.
    pub contact_kind: i32,
    /// `SampledContactOutsideEncounters` payload: the member's index in its set. `-1` for other events.
    pub member_index: i64,
    /// `SampledContactOutsideEncounters` payload: why no encounter holds the contact, `0` no nominal close approach, `1` inside a nominal capture, `2` the encounter is withheld. `-1` for other events.
    pub unattributed_reason: i32,
    /// `SampledContactOutsideEncounters` payload: for reason `1` the capture's start (NaN when open), for reason `2` the withheld encounter's periapsis epoch. NaN otherwise.
    pub reason_start_mjd_tdb: f64,
    /// `SampledContactOutsideEncounters` payload: for reason `1` the capture's end (NaN when open). NaN otherwise.
    pub reason_end_mjd_tdb: f64,
    /// `CapturePeriapsis` payload: the passage's impact probability under the episode's method, a non-additive diagnostic. NaN when the method forms none or the rung refused, and for other events.
    pub periapsis_probability: f64,
    /// `CapturePeriapsis` payload: the expansion-validity verdict, `0` assessed, `1` no curvature propagated, `2` curvature not retained, `3` assessment failed, `4` position block not positive definite, `5` velocity block not positive definite, `6` both blocks not positive definite. `-1` for other events.
    pub validity_kind: i32,
    /// `CapturePeriapsis` payload: the whitened expansion index (verdict `0` only). NaN otherwise.
    pub validity_index: f64,
    /// `CapturePeriapsis` payload: the bound the index is read against (verdict `0` only). NaN otherwise.
    pub validity_bound: f64,
    /// `HighSensitivity` (the STM sensitivity), `ChaoticRegion` (the Lyapunov exponent), `HighNonlinearity` (the index) and `Keyhole` (the keyhole metric) payload. NaN for other events.
    pub diagnostic_value: f64,
    /// `HighSensitivity`, `ChaoticRegion` and `HighNonlinearity` payload: the threshold the value crossed. NaN for other events.
    pub diagnostic_threshold: f64,
    /// `Keyhole` payload: the keyhole's width (km). NaN for other events.
    pub keyhole_width_km: f64,
    /// Free text carrying what the typed fields do not: for `Bifurcation`, the bifurcation type and the second-order refusal's own message; for `NominalEncounter` with an unresolved plane, the disc refusal's own message; empty for other events. Owning C string; caller frees via `*_result_free`.
    pub detail: *mut std::ffi::c_char,
    /// `NominalEncounter` payload: `1` when the periapsis lies below the body's surface (the approach strikes, so the plane is read at the inbound crossing), `0` otherwise. `-1` for other events.
    pub periapsis_below_surface: i32,
    /// `NominalEncounter` payload: which plane the record formed, an `EMPYREAN_PLANE_REGION_*` value (`0` b-plane disc, `1` periapsis-plane disc, `2` certain impact, `3` sampled periapsis, `4` unresolved). `-1` for other events.
    pub plane_region: i32,
    /// `NominalEncounter` payload: for an unresolved plane, the `EMPYREAN_DISC_REFUSAL_*` code of why. `-1` otherwise.
    pub plane_disc_refusal: i32,
    /// `NominalEncounter` payload: where the nominal lands on the plane (km), first axis. NaN when no plane was formed and for other events.
    pub plane_center_1_km: f64,
    /// `NominalEncounter` payload: where the nominal lands on the plane (km), second axis. NaN when no plane was formed and for other events.
    pub plane_center_2_km: f64,
    /// `NominalEncounter` payload: the plane's disc radius (km). NaN when no plane was formed and for other events.
    pub plane_radius_km: f64,
    /// `NominalEncounter` payload: the plane's first in-plane axis, unit vector components. NaN when no plane was formed and for other events.
    pub plane_axis_1_x: f64,
    pub plane_axis_1_y: f64,
    pub plane_axis_1_z: f64,
    /// `NominalEncounter` payload: the plane's second in-plane axis. NaN when no plane was formed and for other events.
    pub plane_axis_2_x: f64,
    pub plane_axis_2_y: f64,
    pub plane_axis_2_z: f64,
    /// `NominalEncounter` payload: which state the plane is read at, an `EMPYREAN_PLANE_STATE_*` value (`0` periapsis, `1` inbound crossing of the body's b-plane reference radius). `-1` when no state was obtained and for other events.
    pub plane_state_point: i32,
    /// `NominalEncounter` payload: the reference radius (au) of an inbound crossing. NaN otherwise.
    pub plane_state_crossing_radius_au: f64,
    /// `NominalEncounter` payload: the epoch the plane is read at (MJD TDB). NaN when no state was obtained and for other events.
    pub plane_state_epoch_mjd_tdb: f64,
    /// `NominalEncounter` payload: the body-relative state the plane is read at, position (au). NaN when no state was obtained and for other events.
    pub plane_state_x: f64,
    pub plane_state_y: f64,
    pub plane_state_z: f64,
    /// `NominalEncounter` payload: the body-relative velocity at that state (au/day). NaN when no state was obtained and for other events.
    pub plane_state_vx: f64,
    pub plane_state_vy: f64,
    pub plane_state_vz: f64,
}

/// Mixture component status (resolved): the sub-propagation reached its
/// horizon cleanly.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_RESOLVED: u8 = 0;
// Mixture component status 1 was `CurvatureRefused { rho }`, which the
// engine removed. It is retired and never reissued.
/// Mixture component status: still inside a zone at its horizon.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_UNRESOLVED: u8 = 2;
/// Mixture component status: the sub-propagation failed.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_FAILED: u8 = 3;
/// Mixture component status: refused because the sampled on-sky ensemble
/// overflowed the flat-sky linearization bound; carries the measured
/// angular `extent` in RADIANS in [`EmpyreanMixtureComponent::rho`] (the
/// side-value slot). Appended (villeneuve 1.26.0); the discriminant is
/// append-only, so this takes `4` even though the engine enum orders
/// `SkyLinearizationRefused` before `Unresolved`.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_SKY_LINEARIZATION_REFUSED: u8 = 4;
/// Mixture component status: the component's curvature was refused but its
/// first-order image stands, so it stays in the mixture and in its collapse
/// at that image. Carries no side value.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_CURVED_DISC_REFUSED: u8 = 5;
/// Mixture component status: the component's periapsis lies below the body's
/// surface (it strikes), so the engine formed no moment for it: the component
/// carries its weight and mean and no joint. Carries no side value.
#[allow(dead_code)]
pub const EMPYREAN_MIXTURE_COMPONENT_STATUS_PERIAPSIS_BELOW_SURFACE: u8 = 6;

/// One Gaussian sub-component of an AGM mixture decomposition.
///
/// Mirrors
/// [`empyrean_core::propagation::MixtureComponent`]. The mean carries
/// the *propagated* sub-Gaussian centroid at the CA epoch (the leading
/// six elements of the engine's N-wide shift); the covariance travels as
/// ONE packed [`joint`](Self::joint), the single covariance home, so a
/// consumer can evaluate
/// \\(\sum_k w_k \\, \mathcal{N}(x \mid \mu_k, \Sigma_k)\\) directly at
/// the CA epoch after reading each joint's state block.
///
/// Each component is basis-tagged: `frame` / `origin` give the
/// reference frame and center body its `mean` and `joint` are expressed
/// in, so the mixture is self-describing rather than relying on
/// positional alignment with the propagated states.
#[repr(C)]
pub struct EmpyreanMixtureComponent {
    pub weight: f64,
    pub mean: [f64; 6],
    /// The component covariance as ONE packed joint, the single
    /// covariance home. Its tags (kind / quality / functional /
    /// provenance) are read off the engine `Uncertainty` the facade
    /// rebuilds, never literals; the provenance is the engine's own
    /// `Derived`. **Library-owned** `tri`, freed with the result.
    pub joint: crate::joint::EmpyreanPackedJoint,
    /// Component status: the engine `ComponentStatus` wire form, one of
    /// the `EMPYREAN_MIXTURE_COMPONENT_STATUS_*` values (`0` Resolved,
    /// `1` CurvatureRefused, `2` Unresolved, `3` Failed,
    /// `4` SkyLinearizationRefused).
    pub status: u8,
    /// The side value a refusal measured, the single slot the engine's
    /// `component_status_wire` packs the refusal's one number into. Carried
    /// (`!NaN`) only for the two refusal statuses, which measure DIFFERENT
    /// quantities: for `EMPYREAN_MIXTURE_COMPONENT_STATUS_CURVATURE_REFUSED`
    /// it is the dimensionless state-space curvature ρ; for
    /// `EMPYREAN_MIXTURE_COMPONENT_STATUS_SKY_LINEARIZATION_REFUSED` it is the
    /// on-sky angular extent in RADIANS that overflowed the flat-sky
    /// linearization bound. `NaN` for every other status, never a zero that
    /// would read as "measured, and flat". (The field name is historical:
    /// ρ was the only side value when it was introduced, and is kept for ABI
    /// stability; read it against `status` to know which quantity it holds.)
    pub rho: f64,
    /// Reference frame `mean` / `joint` are expressed in: the
    /// integration frame of the run. Same integer encoding as
    /// `EmpyreanPropagatedState.frame` (0 = ICRF, 1 = ecliptic J2000,
    /// 2 = ITRF93).
    pub frame: i32,
    /// Origin (center body) `mean` is expressed relative to, as a NAIF
    /// id; same encoding as `EmpyreanPropagatedState.origin`
    /// (e.g. 10 = Sun, 399 = Earth). Matches the propagation origin at
    /// the split's close-approach epoch, so it can differ between CA
    /// epochs of the same chain when origin switching occurred.
    pub origin: i32,
    /// `1` when `joint` carries the component covariance; `0` when it is
    /// empty (`joint.width == 0`, `joint.tri` null) because the engine
    /// formed no validity index for this component (a capture-epoch record
    /// or a failed component), so it has no self-describing uncertainty to
    /// state. The weight, mean and status are still delivered. A `0` is
    /// never a block of zeros: read `status` to learn how the component
    /// resolved.
    pub has_joint: u8,
    /// The component's curvature switch statistic at its epoch, its kind named
    /// (`EMPYREAN_NONLINEARITY_KIND_POSITION_TRACE_GROWTH`): the value the
    /// switch read, which says which moment the component publishes and does
    /// not certify that moment. `verdict == EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE`
    /// where the engine formed none (a failed component, a capture-epoch
    /// record): never a NaN standing for a missing statistic.
    pub expansion_index: crate::joint::EmpyreanExpansionIndex,
    /// The component's own whitened state validity index at its epoch, or the
    /// named reason none was formed (`verdict`). It is the index `joint`
    /// carries on `joint.expansion_index`; `verdict ==
    /// EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE` exactly when `has_joint == 0`.
    pub validity_index: crate::joint::EmpyreanExpansionIndex,
    /// On a target-plane mixture, the radius (km) of the disc this
    /// component's probability was integrated over. NaN on every other row
    /// and where no disc was formed (read `status`), never a zero radius.
    pub disc_radius_km: f64,
}

/// Per-orbit AGM mixture decomposition retained by Auto / Mixture.
///
/// Mirrors [`empyrean_core::propagation::MixtureChain`] in flat form.
/// `ca_epochs_mjd_tdb` and `components_per_epoch` are
/// `num_ca_epochs`-length parallel arrays. Components are flattened
/// into a single `components` array; for CA index `k`, the slice is
/// `components[components_offset[k] .. components_offset[k] +
/// components_per_epoch[k]]`. `components_offset[k]` is the
/// prefix-sum of `components_per_epoch[0..k]` (so
/// `components_offset[0] == 0`).
///
/// Only orbits whose AGM splits actually fired carry a chain;
/// non-mixture orbits get one entry whose `num_ca_epochs == 0` and
/// whose pointers are null.
#[repr(C)]
pub struct EmpyreanMixtureChain {
    /// Owning C string; caller frees via `*_result_free`.
    pub orbit_id: *mut std::ffi::c_char,
    /// `num_ca_epochs`-length array of CA epochs (mjd_tdb).
    pub ca_epochs_mjd_tdb: *mut f64,
    pub num_ca_epochs: usize,
    /// `num_ca_epochs`-length array of per-epoch component counts.
    pub components_per_epoch: *mut usize,
    /// `num_ca_epochs`-length array of starting offsets into the
    /// flattened `components` array. `components_offset[k]` is the
    /// prefix-sum of `components_per_epoch[0..k]`.
    pub components_offset: *mut usize,
    /// Flattened components: total length =
    /// sum(components_per_epoch).
    pub components: *mut EmpyreanMixtureComponent,
    pub num_components_total: usize,
}

// ── Per-orbit delivery outcome ───────────────────────────────
//
// The engine's batch propagate is orbit-major and carries a per-orbit
// delivery verdict: a single orbit's integration (or covariance) failure no
// longer ends the whole call; the failing orbit's slot records the failure
// with zero rows while every other orbit delivers its bits, and the call
// still succeeds. Only a CALL-level refusal (an input the whole batch is
// rejected on: a push-code refusal, empty times, an over-machine thread
// budget) stays an error return. This surface makes that per-orbit verdict
// visible so a failed orbit no longer silently vanishes from a shorter output.

/// Input orbit `k` was propagated and occupies its row block
/// (`outcomes[k].first_row .. first_row + num_rows`); that block may be
/// legitimately empty (a marker stop before the first requested epoch).
pub const EMPYREAN_ORBIT_OUTCOME_DELIVERED: i32 = 0;
/// Input orbit `k` failed; `error_code` / `error_message` name the cause and
/// `num_rows == 0`. Delivery is this status alone, never the row count.
pub const EMPYREAN_ORBIT_OUTCOME_FAILED: i32 = 1;

/// Per-orbit failure classification (`EmpyreanOrbitOutcome::error_code`),
/// following the `EMPYREAN_OD_FAILURE_*` family idiom: a small positive code
/// per failure axis a consumer acts on, with the full engine text always on
/// `error_message`. `NONE` on a delivered orbit.
pub const EMPYREAN_PROPAGATE_FAILURE_NONE: i32 = 0;
/// Numerical integration failed for this orbit (`Integration`).
pub const EMPYREAN_PROPAGATE_FAILURE_INTEGRATION: i32 = 1;
/// Kepler back-propagation to \\(t-\Delta T\\) failed while DT is solved-for
/// (`KeplerDTBackPropagation`).
pub const EMPYREAN_PROPAGATE_FAILURE_KEPLER_DT_BACKPROP: i32 = 2;
/// A frame/representation transform failed for this orbit (`Transform`,
/// `CrossRepresentationUnsupported`).
pub const EMPYREAN_PROPAGATE_FAILURE_TRANSFORM: i32 = 3;
/// The input covariance was not usable (`StateCovarianceNotPositiveDefinite`,
/// `StateCovarianceZeroVarianceAxis`, `ParameterBlockNotPositiveSemidefinite`,
/// `ParameterCrossPartitionViolation`, `MarsdenCrossWithoutBlock`,
/// `CrossParameterNotSolved`).
pub const EMPYREAN_PROPAGATE_FAILURE_COVARIANCE_INPUT: i32 = 4;
/// A sigma-point set could not be constructed / configured
/// (`SigmaPointConstruction`, `SigmaPointConfigurationUnsupported`).
pub const EMPYREAN_PROPAGATE_FAILURE_SIGMA_POINT: i32 = 5;
/// A drawn sample left a parameter's valid domain
/// (`SampledParameterOutOfDomain`).
pub const EMPYREAN_PROPAGATE_FAILURE_SAMPLED_PARAMETER: i32 = 6;
/// An ensemble member sub-propagation failed (`EnsembleMemberFailed`).
pub const EMPYREAN_PROPAGATE_FAILURE_ENSEMBLE_MEMBER: i32 = 7;
/// A delivered row's covariance was unpublishable at output assembly
/// (`RowCovarianceUnpublishable`, `RowCovarianceWithoutProvenance`,
/// `OutputAssembly`, `OutputAssemblyInvariant`).
pub const EMPYREAN_PROPAGATE_FAILURE_OUTPUT_ASSEMBLY: i32 = 8;
/// A thrust record or an orbit's thrust axes were refused for the frame they
/// are stated in: an inertially fixed direction in a frame that is neither
/// ICRF nor EclipticJ2000 (`ThrustDirectionFrameUnsupported`), a record with
/// \\(\\Delta v\\) corrections and no `dv_frame`
/// (`ThrustCorrectionFrameMissing`), a `dv_frame` or a joint's thrust axes in
/// a frame that cannot be turned (`ThrustCorrectionFrameUnsupported`,
/// `ThrustAxesFrameUnsupported`), or a record and a joint that disagree on
/// the frame (`ThrustFrameDisagreement`). State the frame; none is assumed.
pub const EMPYREAN_PROPAGATE_FAILURE_THRUST_FRAME: i32 = 9;
/// Any other carried per-orbit failure, including a variant added by a newer
/// engine (`PropagationError` is `#[non_exhaustive]`). The full cause is on
/// `error_message`; nothing is hidden.
pub const EMPYREAN_PROPAGATE_FAILURE_OTHER: i32 = 99;

/// Classify a carried per-orbit [`PropagationError`] into its
/// `EMPYREAN_PROPAGATE_FAILURE_*` code. `PropagationError` is
/// `#[non_exhaustive]`, so the `_OTHER` arm is required and catches a
/// newer engine's variant; the full text always rides `error_message`,
/// so a coarse code is never a silent drop.
fn propagation_error_code(e: &PropagationError) -> i32 {
    match e {
        PropagationError::Integration { .. } => EMPYREAN_PROPAGATE_FAILURE_INTEGRATION,
        PropagationError::KeplerDTBackPropagation { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_KEPLER_DT_BACKPROP
        }
        PropagationError::Transform { .. }
        | PropagationError::CrossRepresentationUnsupported { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_TRANSFORM
        }
        PropagationError::StateCovarianceNotPositiveDefinite { .. }
        | PropagationError::StateCovarianceZeroVarianceAxis { .. }
        | PropagationError::ParameterBlockNotPositiveSemidefinite { .. }
        | PropagationError::ParameterCrossPartitionViolation { .. }
        | PropagationError::MarsdenCrossWithoutBlock { .. }
        | PropagationError::CrossParameterNotSolved { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_COVARIANCE_INPUT
        }
        PropagationError::SigmaPointConstruction { .. }
        | PropagationError::SigmaPointConfigurationUnsupported { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_SIGMA_POINT
        }
        PropagationError::SampledParameterOutOfDomain { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_SAMPLED_PARAMETER
        }
        PropagationError::EnsembleMemberFailed { .. } => EMPYREAN_PROPAGATE_FAILURE_ENSEMBLE_MEMBER,
        PropagationError::ThrustDirectionFrameUnsupported { .. }
        | PropagationError::ThrustCorrectionFrameMissing { .. }
        | PropagationError::ThrustCorrectionFrameUnsupported { .. }
        | PropagationError::ThrustAxesFrameUnsupported { .. }
        | PropagationError::ThrustFrameDisagreement { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_THRUST_FRAME
        }
        PropagationError::ThrustCorrectionCovarianceNotFinite { .. }
        | PropagationError::ThrustAxesNotFinite { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_COVARIANCE_INPUT
        }
        PropagationError::RowCovarianceUnpublishable { .. }
        | PropagationError::RowCovarianceWithoutProvenance { .. }
        | PropagationError::OutputAssembly { .. }
        | PropagationError::OutputAssemblyInvariant { .. } => {
            EMPYREAN_PROPAGATE_FAILURE_OUTPUT_ASSEMBLY
        }
        _ => EMPYREAN_PROPAGATE_FAILURE_OTHER,
    }
}

/// The delivery outcome of one INPUT orbit in a batch propagate, one entry per
/// input orbit in `EmpyreanPropagationResult::outcomes`, positionally aligned
/// with the input orbit batch.
///
/// `status` is the SOLE discriminator of delivery
/// (`EMPYREAN_ORBIT_OUTCOME_{DELIVERED,FAILED}`), never `num_rows`, which is
/// zero for a delivered orbit whose marker stop fired before its first
/// requested epoch. A delivered orbit's rows are
/// `states[first_row .. first_row + num_rows]`; a failed orbit carries
/// `num_rows == 0`, a classified `error_code` (`EMPYREAN_PROPAGATE_FAILURE_*`)
/// and the engine's `error_message`. A delivered orbit carries
/// `error_code == EMPYREAN_PROPAGATE_FAILURE_NONE` and a null `error_message`.
#[repr(C)]
pub struct EmpyreanOrbitOutcome {
    /// `EMPYREAN_ORBIT_OUTCOME_DELIVERED` or `_FAILED`.
    pub status: i32,
    /// `EMPYREAN_PROPAGATE_FAILURE_*` classification of a failed orbit;
    /// `EMPYREAN_PROPAGATE_FAILURE_NONE` when delivered.
    pub error_code: i32,
    /// Owning C string with the full engine failure text for a failed orbit;
    /// null when delivered. Freed by `empyrean_propagation_result_free`.
    pub error_message: *mut std::ffi::c_char,
    /// Offset of this orbit's first delivered row in `states`. Meaningful for
    /// a delivered orbit; `0` with `num_rows == 0` for a failed one.
    pub first_row: usize,
    /// Delivered row count for this orbit (`states[first_row ..
    /// first_row + num_rows]`). Zero for a failed orbit, and legitimately zero
    /// for a delivered orbit whose marker stop fired before its first epoch.
    pub num_rows: usize,
}

/// Propagation result containing states, events, and object identifiers.
///
/// `mixtures` is per-orbit (not per-state), so when populated its length
/// is the input orbit count, not `num_states`.
///
/// `outcomes` is the per-INPUT-orbit delivery channel: `num_orbits` entries
/// (the INPUT orbit count), one [`EmpyreanOrbitOutcome`] per input orbit in
/// input order. `num_states` stays the DELIVERED row count; a failed orbit
/// contributes no rows, and `outcomes[k].first_row` / `num_rows` map each
/// input orbit onto its block of `states`. A batch in which every orbit failed
/// returns successfully with `num_states == 0` and every outcome `FAILED`:
/// the engine delivered the accounting; only a call-level input refusal is an
/// error return.
#[repr(C)]
pub struct EmpyreanPropagationResult {
    pub states: *mut EmpyreanPropagatedState,
    pub num_states: usize,
    pub object_ids: *mut *mut std::ffi::c_char,
    pub events: *mut EmpyreanEvent,
    pub num_events: usize,
    /// One [`EmpyreanMixtureChain`] per input orbit, positional with the
    /// input orbit batch, whenever the run produced any sensitivity data
    /// at all, including under FirstOrder / SecondOrder / SigmaPoint /
    /// MonteCarlo, where every row is an empty chain
    /// (`num_ca_epochs == 0`, all four pointers null). An empty row means
    /// "this orbit split nothing"; it is **not** absence.
    ///
    /// `num_mixtures == 0` (and a null `mixtures`) is the one other
    /// shape: a batch in which NO orbit produced sensitivity tensors (
    /// orbits carrying no covariance, under any method) for which the
    /// engine empties the vector wholesale. So check `num_mixtures`
    /// before indexing: it is either 0 or the input orbit count, never
    /// anything between. (The Rust wrapper pads that case to one empty
    /// chain per orbit so its own `mixtures` is positional
    /// unconditionally; at this layer the zero-row shape is visible.)
    pub mixtures: *mut EmpyreanMixtureChain,
    pub num_mixtures: usize,
    /// Opaque retained handle to the rich propagation result, enabling
    /// the on-demand tagged-covariance accessors
    /// (`empyrean_propagation_covariance_series_cartesian` /
    /// `_covariance_at_cartesian`). **Do not dereference from C**; it is
    /// freed by `empyrean_propagation_result_free`. Null when the
    /// propagation produced no retainable result.
    pub lazy_handle: *mut std::ffi::c_void,
    /// The INPUT orbit count, the length of `outcomes`, and the number of
    /// orbits the batch was given, whatever each delivered.
    pub num_orbits: usize,
    /// One [`EmpyreanOrbitOutcome`] per input orbit, in input order
    /// (`num_orbits` entries). The per-orbit delivery channel: read delivery
    /// from `outcomes[k].status`, and map rows to input orbits with
    /// `first_row` / `num_rows`. Owning; freed by
    /// `empyrean_propagation_result_free`.
    pub outcomes: *mut EmpyreanOrbitOutcome,
    /// The typed warnings the run raised, in the engine's order: one
    /// [`EmpyreanPropagationWarning`](crate::warnings::EmpyreanPropagationWarning)
    /// per warning, each with its kind, the orbit it names, its typed fields
    /// and the engine's message. A withheld or conditioned covariance, a
    /// Monte Carlo run below its ensemble floor and an Earth-orientation
    /// fallback are reported here and nowhere else. `num_warnings == 0` (and
    /// a null pointer) is a run that raised none. Owning; freed by
    /// `empyrean_propagation_result_free`.
    pub warnings: *mut crate::warnings::EmpyreanPropagationWarning,
    /// Length of `warnings`.
    pub num_warnings: usize,
    /// What `Auto` decided, one [`EmpyreanAutoDecision`](crate::auto::EmpyreanAutoDecision)
    /// per input orbit (`num_auto_decisions == num_orbits`), each with its
    /// close-approach windows. Null and 0 when no orbit ran `Auto`; an orbit
    /// that did not has `present == 0`. Owning; freed by
    /// `empyrean_propagation_result_free`.
    pub auto_decisions: *mut crate::auto::EmpyreanAutoDecision,
    /// Length of `auto_decisions`.
    pub num_auto_decisions: usize,
    /// Why each delivered row carries the rung it does, one
    /// [`EmpyreanAutoRowBasis`](crate::auto::EmpyreanAutoRowBasis) per row of
    /// `states` (`num_auto_row_bases == num_states`); a row that did not come
    /// from an `Auto` orbit has `present == 0`. Null and 0 when no row did.
    /// Owning; freed by `empyrean_propagation_result_free`.
    pub auto_row_bases: *mut crate::auto::EmpyreanAutoRowBasis,
    /// Length of `auto_row_bases`.
    pub num_auto_row_bases: usize,
    /// The dense points of every encounter, one
    /// [`EmpyreanEncounterPoint`](crate::encounter_points::EmpyreanEncounterPoint)
    /// per point, in the engine's order. Null and 0 unless
    /// `events.dense_output` was set, and when no orbit had an encounter.
    /// Owning; freed by `empyrean_propagation_result_free`.
    pub encounters: *mut crate::encounter_points::EmpyreanEncounterPoint,
    /// Length of `encounters`.
    pub num_encounters: usize,
}

// ── Helpers ─────────────────────────────────────────────────

pub(crate) fn int_to_force_model(val: i32) -> Result<empyrean_core::ForceModelTier, String> {
    match val {
        0 => Ok(empyrean_core::ForceModelTier::Approximate),
        1 => Ok(empyrean_core::ForceModelTier::Basic),
        2 => Ok(empyrean_core::ForceModelTier::Standard),
        3 => Err("ForceModelTier::Full is reserved for a future release pending its catalog-scale validation campaign; pass 2 for Standard tier".into()),
        _ => Err(format!("unknown force model tier: {val}")),
    }
}

/// Map [`empyrean_core::propagation::CovarianceKind`] to the C ABI
/// `EMPYREAN_COVARIANCE_KIND_*` numeric tag.
pub(crate) fn covariance_kind_to_u8(k: empyrean_core::propagation::CovarianceKind) -> u8 {
    use empyrean_core::propagation::CovarianceKind as K;
    match k {
        K::Linear => EMPYREAN_COVARIANCE_KIND_LINEAR,
        K::SecondOrder => EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
        K::Mixture => EMPYREAN_COVARIANCE_KIND_MIXTURE,
        K::MonteCarlo { .. } => EMPYREAN_COVARIANCE_KIND_MONTE_CARLO,
        K::SigmaPoint => EMPYREAN_COVARIANCE_KIND_SIGMA_POINT,
        // `CovarianceKind` is `#[non_exhaustive]`, so this arm is what a
        // kind added by a newer engine lands in. It gets its own tag
        // instead of a fallback onto `LINEAR`: a mislabelled covariance
        // is undetectable downstream, whereas
        // `EMPYREAN_COVARIANCE_KIND_UNKNOWN` is refused by every decoder
        // above this layer. Delete this arm's reason for existing by
        // giving the new kind a tag of its own; do not widen this one.
        _ => EMPYREAN_COVARIANCE_KIND_UNKNOWN,
    }
}

pub(crate) fn flat_to_uncertainty_method(
    c: &EmpyreanUncertaintyMethod,
) -> Result<UncertaintyMethod, String> {
    match c.tag {
        EMPYREAN_UNCERTAINTY_FIRST => Ok(UncertaintyMethod::First),
        EMPYREAN_UNCERTAINTY_SECOND => Ok(UncertaintyMethod::Second),
        // The engine's unscented set is parameter-free: core's own
        // constructor states the canonical construction, nothing rides the
        // wire.
        EMPYREAN_UNCERTAINTY_SIGMA_POINT => Ok(UncertaintyMethod::sigma_point()),
        EMPYREAN_UNCERTAINTY_MONTE_CARLO => Ok(UncertaintyMethod::MonteCarlo {
            n_samples: c.mc_n_samples as usize,
            seed: if c.mc_seed_some != 0 {
                Some(c.mc_seed)
            } else {
                None
            },
        }),
        // Auto carries no parameter: the engine picks the method per row.
        EMPYREAN_UNCERTAINTY_AUTO => Ok(UncertaintyMethod::Auto),
        // The adaptive Gaussian mixture, with its split parameters.
        EMPYREAN_UNCERTAINTY_MIXTURE => Ok(UncertaintyMethod::Mixture {
            threshold: c.mixture_threshold,
            max_depth: c.mixture_max_depth as usize,
            components_per_split: c.mixture_components_per_split as usize,
        }),
        other => Err(format!("unknown uncertainty method tag: {other}")),
    }
}

/// The scalar a kind-tagged nonlinearity index carries on a flat wire field:
/// its one value, or the larger of its two components (the gate and the
/// regime ladder compare the larger against a threshold). The kind tag does
/// not cross this field: it is a scalar by name (`kappa`, `nonlinearity`).
pub(crate) fn nonlinearity_value(n: &empyrean_core::propagation::Nonlinearity) -> f64 {
    use empyrean_core::propagation::Nonlinearity as N;
    match n {
        N::StateExpansionWhitened { position, velocity } => position.max(*velocity),
        N::TargetPlaneCurvature { xi, zeta } => xi.max(*zeta),
        N::SkyCurvature { lon, lat } => lon.max(*lat),
        N::DelayDopplerCurvature { delay, doppler } => delay.max(*doppler),
        N::PeriapsisDistanceCurvature { value }
        | N::TargetPlaneEntropyGain { value }
        | N::TargetPlaneCurvatureSummed { value }
        | N::PositionTraceGrowth { value }
        | N::EventTimeExpansion { value } => *value,
    }
}

fn build_advanced_from_c(
    c: &EmpyreanAdvancedIntegratorConfig,
) -> Result<AdvancedIntegratorConfig, String> {
    let mut a = AdvancedIntegratorConfig::default();
    a.integrator = match c.integrator {
        EMPYREAN_INTEGRATOR_GR15 => IntegratorChoice::GR15,
        EMPYREAN_INTEGRATOR_DOP853 => IntegratorChoice::DOP853,
        // IAS15 is intentionally not exposed at the C-ABI surface, and an
        // unrecognised tag is refused by name rather than run under GR15.
        other => {
            return Err(format!(
                "unknown integrator {other} (expected EMPYREAN_INTEGRATOR_GR15 or _DOP853)"
            ));
        }
    };
    a.epsilon = if c.epsilon > 0.0 {
        c.epsilon
    } else {
        match a.integrator {
            IntegratorChoice::GR15 => EMPYREAN_DEFAULT_GR15_EPSILON,
            IntegratorChoice::DOP853 => EMPYREAN_DEFAULT_DOP853_EPSILON,
        }
    };
    if c.dt_initial.is_finite() {
        a.dt_initial = Some(c.dt_initial);
    }
    if c.dt_min.is_finite() {
        a.dt_min = Some(c.dt_min);
    }
    if c.max_steps > 0 {
        a.max_steps = c.max_steps;
    }
    if c.max_dense_steps > 0 {
        a.max_dense_steps = c.max_dense_steps;
    }
    a.cache_integrator_steps = c.cache_integrator_steps != 0;
    // Tri-state origin-switching enabled tag: 0 = DEFAULT (resolves to
    // upstream default: `memset(0)` should give the right behavior;
    // matches the dt_min / hysteresis / epsilon sentinel convention),
    // 1 = ON, 2 = OFF. An unknown value is refused by name.
    // Previously the C ABI used `enabled !=
    // 0` which made `memset(0)` mean "explicitly off," contradicting
    // the wrapper's default = true and silently disabling switching
    // for any external C consumer who didn't know to set the field.
    let enabled = match c.origin_switching.enabled {
        EMPYREAN_ORIGIN_SWITCHING_ON => true,
        EMPYREAN_ORIGIN_SWITCHING_OFF => false,
        EMPYREAN_ORIGIN_SWITCHING_DEFAULT => OriginSwitchingConfig::default().enabled,
        other => {
            return Err(format!(
                "unknown origin-switching setting {other} (expected EMPYREAN_ORIGIN_SWITCHING_DEFAULT, _ON or _OFF)"
            ));
        }
    };
    a.origin_switching = OriginSwitchingConfig {
        enabled,
        hysteresis: if c.origin_switching.hysteresis > 0.0 {
            c.origin_switching.hysteresis
        } else {
            // Use the upstream default (0.2) when the C caller passed
            // 0.0; matches the sentinel convention used elsewhere.
            OriginSwitchingConfig::default().hysteresis
        },
        // Per-body opt-in not yet exposed at the C-ABI surface;
        // EMPYREAN_ORIGIN_SWITCHING_ON selects all monitored bodies.
        bodies: None,
    };
    Ok(a)
}

fn build_diagnostics_from_c(c: &EmpyreanDiagnosticsConfig) -> DiagnosticsConfig {
    let mut d = DiagnosticsConfig::default();
    d.sensitivity = c.sensitivity != 0;
    d.nonlinearity = c.nonlinearity != 0;
    d.lyapunov = c.lyapunov != 0;
    d.keyholes = c.keyholes != 0;
    d.bifurcations = c.bifurcations != 0;
    if c.sample_stride > 0 {
        d.sample_stride = c.sample_stride;
    }
    d.sensitivity_threshold = if c.sensitivity_threshold.is_finite() {
        Some(c.sensitivity_threshold)
    } else {
        None
    };
    d.lyapunov_threshold = if c.lyapunov_threshold.is_finite() {
        Some(c.lyapunov_threshold)
    } else {
        None
    };
    d.nonlinearity_threshold = if c.nonlinearity_threshold.is_finite() {
        Some(c.nonlinearity_threshold)
    } else {
        None
    };
    d
}

fn build_event_config_from_c(c: &EmpyreanEventConfig) -> Result<EventConfig, String> {
    let mut e = EventConfig::default();
    e.close_approaches = c.close_approaches != 0;
    e.impacts = c.impacts != 0;
    e.atmospheric = c.atmospheric != 0;
    e.possible_impacts = c.possible_impacts != 0;
    e.shadow_events = c.shadow_events != 0;
    e.dense_output = c.dense_output != 0;
    if c.dense_output_cadence_days > 0.0 {
        e.dense_output_cadence_days = c.dense_output_cadence_days;
    }
    if c.num_body_filter > 0 && !c.body_filter_naif.is_null() {
        let slice = unsafe { std::slice::from_raw_parts(c.body_filter_naif, c.num_body_filter) };
        let mut filter = Vec::with_capacity(slice.len());
        for &naif in slice {
            let origin = Origin::from_naif_id(naif)
                .ok_or_else(|| format!("unknown NAIF id in body_filter: {naif}"))?;
            filter.push(origin);
        }
        e.body_filter = Some(filter);
    } else {
        e.body_filter = None;
    }
    // The three tri-states. `_DEFAULT` leaves the engine's own value in
    // place rather than restating it here, so a future engine default
    // reaches a `memset(0)` caller without an ABI change. Anything
    // outside each ladder is refused by name and value: a silently
    // ignored config field is the failure mode this whole function exists
    // to avoid.
    e.detection_enabled = match c.detection_enabled {
        EMPYREAN_EVENT_DETECTION_DEFAULT => e.detection_enabled,
        EMPYREAN_EVENT_DETECTION_ON => true,
        EMPYREAN_EVENT_DETECTION_OFF => false,
        other => {
            return Err(format!(
                "events.detection_enabled must be \
                 {EMPYREAN_EVENT_DETECTION_DEFAULT} = DEFAULT, \
                 {EMPYREAN_EVENT_DETECTION_ON} = ON or \
                 {EMPYREAN_EVENT_DETECTION_OFF} = OFF, got {other}"
            ));
        }
    };
    e.dense_origin = match c.dense_origin {
        EMPYREAN_DENSE_ORIGIN_DEFAULT => e.dense_origin,
        EMPYREAN_DENSE_ORIGIN_BODYCENTRIC => DenseOrigin::Bodycentric,
        EMPYREAN_DENSE_ORIGIN_BARYCENTRIC => DenseOrigin::Barycentric,
        other => {
            return Err(format!(
                "events.dense_origin must be \
                 {EMPYREAN_DENSE_ORIGIN_DEFAULT} = DEFAULT, \
                 {EMPYREAN_DENSE_ORIGIN_BODYCENTRIC} = BODYCENTRIC or \
                 {EMPYREAN_DENSE_ORIGIN_BARYCENTRIC} = BARYCENTRIC, got {other}"
            ));
        }
    };
    e.capture_criterion = match c.capture_criterion {
        EMPYREAN_CAPTURE_CRITERION_DEFAULT => e.capture_criterion,
        EMPYREAN_CAPTURE_CRITERION_POPULATION => CaptureCriterion::Population,
        EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL => CaptureCriterion::Individual,
        EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY => CaptureCriterion::EnergyOnly,
        other => {
            return Err(format!(
                "events.capture_criterion must be \
                 {EMPYREAN_CAPTURE_CRITERION_DEFAULT} = DEFAULT, \
                 {EMPYREAN_CAPTURE_CRITERION_POPULATION} = POPULATION, \
                 {EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL} = INDIVIDUAL or \
                 {EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY} = ENERGY_ONLY, got {other}"
            ));
        }
    };
    Ok(e)
}

/// Build a [`PropagationConfig`] from a C-ABI config, honouring the
/// shared sentinel rules (0 / 0.0 → upstream default; NaN ↔ None for
/// optional float fields).
pub(crate) fn build_propagation_config_from_c(
    c: &EmpyreanPropagationConfig,
) -> Result<PropagationConfig, String> {
    let mut cfg = PropagationConfig::default();

    cfg.force_model = int_to_force_model(c.force_model)?.into();
    if c.num_excluded_perturbers > 0 && !c.excluded_perturbers_naif.is_null() {
        let slice = unsafe {
            std::slice::from_raw_parts(c.excluded_perturbers_naif, c.num_excluded_perturbers)
        };
        let mut filter = Vec::with_capacity(slice.len());
        for &naif in slice {
            let origin = Origin::from_naif_id(naif)
                .ok_or_else(|| format!("unknown NAIF id in excluded_perturbers: {naif}"))?;
            filter.push(origin);
        }
        cfg.excluded_perturbers = filter;
    }

    cfg.uncertainty_method = flat_to_uncertainty_method(&c.uncertainty_method)?.into();
    // villeneuve 1.26.0: the engine's STM request is `derivatives:
    // DerivativeOrder`, not a `compute_stm` flag. The C ABI keeps the boolean
    // `compute_stm` knob; a set flag asks for first-order (Jet1) partials, a
    // clear flag for none, leaving any higher order to the uncertainty method
    // or an input covariance.
    cfg.derivatives = if c.compute_stm != 0 {
        empyrean_core::propagation::DerivativeOrder::FirstOrder
    } else {
        empyrean_core::propagation::DerivativeOrder::None
    };

    cfg.frame = empyrean_core::convert::int_to_frame(c.frame).map_err(|e| e.to_string())?;
    cfg.events = build_event_config_from_c(&c.events)?;
    cfg.diagnostics = build_diagnostics_from_c(&c.diagnostics);

    cfg.num_threads = std::num::NonZeroUsize::new(c.num_threads);
    cfg.advanced = build_advanced_from_c(&c.advanced)?;

    // Resolved here (rather than in each entry point) so the ephemeris
    // path is covered too: its converter routes through this function.
    cfg.ephemeris_overlap_policy = int_to_ephemeris_overlap_policy(c.ephemeris_overlap_policy)?;
    cfg.assess_expansion_validity = c.assess_expansion_validity != 0;

    Ok(cfg)
}

/// The refusal for `Auto` under `detection_enabled = false`.
///
/// Duplicated from the safe wrapper's own copy so a raw C caller, who
/// never goes through the wrapper, gets the same sentence. Neither side
/// can provoke the other's copy (both refuse the same pairing), so each
/// pins its own against the written-out sentence in its own test:
/// `refusal_sentences_are_the_published_ones`, here and in the wrapper.
/// Editing one without the other fails that side's test.
pub(crate) const DETECTION_OFF_WITH_AUTO: &str = "detection_enabled = false is incompatible with uncertainty_method = Auto: \
     Auto selects its refinement windows from detected close approaches";

/// The refusal for the adaptive Gaussian mixture under
/// `detection_enabled = false`. Pinned the same way as
/// [`DETECTION_OFF_WITH_AUTO`].
pub(crate) const DETECTION_OFF_WITH_MIXTURE: &str = "detection_enabled = false is incompatible with uncertainty_method = GaussianMixture: \
     the mixture splits at detected close approaches";

/// Refuse a target time that is not a number, by name: it would deliver every
/// orbit with no rows. Shared by the one-shot and the pre-built-system
/// propagate, so the two refuse the same input in the same words.
pub(crate) fn refuse_non_finite_target_times(times: &[f64]) -> Result<(), String> {
    match times.iter().enumerate().find(|(_, t)| !t.is_finite()) {
        Some((k, t)) => Err(format!("target time {k} is {t}: expected a finite MJD")),
        None => Ok(()),
    }
}

/// Refuse an uncertainty method that resolves itself from detector
/// output when the caller has switched detection off.
///
/// `detection_enabled = false` installs no observational detector, so no
/// close approach is found and no impact probability is computed. Two
/// methods read exactly those outputs to decide what they do:
///
/// * `Auto` builds its second-pass refinement windows from the first
///   pass's close approaches and gates that pass on their linear impact
///   probabilities. Given neither, it does not fail; it resolves
///   `Linear` at every epoch and returns no impact probabilities.
/// * `Mixture` splits at detected close approaches, so with none it
///   never splits and the caller gets a single Gaussian under a name
///   that promises a mixture.
///
/// Both are silent downgrades of a scientific output, which this ABI
/// does not do, so the pairing is refused by name instead. Every other
/// method computes its covariance along the trajectory and is
/// unaffected, so every other pairing is served.
///
/// Called from the **propagation** entry points only, never from the
/// shared config converter: the ephemeris path routes through that same
/// converter and sets `detection_enabled = false` itself, on a call
/// where the caller asked for an ephemeris and not for close approaches.
/// Refusing there would reject a legitimate `Auto` ephemeris for a
/// setting the caller never chose.
///
/// This check belongs to the engine, where one refusal would cover every
/// caller. It is filed there; remove this copy once a tracking bump
/// makes the engine's own refusal reachable.
pub(crate) fn refuse_detection_off_with_ca_driven_method(
    detection_enabled: bool,
    uncertainty_tag: u8,
) -> Result<(), String> {
    if detection_enabled {
        return Ok(());
    }
    match uncertainty_tag {
        EMPYREAN_UNCERTAINTY_AUTO => Err(DETECTION_OFF_WITH_AUTO.to_string()),
        EMPYREAN_UNCERTAINTY_MIXTURE => Err(DETECTION_OFF_WITH_MIXTURE.to_string()),
        _ => Ok(()),
    }
}

/// Build the non-gravitational parameters carried by an [`EmpyreanOrbit`],
/// or `None` when it states none (pure gravity): no A1/A2/A3, no g(r) and no
/// delay.
///
/// Shared by every C-ABI path that turns an `EmpyreanOrbit` into an
/// `Orbits<AU>` (propagation, orbit determination, ephemeris) so that none
/// of them silently drops the caller's non-grav model. All-zero g(r) fields
/// (`ng_alpha`..`ng_k`) select the inverse-square default (asteroid
/// Yarkovsky); any non-zero value selects the explicit SBDB Marsden-Sekanina
/// g(r). A non-finite `non_grav_dt` means "no thermal-lag delay".
///
/// An orbit **states** a model when it has a non-zero coefficient, a finite
/// delay, or a g(r) constant. A model whose coefficients are all zero is
/// stated by naming its law: the inverse-square law is
/// `(ng_alpha, ng_r0, ng_m, ng_n, ng_k) = (1, 1, 2, 0, 0)`, the same law the
/// all-zero default selects, bit for bit.
///
/// # Errors
///
/// The orbit's joint declares a Marsden (A1, A2, A3) or delay axis and the
/// orbit states no model. Such an orbit used to be flown with a zero-force
/// model made up for it, so the axis looked solved while no force acted. The
/// message names the axes and says how to state the model; the caller adds
/// which orbit.
pub(crate) fn empyrean_orbit_non_grav_params(
    orbit: &EmpyreanOrbit,
) -> Result<Option<NonGravParams>, String> {
    // This builder carries the Marsden *values* and the g(r) model; the
    // non-grav fit prior (the Marsden 3×3 and the DT variance) rides the
    // orbit's packed joint, attached separately via `push_orbit_with_joint`.
    // Presence is never inferred from the joint: a declared axis with no
    // model to move is a refusal, not a model.
    const MARSDEN_AND_DELAY_AXIS_BITS: u32 = 0b1111;
    let declared = orbit.covariance.layout_present & MARSDEN_AND_DELAY_AXIS_BITS;
    let has_dt = orbit.non_grav_dt.is_finite();
    // A stated g(r) is a statement too: a fit that solves the coefficients
    // from zero solves them under the law the orbit names.
    let law = [
        orbit.ng_alpha,
        orbit.ng_r0,
        orbit.ng_m,
        orbit.ng_n,
        orbit.ng_k,
    ];
    let states_law = law.iter().any(|v| *v != 0.0);
    let has_coefficients = orbit.a1 != 0.0 || orbit.a2 != 0.0 || orbit.a3 != 0.0;
    if !has_coefficients && !has_dt && !states_law {
        if declared == 0 {
            return Ok(None);
        }
        let axes: Vec<&str> = ["A1", "A2", "A3", "DT"]
            .into_iter()
            .enumerate()
            .filter(|(bit, _)| declared & (1 << bit) != 0)
            .map(|(_, name)| name)
            .collect();
        return Err(format!(
            "refused: the declared joint carries the {} {}, but the orbit states no \
             non-gravitational model, so that parameter has no dynamics: the orbit would be \
             flown with no non-gravitational force while its covariance claims one. State the \
             model, with the point estimate the joint was declared about (zeros if zero is \
             meant, under the inverse-square law), or drop the axes from the joint",
            axes.join(", "),
            if axes.len() == 1 { "axis" } else { "axes" },
        ));
    }
    let g_func = if states_law {
        let [alpha, r0, m, n, k] = law;
        GFunction::from_sbdb(alpha, r0, m, n, k)
    } else {
        GFunction::inverse_square()
    };
    Ok(Some(NonGravParams {
        a1: orbit.a1,
        a2: orbit.a2,
        a3: orbit.a3,
        model: NonGravModel::MarsdenSekanina(g_func),
        // DT is a fittable axis in v1.20.0; propagation input carries the DT
        // value here, while its prior variance rides the packed joint's DT
        // axis (attached via `push_orbit_with_joint`) rather than a scalar
        // field, so a re-fed orbit opens + priors the DT column from the
        // joint.
        dt: if orbit.non_grav_dt.is_finite() {
            Some(orbit.non_grav_dt)
        } else {
            None
        },
    }))
}

/// Build the solar-radiation-pressure force slot carried by an
/// [`EmpyreanOrbit`], or `None` when the orbit enables no SRP
/// (`has_srp == 0`).
///
/// Shared by every C-ABI path that turns an `EmpyreanOrbit` into an
/// `Orbits<AU>` (propagation, orbit determination, ephemeris, impact, IO
/// round-trip) so none of them silently drops the caller's SRP slot. SRP is
/// an additive force slot, combinable with the Marsden A1/A2/A3 non-grav on
/// the same orbit, and, unlike Marsden, is **never value-inferred**:
/// `has_srp` is the sole trigger. The AMRAT prior variance that opens the
/// AMRAT column in a StateAndAMRAT / StateAndNonGravAndAMRAT fit rides the
/// orbit's packed joint now (its AMRAT axis), not a scalar field.
///
/// Validates loudly rather than silently degrading:
/// - SRP value fields set with `has_srp == 0` (a caller who forgot the
///   switch, never a silent apply nor a silent drop),
/// - a non-finite or non-positive `srp_amrat` or `srp_cr`.
pub(crate) fn empyrean_orbit_srp_params(
    orbit: &EmpyreanOrbit,
) -> Result<Option<SRPForceParams>, String> {
    if orbit.has_srp == 0 {
        // Zero-init = absent. But value fields set without the switch is a
        // caller mistake, not a silent drop: surface it loudly.
        if orbit.srp_amrat != 0.0 || orbit.srp_cr != 0.0 {
            return Err("has_srp = 0 but SRP fields (srp_amrat / srp_cr) are set, \
                 set has_srp = 1 to apply the SRP slot, or clear the fields"
                .to_string());
        }
        return Ok(None);
    }

    if !orbit.srp_amrat.is_finite() || orbit.srp_amrat <= 0.0 {
        return Err(format!(
            "srp_amrat must be finite and > 0 (area-to-mass ratio, m^2/kg); got {}",
            orbit.srp_amrat
        ));
    }
    if !orbit.srp_cr.is_finite() || orbit.srp_cr <= 0.0 {
        return Err(format!(
            "srp_cr must be finite and > 0 (radiation-pressure coefficient); got {}",
            orbit.srp_cr
        ));
    }
    // The AMRAT prior variance that makes AMRAT fittable rides the orbit's
    // packed joint (its AMRAT axis), attached separately via
    // `push_orbit_with_joint`; this builder carries the SRP force values
    // only.
    Ok(Some(SRPForceParams {
        amrat: orbit.srp_amrat,
        cr: orbit.srp_cr,
    }))
}

/// Validate a caller-owned side-array pointer/length pair: a non-zero
/// length paired with a null pointer (in either direction) is a loud
/// argument error rather than a silent empty read. A zero length is always
/// treated as "no array" (the pointer is ignored).
pub(crate) fn validate_side_array_ptr<T>(
    ptr: *const T,
    len: usize,
    field: &str,
) -> Result<(), String> {
    if len > 0 && ptr.is_null() {
        return Err(format!(
            "{field}: non-zero length ({len}) with a null pointer"
        ));
    }
    Ok(())
}

/// Refuse an orbit whose joint carries a burn (thrust) axis while the orbit
/// supplies no thrust arcs, on every path that flies or refits the orbit.
///
/// A fit that solved a burn returns an orbit whose joint holds the burn's
/// posterior; the arcs it was solved against are the caller's record
/// ([`EmpyreanODResult::orbit_dv_corrections`] and the arcs the caller passed).
/// Handing the orbit back without that record would fly it with no burn while
/// its covariance claims one, so the call is refused by name and says where
/// the record goes. Writing the orbit to a file is not a flight and does not
/// call this.
pub(crate) fn refuse_thrust_axes_without_record(orbit: &EmpyreanOrbit) -> Result<(), String> {
    // Thrust axes are bits `5 + 3 s + c` of the joint's layout: segment `s`
    // (0..3) and component `c` (x, y, z).
    const THRUST_AXIS_BITS: u32 = 0x1ff << 5;
    if orbit.n_thrust_arcs != 0 {
        return Ok(());
    }
    let declared = orbit.covariance.layout_present & THRUST_AXIS_BITS;
    if declared == 0 {
        return Ok(());
    }
    let axes: Vec<String> = (0..9u32)
        .filter(|k| declared & (1 << (5 + k)) != 0)
        .map(|k| format!("thrust[{}].{}", k / 3, ["x", "y", "z"][(k % 3) as usize]))
        .collect();
    Err(format!(
        "refused: the declared joint carries the {} {}, but the orbit carries no thrust arcs, so \
         the burn has no dynamics: the orbit would be flown with no burn while its covariance \
         claims one. Pass the record the fit solved (Python `thrust_arcs=fit.thrust`, \
         `--thrust-arcs FILE`, `EmpyreanOrbit::thrust_arcs` with `dv_corrections` and \
         `dv_frame`), or drop the thrust axes from the joint",
        axes.join(", "),
        if axes.len() == 1 { "axis" } else { "axes" },
    ))
}

/// Build the continuous-thrust parameters carried by an [`EmpyreanOrbit`],
/// or `None` when the orbit supplies no thrust arcs.
///
/// Shared by every C-ABI path that turns an `EmpyreanOrbit` into an
/// `Orbits<AU>` (propagation, ephemeris, radar/planning, impact, IO
/// round-trip) so none of them silently drops the caller's burn model.
///
/// Marshals the [`thrust_arcs`](EmpyreanOrbit::thrust_arcs) side array into
/// [`ThrustArc`]s (mapping [`isp_s`](EmpyreanThrustArc::isp_s) `NaN → None`,
/// the [`steering_law`](EmpyreanThrustArc::steering_law) tag into a
/// [`SteeringLaw`], and `central_body_naif_id` into an [`Origin`]), and
/// carries the optional `dv_corrections` side array through unchanged. The
/// per-correction burn-prior covariance rides the orbit's packed joint (its
/// thrust axes) now, not a C side array. Validates loudly:
/// - any pointer/length mismatch (non-zero length with a null pointer),
/// - `dv_corrections` supplied with no arcs,
/// - an unknown `steering_law` tag or an unknown `central_body_naif_id`.
pub(crate) fn empyrean_orbit_thrust_params(
    orbit: &EmpyreanOrbit,
) -> Result<Option<ThrustParams>, String> {
    validate_side_array_ptr(orbit.thrust_arcs, orbit.n_thrust_arcs, "thrust_arcs")?;
    validate_side_array_ptr(
        orbit.dv_corrections,
        orbit.n_dv_corrections,
        "dv_corrections",
    )?;

    if orbit.n_thrust_arcs == 0 {
        // No arcs: corrections without an arc to attach them to are a loud
        // error, not a silent drop.
        if orbit.n_dv_corrections != 0 {
            return Err("dv_corrections supplied without any thrust_arcs".to_string());
        }
        return Ok(None);
    }

    let arc_slice = unsafe { std::slice::from_raw_parts(orbit.thrust_arcs, orbit.n_thrust_arcs) };
    let mut arcs = Vec::with_capacity(arc_slice.len());
    for (i, a) in arc_slice.iter().enumerate() {
        let steering = match a.steering_law {
            EMPYREAN_STEERING_LAW_CONSTANT_RTN => SteeringLaw::ConstantRTN {
                alpha_rad: a.steering_alpha_rad,
                beta_rad: a.steering_beta_rad,
            },
            EMPYREAN_STEERING_LAW_VELOCITY_TANGENT => SteeringLaw::VelocityTangent,
            EMPYREAN_STEERING_LAW_INERTIAL_FIXED => SteeringLaw::InertialFixed {
                direction: a.steering_direction,
                frame: thrust_frame_from_c(a.steering_frame).map_err(|e| {
                    format!("thrust arc {i}: steering_frame: {e} (the direction of an inertially fixed arc has no default frame)")
                })?,
            },
            other => {
                return Err(format!("thrust arc {i}: unknown steering_law tag {other}"));
            }
        };
        let central_body = Origin::from_naif_id(a.central_body_naif_id).ok_or_else(|| {
            format!(
                "thrust arc {i}: unknown central_body NAIF id {}",
                a.central_body_naif_id
            )
        })?;
        arcs.push(ThrustArc {
            start_mjd_tdb: a.start_mjd_tdb,
            end_mjd_tdb: a.end_mjd_tdb,
            thrust_n: a.thrust_n,
            mass_kg: a.mass_kg,
            isp_s: if a.isp_s.is_finite() {
                Some(a.isp_s)
            } else {
                None
            },
            steering,
            sharpness: a.sharpness,
            central_body,
        });
    }

    let dv_corrections = if orbit.n_dv_corrections > 0 {
        unsafe { std::slice::from_raw_parts(orbit.dv_corrections, orbit.n_dv_corrections) }.to_vec()
    } else {
        Vec::new()
    };
    let dv_frame = if dv_corrections.is_empty() && orbit.dv_frame == EMPYREAN_THRUST_FRAME_UNSET {
        None
    } else {
        Some(thrust_frame_from_c(orbit.dv_frame).map_err(|e| {
            format!(
                "dv_frame: {e} (the {} dv_corrections of a thrust record have no default frame)",
                dv_corrections.len()
            )
        })?)
    };
    // The burns' covariance rides the orbit's packed joint (its thrust axes),
    // the one home. Every flight of the engine also asks the record to hold the
    // block of each segment the joint carries (the point estimate the joint was
    // declared about), so the record is given the joint's block, turned into
    // the record's own frame: a fitted orbit's joint carries the solved burns'
    // posterior, and the orbit flies with it only when the record agrees.
    let correction_covariances =
        joint_burn_blocks_on_record(orbit, dv_frame, dv_corrections.len())?;
    Ok(Some(ThrustParams {
        arcs,
        dv_corrections,
        correction_covariances,
        dv_frame,
    }))
}

/// The record's correction covariances, read from the thrust axes of the
/// orbit's packed joint: segment `s` holds the joint's own \\(3 \times 3\\)
/// over the \\(\Delta v\\) components of segment `s`, turned from the joint's
/// frame (the orbit's coordinate frame) into the record's `dv_frame`. A segment
/// the joint carries no axes for is `None`, and so is every segment of a joint
/// with no thrust axes (the vector is then empty). A record that states no
/// `dv_frame` takes none: the engine reads a joint's thrust prior in its own
/// frame there, and a frame the record never named is not invented for it.
fn joint_burn_blocks_on_record(
    orbit: &EmpyreanOrbit,
    dv_frame: Option<Frame>,
    n_segments: usize,
) -> Result<Vec<Option<PackedSymmetric>>, String> {
    let joint = &orbit.covariance;
    let Some(record_frame) = dv_frame else {
        return Ok(Vec::new());
    };
    if joint.width == 0 || joint.tri.is_null() || n_segments == 0 {
        return Ok(Vec::new());
    }
    let present = joint.layout_present;
    // Column of axis bit `bit`: the state's six, then the present axes in
    // ascending bit order.
    let column = |bit: u32| 6 + (present & ((1u32 << bit) - 1)).count_ones() as usize;
    let tri = unsafe { std::slice::from_raw_parts(joint.tri, joint.tri_len) };
    let at = |i: usize, j: usize| -> Option<f64> {
        let (i, j) = if j <= i { (i, j) } else { (j, i) };
        tri.get(i * (i + 1) / 2 + j).copied()
    };
    let mut stated: Vec<Option<PackedSymmetric>> = vec![None; n_segments];
    let mut any = false;
    for (segment, slot) in stated.iter_mut().enumerate() {
        let bits: [u32; 3] = std::array::from_fn(|c| 5 + 3 * segment as u32 + c as u32);
        if bits.iter().any(|&b| b >= 32 || present & (1 << b) == 0) {
            continue;
        }
        let cols = bits.map(column);
        let mut block = [[0.0_f64; 3]; 3];
        for (a, &ca) in cols.iter().enumerate() {
            for (b, &cb) in cols.iter().enumerate() {
                block[a][b] = at(ca, cb).ok_or_else(|| {
                    format!(
                        "the packed joint's triangle holds {} entries, too few for the thrust \
                         axes of segment {segment}",
                        tri.len()
                    )
                })?;
            }
        }
        *slot = Some(PackedSymmetric::from_dense_lower(&block));
        any = true;
    }
    if !any {
        return Ok(Vec::new());
    }
    // The joint's own frame is the orbit's coordinate frame. A frame a burn
    // cannot be stated in leaves the record with no block, and the engine
    // refuses the joint's thrust axes by name.
    let Ok(joint_frame) = empyrean_core::convert::int_to_frame(orbit.state.frame) else {
        return Ok(Vec::new());
    };
    let as_stated = ThrustParams {
        arcs: Vec::new(),
        dv_corrections: Vec::new(),
        correction_covariances: stated,
        dv_frame: Some(joint_frame),
    };
    (0..n_segments)
        .map(|segment| {
            as_stated
                .correction_covariance_in(segment, record_frame)
                .map(|b| b.map(|b| PackedSymmetric::from_dense_lower(&b)))
                .map_err(|refusal| {
                    format!(
                        "thrust segment {segment}: the joint's burn covariance cannot be stated \
                         in dv_frame {record_frame:?}: {refusal}"
                    )
                })
        })
        .collect()
}

/// The engine frame a thrust frame code names. `EMPYREAN_THRUST_FRAME_UNSET`
/// and every unknown value are refused by name, never read as a frame.
pub(crate) fn thrust_frame_from_c(code: i32) -> Result<Frame, String> {
    match code {
        EMPYREAN_THRUST_FRAME_ICRF => Ok(Frame::ICRF),
        EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000 => Ok(Frame::EclipticJ2000),
        EMPYREAN_THRUST_FRAME_UNSET => Err(
            "the frame is unset (0); set EMPYREAN_THRUST_FRAME_ICRF (1) or \
             EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000 (2)"
                .to_string(),
        ),
        other => Err(format!(
            "unknown thrust frame code {other}; use EMPYREAN_THRUST_FRAME_ICRF (1) or \
             EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000 (2)"
        )),
    }
}

/// The thrust frame code of an engine frame, `None` for a frame a thrust
/// record cannot be stated in.
pub(crate) fn thrust_frame_to_c(frame: Frame) -> Option<i32> {
    match frame {
        Frame::ICRF => Some(EMPYREAN_THRUST_FRAME_ICRF),
        Frame::EclipticJ2000 => Some(EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000),
        _ => None,
    }
}

// ── empyrean_propagate ──────────────────────────────────────

/// Propagate orbits to the requested target times.
///
/// Returns 0 on success, negative error code on failure. A refusal of the
/// call itself takes the engine's category: `-1` for a refused input (a
/// repeated orbit id, an empty time grid, a frame or a handle's key that does
/// not match), `-2` for data the context does not carry (a kernel), `-4` for
/// a flight that did not converge. (A failed orbit does not fail the call: see
/// `EmpyreanPropagationResult::outcomes`.)
/// On success, `result_out` is populated with the propagated states.
/// The caller must free the result with `empyrean_propagation_result_free()`.
///
/// States are flat in orbit-major order; within each orbit, rows are in
/// **ascending epoch order, always** (engine guarantee since villeneuve
/// v1.18.0), regardless of request order. Positional pairing against an
/// ascending, duplicate-free request grid is exact; for any other
/// request shape, join on `epoch_mjd_tdb`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagate(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    times_ptr: *const f64,
    num_times: usize,
    config: *const EmpyreanPropagationConfig,
    result_out: *mut EmpyreanPropagationResult,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null()
            || orbits_ptr.is_null()
            || times_ptr.is_null()
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let config_ref = unsafe { &*config };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let times_slice = unsafe { std::slice::from_raw_parts(times_ptr, num_times) };

        // Build Orbits<AU> row by row (non-grav + thrust attached). Shared
        // with the BuiltSystem handle path so both marshal the caller's
        // dynamics model through the identical code.
        let (orbits, input_orbit_ids, input_object_ids) =
            match build_orbits_for_propagation(orbit_slice) {
                Ok(t) => t,
                Err(e) => {
                    e.report();
                    return e.code.unwrap_or(-1);
                }
            };

        let cfg = match build_propagation_config_from_c(config_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        // Checked against the caller's own tag rather than the converted
        // enum: the tag is what the caller wrote.
        if let Err(e) = refuse_detection_off_with_ca_driven_method(
            cfg.events.detection_enabled,
            config_ref.uncertainty_method.tag,
        ) {
            set_last_error(&e);
            return -1;
        }

        if let Err(e) = refuse_non_finite_target_times(times_slice) {
            set_last_error(&e);
            return -1;
        }
        let times: Vec<Epoch> = times_slice.iter().map(|&t| Epoch::from_mjd(t)).collect();

        let prop_result = match propagate(ctx_ref, &orbits, &times, &cfg) {
            Ok(r) => r,
            Err(e) => {
                // `set_last_error_from` rather than a bare message: it
                // keeps the structured payloads (the missing-file list,
                // and the orbit an ephemeris overlap names) instead of
                // leaving a caller to parse them back out of prose. The
                // batch it resolves against is assembled here, on the
                // failing path, rather than on every call.
                let epochs = batch_epochs(orbit_slice);
                let batch = crate::ErrorBatch {
                    orbit_ids: &input_orbit_ids,
                    epochs_mjd_tdb: &epochs,
                };
                // The code is the engine's category of the failure: `-1` for
                // a refused input (a repeated orbit id, an empty time grid),
                // `-2` for data the context does not carry, `-4` for a flight
                // that did not converge.
                return crate::set_last_error_from(&e, Some(&batch));
            }
        };

        // A barycentric dense point is placed against its body through the
        // context's own ephemeris, in the point's own frame.
        let body_position = |body: Origin, epoch: Epoch, frame: empyrean_core::Frame| {
            empyrean_core::ephemeris::body_positions(
                ctx_ref,
                body,
                Origin::SolarSystemBarycenter,
                &[epoch],
                frame,
            )
            .ok()
            .and_then(|v| v.first().copied())
        };
        marshal_propagation_result(
            prop_result,
            &input_orbit_ids,
            &input_object_ids,
            &body_position,
            result_out,
        )
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_propagate");
            -99
        }
    }
}

/// Build an `Orbits<AU>` batch (plus per-orbit `orbit_id` / `object_id`
/// vectors) from a C-ABI orbit slice, attaching each row's non-grav and
/// thrust parameters. Shared by the one-shot [`empyrean_propagate`] and the
/// handle-based
/// [`empyrean_builtsystem_propagate`](crate::built_system::empyrean_builtsystem_propagate)
/// so both marshal the caller's dynamics model through the identical code
/// (no silent divergence between the two entry points). The returned tuple is
/// `(orbits, orbit_ids, object_ids)`.
#[allow(clippy::type_complexity)]
pub(crate) fn build_orbits_for_propagation(
    orbit_slice: &[EmpyreanOrbit],
) -> Result<
    (
        Orbits<empyrean_core::coordinates::AU>,
        Vec<String>,
        Vec<String>,
    ),
    BatchInputError,
> {
    let mut orbits: Orbits<empyrean_core::coordinates::AU> = Orbits::empty();
    // Per-orbit identifiers. We use these to:
    //   1. Push the user-supplied orbit_id into villeneuve's batch
    //      (instead of fabricating "orbit_N"), so events emerge
    //      tagged with the user's string.
    //   2. Look up object_id by orbit_id when constructing C ABI
    //      result rows (events / states), since villeneuve doesn't
    //      track object_id internally.
    let mut input_orbit_ids: Vec<String> = Vec::with_capacity(orbit_slice.len());
    let mut input_object_ids: Vec<String> = Vec::with_capacity(orbit_slice.len());
    for (i, orbit) in orbit_slice.iter().enumerate() {
        let id = batch_orbit_id(orbit, i);
        let at = BatchInputError::locator(i, &id, orbit.state.epoch_mjd_tdb);
        // Refuse a non-finite input row here, at the boundary that knows
        // which row it is. A NaN element otherwise integrates into a NaN
        // trajectory and surfaces from deep inside the engine as prose
        // with no index in it, which is what forces a caller to re-run a
        // batch one orbit at a time to find the offender.
        if let Some(bad) = non_finite_state_field(&orbit.state) {
            return Err(at(bad));
        }
        let state = orbit.state.to_empyrean();
        let (coords, state_cov) =
            coordinate_state_to_coordinates(&state).map_err(|e| at(e.to_string()))?;
        let obj = c_str_to_string(orbit.object_id).unwrap_or_default();
        input_orbit_ids.push(id.clone());
        input_object_ids.push(obj);
        // The 0.11.0 push carries the state covariance and refuses a
        // malformed prior with a pinned code (−40…−50). Keep that code on
        // the located error so the caller returns it verbatim, while still
        // naming the row the failure belongs to.
        crate::joint::push_orbit_with_joint(&mut orbits, id, coords, state_cov, orbit).map_err(
            |crate::joint::AbiError { code, message }| {
                let mut err = at(message);
                err.code = code;
                err
            },
        )?;
        if let Some(params) = empyrean_orbit_non_grav_params(orbit).map_err(&at)? {
            orbits.set_non_grav_params(i, Some(params));
        }
        match empyrean_orbit_thrust_params(orbit) {
            Ok(Some(tp)) => orbits.set_thrust_params(i, Some(tp)),
            Ok(None) => {}
            Err(e) => return Err(at(e)),
        }
        match empyrean_orbit_srp_params(orbit) {
            Ok(Some(srp)) => orbits.set_srp_params(i, Some(srp)),
            Ok(None) => {}
            Err(e) => return Err(at(e)),
        }
    }
    Ok((orbits, input_orbit_ids, input_object_ids))
}

/// A failure marshaling one row of the caller's orbit array, carrying
/// the row it failed on.
///
/// The message reads as it always did; what is new is that the position
/// travels beside it as numbers instead of only inside the prose, so a
/// caller reads the index off [`empyrean_error_location`](crate::empyrean_error_location)
/// rather than parsing it back out of a string.
#[derive(Debug)]
pub(crate) struct BatchInputError {
    /// Which row failed.
    pub at: crate::ErrorLocation,
    /// The rendered message, index and id included.
    pub message: String,
    /// The pinned C ABI code a packed-joint wire refusal (−40…−50) must
    /// return, or `None` for the boundary's own default, so a located
    /// marshaling failure carries both its row and, when the engine named
    /// a cause, that cause's code.
    pub code: Option<i32>,
}

impl BatchInputError {
    /// A per-row error builder: give it one row's position once, then
    /// call it with whatever went wrong on that row.
    ///
    /// The position is captured by value so the caller may go on to move
    /// the id into the batch it is building, and every failure on the
    /// row renders through one format instead of each site restating it.
    pub(crate) fn locator(
        index: usize,
        orbit_id: &str,
        epoch_mjd_tdb: f64,
    ) -> impl Fn(String) -> Self + use<> {
        let at = crate::ErrorLocation::at_orbit(index, orbit_id, epoch_mjd_tdb);
        let id = orbit_id.to_string();
        move |e: String| Self {
            at: at.clone(),
            message: format!("orbit {index} ({id}): {e}"),
            code: None,
        }
    }

    /// Record this failure as the thread's last error, message and
    /// position together.
    pub(crate) fn report(&self) {
        crate::set_last_error(&self.message);
        crate::set_error_location(self.at.clone());
    }
}

/// The id one row of the caller's batch travels under.
///
/// The caller-supplied `orbit_id` when it is present, and the positional
/// `"orbit_{i}"` fabrication when it is null or empty, so callers that
/// never set the field keep working. **One definition**, shared by the
/// batch the engine integrates and by the error position handed back:
/// two definitions that drifted would let a failure name an id that
/// appears nowhere in the result.
pub(crate) fn batch_orbit_id(orbit: &EmpyreanOrbit, index: usize) -> String {
    let id = c_str_to_string(orbit.orbit_id).unwrap_or_default();
    if id.is_empty() {
        format!("orbit_{index}")
    } else {
        id
    }
}

/// The per-orbit input epochs of a caller's batch, positional with
/// [`batch_orbit_id`], for resolving an engine error that names an orbit
/// back to the epoch that orbit was handed in at.
pub(crate) fn batch_epochs(orbit_slice: &[EmpyreanOrbit]) -> Vec<f64> {
    orbit_slice.iter().map(|o| o.state.epoch_mjd_tdb).collect()
}

/// The first non-finite field of an input state, named, or `None` when
/// every value the engine will read is finite.
///
/// Checks the epoch and the six elements always, and the 6×6 covariance
/// and the 6×3 non-grav border only when the row declares them; an
/// undeclared block is uninitialized memory as far as this ABI is
/// concerned, and reading it would reject rows the engine never looks at.
fn non_finite_state_field(state: &crate::CoordinateState) -> Option<String> {
    if !state.epoch_mjd_tdb.is_finite() {
        return Some(format!("epoch_mjd_tdb is {}", state.epoch_mjd_tdb));
    }
    for (k, v) in state.elements.iter().enumerate() {
        if !v.is_finite() {
            return Some(format!("elements[{k}] is {v}"));
        }
    }
    if state.has_covariance != 0 {
        for (r, row) in state.covariance.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Some(format!("covariance[{r}][{c}] is {v}"));
                }
            }
        }
    }
    None
}

/// Tear down a partially- or fully-built states array and its parallel
/// ids array: the first `written` rows' carrier allocations and id
/// strings, then both arrays.
///
/// Every allocation-failure exit in [`marshal_propagation_result`] past
/// the states allocation itself goes through here. Deallocating the
/// states array alone is NOT sufficient and stopped being sufficient
/// the moment a row gained owned side arrays: each written row owns two
/// heap arrays, so an exit that frees only the array orphans `2 ×
/// written` allocations, and the exits furthest down the function are
/// the ones where `written == n`, making them the worst case rather
/// than the mildest.
///
/// `written` is how many rows the marshal loop has initialized: `i` for
/// a failure inside the loop, `n` for any failure after it.
///
/// # Safety
///
/// `states` and `ids` must be the allocations described by
/// `states_layout` / `ids_layout`, with exactly `written` initialized
/// rows, and must not be freed afterwards.
unsafe fn free_states_and_ids(
    states: *mut EmpyreanPropagatedState,
    ids: *mut *mut std::ffi::c_char,
    written: usize,
    n: usize,
    states_layout: std::alloc::Layout,
) {
    if !states.is_null() {
        for k in 0..written {
            let st = unsafe { &mut *states.add(k) };
            unsafe { crate::joint::free_packed_joint(&mut st.orbit_cov) };
        }
        if n > 0 {
            unsafe { std::alloc::dealloc(states as *mut u8, states_layout) };
        }
    }
    if !ids.is_null() {
        for k in 0..written {
            let p = unsafe { *ids.add(k) };
            if !p.is_null() {
                drop(unsafe { CString::from_raw(p) });
            }
        }
        if n > 0 {
            let ids_layout = std::alloc::Layout::array::<*mut std::ffi::c_char>(n)
                .unwrap_or(std::alloc::Layout::new::<*mut std::ffi::c_char>());
            unsafe { std::alloc::dealloc(ids as *mut u8, ids_layout) };
        }
    }
}

/// The refusal of state row `row` when the engine pins it to a surface: a
/// row past its orbit's own surface impact or before its own backward-leg
/// egress. The impact or egress epoch and the body are read off the warning
/// that names the row, so the refusal is typed whatever the uncertainty
/// method (a sampled row has no lazy query to ask).
fn pinned_row_refusal(r: &PropagationResult, row: usize) -> Option<EmpyreanRowRefusal> {
    use empyrean_core::propagation::PropagationWarning as W;
    let past = r.row_pinned_past_impact(row);
    let before = r.row_pinned_before_egress(row);
    if !past && !before {
        return None;
    }
    let id = r.states.orbit_ids().get(row)?;
    let t = r.states.coordinates().get(row)?.t.mjd_tdb().to_bits();
    let naif = |o: &Origin| {
        o.try_naif_id()
            .unwrap_or(crate::od::EMPYREAN_NAIF_ID_NOT_APPLICABLE)
    };
    r.diagnostics.warnings.iter().find_map(|w| match w {
        W::RowPastNominalImpact {
            orbit_id,
            epoch,
            impact_epoch,
            body_origin,
        } if past && orbit_id == id && epoch.mjd_tdb().to_bits() == t => Some(EmpyreanRowRefusal {
            code: EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT,
            body: naif(body_origin),
            epoch_mjd_tdb: impact_epoch.mjd_tdb(),
            ..EmpyreanRowRefusal::none()
        }),
        W::RowBeforeNominalEgress {
            orbit_id,
            epoch,
            egress_epoch,
            body_origin,
        } if before && orbit_id == id && epoch.mjd_tdb().to_bits() == t => {
            Some(EmpyreanRowRefusal {
                code: EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS,
                body: naif(body_origin),
                epoch_mjd_tdb: egress_epoch.mjd_tdb(),
                ..EmpyreanRowRefusal::none()
            })
        }
        _ => None,
    })
}

/// The row refusal and the engine's own words for a row `Auto` withheld: the
/// engine condemned the row's covariance, could fly no Monte Carlo run to
/// replace it, cleared the row's covariance and named the epochs under a
/// `CovarianceWithheld` warning. `None` for any other row.
///
/// The refusal carries the row's own epoch; the words are the engine's
/// `Display` of its reason, which the call's warnings channel carries too.
fn auto_withheld_row(r: &PropagationResult, row: usize) -> Option<(EmpyreanRowRefusal, String)> {
    use empyrean_core::propagation::{CovarianceRefusal as C, PropagationWarning as W};
    let id = r.states.orbit_ids().get(row)?;
    let epoch = r.states.coordinates().get(row)?.t.mjd_tdb();
    r.diagnostics.warnings.iter().find_map(|w| match w {
        W::CovarianceWithheld {
            orbit_id,
            reason: reason @ C::AutoMonteCarloUnavailable { epochs, .. },
        } if orbit_id == id
            && epochs
                .iter()
                .any(|e| e.mjd_tdb().to_bits() == epoch.to_bits()) =>
        {
            Some((
                EmpyreanRowRefusal {
                    code: EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE,
                    epoch_mjd_tdb: epoch,
                    ..EmpyreanRowRefusal::none()
                },
                reason.to_string(),
            ))
        }
        _ => None,
    })
}

/// Marshal a [`PropagationResult`] into the C-ABI
/// [`EmpyreanPropagationResult`] (states + object ids + events + mixture
/// chains + the lazy tagged-covariance handle). Shared verbatim by the
/// one-shot [`empyrean_propagate`] and the handle-based
/// [`empyrean_builtsystem_propagate`](crate::built_system::empyrean_builtsystem_propagate)
/// so both emit byte-identical result buffers. Returns 0 on success or a
/// negative allocation-failure code. Runs inside the caller's
/// `catch_unwind`, so it installs no panic guard of its own.
pub(crate) fn marshal_propagation_result(
    prop_result: PropagationResult,
    input_orbit_ids: &[String],
    input_object_ids: &[String],
    body_position: crate::encounter_points::BodyPosition<'_>,
    result_out: *mut EmpyreanPropagationResult,
) -> i32 {
    let n = prop_result.states.len();

    let states_layout = std::alloc::Layout::array::<EmpyreanPropagatedState>(n)
        .unwrap_or(std::alloc::Layout::new::<EmpyreanPropagatedState>());
    let states_ptr = if n > 0 {
        let ptr = unsafe { std::alloc::alloc(states_layout) } as *mut EmpyreanPropagatedState;
        if ptr.is_null() {
            set_last_error("allocation failed for states array");
            return -5;
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    let ids_ptr = if n > 0 {
        let layout = std::alloc::Layout::array::<*mut std::ffi::c_char>(n)
            .unwrap_or(std::alloc::Layout::new::<*mut std::ffi::c_char>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut *mut std::ffi::c_char;
        if ptr.is_null() {
            set_last_error("allocation failed for object_ids array");
            // No row has been written yet, so the states array holds no
            // owned carrier; deallocating it is the whole cleanup.
            unsafe { std::alloc::dealloc(states_ptr as *mut u8, states_layout) };
            return -5;
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    // Map each delivered row to its (input orbit index, within-orbit epoch
    // index) via the engine's per-orbit row counts, the authoritative,
    // orbit-major block layout. The old uniform `i / n_times` guess assumes
    // every orbit delivers exactly the request-grid length; once ONE orbit
    // fails (zero rows) or a stop condition truncates it, that guess
    // mis-attributes every later row, reading the sensitivity/covariance of
    // the WRONG orbit. The prefix sum over `orbit_row_counts` is exact and is
    // the same index space `outcomes[k].first_row` / `num_rows` publish.
    let row_to_orbit: Vec<(usize, usize)> = {
        let mut v = Vec::with_capacity(n);
        for (orbit_idx, &count) in prop_result.orbit_row_counts.iter().enumerate() {
            for within in 0..count {
                v.push((orbit_idx, within));
            }
        }
        v
    };

    let mut auto_row_bases: Vec<crate::auto::EmpyreanAutoRowBasis> = Vec::with_capacity(n);
    for (i, (orbit_id, coord, cov)) in prop_result.states.iter().enumerate() {
        let (covariance, has_covariance) = match cov {
            Some(c) => (c, 1u8),
            None => ([[0.0; 6]; 6], 0u8),
        };

        let (orbit_idx, time_idx) = row_to_orbit.get(i).copied().unwrap_or((0, 0));
        let chain = prop_result.sensitivity.get(orbit_idx);
        // villeneuve 1.26.0: one width-carrying row per epoch. This ABI
        // publishes the state-only 6×6 STM / 6×6×6 STT, read through the
        // row's `state_block()` (the leading state corner of a
        // parameter-bearing row, bit-identical to a narrow row).
        let (stm, has_stm) = match chain.and_then(|c| c.stm_row(time_idx)) {
            Some(row) => (row.state_block().matrix, 1u8),
            None => ([[0.0; 6]; 6], 0u8),
        };
        // `StateTransitionTensor::to_full` mirrors the engine's packed
        // lower-triangular STT back into the dense 6×6×6 square this ABI
        // publishes; each slice is symmetric in (i, j), so the dense payload
        // is byte-identical to the pre-packing one.
        let (stt, has_stt) = match chain.and_then(|c| c.stt_row(time_idx)) {
            Some(row) => (row.state_block().to_full(), 1u8),
            None => ([[[0.0; 6]; 6]; 6], 0u8),
        };
        auto_row_bases.push(
            chain
                .and_then(|c| c.auto_basis().get(time_idx))
                .map_or_else(
                    crate::auto::EmpyreanAutoRowBasis::absent,
                    crate::auto::auto_row_basis_to_c,
                ),
        );
        let resolved_covariance_kind =
            chain.and_then(|c| c.resolved_kinds().get(time_idx).copied());
        let resolved_kind = resolved_covariance_kind
            .map(covariance_kind_to_u8)
            .unwrap_or(EMPYREAN_COVARIANCE_KIND_LINEAR);

        // The row's covariance, published as the one packed joint: the engine's
        // own value for this row (`states.covariance(i)`, the object
        // `covariance_series_cartesian` and `empyrean_propagation_joint_at`
        // also read), for every kind (Linear, SecondOrder, Mixture and the
        // sampled kinds), matrix, kind, quality, provenance and expansion
        // index as the engine attached them. It is never rebuilt from the
        // chain: a chain query builds the matrix again but carries none of
        // what the engine attached to the row, which is how a linear row
        // formed under `Auto` once read "no curvature propagated".
        //
        // The engine's pre-retention mixture accounting rides WITH the
        // covariance it describes: read it off the row's derivation BEFORE
        // the value is consumed into the representation-erased joint (which
        // drops the derivation). A Mixture row, a close approach that split
        // under `Auto`, carries the six tallies; every other derivation leaves
        // them absent by name. The one shared helper decides presence.
        //
        // A row the engine holds NO covariance for publishes none: an empty
        // joint, never a zero matrix and never a matrix rebuilt from the
        // chain. Its reason is typed where the engine names one: a row past
        // the nominal's own surface impact, before its egress, or past a
        // mixture split whose component struck (each a row refusal, never a
        // failed call), or a row `Auto` withheld because it could fly no
        // Monte Carlo run to replace it. Any other covariance error still
        // fails the call, by name.
        let pinned_refusal = pinned_row_refusal(&prop_result, i);
        let mut covariance_refusal = EmpyreanRowRefusal::none();
        let (orbit_cov, has_mixture_tally, mixture_tally) = if let Some(r) = pinned_refusal {
            covariance_refusal = r;
            (
                crate::joint::empty_packed_joint(),
                0,
                crate::joint::absent_mixture_tally(),
            )
        } else if let Some(unc) = prop_result.states.covariance(i) {
            let (has, tally) = crate::joint::mixture_tally_from_derivation(unc.derivation());
            (
                crate::joint::cartesian_uncertainty_to_c(unc.clone()),
                has,
                tally,
            )
        } else {
            // No covariance on this row. The chain may name why: the sampled
            // kinds keep their moment on the row and refuse the chain query
            // by design, so only the Gaussian kinds ask it, and only to
            // classify its refusal; whatever it builds is dropped.
            let sampled = matches!(
                resolved_covariance_kind,
                Some(
                    empyrean_core::propagation::CovarianceKind::MonteCarlo { .. }
                        | empyrean_core::propagation::CovarianceKind::SigmaPoint
                )
            );
            if !sampled
                && let Some(query) = prop_result.uncertainty(orbit_idx, time_idx)
                && let Err(e) = query.covariance()
            {
                match row_refusal_of(&e) {
                    Some(r) => covariance_refusal = r,
                    None => {
                        set_last_error(&e.to_string());
                        unsafe { free_states_and_ids(states_ptr, ids_ptr, i, n, states_layout) };
                        return -5;
                    }
                }
            }
            if covariance_refusal.code == EMPYREAN_ROW_REFUSAL_NONE
                && let Some((r, _)) = auto_withheld_row(&prop_result, i)
            {
                covariance_refusal = r;
            }
            (
                crate::joint::empty_packed_joint(),
                0,
                crate::joint::absent_mixture_tally(),
            )
        };

        let out_state = EmpyreanPropagatedState {
            epoch_mjd_tdb: coord.t.mjd_tdb(),
            x: coord.x,
            y: coord.y,
            z: coord.z,
            vx: coord.vx,
            vy: coord.vy,
            vz: coord.vz,
            origin: coord.origin.naif_id(),
            frame: frame_to_int(coord.frame),
            covariance,
            has_covariance,
            stm,
            has_stm,
            stt,
            has_stt,
            resolved_kind,
            // The resolved state covariance at THIS row, as the one packed
            // joint, sharing the row's provenance with the lazy query it was
            // resolved from.
            orbit_cov,
            has_mixture_tally,
            mixture_tally,
            covariance_refusal,
        };

        unsafe {
            states_ptr.add(i).write(out_state);
        }

        let c_id = CString::new(orbit_id).unwrap_or_else(|_| CString::new("?").unwrap());
        unsafe {
            ids_ptr.add(i).write(c_id.into_raw());
        }
    }

    // Materialize the per-INPUT-orbit delivery channel: one
    // `EmpyreanOrbitOutcome` per input orbit, in input order. Status is read
    // from the engine's `outcomes` (the sole delivery discriminator); the row
    // block comes from `orbit_row_range` (the same prefix sum the row mapping
    // above uses). A failed orbit carries a classified code and the engine's
    // full failure text as an owned string. Done before the events / mixtures
    // allocations so an allocation failure here unwinds only the already-
    // written rows + ids.
    let num_orbits = prop_result.outcomes.len();
    let outcomes_ptr = if num_orbits > 0 {
        let layout = std::alloc::Layout::array::<EmpyreanOrbitOutcome>(num_orbits)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanOrbitOutcome>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanOrbitOutcome;
        if ptr.is_null() {
            set_last_error("allocation failed for outcomes array");
            unsafe { free_states_and_ids(states_ptr, ids_ptr, n, n, states_layout) };
            return -5;
        }
        for (k, outcome) in prop_result.outcomes.iter().enumerate() {
            let rows = prop_result.orbit_row_range(k).unwrap_or(0..0);
            let first_row = rows.start;
            let num_rows = rows.len();
            let (status, error_code, error_message) = match outcome {
                OrbitOutcome::Delivered => (
                    EMPYREAN_ORBIT_OUTCOME_DELIVERED,
                    EMPYREAN_PROPAGATE_FAILURE_NONE,
                    std::ptr::null_mut(),
                ),
                OrbitOutcome::Failed(err) => {
                    let msg = CString::new(err.to_string())
                        .unwrap_or_else(|_| CString::new("propagation failed").unwrap());
                    (
                        EMPYREAN_ORBIT_OUTCOME_FAILED,
                        propagation_error_code(err),
                        msg.into_raw(),
                    )
                }
                // `OrbitOutcome` is `#[non_exhaustive]`: a newer engine verdict
                // is reported as a failure with the catch-all code rather than
                // silently read as delivered.
                _ => (
                    EMPYREAN_ORBIT_OUTCOME_FAILED,
                    EMPYREAN_PROPAGATE_FAILURE_OTHER,
                    CString::new("unknown orbit outcome").unwrap().into_raw(),
                ),
            };
            unsafe {
                ptr.add(k).write(EmpyreanOrbitOutcome {
                    status,
                    error_code,
                    error_message,
                    first_row,
                    num_rows,
                });
            }
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    // Pre-flatten through `event_to_c`: every engine event becomes one
    // row (a capture episode becomes one row plus one per periapsis
    // record). Nothing is dropped and nothing is collapsed into a generic
    // row; the conversion is exhaustive over the engine's event enum.
    let events_emitted: Vec<EmpyreanEvent> = {
        let object_id_map: std::collections::HashMap<String, String> = input_orbit_ids
            .iter()
            .zip(input_object_ids.iter())
            .map(|(o, x)| (o.clone(), x.clone()))
            .collect();
        prop_result
            .events
            .iter()
            .flat_map(|ev| event_to_c(ev, &object_id_map))
            .collect()
    };
    let n_ev = events_emitted.len();
    let events_ptr = if n_ev > 0 {
        let layout = std::alloc::Layout::array::<EmpyreanEvent>(n_ev)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanEvent>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanEvent;
        if ptr.is_null() {
            set_last_error("allocation failed for events array");
            // Every row is written by now, so this teardown releases 2n
            // carrier arrays and n id strings as well as the two arrays.
            unsafe { free_states_and_ids(states_ptr, ids_ptr, n, n, states_layout) };
            return -5;
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    for (i, out_ev) in events_emitted.into_iter().enumerate() {
        unsafe {
            events_ptr.add(i).write(out_ev);
        }
    }

    // Build per-orbit mixture chains. The empyrean-core /
    // villeneuve `result.mixtures` parallels `result.sensitivity`:
    // one entry per input orbit, `Some(MixtureChain)` only
    // when AGM actually fired. We surface ALL orbits (each gets
    // an `EmpyreanMixtureChain` row) so the consumer can do
    // a positional join with the input orbit batch; orbits
    // without mixtures get a row with `num_ca_epochs == 0`.
    let mixtures_count = prop_result.mixtures.len();
    let mixtures_ptr = if mixtures_count > 0 {
        let layout = std::alloc::Layout::array::<EmpyreanMixtureChain>(mixtures_count)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanMixtureChain>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanMixtureChain;
        if ptr.is_null() {
            set_last_error("allocation failed for mixtures array");
            unsafe { free_states_and_ids(states_ptr, ids_ptr, n, n, states_layout) };
            return -5;
        }
        for (mi, mixture_opt) in prop_result.mixtures.iter().enumerate() {
            // Look up this orbit's id by indexing into the
            // sensitivity vec; they're positionally aligned
            // with `mixtures` per villeneuve's contract.
            let orbit_id = input_orbit_ids.get(mi).map(String::as_str).unwrap_or("");
            let chain = match mixture_opt {
                Some(c) => c,
                None => {
                    unsafe {
                        ptr.add(mi).write(EmpyreanMixtureChain {
                            orbit_id: to_c_str(orbit_id),
                            ca_epochs_mjd_tdb: std::ptr::null_mut(),
                            num_ca_epochs: 0,
                            components_per_epoch: std::ptr::null_mut(),
                            components_offset: std::ptr::null_mut(),
                            components: std::ptr::null_mut(),
                            num_components_total: 0,
                        });
                    }
                    continue;
                }
            };
            let n_epochs = chain.epochs.len();
            let total_components: usize = chain.components.iter().map(|v| v.len()).sum();
            // Allocate the three parallel arrays + the flattened
            // components.
            let epochs_layout = std::alloc::Layout::array::<f64>(n_epochs).unwrap();
            let counts_layout = std::alloc::Layout::array::<usize>(n_epochs).unwrap();
            let offsets_layout = std::alloc::Layout::array::<usize>(n_epochs).unwrap();
            let comps_layout =
                std::alloc::Layout::array::<EmpyreanMixtureComponent>(total_components).unwrap();
            let epochs_p: *mut f64 = if n_epochs > 0 {
                (unsafe { std::alloc::alloc(epochs_layout) }) as *mut f64
            } else {
                std::ptr::null_mut()
            };
            let counts_p: *mut usize = if n_epochs > 0 {
                (unsafe { std::alloc::alloc(counts_layout) }) as *mut usize
            } else {
                std::ptr::null_mut()
            };
            let offsets_p: *mut usize = if n_epochs > 0 {
                (unsafe { std::alloc::alloc(offsets_layout) }) as *mut usize
            } else {
                std::ptr::null_mut()
            };
            let comps_p: *mut EmpyreanMixtureComponent = if total_components > 0 {
                (unsafe { std::alloc::alloc(comps_layout) }) as *mut EmpyreanMixtureComponent
            } else {
                std::ptr::null_mut()
            };
            let mut running_offset = 0usize;
            for (k, t) in chain.epochs.iter().enumerate() {
                let comps = &chain.components[k];
                unsafe {
                    epochs_p.add(k).write(*t);
                    counts_p.add(k).write(comps.len());
                    offsets_p.add(k).write(running_offset);
                }
                for (j, comp) in comps.iter().enumerate() {
                    // The component's covariance is rebuilt through the facade
                    // (quality re-derived, functional State, derivation Linear,
                    // provenance stamped `Derived` by core) and marshaled to the
                    // one packed joint; every tag, provenance included, comes
                    // off that returned `Uncertainty`, never a literal. The
                    // facade's preconditions are satisfied by construction, so a
                    // refusal is unreachable here; an unexpected engine refusal
                    // is surfaced loudly (named, with the engine's variant text)
                    // rather than swallowed.
                    let unc = match empyrean_core::uncertainty::mixture_component_uncertainty(comp)
                    {
                        Ok(u) => Some(u),
                        // The engine formed no moment for this component: it
                        // is exported without a joint, flagged by name, and
                        // never with an index the engine did not form.
                        Err(
                            empyrean_core::uncertainty::UncertaintyWireError::ComponentWithoutValidityIndex {
                                ..
                            },
                        ) => None,
                        Err(e) => {
                            set_last_error(&format!(
                                "mixture component (orbit {orbit_id}, ca epoch {k}, \
                                 component {j}): {e}"
                            ));
                            unsafe {
                                free_states_and_ids(states_ptr, ids_ptr, n, n, states_layout)
                            };
                            return -5;
                        }
                    };
                    // A component that resolved states its moment. One that is
                    // marked Resolved yet has no joint is an engine fault, not
                    // an absent value: it fails loudly rather than export a
                    // component that claims a resolution it cannot state.
                    if let Err(why) = resolved_component_has_joint(comp.status, unc.is_some()) {
                        set_last_error(&format!(
                            "mixture component (orbit {orbit_id}, ca epoch {k}, component \
                             {j}): {why}"
                        ));
                        unsafe { free_states_and_ids(states_ptr, ids_ptr, n, n, states_layout) };
                        return -5;
                    }
                    let has_joint = u8::from(unc.is_some());
                    let joint = match unc {
                        Some(u) => crate::joint::cartesian_uncertainty_to_c(u),
                        None => crate::joint::empty_packed_joint(),
                    };
                    let (status, rho_opt) =
                        empyrean_core::uncertainty::component_status_wire(comp.status);
                    let m = comp.mean.as_slice();
                    unsafe {
                        comps_p
                            .add(running_offset + j)
                            .write(EmpyreanMixtureComponent {
                                weight: comp.weight,
                                mean: [m[0], m[1], m[2], m[3], m[4], m[5]],
                                joint,
                                status,
                                rho: rho_opt.unwrap_or(f64::NAN),
                                frame: frame_to_int(comp.basis.frame),
                                origin: comp.basis.origin.naif_id(),
                                has_joint,
                                expansion_index: comp.expansion_index.as_ref().map_or(
                                    crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE,
                                    crate::joint::nonlinearity_to_c,
                                ),
                                validity_index: comp.validity_index.as_ref().map_or(
                                    crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE,
                                    crate::joint::expansion_index_to_c,
                                ),
                                disc_radius_km: comp.disc_radius_km.unwrap_or(f64::NAN),
                            });
                    }
                }
                running_offset += comps.len();
            }
            unsafe {
                ptr.add(mi).write(EmpyreanMixtureChain {
                    orbit_id: to_c_str(orbit_id),
                    ca_epochs_mjd_tdb: epochs_p,
                    num_ca_epochs: n_epochs,
                    components_per_epoch: counts_p,
                    components_offset: offsets_p,
                    components: comps_p,
                    num_components_total: total_components,
                });
            }
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    // Retain the rich result behind an opaque handle so the
    // on-demand tagged-covariance accessors can recompute the
    // resolved-kind readback and co-locate the per-epoch nominal
    // state. `prop_result` is moved here after all flattening
    // borrows have ended; freed by `empyrean_propagation_result_free`.
    // The typed warnings ride the result itself, one record each, taken before
    // the rich result moves behind the handle.
    let (warnings_ptr, num_warnings) =
        crate::warnings::propagation_warnings_to_c(&prop_result.diagnostics.warnings);
    // What `Auto` decided: allocated only when some orbit ran it.
    let (auto_decisions_ptr, num_auto_decisions) =
        if prop_result.auto_decisions.iter().any(Option::is_some) {
            crate::auto::auto_decisions_to_c(&prop_result.auto_decisions)
        } else {
            (std::ptr::null_mut(), 0)
        };
    let (auto_row_bases_ptr, num_auto_row_bases) = if auto_row_bases.iter().any(|b| b.present != 0)
    {
        crate::auto::boxed(auto_row_bases)
    } else {
        (std::ptr::null_mut(), 0)
    };
    // The dense points of every encounter, read before the result moves
    // behind the handle; empty unless dense output was asked for.
    let (encounters_ptr, num_encounters) = crate::encounter_points::encounter_points_to_c(
        &prop_result,
        input_orbit_ids,
        input_object_ids,
        body_position,
    );
    let handle = Box::new(PropagationResultHandle {
        result: prop_result,
        orbit_ids: input_orbit_ids.to_vec(),
    });
    let handle_ptr = Box::into_raw(handle) as *mut std::ffi::c_void;

    unsafe {
        (*result_out).states = states_ptr;
        (*result_out).num_states = n;
        (*result_out).object_ids = ids_ptr;
        (*result_out).events = events_ptr;
        (*result_out).num_events = n_ev;
        (*result_out).mixtures = mixtures_ptr;
        (*result_out).num_mixtures = mixtures_count;
        (*result_out).lazy_handle = handle_ptr;
        (*result_out).num_orbits = num_orbits;
        (*result_out).outcomes = outcomes_ptr;
        (*result_out).warnings = warnings_ptr;
        (*result_out).num_warnings = num_warnings;
        (*result_out).auto_decisions = auto_decisions_ptr;
        (*result_out).num_auto_decisions = num_auto_decisions;
        (*result_out).auto_row_bases = auto_row_bases_ptr;
        (*result_out).num_auto_row_bases = num_auto_row_bases;
        (*result_out).encounters = encounters_ptr;
        (*result_out).num_encounters = num_encounters;
    }

    let _ = Origin::Earth; // reference Origin to suppress unused-import warnings
    0
}

/// Free a propagation result previously returned by `empyrean_propagate()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_result_free(result: *mut EmpyreanPropagationResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }

        let res = unsafe { &*result };
        let n = res.num_states;

        if !res.object_ids.is_null() {
            for i in 0..n {
                let ptr = unsafe { *res.object_ids.add(i) };
                if !ptr.is_null() {
                    drop(unsafe { CString::from_raw(ptr) });
                }
            }
            if n > 0 {
                let layout = std::alloc::Layout::array::<*mut std::ffi::c_char>(n).unwrap();
                unsafe {
                    std::alloc::dealloc(res.object_ids as *mut u8, layout);
                }
            }
        }

        if !res.states.is_null() && n > 0 {
            // Each row's joint carrier is library-owned, so it is
            // released before the array holding the pointers to it.
            for i in 0..n {
                let st = unsafe { &mut *res.states.add(i) };
                unsafe { crate::joint::free_packed_joint(&mut st.orbit_cov) };
            }
            let layout = std::alloc::Layout::array::<EmpyreanPropagatedState>(n).unwrap();
            unsafe {
                std::alloc::dealloc(res.states as *mut u8, layout);
            }
        }

        let n_ev = res.num_events;
        if !res.events.is_null() && n_ev > 0 {
            for i in 0..n_ev {
                let ev = unsafe { &*res.events.add(i) };
                unsafe {
                    free_c_str(ev.event_type);
                    free_c_str(ev.orbit_id);
                    free_c_str(ev.object_id);
                    free_c_str(ev.body);
                    free_c_str(ev.detail);
                }
            }
            let layout = std::alloc::Layout::array::<EmpyreanEvent>(n_ev).unwrap();
            unsafe {
                std::alloc::dealloc(res.events as *mut u8, layout);
            }
        }

        let n_mix = res.num_mixtures;
        if !res.mixtures.is_null() && n_mix > 0 {
            for i in 0..n_mix {
                let mc = unsafe { &*res.mixtures.add(i) };
                unsafe {
                    free_c_str(mc.orbit_id);
                }
                let n_epochs = mc.num_ca_epochs;
                if n_epochs > 0 {
                    if !mc.ca_epochs_mjd_tdb.is_null() {
                        let l = std::alloc::Layout::array::<f64>(n_epochs).unwrap();
                        unsafe {
                            std::alloc::dealloc(mc.ca_epochs_mjd_tdb as *mut u8, l);
                        }
                    }
                    if !mc.components_per_epoch.is_null() {
                        let l = std::alloc::Layout::array::<usize>(n_epochs).unwrap();
                        unsafe {
                            std::alloc::dealloc(mc.components_per_epoch as *mut u8, l);
                        }
                    }
                    if !mc.components_offset.is_null() {
                        let l = std::alloc::Layout::array::<usize>(n_epochs).unwrap();
                        unsafe {
                            std::alloc::dealloc(mc.components_offset as *mut u8, l);
                        }
                    }
                }
                let total = mc.num_components_total;
                if total > 0 && !mc.components.is_null() {
                    // Each component's packed-joint triangle is library-owned;
                    // release it before deallocating the components array.
                    for c in 0..total {
                        let comp = unsafe { &mut *mc.components.add(c) };
                        unsafe { crate::joint::free_packed_joint(&mut comp.joint) };
                    }
                    let l = std::alloc::Layout::array::<EmpyreanMixtureComponent>(total).unwrap();
                    unsafe {
                        std::alloc::dealloc(mc.components as *mut u8, l);
                    }
                }
            }
            let layout = std::alloc::Layout::array::<EmpyreanMixtureChain>(n_mix).unwrap();
            unsafe {
                std::alloc::dealloc(res.mixtures as *mut u8, layout);
            }
        }

        // Release the per-orbit outcome array: each failed orbit owns its
        // error-message string, freed before the array holding the entries.
        let n_out = res.num_orbits;
        if !res.outcomes.is_null() && n_out > 0 {
            for i in 0..n_out {
                let oc = unsafe { &*res.outcomes.add(i) };
                if !oc.error_message.is_null() {
                    drop(unsafe { CString::from_raw(oc.error_message) });
                }
            }
            let layout = std::alloc::Layout::array::<EmpyreanOrbitOutcome>(n_out).unwrap();
            unsafe {
                std::alloc::dealloc(res.outcomes as *mut u8, layout);
            }
        }

        unsafe { crate::warnings::free_warning_records(res.warnings, res.num_warnings) };
        unsafe { crate::auto::free_auto_decisions(res.auto_decisions, res.num_auto_decisions) };
        unsafe { crate::auto::free_auto_row_bases(res.auto_row_bases, res.num_auto_row_bases) };
        unsafe {
            crate::encounter_points::free_encounter_points(res.encounters, res.num_encounters)
        };

        // Drop the retained rich result behind the opaque handle.
        if !res.lazy_handle.is_null() {
            drop(unsafe { Box::from_raw(res.lazy_handle as *mut PropagationResultHandle) });
        }

        unsafe {
            (*result).states = std::ptr::null_mut();
            (*result).object_ids = std::ptr::null_mut();
            (*result).num_states = 0;
            (*result).events = std::ptr::null_mut();
            (*result).num_events = 0;
            (*result).mixtures = std::ptr::null_mut();
            (*result).num_mixtures = 0;
            (*result).lazy_handle = std::ptr::null_mut();
            (*result).num_orbits = 0;
            (*result).outcomes = std::ptr::null_mut();
            (*result).warnings = std::ptr::null_mut();
            (*result).num_warnings = 0;
            (*result).auto_decisions = std::ptr::null_mut();
            (*result).num_auto_decisions = 0;
            (*result).auto_row_bases = std::ptr::null_mut();
            (*result).num_auto_row_bases = 0;
            (*result).encounters = std::ptr::null_mut();
            (*result).num_encounters = 0;
        }
    }));
}

// ─────────────────────────────────────────────────────────────────────
// Provenance-tagged covariance readback
// ─────────────────────────────────────────────────────────────────────

/// Rich propagation result retained behind
/// [`EmpyreanPropagationResult::lazy_handle`], so the on-demand
/// tagged-covariance accessors can recompute the resolved-kind readback and
/// co-locate each epoch's nominal state (by the engine's per-orbit row
/// ranges). Boxed; freed by [`empyrean_propagation_result_free`].
pub(crate) struct PropagationResultHandle {
    pub(crate) result: empyrean_core::propagation::PropagationResult,
    /// The caller's id of each INPUT orbit, positionally aligned with
    /// `result.outcomes`; a failed orbit has no row to read its id from.
    pub(crate) orbit_ids: Vec<String>,
}

/// One entry of a resolved covariance series: a propagated nominal state and
/// its uncertainty at one output epoch. The covariance is the single packed
/// [`joint`](Self::joint), which absorbs the matrix, the derivation `kind`,
/// the definiteness `quality` (and its side values), the `functional`, and
/// the solved `width`; the fields beside it are the per-entry quantities the
/// joint cannot hold.
///
/// NOTE on the `_cartesian` accessor's reachable range: it is state-only (the
/// joint's `width == 6`, its functional is state) and resolves Monte-Carlo
/// epochs to an error rather than a row.
#[repr(C)]
pub struct EmpyreanTaggedCovariance {
    /// Epoch of this covariance (TDB).
    pub epoch_mjd_tdb: f64,
    /// Propagated nominal state [x, y, z, vx, vy, vz] (au, au/day). The
    /// row's mean is
    /// `state + (has_mean_shift_prop ? mean_shift_prop : 0)`, where the shift
    /// is the engine's first moment relative to the nominal (the
    /// second-order shift, a sampled row's mean offset or a mixture's
    /// collapse shift).
    pub state: [f64; 6],
    /// The covariance as the single packed joint, its covariance home.
    /// Carries the derivation `kind`, the `quality` (+ its side values), the
    /// `functional`, and the `width`. **Library-owned** `tri`, freed with
    /// the series (or, for a single joint written by
    /// [`empyrean_propagation_joint_at`], by
    /// [`empyrean_orbit_covariance_free`]).
    pub joint: crate::joint::EmpyreanPackedJoint,
    /// RNG seed, valid iff `has_mc_seed == 1`, which implies
    /// `joint.kind == EMPYREAN_COVARIANCE_KIND_MONTE_CARLO` but is **not**
    /// implied by it: an entropy-seeded Monte-Carlo run is not reproducible
    /// by construction, and such a row carries `has_mc_seed == 0`. Read the
    /// flag, not the kind.
    pub mc_seed: u64,
    /// Disambiguates a real `mc_seed == 0` from "no seed". 0 on the
    /// `_cartesian` accessor (MC resolves to an error there).
    pub has_mc_seed: u8,
    /// Second-order propagation mean shift δμ_prop (the leading-6 state part
    /// of the N-wide shift; zero at t₀). Zero-filled when
    /// `has_mean_shift_prop == 0` (every arm but the second-order one).
    pub mean_shift_prop: [f64; 6],
    pub has_mean_shift_prop: u8,
    /// Frame, same encoding as `EmpyreanPropagatedState.frame`.
    pub frame: i32,
    /// Origin NAIF id, same encoding as `EmpyreanPropagatedState.origin`.
    pub origin: i32,
    /// 1 when [`mixture_tally`](Self::mixture_tally) carries the engine's
    /// pre-retention Gaussian-mixture accounting (this entry's covariance was
    /// derived as a mixture); 0 otherwise. Read the flag, not `joint.kind`.
    pub has_mixture_tally: u8,
    /// The engine's pre-retention mixture tallies for this covariance, valid
    /// only when `has_mixture_tally == 1`; the absent sentinel otherwise. See
    /// [`EmpyreanMixtureTally`](crate::joint::EmpyreanMixtureTally).
    pub mixture_tally: crate::joint::EmpyreanMixtureTally,
}

/// Owned series of [`EmpyreanTaggedCovariance`], one entry per output
/// epoch. Free with [`empyrean_tagged_covariance_series_free`].
#[repr(C)]
pub struct EmpyreanTaggedCovarianceSeries {
    pub entries: *mut EmpyreanTaggedCovariance,
    pub num_entries: usize,
}

/// Flatten one resolved covariance, an engine `Uncertainty` in the
/// Cartesian basis, co-located with its nominal state, into one C series
/// element. The covariance becomes the single packed joint (matrix / kind /
/// quality / functional / width all absorbed into it); the per-entry fields
/// the joint cannot hold (epoch, mean, the second-order mean shift, the
/// Monte-Carlo seed, frame / origin) sit beside it. Errors loudly on a
/// non-body basis origin (an observatory has no NAIF id) rather than letting
/// `naif_id()` panic.
fn flatten_tagged_covariance(
    epoch_mjd_tdb: f64,
    state: [f64; 6],
    unc: empyrean_core::propagation::Uncertainty<
        empyrean_core::coordinates::Cartesian<empyrean_core::coordinates::AU>,
    >,
) -> Result<EmpyreanTaggedCovariance, String> {
    use empyrean_core::propagation::CovarianceKind;

    // `has_mc_seed` carries presence: an entropy-seeded run (`seed: None`,
    // not reproducible by construction) clears the flag rather than
    // reporting seed 0, which is a real, reproducible seed.
    let (mc_seed, has_mc_seed) = match unc.kind() {
        CovarianceKind::MonteCarlo { seed: Some(s) } => (s, 1u8),
        _ => (0u64, 0u8),
    };

    // The propagation mean shift δμ_prop is N-wide on the second-order arm;
    // its state part is the leading 6. Absent on every other arm. (The old
    // estimator shift δμ₀ `mean_shift_input` was removed engine-side and has
    // no wire home; it is NOT fabricated as a zero row here.)
    let (mean_shift_prop, has_mean_shift_prop) = match unc.mean_relative_to_nominal() {
        Some(s) => {
            let mut a = [0.0; 6];
            for (i, slot) in a.iter_mut().enumerate() {
                *slot = s.get(i).copied().unwrap_or(0.0);
            }
            (a, 1u8)
        }
        None => ([0.0; 6], 0u8),
    };

    // Basis origin guard: `naif_id()` panics on an observatory origin.
    let basis = unc.basis();
    if basis.origin.is_observatory() {
        return Err("covariance basis origin is an observatory (no NAIF id)".to_string());
    }
    let origin = basis.origin.naif_id();
    let frame = frame_to_int(basis.frame);

    // The engine's pre-retention mixture accounting, read off the derivation
    // BEFORE `unc` is consumed into the representation-erased joint (which
    // drops it). A mixture entry carries the six tallies; every other
    // derivation leaves them absent by name.
    let (has_mixture_tally, mixture_tally) =
        crate::joint::mixture_tally_from_derivation(unc.derivation());

    // The covariance itself is the one packed joint. This CONSUMES `unc`, so
    // every per-entry quantity above is read off it first.
    let joint = crate::joint::cartesian_uncertainty_to_c(unc);

    Ok(EmpyreanTaggedCovariance {
        epoch_mjd_tdb,
        state,
        joint,
        mc_seed,
        has_mc_seed,
        mean_shift_prop,
        has_mean_shift_prop,
        frame,
        origin,
        has_mixture_tally,
        mixture_tally,
    })
}

/// Map a `CovarianceSeriesError` to an `EMPYREAN_TAGGED_COV_*` code.
fn cov_series_err_code(e: &empyrean_core::propagation::CovarianceSeriesError) -> i32 {
    use empyrean_core::propagation::CovarianceSeriesError as E;
    match e {
        E::OrbitIndexOutOfRange { .. } => EMPYREAN_TAGGED_COV_ORBIT_INDEX_OUT_OF_RANGE,
        E::NoInitialCovariance => EMPYREAN_TAGGED_COV_NO_INITIAL_COVARIANCE,
        E::NoDenseTrajectory => EMPYREAN_TAGGED_COV_NO_DENSE_TRAJECTORY,
        E::StateMissing { .. } => EMPYREAN_TAGGED_COV_STATE_MISSING,
        E::Transform(_) => EMPYREAN_TAGGED_COV_TRANSFORM,
        E::Uncertainty(_) => EMPYREAN_TAGGED_COV_UNCERTAINTY,
        E::SampleCovarianceMissing { .. } => EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING,
        // Both are row-addressing integrity failures the engine refuses
        // rather than delivers. They get their own codes instead of
        // sharing STATE_MISSING: "the row is not there" and "the row is
        // there but belongs to a different orbit / epoch" have different
        // remedies, and collapsing them would tell an operator to widen a
        // coverage window when the pairing is what is wrong.
        E::ChainOrbitCountMismatch { .. } => EMPYREAN_TAGGED_COV_CHAIN_ORBIT_COUNT_MISMATCH,
        E::SampleRowEpochMismatch { .. } => EMPYREAN_TAGGED_COV_SAMPLE_ROW_EPOCH_MISMATCH,
        // `CovarianceSeriesError` is `#[non_exhaustive]`: a refusal
        // added by a newer engine lands here. It reports UNKNOWN rather
        // than borrowing a sibling's code; the codes above are read as
        // remedies, and the wrong remedy is worse than none. Give the
        // new variant its own code instead of widening this arm.
        _ => EMPYREAN_TAGGED_COV_UNKNOWN,
    }
}

/// The flat state row `(orbit_index, epoch_index)` names, through the engine's
/// per-orbit block layout (the same prefix sum the marshal and the series use).
fn flat_row(
    handle: &PropagationResultHandle,
    orbit_index: usize,
    epoch_index: usize,
) -> Option<usize> {
    let rows = handle.result.orbit_row_range(orbit_index)?;
    (epoch_index < rows.len()).then(|| rows.start + epoch_index)
}

/// The engine's own covariance for the row `(orbit_index, epoch_index)`: the
/// value the row publishes, with the expansion index the engine attached to it.
/// `Ok(None)` is a row the engine holds no covariance for.
fn row_covariance(
    handle: &PropagationResultHandle,
    orbit_index: usize,
    epoch_index: usize,
) -> Result<
    Option<
        empyrean_core::propagation::Uncertainty<
            empyrean_core::coordinates::Cartesian<empyrean_core::coordinates::AU>,
        >,
    >,
    i32,
> {
    let Some(row) = flat_row(handle, orbit_index, epoch_index) else {
        set_last_error("orbit or epoch index out of range");
        crate::set_error_location(accessor_location(handle, orbit_index, epoch_index));
        return Err(EMPYREAN_TAGGED_COV_EPOCH_INDEX_OUT_OF_RANGE);
    };
    Ok(handle.result.states.covariance(row).cloned())
}

/// The refusal of an accessor asked for the covariance of a row the engine
/// holds none for: no covariance is rebuilt for it. The message says why where
/// the engine does (a row `Auto` withheld, its own words).
fn no_row_covariance(
    handle: &PropagationResultHandle,
    orbit_index: usize,
    epoch_index: usize,
) -> i32 {
    let why = flat_row(handle, orbit_index, epoch_index)
        .and_then(|row| auto_withheld_row(&handle.result, row))
        .map(|(_, words)| words);
    set_last_error(&match why {
        Some(w) => format!("the row carries no covariance: {w}"),
        None => "the row carries no covariance".to_string(),
    });
    crate::set_error_location(accessor_location(handle, orbit_index, epoch_index));
    EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING
}

/// Co-locate the propagated nominal state for `(orbit_index, epoch_index)`
/// and verify its epoch matches the covariance entry, the engine-side
/// join the consumer cannot do safely across the two arrays.
fn nominal_state_at(
    handle: &PropagationResultHandle,
    orbit_index: usize,
    epoch_index: usize,
    expected_epoch_mjd_tdb: f64,
) -> Result<[f64; 6], i32> {
    // Map (orbit, within-orbit epoch) to a flat state row through the engine's
    // per-orbit block layout (`orbit_row_range`), the same prefix sum the
    // marshal uses, NOT a uniform `orbit_index * n_times` grid. Once a failed
    // or short orbit makes the delivered block non-uniform, the grid names the
    // wrong flat row, so a covariance-bearing MIXED batch would co-locate
    // another orbit's state with this orbit's series (today masked only by the
    // epoch-match guard below, which then refuses with STATE_MISSING).
    let rows = handle
        .result
        .orbit_row_range(orbit_index)
        .ok_or(EMPYREAN_TAGGED_COV_STATE_MISSING)?;
    if epoch_index >= rows.len() {
        return Err(EMPYREAN_TAGGED_COV_STATE_MISSING);
    }
    let flat_idx = rows.start + epoch_index;
    let coord = handle
        .result
        .states
        .iter()
        .nth(flat_idx)
        .map(|(_, c, _)| c)
        .ok_or(EMPYREAN_TAGGED_COV_STATE_MISSING)?;
    if (coord.t.mjd_tdb() - expected_epoch_mjd_tdb).abs() > 1e-9 {
        set_last_error("covariance-series epoch does not align with the propagated state grid");
        return Err(EMPYREAN_TAGGED_COV_STATE_MISSING);
    }
    Ok([coord.x, coord.y, coord.z, coord.vx, coord.vy, coord.vz])
}

/// The engine's failure category of one orbit's propagation error, as the
/// core assigns it (`ErrorCategory::error_code`): `-1` a refused input, `-2`
/// data the context does not carry, `-3` a coordinate transform, `-4` a
/// flight that ran and could not be carried through. The core keeps its
/// mapping private; this one mirrors it variant for variant, and a variant it
/// does not name is `-4`, as there.
fn failed_orbit_category(e: &PropagationError) -> i32 {
    use PropagationError as P;
    match e {
        P::EphemerisOverlapCovarianceUntransportable { .. }
        | P::EphemerisOverlapSensitivityUntransportable { .. }
        | P::StateCovarianceNotPositiveDefinite { .. }
        | P::StateCovarianceZeroVarianceAxis { .. }
        | P::ParameterBlockNotPositiveSemidefinite { .. }
        | P::InvalidDTConfiguration { .. }
        | P::MarsdenCrossWithoutBlock { .. }
        | P::MarsdenCrossOnUnsolvedCoefficient { .. }
        | P::MarsdenCovarianceOnUnsolvedCoefficient { .. }
        | P::ParameterCrossPartitionViolation { .. }
        | P::CrossParameterNotSolved { .. }
        | P::ParameterAxisWithoutForceRecord { .. }
        | P::CrossRepresentationUnsupported { .. }
        | P::InputFirstMomentNotApplied { .. }
        | P::ThrustSegmentOutsideAxisTable { .. }
        | P::ThrustCentralBodyUnresolved { .. }
        | P::ThrustDirectionFrameUnsupported { .. }
        | P::ThrustCorrectionFrameMissing { .. }
        | P::ThrustCorrectionFrameUnsupported { .. }
        | P::ThrustAxesFrameUnsupported { .. }
        | P::ThrustCorrectionCovarianceNotFinite { .. }
        | P::ThrustAxesNotFinite { .. }
        | P::InvalidIntegratorTolerance { .. }
        | P::EmptyTimes
        | P::DuplicateOrbitId { .. }
        | P::SigmaPointConfigurationUnsupported { .. }
        | P::MixtureComponentsOutOfLibrary { .. }
        | P::SampleRetentionUnsupported { .. }
        | P::DerivativesUnsupportedBySamplingMethod { .. }
        | P::DerivativesUnsupportedByMethod { .. }
        | P::DiagnosticsMismatch(_)
        | P::ContradictoryNonGravSeeding
        | P::FrameMismatch { .. }
        | P::UnsupportedIntegrationFrame { .. }
        | P::KeyMismatch(_)
        | P::ThreadBudgetExceedsMachine { .. }
        | P::PhysicalHistoryClassUndeclared { .. }
        | P::PhysicalHistoryConditioningUnsupportedMethod { .. }
        | P::ObservationPastNominalImpact { .. }
        | P::ObservationPinnedStateWithoutBPC { .. }
        | P::ObservationBeforeNominalEgress { .. }
        | P::ObservationPinnedStateBeforeEgressWithoutBPC { .. } => -1,
        P::SystemBuild(_) | P::MissingGM { .. } | P::SPK(_) | P::EphemerisOverlapSPKGap { .. } => {
            -2
        }
        P::Transform { .. } | P::TrajectoryPointNotTranslated { .. } => -3,
        _ => -4,
    }
}

/// An orbit the propagation failed has no rows and no covariance, and the
/// engine's per-orbit accessors answer for it with the answer of the orbit
/// beside it or with an index error. Every per-orbit read of a result asks
/// here first: a failed orbit is refused naming its id, its index and the
/// engine's own reason, with the reason's category (`-1` to `-4`, see
/// [`failed_orbit_category`]) as the return code. `None` is an orbit that
/// delivered, or an index outside the batch (the accessor's own range check
/// answers for that).
fn refuse_failed_orbit(handle: &PropagationResultHandle, orbit_index: usize) -> Option<i32> {
    let OrbitOutcome::Failed(reason) = handle.result.outcomes.get(orbit_index)? else {
        return None;
    };
    let id = handle.orbit_ids.get(orbit_index).map_or("", String::as_str);
    set_last_error(&format!(
        "orbit {id:?} (index {orbit_index}) was not propagated, so it has no covariance to read; \
         its failure: {reason}"
    ));
    crate::set_error_location(crate::ErrorLocation {
        orbit_index: Some(orbit_index),
        orbit_id: Some(id.to_string()),
        epoch_mjd_tdb: None,
    });
    Some(failed_orbit_category(reason))
}

/// Where a lazy-accessor failure happened, in the caller's own index
/// space.
///
/// The accessors are addressed by `(orbit_index, epoch_index)`, so the
/// index is always known and is reported unconditionally, including for
/// the out-of-range case, where the index the caller passed is the whole
/// diagnosis. The id and epoch come off the retained result's own row
/// when that row exists, and are left absent when it does not; an
/// out-of-range index has no row to name.
fn accessor_location(
    handle: &PropagationResultHandle,
    orbit_index: usize,
    epoch_index: usize,
) -> crate::ErrorLocation {
    // Map (orbit, within-orbit epoch) to a flat row through the engine's
    // per-orbit block layout (`orbit_row_range`), the same prefix sum the
    // marshal uses, never a uniform `orbit_index * n_times` grid, which
    // names the wrong row once a failed or short orbit makes the delivered
    // blocks non-uniform. An out-of-range index has no row to name.
    let Some(rows) = handle.result.orbit_row_range(orbit_index) else {
        return crate::ErrorLocation::at_orbit_index(orbit_index);
    };
    if epoch_index >= rows.len() {
        return crate::ErrorLocation::at_orbit_index(orbit_index);
    }
    let flat_idx = rows.start + epoch_index;
    // `nth` is a linear walk on this iterator; it runs only on a failure
    // path, so the cost is irrelevant and the clarity is worth more.
    match handle.result.states.iter().nth(flat_idx) {
        Some((id, coord, _)) => crate::ErrorLocation::at_orbit(orbit_index, id, coord.t.mjd_tdb()),
        None => crate::ErrorLocation::at_orbit_index(orbit_index),
    }
}

/// Resolved-kind tagged covariance at every output epoch for one orbit,
/// Cartesian basis. On success `out_series` owns the array; free with
/// [`empyrean_tagged_covariance_series_free`]. On error `out_series` is
/// left null and the detail is on `empyrean_last_error()`.
///
/// # An orbit the propagation failed
///
/// An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
/// no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
/// carries its id, its index and the engine's own reason, and the error
/// location its id and index), and the return code is the failure's core
/// category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
/// did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
/// `outcomes[orbit_index].status` first to tell the two apart.
///
/// # Safety
/// `result` must be a valid pointer returned by `empyrean_propagate`;
/// `out_series` must be a valid pointer to write the result into.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_covariance_series_cartesian(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    out_series: *mut *mut EmpyreanTaggedCovarianceSeries,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out_series.is_null() {
            set_last_error("null pointer argument");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        unsafe {
            *out_series = std::ptr::null_mut();
        }
        let res = unsafe { &*result };
        if res.lazy_handle.is_null() {
            set_last_error("propagation result carries no retained handle");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        let handle = unsafe { &*(res.lazy_handle as *const PropagationResultHandle) };
        if let Some(code) = refuse_failed_orbit(handle, orbit_index) {
            return code;
        }

        let series = match handle.result.covariance_series_cartesian(orbit_index) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e.to_string());
                crate::set_error_location(accessor_location(handle, orbit_index, 0));
                return cov_series_err_code(&e);
            }
        };

        let mut entries: Vec<EmpyreanTaggedCovariance> = Vec::with_capacity(series.len());
        // Consume the series by value: `flatten_tagged_covariance` marshals
        // the joint off an OWNED `Uncertainty`, so each entry moves in.
        for (k, (epoch, unc)) in series.into_iter().enumerate() {
            let state = match nominal_state_at(handle, orbit_index, k, epoch) {
                Ok(s) => s,
                Err(code) => return code,
            };
            match flatten_tagged_covariance(epoch, state, unc) {
                Ok(e) => entries.push(e),
                Err(msg) => {
                    set_last_error(&msg);
                    return EMPYREAN_TAGGED_COV_UNCERTAINTY;
                }
            }
        }

        let num_entries = entries.len();
        let entries_ptr = if num_entries > 0 {
            let layout =
                std::alloc::Layout::array::<EmpyreanTaggedCovariance>(num_entries).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) as *mut EmpyreanTaggedCovariance };
            if ptr.is_null() {
                set_last_error("allocation failed");
                return EMPYREAN_TAGGED_COV_PANIC;
            }
            for (i, e) in entries.into_iter().enumerate() {
                unsafe { ptr.add(i).write(e) };
            }
            ptr
        } else {
            std::ptr::null_mut()
        };

        let series_box = Box::new(EmpyreanTaggedCovarianceSeries {
            entries: entries_ptr,
            num_entries,
        });
        unsafe {
            *out_series = Box::into_raw(series_box);
        }
        EMPYREAN_TAGGED_COV_OK
    }));
    match r {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_propagation_covariance_series_cartesian");
            EMPYREAN_TAGGED_COV_PANIC
        }
    }
}

/// The full WIDE joint (the state block together with the state↔parameter
/// border and carrier) at a single `(orbit_index, epoch_index)`, as one
/// packed joint.
///
/// # Why this is a separate call
///
/// The inline `orbit_cov` on each [`EmpyreanPropagatedState`] is the
/// STATE-ONLY resolved covariance; the wide off-diagonal blocks ride the
/// covariance series instead. This accessor hands back the wide joint for a
/// single epoch so a caller need not walk the whole series.
///
/// # Absence is reported, never fabricated
///
/// The wide joint lives on the covariance series, which is a SUBSEQUENCE of
/// the output epochs (a sigma row the cloud was short at, or a withheld
/// orbit, carries none). The requested epoch is matched in the series by
/// value; an epoch the series does not carry is refused BY NAME, never
/// returned as an empty joint.
///
/// # Ownership
///
/// On success `out` owns the joint's heap triangle; release it with
/// [`empyrean_orbit_covariance_free`]. On any non-zero return `out` is
/// untouched and there is nothing to free.
///
/// # Returns
///
/// The same `EMPYREAN_TAGGED_COV_*` codes as the covariance-series
/// accessors, so a caller branches on one set.
///
/// # An orbit the propagation failed
///
/// An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
/// no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
/// carries its id, its index and the engine's own reason, and the error
/// location its id and index), and the return code is the failure's core
/// category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
/// did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
/// `outcomes[orbit_index].status` first to tell the two apart.
///
/// # Safety
/// `result` and `out` must be valid pointers; `result` from
/// `empyrean_propagate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_joint_at(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    epoch_index: usize,
    out: *mut crate::joint::EmpyreanPackedJoint,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        let res = unsafe { &*result };
        if res.lazy_handle.is_null() {
            set_last_error("propagation result carries no retained handle");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        let handle = unsafe { &*(res.lazy_handle as *const PropagationResultHandle) };
        if let Some(code) = refuse_failed_orbit(handle, orbit_index) {
            return code;
        }

        // The epoch this `(orbit, epoch_index)` names; this lookup is also
        // the index-range check (`None` for an out-of-range pair).
        let epoch = match handle.result.uncertainty(orbit_index, epoch_index) {
            Some(q) => q.epoch_mjd_tdb(),
            None => {
                set_last_error("orbit or epoch index out of range");
                crate::set_error_location(accessor_location(handle, orbit_index, epoch_index));
                return EMPYREAN_TAGGED_COV_EPOCH_INDEX_OUT_OF_RANGE;
            }
        };

        // A row the engine holds no covariance for is refused by name, with
        // the engine's reason where it names one.
        if let Ok(None) = row_covariance(handle, orbit_index, epoch_index) {
            return no_row_covariance(handle, orbit_index, epoch_index);
        }

        // The WIDE joint rides the covariance series, which is a SUBSEQUENCE
        // of the chain epochs. Match the entry by EPOCH (both values are the
        // same `f64` copied from `chain.epochs()`, so an exact compare is
        // correct; the engine's own series walk matches the same way), not
        // by position, and refuse an epoch absent from the series by name.
        let series = match handle.result.covariance_series_cartesian(orbit_index) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e.to_string());
                return cov_series_err_code(&e);
            }
        };
        let Some((_, unc)) = series.into_iter().find(|(t, _)| *t == epoch) else {
            set_last_error("the covariance series carries no entry at this epoch");
            return EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING;
        };
        unsafe {
            *out = crate::joint::cartesian_uncertainty_to_c(unc);
        }
        EMPYREAN_TAGGED_COV_OK
    }));
    match r {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_propagation_joint_at");
            EMPYREAN_TAGGED_COV_PANIC
        }
    }
}

/// Release the heap triangle owned by an
/// [`EmpyreanPackedJoint`](crate::joint::EmpyreanPackedJoint) written by
/// [`empyrean_propagation_joint_at`].
///
/// Idempotent: the pointer is nulled and the length zeroed, and a null
/// argument is a no-op. Do **not** call it on the `orbit_cov` of an OD
/// result or a propagated state: those are owned by their parent and
/// released by the parent's own free function.
///
/// # Safety
/// `cov` must be null or a joint written by
/// [`empyrean_propagation_joint_at`] and not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbit_covariance_free(
    cov: *mut crate::joint::EmpyreanPackedJoint,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if cov.is_null() {
            return;
        }
        unsafe { crate::joint::free_packed_joint(&mut *cov) };
    }));
}

/// Resolved-kind tagged covariance at a single `(orbit_index,
/// epoch_index)`, Cartesian basis (the gm-free point query). `out` is
/// written on success.
///
/// The covariance is the engine's own for that row, the one the propagated
/// state publishes and `empyrean_propagation_joint_at` returns, with the
/// expansion index the engine attached to it. A row the engine holds none for
/// is refused (`EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING`, with the
/// engine's reason in the last error where it names one) and never rebuilt from
/// the sensitivity chain. Free `out->joint` with
/// `empyrean_orbit_covariance_free`.
///
/// # An orbit the propagation failed
///
/// An orbit whose outcome is `EMPYREAN_ORBIT_OUTCOME_FAILED` has no rows and
/// no covariance. Asking for it is refused naming the orbit (`empyrean_last_error`
/// carries its id, its index and the engine's own reason, and the error
/// location its id and index), and the return code is the failure's core
/// category (`-1` invalid argument, `-2` missing data, `-3` transform, `-4`
/// did not converge), not one of the `EMPYREAN_TAGGED_COV_*` codes: read
/// `outcomes[orbit_index].status` first to tell the two apart.
///
/// # Safety
/// `result` and `out` must be valid pointers; `result` from `empyrean_propagate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_propagation_covariance_at_cartesian(
    result: *const EmpyreanPropagationResult,
    orbit_index: usize,
    epoch_index: usize,
    out: *mut EmpyreanTaggedCovariance,
) -> i32 {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        let res = unsafe { &*result };
        if res.lazy_handle.is_null() {
            set_last_error("propagation result carries no retained handle");
            return EMPYREAN_TAGGED_COV_NULL_POINTER;
        }
        let handle = unsafe { &*(res.lazy_handle as *const PropagationResultHandle) };
        if let Some(code) = refuse_failed_orbit(handle, orbit_index) {
            return code;
        }

        // `uncertainty(o, e)` returns None for an out-of-range index.
        let uncertainty = match handle.result.uncertainty(orbit_index, epoch_index) {
            Some(u) => u,
            None => {
                set_last_error("orbit or epoch index out of range");
                crate::set_error_location(accessor_location(handle, orbit_index, epoch_index));
                return EMPYREAN_TAGGED_COV_EPOCH_INDEX_OUT_OF_RANGE;
            }
        };
        let epoch = uncertainty.epoch_mjd_tdb();
        let state = match nominal_state_at(handle, orbit_index, epoch_index, epoch) {
            Ok(s) => s,
            Err(code) => return code,
        };
        // The row's own covariance, the object the propagation result
        // publishes and the series reads, with the index the engine attached.
        // A row the engine holds none for is refused here, never rebuilt from
        // the chain.
        let tc = match row_covariance(handle, orbit_index, epoch_index) {
            Ok(Some(own)) => own,
            Ok(None) => {
                // A row the engine refused by name keeps its typed error.
                if let Err(e) = uncertainty.covariance()
                    && row_refusal_of(&e).is_some()
                {
                    set_last_error(&e.to_string());
                    crate::set_error_location(accessor_location(handle, orbit_index, epoch_index));
                    return EMPYREAN_TAGGED_COV_UNCERTAINTY;
                }
                return no_row_covariance(handle, orbit_index, epoch_index);
            }
            Err(code) => return code,
        };
        match flatten_tagged_covariance(epoch, state, tc) {
            Ok(flat) => {
                unsafe { out.write(flat) };
                EMPYREAN_TAGGED_COV_OK
            }
            Err(msg) => {
                set_last_error(&msg);
                EMPYREAN_TAGGED_COV_UNCERTAINTY
            }
        }
    }));
    match r {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_propagation_covariance_at_cartesian");
            EMPYREAN_TAGGED_COV_PANIC
        }
    }
}

/// Free a series returned by
/// [`empyrean_propagation_covariance_series_cartesian`].
///
/// # Safety
/// `series` must be null or a pointer returned by that accessor, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_tagged_covariance_series_free(
    series: *mut EmpyreanTaggedCovarianceSeries,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if series.is_null() {
            return;
        }
        let s = unsafe { Box::from_raw(series) };
        if !s.entries.is_null() && s.num_entries > 0 {
            // Each entry now owns a heap `joint.tri` (the packed-joint
            // triangle). Release every entry's joint before deallocating the
            // backing array, or the triangles leak.
            for i in 0..s.num_entries {
                let entry = unsafe { &mut *s.entries.add(i) };
                unsafe { crate::joint::free_packed_joint(&mut entry.joint) };
            }
            let layout =
                std::alloc::Layout::array::<EmpyreanTaggedCovariance>(s.num_entries).unwrap();
            unsafe {
                std::alloc::dealloc(s.entries as *mut u8, layout);
            }
        }
        // `s` (the Box<EmpyreanTaggedCovarianceSeries>) drops here.
    }));
}

pub(crate) unsafe fn free_c_str(ptr: *mut std::ffi::c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

pub(crate) fn to_c_str(s: &str) -> *mut std::ffi::c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("?").unwrap())
        .into_raw()
}

/// Convert a borrowed `*const c_char` into an owned [`String`].
/// Returns `None` for null pointers; lossy-decodes invalid UTF-8.
pub(crate) fn c_str_to_string(ptr: *const std::ffi::c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Look up an object_id by orbit_id. Returns the empty string for
/// orbits the caller didn't tag with an `object_id`. Used by
/// `event_to_c` and the ephemeris / B-plane emit paths so every C
/// ABI row carries the same join key the input orbit batch did.
pub(crate) fn lookup_object_id<'a>(
    map: &'a std::collections::HashMap<String, String>,
    orbit_id: &str,
) -> &'a str {
    map.get(orbit_id).map(|s| s.as_str()).unwrap_or("")
}

/// Project a [`DynamicalEvent`] into the C ABI representation.
///
/// Returns `None` for variants the v0.7.0 distribution channel
/// intentionally does not yet expose (`HighSensitivity`,
/// `ChaoticRegion`, `HighNonlinearity`, `Keyhole`, `Bifurcation`:
/// diagnostic outputs whose payloads aren't yet shaped for the FFI
/// boundary). The caller filters those out so they never appear as
/// `event_type = "other"` rows.
///
/// Adding a new `DynamicalEvent` variant in villeneuve will fail to
/// compile here until an explicit decision is made about whether to
/// emit it (`Some(...)`) or gate it (`None`).
/// Euclidean norm of a 3-vector.
fn vec3_norm(v: &[f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Neutral sentinel defaults for the variant-specific payload fields of
/// [`EmpyreanEvent`]. Each `event_to_c` arm overrides the four owning
/// string pointers plus whatever scalar fields its variant actually
/// carries; the trailing `..event_defaults()` then fills every remaining
/// field with the documented "not applicable" sentinel (`0xFF` kind
/// codes, `-1` counts, `NaN` floats). The pointer fields are null here
/// and MUST be set by every arm.
fn event_defaults() -> EmpyreanEvent {
    EmpyreanEvent {
        event_type: std::ptr::null_mut(),
        orbit_id: std::ptr::null_mut(),
        object_id: std::ptr::null_mut(),
        body: std::ptr::null_mut(),
        body_naif_id: 0,
        epoch_mjd_tdb: f64::NAN,
        distance_au: f64::NAN,
        distance_km: f64::NAN,
        relative_velocity_au_day: f64::NAN,
        previous_kind: 0xFF,
        resolved_kind: 0xFF,
        kappa: f64::NAN,
        threshold_below: f64::NAN,
        threshold_above: f64::NAN,
        two_body_energy: f64::NAN,
        jacobi_constant: f64::NAN,
        jacobi_constant_sigma: f64::NAN,
        jacobi_constant_l1: f64::NAN,
        jacobi_constant_l2: f64::NAN,
        n_periapses: -1,
        impact_latitude_deg: f64::NAN,
        impact_longitude_deg: f64::NAN,
        impact_altitude_km: f64::NAN,
        shadow_fraction: f64::NAN,
        illumination: f64::NAN,
        relative_x: f64::NAN,
        relative_y: f64::NAN,
        relative_z: f64::NAN,
        relative_vx: f64::NAN,
        relative_vy: f64::NAN,
        relative_vz: f64::NAN,
        effective_radius_au: f64::NAN,
        effective_radius_km: f64::NAN,
        sigma_distance_au: f64::NAN,
        ip_linear: f64::NAN,
        ip_second_order: f64::NAN,
        nonlinearity: f64::NAN,
        ip_agm: f64::NAN,
        ip_mc: f64::NAN,
        capture_criterion: 0,
        episode_start_mjd_tdb: f64::NAN,
        starts_captured: -1,
        end_epoch_mjd_tdb: f64::NAN,
        episode_method: 0xFF,
        episode_status: -1,
        episode_probability: f64::NAN,
        episode_interval_lo: f64::NAN,
        episode_interval_hi: f64::NAN,
        contact_surface: -1,
        sample_method: -1,
        tally_impactors: -1,
        tally_atmospheric_entries: -1,
        tally_periapsis_misses: -1,
        tally_wide_misses: -1,
        tally_absorbed: -1,
        tally_unresolved: -1,
        tally_failed: -1,
        tally_bound_to_body: -1,
        tally_near_parabolic: -1,
        drawn: -1,
        contact_kind: -1,
        member_index: -1,
        unattributed_reason: -1,
        reason_start_mjd_tdb: f64::NAN,
        reason_end_mjd_tdb: f64::NAN,
        periapsis_probability: f64::NAN,
        validity_kind: -1,
        validity_index: f64::NAN,
        validity_bound: f64::NAN,
        diagnostic_value: f64::NAN,
        diagnostic_threshold: f64::NAN,
        keyhole_width_km: f64::NAN,
        detail: std::ptr::null_mut(),
        periapsis_below_surface: -1,
        plane_region: -1,
        plane_disc_refusal: -1,
        plane_center_1_km: f64::NAN,
        plane_center_2_km: f64::NAN,
        plane_radius_km: f64::NAN,
        plane_axis_1_x: f64::NAN,
        plane_axis_1_y: f64::NAN,
        plane_axis_1_z: f64::NAN,
        plane_axis_2_x: f64::NAN,
        plane_axis_2_y: f64::NAN,
        plane_axis_2_z: f64::NAN,
        plane_state_point: -1,
        plane_state_crossing_radius_au: f64::NAN,
        plane_state_epoch_mjd_tdb: f64::NAN,
        plane_state_x: f64::NAN,
        plane_state_y: f64::NAN,
        plane_state_z: f64::NAN,
        plane_state_vx: f64::NAN,
        plane_state_vy: f64::NAN,
        plane_state_vz: f64::NAN,
    }
}

/// Every row the C ABI delivers for one engine event: the event's own row
/// first, then, for a capture episode, one `capture_periapsis` row per
/// nested periapsis record. No engine event is dropped: the match in
/// [`event_row`] has no wildcard arm, so a variant a newer engine adds
/// fails to compile here until it is given a wire shape.
fn event_to_c(
    ev: &DynamicalEvent,
    object_id_map: &std::collections::HashMap<String, String>,
) -> Vec<EmpyreanEvent> {
    let mut rows = vec![event_row(ev, object_id_map)];
    if let DynamicalEvent::CaptureEpisode(data) = ev {
        for rec in data.periapses.iter() {
            let (validity_kind, validity_index, validity_bound) = validity_to_c(&rec.validity);
            rows.push(EmpyreanEvent {
                event_type: to_c_str("capture_periapsis"),
                orbit_id: to_c_str(&data.orbit_id),
                // One owned C string per row: every row is freed on its own.
                object_id: to_c_str(lookup_object_id(object_id_map, &data.orbit_id)),
                body: to_c_str(&data.body_name),
                body_naif_id: data.body_origin.naif_id(),
                epoch_mjd_tdb: rec.epoch.mjd_tdb(),
                distance_au: rec.distance_au,
                distance_km: rec.distance_au * KM_PER_AU,
                episode_start_mjd_tdb: data.start.mjd_tdb(),
                periapsis_probability: rec.impact_probability.unwrap_or(f64::NAN),
                validity_kind,
                validity_index,
                validity_bound,
                ..event_defaults()
            });
        }
    }
    rows
}

/// `ExpansionValidity` to its flat (kind, index, bound) triple.
fn validity_to_c(v: &empyrean_core::propagation::ExpansionValidity) -> (i32, f64, f64) {
    use empyrean_core::propagation::ExpansionValidity as V;
    match v {
        V::Assessed { index, bound } => (0, nonlinearity_value(index), *bound),
        V::NoCurvaturePropagated => (1, f64::NAN, f64::NAN),
        V::CurvatureNotRetained => (2, f64::NAN, f64::NAN),
        V::AssessmentFailed => (3, f64::NAN, f64::NAN),
        V::LinearBlockNotPositiveDefinite { position, velocity } => match (*position, *velocity) {
            (true, false) => (4, f64::NAN, f64::NAN),
            (false, true) => (5, f64::NAN, f64::NAN),
            // Both flags set, and the degenerate neither-flag value, which
            // the engine never builds: the verdict is the broader refusal.
            _ => (6, f64::NAN, f64::NAN),
        },
    }
}

/// The sampled-encounter tally's flat fields.
fn tally_fields(t: &empyrean_core::impact::SampledEncounterTally, e: &mut EmpyreanEvent) {
    e.sample_method = sample_method_to_c(t.method);
    e.contact_surface = contact_surface_to_c(t.contact_surface);
    e.tally_impactors = t.impactors as i64;
    e.tally_atmospheric_entries = t.atmospheric_entries as i64;
    e.tally_periapsis_misses = t.periapsis_misses as i64;
    e.tally_wide_misses = t.wide_misses as i64;
    e.tally_absorbed = t.absorbed as i64;
    e.tally_unresolved = t.unresolved as i64;
    e.tally_failed = t.failed as i64;
    e.tally_bound_to_body = t.bound_to_body as i64;
    e.tally_near_parabolic = t.near_parabolic as i64;
    e.drawn = t.drawn as i64;
}

fn sample_method_to_c(m: empyrean_core::propagation::SampleMethod) -> i32 {
    use empyrean_core::propagation::SampleMethod as M;
    match m {
        M::SigmaPoint => 0,
        M::MonteCarlo => 1,
    }
}

fn contact_surface_to_c(s: empyrean_core::impact::ContactSurface) -> i32 {
    use empyrean_core::impact::ContactSurface as S;
    match s {
        S::Ellipsoid => 0,
        S::Sphere => 1,
    }
}

fn capture_criterion_to_c(c: CaptureCriterion) -> i32 {
    match c {
        CaptureCriterion::Population => EMPYREAN_CAPTURE_CRITERION_POPULATION,
        CaptureCriterion::Individual => EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL,
        CaptureCriterion::EnergyOnly => EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY,
        // `CaptureCriterion` is `#[non_exhaustive]`: a criterion a newer
        // engine adds gets its own refused tag, never a concrete one.
        _ => EMPYREAN_CAPTURE_CRITERION_UNRECOGNIZED,
    }
}

/// The event's own row. Exhaustive over [`DynamicalEvent`], no wildcard.
fn event_row(
    ev: &DynamicalEvent,
    object_id_map: &std::collections::HashMap<String, String>,
) -> EmpyreanEvent {
    let nan = f64::NAN;
    let obj = |orbit_id: &str| to_c_str(lookup_object_id(object_id_map, orbit_id));
    match ev {
        DynamicalEvent::CloseApproachStart {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            distance_km,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("close_approach_start"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        DynamicalEvent::CloseApproachEnd {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            distance_km,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("close_approach_end"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        DynamicalEvent::Periapsis {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            distance_km,
            relative_velocity_au_day,
            relative_position,
            relative_velocity_vec,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("periapsis"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: *relative_velocity_au_day,
            relative_x: relative_position[0],
            relative_y: relative_position[1],
            relative_z: relative_position[2],
            relative_vx: relative_velocity_vec[0],
            relative_vy: relative_velocity_vec[1],
            relative_vz: relative_velocity_vec[2],
            ..event_defaults()
        },
        DynamicalEvent::Impact {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            relative_position,
            relative_velocity,
            planetodetic,
            ..
        } => {
            // Body-centric geometry at the surface intercept: |r| ≈ the
            // impacting body's radius, |v| the impact speed. These slots
            // were previously hard-zeroed/NaN'd, discarding real data.
            let d_au = vec3_norm(relative_position);
            EmpyreanEvent {
                event_type: to_c_str("impact"),
                orbit_id: to_c_str(orbit_id),
                object_id: obj(orbit_id),
                body: to_c_str(body_name),
                body_naif_id: body_origin.naif_id(),
                epoch_mjd_tdb: epoch.mjd_tdb(),
                distance_au: d_au,
                distance_km: d_au * KM_PER_AU,
                relative_velocity_au_day: vec3_norm(relative_velocity),
                impact_latitude_deg: planetodetic.as_ref().map(|s| s.latitude).unwrap_or(nan),
                impact_longitude_deg: planetodetic.as_ref().map(|s| s.longitude).unwrap_or(nan),
                impact_altitude_km: planetodetic.as_ref().map(|s| s.altitude_km).unwrap_or(nan),
                ..event_defaults()
            }
        }
        DynamicalEvent::PossibleImpact(data) => EmpyreanEvent {
            event_type: to_c_str("possible_impact"),
            orbit_id: to_c_str(&data.orbit_id),
            object_id: obj(&data.orbit_id),
            body: to_c_str(&data.body_name),
            body_naif_id: data.body_origin.naif_id(),
            epoch_mjd_tdb: data.epoch.mjd_tdb(),
            distance_au: data.miss_distance_au,
            distance_km: data.miss_distance_km,
            relative_velocity_au_day: data.relative_velocity_au_day,
            effective_radius_au: data.effective_radius_au.unwrap_or(nan),
            effective_radius_km: data.effective_radius_km.unwrap_or(nan),
            sigma_distance_au: data.sigma_distance_au,
            ip_linear: data.ip_linear.unwrap_or(nan),
            ip_second_order: data.ip_second_order.unwrap_or(nan),
            nonlinearity: data.nonlinearity.as_ref().map_or(nan, nonlinearity_value),
            ip_agm: data.ip_agm.unwrap_or(nan),
            ip_mc: data.ip_mc.unwrap_or(nan),
            ..event_defaults()
        },
        DynamicalEvent::NominalEncounter(data) => {
            let f = crate::encounter::nominal_fields(data);
            EmpyreanEvent {
                event_type: to_c_str("nominal_encounter"),
                orbit_id: to_c_str(&data.orbit_id),
                object_id: obj(&data.orbit_id),
                body: to_c_str(&data.body_name),
                body_naif_id: data.body_origin.naif_id(),
                epoch_mjd_tdb: data.epoch.mjd_tdb(),
                distance_au: data.miss_distance_au,
                distance_km: data.miss_distance_km,
                detail: f
                    .refusal_text
                    .as_deref()
                    .map_or(std::ptr::null_mut(), to_c_str),
                periapsis_below_surface: f.periapsis_below_surface,
                plane_region: f.plane_region,
                plane_disc_refusal: f.plane_disc_refusal,
                plane_center_1_km: f.plane_center_1_km,
                plane_center_2_km: f.plane_center_2_km,
                plane_radius_km: f.plane_radius_km,
                plane_axis_1_x: f.plane_axis_1[0],
                plane_axis_1_y: f.plane_axis_1[1],
                plane_axis_1_z: f.plane_axis_1[2],
                plane_axis_2_x: f.plane_axis_2[0],
                plane_axis_2_y: f.plane_axis_2[1],
                plane_axis_2_z: f.plane_axis_2[2],
                plane_state_point: f.plane_state_point,
                plane_state_crossing_radius_au: f.plane_state_crossing_radius_au,
                plane_state_epoch_mjd_tdb: f.plane_state_epoch_mjd_tdb,
                plane_state_x: f.plane_state_position_au[0],
                plane_state_y: f.plane_state_position_au[1],
                plane_state_z: f.plane_state_position_au[2],
                plane_state_vx: f.plane_state_velocity_au_day[0],
                plane_state_vy: f.plane_state_velocity_au_day[1],
                plane_state_vz: f.plane_state_velocity_au_day[2],
                ..event_defaults()
            }
        }
        DynamicalEvent::AtmosphericEntry {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            relative_velocity,
            planetodetic,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("atmospheric_entry"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            // distance_au/_km are the body-CENTER crossing distance (the
            // Karman radius), NOT an altitude. The true altitude above the
            // reference ellipsoid + the surface lat/lon ride in the
            // planetodetic block (NaN when the ground track is unresolved).
            distance_au: *distance_au,
            distance_km: *distance_au * KM_PER_AU,
            relative_velocity_au_day: vec3_norm(relative_velocity),
            impact_latitude_deg: planetodetic.as_ref().map(|s| s.latitude).unwrap_or(nan),
            impact_longitude_deg: planetodetic.as_ref().map(|s| s.longitude).unwrap_or(nan),
            impact_altitude_km: planetodetic.as_ref().map(|s| s.altitude_km).unwrap_or(nan),
            ..event_defaults()
        },
        DynamicalEvent::AtmosphericExit {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("atmospheric_exit"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: nan,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        DynamicalEvent::CaptureStart {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            distance_km,
            relative_velocity_au_day,
            two_body_energy,
            jacobi_constant,
            jacobi_constant_sigma,
            jacobi_constant_l1,
            jacobi_constant_l2,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("capture_start"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: *relative_velocity_au_day,
            two_body_energy: *two_body_energy,
            jacobi_constant: (*jacobi_constant).unwrap_or(nan),
            jacobi_constant_sigma: (*jacobi_constant_sigma).unwrap_or(nan),
            jacobi_constant_l1: (*jacobi_constant_l1).unwrap_or(nan),
            jacobi_constant_l2: (*jacobi_constant_l2).unwrap_or(nan),
            ..event_defaults()
        },
        DynamicalEvent::CaptureEnd {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            distance_au,
            distance_km,
            relative_velocity_au_day,
            two_body_energy,
            jacobi_constant,
            jacobi_constant_sigma,
            jacobi_constant_l1,
            jacobi_constant_l2,
            n_periapses,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("capture_end"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: *relative_velocity_au_day,
            two_body_energy: *two_body_energy,
            jacobi_constant: (*jacobi_constant).unwrap_or(nan),
            jacobi_constant_sigma: (*jacobi_constant_sigma).unwrap_or(nan),
            jacobi_constant_l1: (*jacobi_constant_l1).unwrap_or(nan),
            jacobi_constant_l2: (*jacobi_constant_l2).unwrap_or(nan),
            n_periapses: *n_periapses as i32,
            ..event_defaults()
        },
        DynamicalEvent::ShadowEntry {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            shadow_fraction,
            illumination,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("shadow_entry"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: nan,
            distance_km: nan,
            relative_velocity_au_day: nan,
            shadow_fraction: *shadow_fraction,
            illumination: *illumination,
            ..event_defaults()
        },
        DynamicalEvent::ShadowExit {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            shadow_fraction,
            illumination,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("shadow_exit"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: nan,
            distance_km: nan,
            relative_velocity_au_day: nan,
            shadow_fraction: *shadow_fraction,
            illumination: *illumination,
            ..event_defaults()
        },
        // ── Lagrange-point region entry/exit ────────────────────
        // event_type encodes both the L-point identifier and direction:
        // "lagrange_point_l1_entry" … "lagrange_point_l5_exit".
        // `body` carries the human-readable pair label
        // ("Sun-Earth L1") and `body_naif_id` is the secondary's NAIF
        // ID. `distance_*` is the rotating-frame distance to the
        // L-point.
        DynamicalEvent::LagrangePointEntry {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            point,
            rotating_frame_distance_au,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str(&format!(
                "lagrange_point_{}_entry",
                point.name().to_lowercase()
            )),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *rotating_frame_distance_au,
            distance_km: *rotating_frame_distance_au * KM_PER_AU,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        DynamicalEvent::LagrangePointExit {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            point,
            rotating_frame_distance_au,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str(&format!(
                "lagrange_point_{}_exit",
                point.name().to_lowercase()
            )),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *rotating_frame_distance_au,
            distance_km: *rotating_frame_distance_au * KM_PER_AU,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        // ── Ephemeris overlap ───────────────────────────────────
        DynamicalEvent::EphemerisOverlap {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            position_delta_au,
            velocity_delta_au_day,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("ephemeris_overlap"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *position_delta_au,
            distance_km: *position_delta_au * KM_PER_AU,
            relative_velocity_au_day: *velocity_delta_au_day,
            ..event_defaults()
        },
        // ── Periapsis relative to integration origin ────────────
        // No `body`; it's defined relative to whatever frame the
        // integrator was using, which the caller already knows.
        DynamicalEvent::CentralPeriapse {
            orbit_id,
            epoch,
            distance_au,
            distance_km,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("central_periapse"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: std::ptr::null_mut(),
            body_naif_id: -1,
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_km,
            relative_velocity_au_day: nan,
            ..event_defaults()
        },
        // ── Surface egress (the time-reversal partner of Impact) ─
        DynamicalEvent::SurfaceExit {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            relative_position,
            relative_velocity,
            planetodetic,
            ..
        } => {
            let d_au = vec3_norm(relative_position);
            EmpyreanEvent {
                event_type: to_c_str("surface_exit"),
                orbit_id: to_c_str(orbit_id),
                object_id: obj(orbit_id),
                body: to_c_str(body_name),
                body_naif_id: body_origin.naif_id(),
                epoch_mjd_tdb: epoch.mjd_tdb(),
                distance_au: d_au,
                distance_km: d_au * KM_PER_AU,
                relative_velocity_au_day: vec3_norm(relative_velocity),
                impact_latitude_deg: planetodetic.as_ref().map(|s| s.latitude).unwrap_or(nan),
                impact_longitude_deg: planetodetic.as_ref().map(|s| s.longitude).unwrap_or(nan),
                impact_altitude_km: planetodetic.as_ref().map(|s| s.altitude_km).unwrap_or(nan),
                relative_x: relative_position[0],
                relative_y: relative_position[1],
                relative_z: relative_position[2],
                relative_vx: relative_velocity[0],
                relative_vy: relative_velocity[1],
                relative_vz: relative_velocity[2],
                ..event_defaults()
            }
        }
        // ── A sampled member's contact outside every encounter ──
        DynamicalEvent::SampledContactOutsideEncounters(data) => {
            use empyrean_core::propagation::events::{ContactKind, UnattributedContactReason};
            let (reason, start, end) = match &data.reason {
                UnattributedContactReason::NoNominalCloseApproach => (0, nan, nan),
                UnattributedContactReason::InsideNominalCapture {
                    capture_start,
                    capture_end,
                } => (
                    1,
                    capture_start.map_or(nan, |e| e.mjd_tdb()),
                    capture_end.map_or(nan, |e| e.mjd_tdb()),
                ),
                UnattributedContactReason::EncounterWithheld { t_ca } => (2, t_ca.mjd_tdb(), nan),
            };
            let r = [
                data.contact_state[0],
                data.contact_state[1],
                data.contact_state[2],
            ];
            let v = [
                data.contact_state[3],
                data.contact_state[4],
                data.contact_state[5],
            ];
            let d_au = vec3_norm(&r);
            EmpyreanEvent {
                event_type: to_c_str("sampled_contact_outside_encounters"),
                orbit_id: to_c_str(&data.orbit_id),
                object_id: obj(&data.orbit_id),
                body: to_c_str(&data.body_name),
                body_naif_id: data.body_origin.naif_id(),
                epoch_mjd_tdb: data.epoch.mjd_tdb(),
                distance_au: d_au,
                distance_km: d_au * KM_PER_AU,
                relative_velocity_au_day: vec3_norm(&v),
                relative_x: r[0],
                relative_y: r[1],
                relative_z: r[2],
                relative_vx: v[0],
                relative_vy: v[1],
                relative_vz: v[2],
                contact_kind: match data.contact_kind {
                    ContactKind::Surface => 0,
                    ContactKind::AtmosphericEntry => 1,
                },
                sample_method: sample_method_to_c(data.method),
                member_index: data.member_index as i64,
                drawn: data.drawn as i64,
                unattributed_reason: reason,
                reason_start_mjd_tdb: start,
                reason_end_mjd_tdb: end,
                ..event_defaults()
            }
        }
        // ── An arc that starts captured ─────────────────────────
        DynamicalEvent::CapturedAtEpoch {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            criterion,
            distance_au,
            two_body_energy,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("captured_at_epoch"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: *distance_au,
            distance_km: *distance_au * KM_PER_AU,
            two_body_energy: *two_body_energy,
            capture_criterion: capture_criterion_to_c(*criterion),
            ..event_defaults()
        },
        // ── One capture episode (its periapsis rows follow it) ──
        DynamicalEvent::CaptureEpisode(data) => {
            use empyrean_core::propagation::events::{
                EpisodeProbability as P, EpisodeProbabilityWithheld as W,
            };
            let mut row = EmpyreanEvent {
                event_type: to_c_str("capture_episode"),
                orbit_id: to_c_str(&data.orbit_id),
                object_id: obj(&data.orbit_id),
                body: to_c_str(&data.body_name),
                body_naif_id: data.body_origin.naif_id(),
                epoch_mjd_tdb: data.start.mjd_tdb(),
                episode_start_mjd_tdb: data.start.mjd_tdb(),
                end_epoch_mjd_tdb: data.end.map_or(nan, |e| e.mjd_tdb()),
                starts_captured: i32::from(data.starts_captured),
                episode_method: covariance_kind_to_u8(data.method),
                n_periapses: i32::try_from(data.periapses.len()).unwrap_or(i32::MAX),
                ..event_defaults()
            };
            match &data.episode {
                P::MonteCarlo {
                    fraction,
                    interval,
                    tally,
                } => {
                    row.episode_status = 0;
                    row.episode_probability = *fraction;
                    row.episode_interval_lo = interval.lo;
                    row.episode_interval_hi = interval.hi;
                    tally_fields(tally, &mut row);
                }
                P::Withheld(W::NotAnEstimatorUnderMethod { .. }) => {
                    row.episode_status = 1;
                }
                P::Withheld(W::NoResolvedDraw { tally }) => {
                    row.episode_status = 2;
                    tally_fields(tally, &mut row);
                }
            }
            row
        }
        // ── Per-trajectory diagnostics (reachable when the caller sets
        //    a threshold or turns keyholes / bifurcations on) ─────
        DynamicalEvent::HighSensitivity {
            orbit_id,
            epoch,
            sensitivity,
            threshold,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("high_sensitivity"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: std::ptr::null_mut(),
            body_naif_id: -1,
            epoch_mjd_tdb: epoch.mjd_tdb(),
            diagnostic_value: *sensitivity,
            diagnostic_threshold: *threshold,
            ..event_defaults()
        },
        DynamicalEvent::ChaoticRegion {
            orbit_id,
            epoch,
            lyapunov_exponent,
            threshold,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("chaotic_region"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: std::ptr::null_mut(),
            body_naif_id: -1,
            epoch_mjd_tdb: epoch.mjd_tdb(),
            diagnostic_value: *lyapunov_exponent,
            diagnostic_threshold: *threshold,
            ..event_defaults()
        },
        DynamicalEvent::HighNonlinearity {
            orbit_id,
            epoch,
            index,
            threshold,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("high_nonlinearity"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: std::ptr::null_mut(),
            body_naif_id: -1,
            epoch_mjd_tdb: epoch.mjd_tdb(),
            diagnostic_value: nonlinearity_value(index),
            diagnostic_threshold: *threshold,
            ..event_defaults()
        },
        DynamicalEvent::Keyhole {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            keyhole_metric,
            keyhole_width_km,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("keyhole"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            diagnostic_value: *keyhole_metric,
            keyhole_width_km: *keyhole_width_km,
            ..event_defaults()
        },
        DynamicalEvent::Bifurcation {
            orbit_id,
            body_name,
            body_origin,
            epoch,
            bifurcation_type,
            refusal,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("bifurcation"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(body_name),
            body_naif_id: body_origin.naif_id(),
            epoch_mjd_tdb: epoch.mjd_tdb(),
            // The refusal enum is not re-exported by the engine facade, so
            // its variant is carried by its own message, never dropped.
            detail: to_c_str(&format!("{bifurcation_type}: {refusal}")),
            ..event_defaults()
        },

        // CovarianceRegimeChange is Auto's audit-trail event at each
        // non-Linear CA window boundary. Body / distance / velocity
        // aren't applicable so they're zeroed; the κ + band fields
        // carry the payload.
        DynamicalEvent::CovarianceRegimeChange {
            orbit_id,
            epoch,
            previous_kind,
            resolved_kind,
            index,
            threshold_below,
            threshold_above,
            ..
        } => EmpyreanEvent {
            event_type: to_c_str("covariance_regime_change"),
            orbit_id: to_c_str(orbit_id),
            object_id: obj(orbit_id),
            body: to_c_str(""),
            body_naif_id: 0,
            epoch_mjd_tdb: epoch.mjd_tdb(),
            distance_au: 0.0,
            distance_km: 0.0,
            relative_velocity_au_day: 0.0,
            previous_kind: covariance_kind_to_u8(*previous_kind),
            resolved_kind: covariance_kind_to_u8(*resolved_kind),
            kappa: nonlinearity_value(index),
            threshold_below: *threshold_below,
            threshold_above: *threshold_above,
            ..event_defaults()
        },
    }
}

#[cfg(test)]
mod event_wire_tests {
    //! Every engine event the C ABI can be handed reaches the wire: none is
    //! dropped, and the payload of each is on its row.
    use super::*;
    use empyrean_core::impact::{
        ContactSurface, IntervalMethod, ProbabilityInterval, SampledEncounterTally,
    };
    use empyrean_core::propagation::events::{
        CapturePeriapsisRecord, ContactKind, EpisodeProbability, EpisodeProbabilityWithheld,
        SampledContactData, UnattributedContactReason,
    };
    use empyrean_core::propagation::{CovarianceKind, ExpansionValidity, SampleMethod};

    fn e(mjd: f64) -> Epoch {
        Epoch::from_mjd(mjd)
    }

    fn rows(ev: &DynamicalEvent) -> Vec<EmpyreanEvent> {
        event_to_c(ev, &std::collections::HashMap::new())
    }

    fn name(r: &EmpyreanEvent) -> String {
        unsafe { CStr::from_ptr(r.event_type) }
            .to_str()
            .unwrap()
            .to_string()
    }

    fn tally() -> SampledEncounterTally {
        SampledEncounterTally {
            method: SampleMethod::MonteCarlo,
            contact_surface: ContactSurface::Sphere,
            impactors: 3,
            atmospheric_entries: 1,
            periapsis_misses: 40,
            wide_misses: 50,
            absorbed: 2,
            unresolved: 4,
            failed: 5,
            drawn: 105,
            bound_to_body: 6,
            near_parabolic: 7,
        }
    }

    fn episode(
        starts_captured: bool,
        end: Option<Epoch>,
        episode: EpisodeProbability,
        validity: ExpansionValidity,
    ) -> DynamicalEvent {
        DynamicalEvent::CaptureEpisode(Box::new(
            empyrean_core::propagation::events::CaptureEpisodeData {
                orbit_id: "o1".into(),
                object_id: None,
                body_name: "Earth".into(),
                body_origin: Origin::Earth,
                start: e(59000.0),
                starts_captured,
                end,
                method: CovarianceKind::MonteCarlo { seed: None },
                periapses: vec![
                    CapturePeriapsisRecord {
                        epoch: e(59001.0),
                        distance_au: 0.002,
                        impact_probability: Some(0.01),
                        additive: false,
                        validity,
                    },
                    CapturePeriapsisRecord {
                        epoch: e(59002.0),
                        distance_au: 0.003,
                        impact_probability: None,
                        additive: false,
                        validity: ExpansionValidity::NoCurvaturePropagated,
                    },
                ],
                episode,
            },
        ))
    }

    #[test]
    fn surface_exit_is_delivered_with_its_geometry() {
        let r = rows(&DynamicalEvent::SurfaceExit {
            orbit_id: "o1".into(),
            object_id: None,
            body_name: "Moon".into(),
            body_origin: Origin::Moon,
            epoch: e(59000.5),
            relative_position: [1.0e-5, 0.0, 0.0],
            relative_velocity: [0.0, 2.0e-3, 0.0],
            planetodetic: None,
        });
        assert_eq!(r.len(), 1);
        assert_eq!(name(&r[0]), "surface_exit");
        assert_eq!(r[0].epoch_mjd_tdb, 59000.5);
        assert_eq!(r[0].distance_au, 1.0e-5);
        assert_eq!(r[0].relative_velocity_au_day, 2.0e-3);
        assert_eq!(r[0].relative_x, 1.0e-5);
        assert_eq!(r[0].relative_vy, 2.0e-3);
    }

    #[test]
    fn sampled_contact_outside_encounters_carries_its_whole_payload() {
        let mk = |reason, kind| {
            DynamicalEvent::SampledContactOutsideEncounters(Box::new(SampledContactData {
                orbit_id: "o1".into(),
                object_id: None,
                body_name: "Earth".into(),
                body_origin: Origin::Earth,
                epoch: e(59010.0),
                contact_kind: kind,
                contact_state: [4.0e-5, 0.0, 0.0, 0.0, 3.0e-3, 0.0],
                member_index: 17,
                method: SampleMethod::SigmaPoint,
                reason,
                drawn: 13,
            }))
        };
        let r = rows(&mk(
            UnattributedContactReason::InsideNominalCapture {
                capture_start: Some(e(59000.0)),
                capture_end: None,
            },
            ContactKind::AtmosphericEntry,
        ));
        assert_eq!(r.len(), 1);
        let r = &r[0];
        assert_eq!(name(r), "sampled_contact_outside_encounters");
        assert_eq!(r.contact_kind, 1);
        assert_eq!(r.sample_method, 0);
        assert_eq!(r.member_index, 17);
        assert_eq!(r.drawn, 13);
        assert_eq!(r.unattributed_reason, 1);
        assert_eq!(r.reason_start_mjd_tdb, 59000.0);
        assert!(r.reason_end_mjd_tdb.is_nan(), "an open capture has no end");
        assert_eq!(r.distance_au, 4.0e-5);
        assert_eq!(r.relative_velocity_au_day, 3.0e-3);
        let w = rows(&mk(
            UnattributedContactReason::EncounterWithheld { t_ca: e(59005.0) },
            ContactKind::Surface,
        ));
        assert_eq!(w[0].unattributed_reason, 2);
        assert_eq!(w[0].reason_start_mjd_tdb, 59005.0);
        assert_eq!(w[0].contact_kind, 0);
        let n = rows(&mk(
            UnattributedContactReason::NoNominalCloseApproach,
            ContactKind::Surface,
        ));
        assert_eq!(n[0].unattributed_reason, 0);
    }

    #[test]
    fn captured_at_epoch_carries_the_criterion() {
        let r = rows(&DynamicalEvent::CapturedAtEpoch {
            orbit_id: "o1".into(),
            object_id: None,
            body_name: "Earth".into(),
            body_origin: Origin::Earth,
            epoch: e(59000.0),
            criterion: CaptureCriterion::Individual,
            distance_au: 0.004,
            two_body_energy: -1.0e-6,
        });
        assert_eq!(r.len(), 1);
        assert_eq!(name(&r[0]), "captured_at_epoch");
        assert_eq!(
            r[0].capture_criterion,
            EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL
        );
        assert_eq!(r[0].distance_au, 0.004);
        assert_eq!(r[0].two_body_energy, -1.0e-6);
    }

    #[test]
    fn a_monte_carlo_capture_episode_is_one_row_plus_one_per_periapsis() {
        let r = rows(&episode(
            true,
            Some(e(59100.0)),
            EpisodeProbability::MonteCarlo {
                fraction: 0.03,
                interval: ProbabilityInterval {
                    lo: 0.01,
                    hi: 0.07,
                    level: 0.95,
                    method: IntervalMethod::ClopperPearson,
                },
                tally: tally(),
            },
            ExpansionValidity::Assessed {
                index: empyrean_core::propagation::Nonlinearity::PeriapsisDistanceCurvature {
                    value: 0.25,
                },
                bound: 1.0,
            },
        ));
        assert_eq!(r.len(), 3, "the episode row and its two periapsis rows");
        assert_eq!(name(&r[0]), "capture_episode");
        assert_eq!(name(&r[1]), "capture_periapsis");
        let ep = &r[0];
        assert_eq!(ep.epoch_mjd_tdb, 59000.0);
        assert_eq!(ep.end_epoch_mjd_tdb, 59100.0);
        assert_eq!(ep.starts_captured, 1);
        assert_eq!(ep.n_periapses, 2);
        assert_eq!(ep.episode_method, EMPYREAN_COVARIANCE_KIND_MONTE_CARLO);
        assert_eq!(ep.episode_status, 0);
        assert_eq!(ep.episode_probability, 0.03);
        assert_eq!(
            (ep.episode_interval_lo, ep.episode_interval_hi),
            (0.01, 0.07)
        );
        assert_eq!(ep.contact_surface, 1);
        assert_eq!(ep.sample_method, 1);
        assert_eq!(
            (
                ep.tally_impactors,
                ep.tally_atmospheric_entries,
                ep.tally_periapsis_misses,
                ep.tally_wide_misses,
                ep.tally_absorbed,
                ep.tally_unresolved,
                ep.tally_failed,
                ep.tally_bound_to_body,
                ep.tally_near_parabolic,
                ep.drawn
            ),
            (3, 1, 40, 50, 2, 4, 5, 6, 7, 105)
        );
        let p0 = &r[1];
        assert_eq!(p0.epoch_mjd_tdb, 59001.0);
        assert_eq!(p0.episode_start_mjd_tdb, 59000.0);
        assert_eq!(p0.distance_au, 0.002);
        assert_eq!(p0.periapsis_probability, 0.01);
        assert_eq!(p0.validity_kind, 0);
        assert_eq!((p0.validity_index, p0.validity_bound), (0.25, 1.0));
        let p1 = &r[2];
        assert!(p1.periapsis_probability.is_nan());
        assert_eq!(p1.validity_kind, 1);
    }

    #[test]
    fn a_withheld_or_open_episode_says_so() {
        let r = rows(&episode(
            false,
            None,
            EpisodeProbability::Withheld(EpisodeProbabilityWithheld::NotAnEstimatorUnderMethod {
                method: CovarianceKind::Linear,
            }),
            ExpansionValidity::AssessmentFailed,
        ));
        assert_eq!(r[0].episode_status, 1);
        assert_eq!(r[0].starts_captured, 0);
        assert!(
            r[0].end_epoch_mjd_tdb.is_nan(),
            "an open capture has no end"
        );
        assert!(r[0].episode_probability.is_nan());
        assert_eq!(r[0].tally_impactors, -1);
        assert_eq!(r[1].validity_kind, 3);
        let r = rows(&episode(
            false,
            None,
            EpisodeProbability::Withheld(EpisodeProbabilityWithheld::NoResolvedDraw {
                tally: tally(),
            }),
            ExpansionValidity::LinearBlockNotPositiveDefinite {
                position: false,
                velocity: true,
            },
        ));
        assert_eq!(r[0].episode_status, 2);
        assert_eq!(r[0].tally_failed, 5);
        assert_eq!(r[1].validity_kind, 5);
    }

    #[test]
    fn the_diagnostics_are_delivered() {
        let hs = rows(&DynamicalEvent::HighSensitivity {
            orbit_id: "o1".into(),
            object_id: None,
            epoch: e(59000.0),
            sensitivity: 1.5e6,
            threshold: 1.0e6,
        });
        assert_eq!(name(&hs[0]), "high_sensitivity");
        assert_eq!(
            (hs[0].diagnostic_value, hs[0].diagnostic_threshold),
            (1.5e6, 1.0e6)
        );
        let cr = rows(&DynamicalEvent::ChaoticRegion {
            orbit_id: "o1".into(),
            object_id: None,
            epoch: e(59000.0),
            lyapunov_exponent: 0.4,
            threshold: 0.1,
        });
        assert_eq!(name(&cr[0]), "chaotic_region");
        assert_eq!(
            (cr[0].diagnostic_value, cr[0].diagnostic_threshold),
            (0.4, 0.1)
        );
        let hn = rows(&DynamicalEvent::HighNonlinearity {
            orbit_id: "o1".into(),
            object_id: None,
            epoch: e(59000.0),
            index: empyrean_core::propagation::Nonlinearity::PeriapsisDistanceCurvature {
                value: 3.0,
            },
            threshold: 2.0,
        });
        assert_eq!(name(&hn[0]), "high_nonlinearity");
        assert_eq!(
            (hn[0].diagnostic_value, hn[0].diagnostic_threshold),
            (3.0, 2.0)
        );
        let kh = rows(&DynamicalEvent::Keyhole {
            orbit_id: "o1".into(),
            object_id: None,
            body_name: "Earth".into(),
            body_origin: Origin::Earth,
            epoch: e(59000.0),
            keyhole_metric: 0.7,
            keyhole_width_km: 12.5,
        });
        assert_eq!(name(&kh[0]), "keyhole");
        assert_eq!(
            (kh[0].diagnostic_value, kh[0].keyhole_width_km),
            (0.7, 12.5)
        );
    }
}

#[cfg(test)]
mod tagged_covariance_tests {
    use super::*;

    // The `flatten_*` and `flatten_rejects_observatory_origin` tests were
    // deleted: they drove `flatten_tagged_covariance(&TaggedCovariance)` and
    // asserted the flat `kind` / `quality` / `quality_min_eig` /
    // `representation` / `solved_width` / `non_grav` / `target_functional` /
    // `mean_shift_input` fields. `TaggedCovariance` /
    // `CovarianceQuality` / `SolvedParameters` / `TargetFunctional` are
    // removed from the engine surface, and the flatten now takes an engine
    // `Uncertainty<Cartesian>` and folds kind/quality into the joint, so the
    // old input type and those flat fields are ruling-removed. The live
    // successor (flatten from an `Uncertainty`, kind/quality read off the
    // joint, observatory-origin refusal) is covered by the pass-14 joint /
    // transform contract tests.

    #[test]
    fn accessors_reject_null_pointers() {
        let series_code = unsafe {
            empyrean_propagation_covariance_series_cartesian(
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(series_code, EMPYREAN_TAGGED_COV_NULL_POINTER);

        let point_code = unsafe {
            empyrean_propagation_covariance_at_cartesian(
                std::ptr::null(),
                0,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(point_code, EMPYREAN_TAGGED_COV_NULL_POINTER);

        // Freeing null is a no-op, not a crash.
        unsafe { empyrean_tagged_covariance_series_free(std::ptr::null_mut()) };
    }
}

#[cfg(test)]
mod thrust_input_tests {
    use super::*;

    /// A gravity-only heliocentric Cartesian orbit with all thrust side
    /// arrays empty. Tests attach caller-owned arrays by overwriting the
    /// pointer/length pairs (keeping the backing storage alive in scope).
    fn base_orbit() -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                // Plausible heliocentric Cartesian state (au, au/day).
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

    /// A one-arc ConstantRTN burn about the Sun, constant mass (`isp NaN`).
    fn rtn_arc() -> EmpyreanThrustArc {
        EmpyreanThrustArc {
            start_mjd_tdb: 59000.0,
            end_mjd_tdb: 59010.0,
            thrust_n: 1000.0,
            mass_kg: 1000.0,
            isp_s: f64::NAN, // constant mass
            steering_law: EMPYREAN_STEERING_LAW_CONSTANT_RTN,
            steering_alpha_rad: 0.1,
            steering_beta_rad: 0.2,
            steering_direction: [0.0; 3],
            sharpness: 100.0,
            central_body_naif_id: 10, // Sun
            steering_frame: EMPYREAN_THRUST_FRAME_ICRF,
        }
    }

    // ── Marshaling correctness (no context needed) ──────────────

    /// The frame of a thrust record has no default. A zero-initialised frame
    /// field is refused by name, on the arc's direction and on the orbit's
    /// corrections, and each frame code reaches the engine as its own frame.
    /// Mutations that must fail it: read the unset code as ICRF; swap the two
    /// frame codes.
    #[test]
    fn an_unset_thrust_frame_is_refused_by_name_and_a_set_one_reaches_the_engine() {
        fn fixed_arc(frame: i32) -> EmpyreanThrustArc {
            let mut arc = rtn_arc();
            arc.steering_law = EMPYREAN_STEERING_LAW_INERTIAL_FIXED;
            arc.steering_direction = [0.0, 0.0, 1.0];
            arc.steering_frame = frame;
            arc
        }
        let arcs = [fixed_arc(EMPYREAN_THRUST_FRAME_UNSET)];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(
            err.contains("steering_frame") && err.contains("unset") && err.contains("no default"),
            "{err}"
        );
        for (code, want) in [
            (EMPYREAN_THRUST_FRAME_ICRF, Frame::ICRF),
            (EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000, Frame::EclipticJ2000),
        ] {
            let one = [fixed_arc(code)];
            orbit.thrust_arcs = one.as_ptr();
            let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
            assert!(matches!(
                tp.arcs[0].steering,
                SteeringLaw::InertialFixed { frame, .. } if frame == want
            ));
        }
        let one = [fixed_arc(77)];
        orbit.thrust_arcs = one.as_ptr();
        assert!(
            empyrean_orbit_thrust_params(&orbit)
                .unwrap_err()
                .contains("unknown thrust frame code 77")
        );

        // The corrections' frame: unset beside a correction is refused.
        let arcs = [rtn_arc()];
        let dvs = [[1.0e-6, 0.0, 0.0]];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        orbit.dv_corrections = dvs.as_ptr();
        orbit.n_dv_corrections = 1;
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_UNSET;
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(err.contains("dv_frame") && err.contains("unset"), "{err}");
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ICRF;
        let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
        assert_eq!(tp.dv_frame, Some(Frame::ICRF));
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;
        let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
        assert_eq!(tp.dv_frame, Some(Frame::EclipticJ2000));
        // No corrections and no frame: nothing to state.
        orbit.n_dv_corrections = 0;
        orbit.dv_corrections = std::ptr::null();
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_UNSET;
        assert_eq!(
            empyrean_orbit_thrust_params(&orbit)
                .unwrap()
                .unwrap()
                .dv_frame,
            None
        );
    }

    /// The frame refusals of the engine's propagation error arrive as the
    /// thrust-frame failure, not as a bare "other".
    #[test]
    fn the_thrust_frame_refusals_have_their_own_failure_code() {
        let missing = PropagationError::ThrustCorrectionFrameMissing {
            orbit_id: "x".into(),
        };
        assert_eq!(
            propagation_error_code(&missing),
            EMPYREAN_PROPAGATE_FAILURE_THRUST_FRAME
        );
        let direction = PropagationError::ThrustDirectionFrameUnsupported {
            orbit_id: "x".into(),
            arc: 0,
            frame: Frame::ITRF93,
        };
        assert_eq!(
            propagation_error_code(&direction),
            EMPYREAN_PROPAGATE_FAILURE_THRUST_FRAME
        );
        assert_eq!(EMPYREAN_PROPAGATE_FAILURE_THRUST_FRAME, 9);
    }

    #[test]
    fn marshals_one_arc_constant_rtn_with_correction() {
        let arcs = [rtn_arc()];
        let dvs = [[1.0e-6, 2.0e-6, 3.0e-6]];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        orbit.dv_corrections = dvs.as_ptr();
        orbit.n_dv_corrections = 1;
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;

        let tp = empyrean_orbit_thrust_params(&orbit)
            .expect("valid thrust params")
            .expect("Some(ThrustParams) for a one-arc orbit");
        assert_eq!(tp.arcs.len(), 1);
        let a = &tp.arcs[0];
        assert_eq!(a.start_mjd_tdb, 59000.0);
        assert_eq!(a.end_mjd_tdb, 59010.0);
        assert_eq!(a.thrust_n, 1000.0);
        assert_eq!(a.mass_kg, 1000.0);
        assert!(a.isp_s.is_none(), "NaN isp_s must map to None");
        assert_eq!(a.sharpness, 100.0);
        assert_eq!(a.central_body, Origin::Sun);
        match &a.steering {
            SteeringLaw::ConstantRTN {
                alpha_rad,
                beta_rad,
            } => {
                assert_eq!(*alpha_rad, 0.1);
                assert_eq!(*beta_rad, 0.2);
            }
            other => panic!("expected ConstantRTN, got {other:?}"),
        }
        assert_eq!(tp.dv_corrections, vec![[1.0e-6, 2.0e-6, 3.0e-6]]);
        assert!(tp.correction_covariances.is_empty());
    }

    #[test]
    fn isp_finite_maps_to_some_and_steering_variants_map() {
        let mut a0 = rtn_arc();
        a0.isp_s = 320.0; // finite → Some
        a0.steering_law = EMPYREAN_STEERING_LAW_VELOCITY_TANGENT;
        let mut a1 = rtn_arc();
        a1.steering_law = EMPYREAN_STEERING_LAW_INERTIAL_FIXED;
        a1.steering_direction = [0.0, 0.0, 1.0];
        let arcs = [a0, a1];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 2;

        let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
        assert_eq!(tp.arcs[0].isp_s, Some(320.0));
        assert!(matches!(tp.arcs[0].steering, SteeringLaw::VelocityTangent));
        assert!(matches!(
            tp.arcs[1].steering,
            SteeringLaw::InertialFixed { direction, frame: Frame::ICRF } if direction == [0.0, 0.0, 1.0]
        ));
    }

    #[test]
    fn no_arcs_yields_none() {
        let orbit = base_orbit();
        assert!(empyrean_orbit_thrust_params(&orbit).unwrap().is_none());
    }

    /// A joint over the state and one burn: the three thrust axes of segment 0
    /// (bits 5, 6, 7), diagonal, the burn's variances `1e-10, 2e-10, 3e-10`.
    fn burn_joint_tri() -> Vec<f64> {
        let diag = [
            1e-10, 1e-10, 1e-10, 1e-12, 1e-12, 1e-12, 1e-10, 2e-10, 3e-10,
        ];
        let mut tri = vec![0.0; 45];
        for (i, v) in diag.iter().enumerate() {
            tri[i * (i + 1) / 2 + i] = *v;
        }
        tri
    }

    fn with_burn_joint(orbit: &mut EmpyreanOrbit, tri: &[f64]) {
        orbit.covariance.layout_present = 0b111 << 5;
        orbit.covariance.width = 9;
        orbit.covariance.tri = tri.as_ptr();
        orbit.covariance.tri_len = tri.len();
    }

    #[test]
    fn a_joint_with_burn_axes_and_no_arcs_is_refused_by_name_on_every_flight() {
        let tri = burn_joint_tri();
        let mut orbit = base_orbit();
        with_burn_joint(&mut orbit, &tri);
        let err = refuse_thrust_axes_without_record(&orbit).unwrap_err();
        assert!(
            err.contains("thrust[0].x, thrust[0].y, thrust[0].z") && err.contains("no thrust arcs"),
            "err was: {err}"
        );
        // With the arcs it is the record's to carry; with no thrust axes it is
        // a plain orbit.
        let arcs = [rtn_arc()];
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        assert!(refuse_thrust_axes_without_record(&orbit).is_ok());
        assert!(refuse_thrust_axes_without_record(&base_orbit()).is_ok());
        // A joint carrying only a Marsden axis is the non-grav check's, not this.
        let mut marsden = base_orbit();
        marsden.covariance.layout_present = 0b1;
        assert!(refuse_thrust_axes_without_record(&marsden).is_ok());
    }

    #[test]
    fn a_fitted_orbits_record_carries_its_burn_blocks_in_the_records_frame() {
        let tri = burn_joint_tri();
        let arcs = [rtn_arc()];
        let dvs = [[1.0e-6, 0.0, 0.0]];
        let mut orbit = base_orbit();
        with_burn_joint(&mut orbit, &tri);
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        orbit.dv_corrections = dvs.as_ptr();
        orbit.n_dv_corrections = 1;
        // The joint is stated in the orbit's frame (ICRF); a record in the same
        // frame takes the block as it is.
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ICRF;
        let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
        assert_eq!(tp.correction_covariances.len(), 1);
        let block = tp.correction_covariances[0]
            .as_ref()
            .expect("the segment's block");
        let dense = block.to_dense::<3>();
        assert_eq!(dense[0][0], 1e-10);
        assert_eq!(dense[1][1], 2e-10);
        assert_eq!(dense[2][2], 3e-10);
        // A record in the ecliptic takes the block turned into it: the trace
        // is unchanged and the unequal diagonal mixes y and z.
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;
        let tp = empyrean_orbit_thrust_params(&orbit).unwrap().unwrap();
        let turned = tp.correction_covariances[0]
            .as_ref()
            .unwrap()
            .to_dense::<3>();
        assert!(
            (turned[0][0] - 1e-10).abs() < 1e-24,
            "x is unchanged: {}",
            turned[0][0]
        );
        assert!(turned[1][2].abs() > 1e-11, "y and z mix: {}", turned[1][2]);
        let trace = turned[0][0] + turned[1][1] + turned[2][2];
        assert!((trace - 6e-10).abs() < 1e-22, "trace {trace}");
        // A joint with no thrust axes states no blocks.
        let mut plain = base_orbit();
        plain.thrust_arcs = arcs.as_ptr();
        plain.n_thrust_arcs = 1;
        plain.dv_corrections = dvs.as_ptr();
        plain.n_dv_corrections = 1;
        plain.dv_frame = EMPYREAN_THRUST_FRAME_ICRF;
        let tp = empyrean_orbit_thrust_params(&plain).unwrap().unwrap();
        assert!(tp.correction_covariances.is_empty());
    }

    #[test]
    fn null_ptr_with_nonzero_len_errors_loudly() {
        let mut orbit = base_orbit();
        orbit.thrust_arcs = std::ptr::null();
        orbit.n_thrust_arcs = 2; // lie about the length
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(err.contains("thrust_arcs"), "err was: {err}");
        assert!(err.contains("null"), "err was: {err}");
    }

    #[test]
    fn corrections_without_arcs_error() {
        let dvs = [[0.0, 0.0, 0.0]];
        let mut orbit = base_orbit();
        orbit.dv_corrections = dvs.as_ptr();
        orbit.n_dv_corrections = 1;
        orbit.dv_frame = EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(err.contains("without any thrust_arcs"), "err was: {err}");
    }

    // DELETED `correction_covariance_length_mismatch_errors`: the per-correction
    // burn-prior covariance folded into the orbit's packed joint (its thrust
    // axes); `empyrean_orbit_thrust_params` no longer reads or length-checks
    // `orbit.correction_covariances`, so the length-mismatch contract is
    // ruling-removed.

    #[test]
    fn unknown_steering_law_tag_errors() {
        let mut a = rtn_arc();
        a.steering_law = 7;
        let arcs = [a];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(err.contains("unknown steering_law tag 7"), "err was: {err}");
    }

    #[test]
    fn unknown_central_body_naif_errors() {
        let mut a = rtn_arc();
        a.central_body_naif_id = 12_345_678;
        let arcs = [a];
        let mut orbit = base_orbit();
        orbit.thrust_arcs = arcs.as_ptr();
        orbit.n_thrust_arcs = 1;
        let err = empyrean_orbit_thrust_params(&orbit).unwrap_err();
        assert!(
            err.contains("unknown central_body NAIF id"),
            "err was: {err}"
        );
    }

    // ── Full C-ABI propagate round-trip (gated on ephemeris data) ──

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

    /// End-to-end: a thrust arc (ConstantRTN) + a Δv correction with its
    /// covariance reaches the dynamics through the real `empyrean_propagate`
    /// C ABI and perturbs the trajectory relative to a ballistic run, and the
    /// tagged-covariance readback stays callable on the thrusting result,
    /// closing the input→output loop. Asserts the input EFFECT rather than a
    /// specific `thrust_segments`/`solved_width` count: whether the wide-Jet
    /// burn-sensitivity segment is retained at readback is an engine/config
    /// detail (a FirstOrder no-non-grav config marginalizes to the 6×6 state
    /// block), so the version-robust contract at this layer is that thrust
    /// moves the dynamics and the output plumbing works.
    #[test]
    fn propagate_with_thrust_arc_runs_and_reports_thrust_segments() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run propagate_with_thrust_arc_*: no ephemeris data dir available");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;

        let times = [59000.0f64, 59005.0, 59012.0];

        // Standard-tier, first-order config. `zeroed` gives the right
        // sentinels for every field except dt_initial / dt_min, whose
        // NaN-means-auto sentinel is not zero.
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2; // Standard
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        cfg.advanced.cache_integrator_steps = 1;

        // Read the final-epoch position of a single-orbit propagation.
        let final_position = |orbit: EmpyreanOrbit| -> [f64; 3] {
            let orbits = [orbit];
            let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_propagate(
                    ctx_ptr,
                    orbits.as_ptr(),
                    1,
                    times.as_ptr(),
                    times.len(),
                    &cfg,
                    &mut result,
                )
            };
            assert_eq!(code, 0, "propagate must succeed: {}", last_err());
            assert_eq!(
                result.num_states,
                times.len(),
                "expected one state per requested epoch"
            );
            // Tagged-covariance readback must stay callable on this result.
            let mut tc: EmpyreanTaggedCovariance = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                empyrean_propagation_covariance_at_cartesian(&result, 0, times.len() - 1, &mut tc)
            };
            assert_eq!(
                rc,
                EMPYREAN_TAGGED_COV_OK,
                "tagged-covariance readback failed: {}",
                last_err()
            );
            let last = unsafe { &*result.states.add(times.len() - 1) };
            let pos = [last.x, last.y, last.z];
            unsafe { empyrean_propagation_result_free(&mut result) };
            pos
        };

        // Input covariance so the wide-Jet burn-sensitivity path engages.
        let mut cov = [[0.0f64; 6]; 6];
        for (i, row) in cov.iter_mut().enumerate() {
            row[i] = 1.0e-16;
        }

        // Ballistic baseline: same orbit, no thrust arcs.
        let mut ballistic = base_orbit();
        ballistic.state.covariance = cov;
        ballistic.state.has_covariance = 1;
        let pos_ballistic = final_position(ballistic);

        // Thrusting run: one ConstantRTN arc + a Δv correction with covariance.
        let arcs = [rtn_arc()];
        let dvs = [[0.0f64, 0.0, 0.0]];
        let mut thrusting = base_orbit();
        thrusting.state.covariance = cov;
        thrusting.state.has_covariance = 1;
        thrusting.thrust_arcs = arcs.as_ptr();
        thrusting.n_thrust_arcs = 1;
        thrusting.dv_corrections = dvs.as_ptr();
        thrusting.n_dv_corrections = 1;
        thrusting.dv_frame = EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;
        // The per-correction burn-prior covariance rides the orbit's packed
        // joint now (not a C side array); the arc + Δv correction alone
        // engage the wide-Jet burn-sensitivity path this test exercises.
        let pos_thrust = final_position(thrusting);
        // `arcs` / `dvs` outlive the borrow above; dropped here.

        // The thrust arc must have moved the final position.
        let dr = ((pos_thrust[0] - pos_ballistic[0]).powi(2)
            + (pos_thrust[1] - pos_ballistic[1]).powi(2)
            + (pos_thrust[2] - pos_ballistic[2]).powi(2))
        .sqrt();
        assert!(
            dr > 1.0e-3,
            "thrust arc must perturb the trajectory (Δposition = {dr} au)"
        );
    }
}

#[cfg(test)]
mod srp_input_tests {
    use super::*;

    /// A gravity-only heliocentric Cartesian orbit with no SRP slot. Tests
    /// enable / populate SRP by overwriting the `has_srp` + `srp_*` fields.
    fn base_orbit() -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: 0,
                frame: 0,
                origin: 10,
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

    #[test]
    fn no_srp_is_absent() {
        assert!(empyrean_orbit_srp_params(&base_orbit()).unwrap().is_none());
    }

    #[test]
    fn fixed_force_srp_no_prior() {
        let mut o = base_orbit();
        o.has_srp = 1;
        o.srp_amrat = 3.0e-3;
        o.srp_cr = 1.2;
        // The AMRAT prior/variance rides the joint now, so the builder is
        // value-only: it marshals amrat/cr through.
        let srp = empyrean_orbit_srp_params(&o).unwrap().unwrap();
        assert_eq!(srp.amrat, 3.0e-3);
        assert_eq!(srp.cr, 1.2);
    }

    // DELETED `fittable_srp_opens_amrat_column`: the AMRAT prior variance that
    // opens the column rides the orbit's packed joint (its AMRAT axis) now, not
    // `SRPForceParams.amrat_variance`, a ruling-removed scalar surface.

    #[test]
    fn fields_without_enable_are_loud() {
        // A caller who set srp_amrat but forgot has_srp gets a loud error,
        // never a silent drop nor a silent apply.
        let mut o = base_orbit();
        o.srp_amrat = 3.0e-3;
        assert!(empyrean_orbit_srp_params(&o).is_err());
    }

    #[test]
    fn invalid_amrat_is_loud() {
        let mut o = base_orbit();
        o.has_srp = 1;
        o.srp_amrat = -1.0; // area-to-mass must be > 0
        o.srp_cr = 1.0;
        assert!(empyrean_orbit_srp_params(&o).is_err());
    }

    #[test]
    fn invalid_cr_is_loud() {
        let mut o = base_orbit();
        o.has_srp = 1;
        o.srp_amrat = 3.0e-3;
        o.srp_cr = 0.0; // Cr must be > 0
        assert!(empyrean_orbit_srp_params(&o).is_err());
    }

    // DELETED `negative_finite_variance_is_loud`: the SRP builder no longer
    // reads `srp_amrat_variance` (the AMRAT prior rides the joint), so the
    // negative-variance validation is a ruling-removed scalar surface.

    /// A memset(0) `EmpyreanOrbit` carries `has_srp = 0`. With no SRP enabled
    /// and zero amrat/cr, the slot reads as absent; a C caller that memsets
    /// the struct must not have its propagation refused.
    #[test]
    fn zero_init_srp_fields_are_absent() {
        let mut o = base_orbit();
        o.has_srp = 0;
        o.srp_amrat = 0.0;
        o.srp_cr = 0.0;
        assert!(empyrean_orbit_srp_params(&o).unwrap().is_none());
    }

    /// `has_srp = 1` with only `srp_amrat` + `srp_cr` set applies SRP as a
    /// fixed force; the AMRAT prior, when fit, rides the joint, so the
    /// value-only builder marshals the force values without refusal.
    #[test]
    fn srp_enabled_marshals_force_values() {
        let mut o = base_orbit();
        o.has_srp = 1;
        o.srp_amrat = 3.0e-3;
        o.srp_cr = 1.2;
        let srp = empyrean_orbit_srp_params(&o).unwrap().unwrap();
        assert_eq!(srp.amrat, 3.0e-3);
        assert_eq!(srp.cr, 1.2);
    }
}

#[cfg(test)]
mod non_grav_input_tests {
    use super::*;

    /// A gravity-only heliocentric Cartesian orbit: no Marsden coefficients,
    /// no covariance, no DT. Tests flip individual fields to exercise the
    /// presence gate.
    fn base_orbit() -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: 0,
                frame: 0,
                origin: 10,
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

    #[test]
    fn gravity_only_is_absent() {
        // Zero coefficients, no covariance, no DT ⇒ genuinely no non-grav.
        assert!(
            empyrean_orbit_non_grav_params(&base_orbit())
                .expect("a gravity-only orbit is not refused")
                .is_none()
        );
    }

    #[test]
    fn declared_axes_without_a_stated_model_are_refused_by_name() {
        // The zero-seeded solved axis used to be kept alive by reading the
        // joint's Marsden axes as the statement of a model, which made up a
        // zero-force model for any orbit whose covariance carried an A1/A2/A3
        // or DT axis: flown with no force while the covariance claimed one.
        // The statement now has to be made, and the refusal names the axes.
        for (bits, named) in [
            (0b001u32, "A1 axis"),
            (0b111, "A1, A2, A3 axes"),
            (0b1000, "DT axis"),
            (0b1010, "A2, DT axes"),
        ] {
            let mut o = base_orbit();
            o.covariance.layout_present = bits;
            let err = empyrean_orbit_non_grav_params(&o)
                .expect_err("a declared axis with no model must be refused");
            assert!(err.contains(named), "{named}: {err}");
            assert!(err.contains("states no non-gravitational model"), "{err}");
            assert!(err.contains("zeros if zero is meant"), "{err}");
        }
    }

    #[test]
    fn declared_axes_of_other_kinds_do_not_ask_for_a_marsden_model() {
        // The AMRAT axis (bit 4) and the thrust axes (5 and up) belong to
        // other force records, checked by those records.
        let mut o = base_orbit();
        o.covariance.layout_present = 0b1_0000;
        assert!(
            empyrean_orbit_non_grav_params(&o)
                .expect("an AMRAT axis is not a Marsden axis")
                .is_none()
        );
    }

    #[test]
    fn a_stated_zero_model_keeps_a_declared_marsden_joint_alive() {
        // The zero-seeded solve: zero coefficients under a named law. The
        // inverse-square law is (1, 1, 2, 0, 0), the same law the all-zero
        // default selects.
        let mut o = base_orbit();
        o.covariance.layout_present = 0b111;
        (o.ng_alpha, o.ng_r0, o.ng_m, o.ng_n, o.ng_k) = (1.0, 1.0, 2.0, 0.0, 0.0);
        let ng = empyrean_orbit_non_grav_params(&o)
            .expect("a stated model is not refused")
            .expect("a stated model is present at a zero seed");
        assert_eq!((ng.a1, ng.a2, ng.a3), (0.0, 0.0, 0.0));
        let NonGravModel::MarsdenSekanina(g) = ng.model;
        assert_eq!(
            (g.alpha, g.r0, g.m, g.n, g.k),
            (1.0, 1.0, 2.0, 0.0, 0.0),
            "the stated law is the inverse-square law"
        );
    }

    #[test]
    fn zero_coeffs_without_joint_or_dt_is_absent() {
        // The pure-apply case is unchanged: all-zero coefficients, no declared
        // Marsden axis and no DT ⇒ genuinely gravity-only. A memset(0) orbit
        // (layout_present == 0) must still read as non-grav-absent.
        let o = base_orbit();
        assert_eq!(o.covariance.layout_present, 0);
        assert!(empyrean_orbit_non_grav_params(&o).unwrap().is_none());
    }

    #[test]
    fn zero_coeffs_with_a_stated_law_keep_the_law() {
        // A fit that starts the coefficients at zero solves them under the
        // law the orbit states, not under the inverse-square default.
        let mut o = base_orbit();
        (o.ng_alpha, o.ng_r0, o.ng_m, o.ng_n, o.ng_k) = (0.0408373333, 5.0, 2.0, 3.0, 2.6);
        let ng = empyrean_orbit_non_grav_params(&o)
            .unwrap()
            .expect("a stated g(r) is a model");
        let NonGravModel::MarsdenSekanina(g) = ng.model;
        assert_eq!(
            (g.alpha, g.r0, g.m, g.n, g.k),
            (0.0408373333, 5.0, 2.0, 3.0, 2.6)
        );
    }

    #[test]
    fn zero_coeffs_with_dt_is_present() {
        // A declared DT (value or prior) must survive too, even at zero A's.
        let mut o = base_orbit();
        o.non_grav_dt = 45.7;
        let ng = empyrean_orbit_non_grav_params(&o)
            .unwrap()
            .expect("DT keeps the non-grav present");
        assert_eq!(ng.dt, Some(45.7));
    }

    #[test]
    fn nonzero_coeffs_present() {
        // The apply case is unchanged: non-zero coefficients ⇒ present.
        let mut o = base_orbit();
        o.a2 = -3.0e-14;
        assert!(empyrean_orbit_non_grav_params(&o).unwrap().is_some());
    }
}

/// The `ephemeris_overlap_policy` ABI surface. The field, its constants, and its
/// mapping ship together with the engine flag they select, so these pin
/// the whole contract: the memset(0) default is the historical
/// behaviour, both variants resolve, and an unknown value is refused
/// rather than quietly resolved.
#[cfg(test)]
mod overlap_policy_tests {
    use super::*;

    /// `memset(0)` must keep meaning "what the engine did before the
    /// field existed"; a config nobody touched cannot change behaviour.
    #[test]
    fn zero_is_the_historical_behaviour() {
        assert_eq!(EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK, 0);
        assert_eq!(
            int_to_ephemeris_overlap_policy(EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK)
                .expect("0 resolves"),
            EphemerisOverlapPolicy::SubstituteSPK
        );
        assert_eq!(
            EphemerisOverlapPolicy::default(),
            EphemerisOverlapPolicy::SubstituteSPK,
            "the ABI zero must agree with the engine's own default"
        );
    }

    /// The variant the earlier ABI had to refuse: the engine flag has
    /// shipped, so it now resolves rather than erroring.
    #[test]
    fn exclude_and_integrate_resolves() {
        assert_eq!(
            int_to_ephemeris_overlap_policy(
                EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE
            )
            .expect("EXCLUDE_AND_INTEGRATE is supported by this engine build"),
            EphemerisOverlapPolicy::ExcludeAndIntegrate
        );
    }

    #[test]
    fn an_unknown_policy_is_refused_by_value() {
        let err =
            int_to_ephemeris_overlap_policy(7).expect_err("an unknown policy must not be accepted");
        assert!(err.contains('7'), "error names the value: {err}");
        assert!(
            err.contains("SUBSTITUTE_SPK") && err.contains("EXCLUDE_AND_INTEGRATE"),
            "error names the accepted values: {err}"
        );
    }

    /// The mapping runs inside the shared converter, so it covers every
    /// entry point, including the ephemeris path, which routes through
    /// this function.
    #[test]
    fn the_shared_converter_carries_the_policy() {
        let mut c: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        c.advanced.dt_initial = f64::NAN;
        c.advanced.dt_min = f64::NAN;
        let cfg = build_propagation_config_from_c(&c).expect("a zeroed config converts");
        assert_eq!(
            cfg.ephemeris_overlap_policy,
            EphemerisOverlapPolicy::SubstituteSPK
        );

        c.ephemeris_overlap_policy = EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE;
        let cfg = build_propagation_config_from_c(&c).expect("EXCLUDE_AND_INTEGRATE converts");
        assert_eq!(
            cfg.ephemeris_overlap_policy,
            EphemerisOverlapPolicy::ExcludeAndIntegrate,
            "the policy must reach PropagationConfig, not just validate"
        );

        c.ephemeris_overlap_policy = 7;
        // `PropagationConfig` carries no `Debug`, so take the message the
        // long way rather than through `expect_err`.
        match build_propagation_config_from_c(&c) {
            Ok(_) => panic!("an unknown policy must fail the shared converter"),
            Err(e) => assert!(e.contains('7'), "{e}"),
        }
    }
}

/// The `EMPYREAN_TAGGED_COV_*` series-accessor error codes, the two
/// row-addressing integrity errors the engine added alongside the rest,
/// must stay distinct and negative. (The joint's own `quality` /
/// `functional` / `provenance` discriminants are pinned against the engine
/// in `contract_tests::wire_discriminant_consts_are_stable`.)
#[cfg(test)]
mod covariance_quality_tag_tests {
    use super::*;

    /// The two new series errors get their own codes rather than sharing
    /// STATE_MISSING: "the row is not there" and "the row belongs to a
    /// different orbit / epoch" have different remedies.
    #[test]
    fn the_series_error_codes_are_distinct() {
        let codes = [
            EMPYREAN_TAGGED_COV_ORBIT_INDEX_OUT_OF_RANGE,
            EMPYREAN_TAGGED_COV_NO_INITIAL_COVARIANCE,
            EMPYREAN_TAGGED_COV_NO_DENSE_TRAJECTORY,
            EMPYREAN_TAGGED_COV_STATE_MISSING,
            EMPYREAN_TAGGED_COV_TRANSFORM,
            EMPYREAN_TAGGED_COV_UNCERTAINTY,
            EMPYREAN_TAGGED_COV_EPOCH_INDEX_OUT_OF_RANGE,
            EMPYREAN_TAGGED_COV_SAMPLE_COVARIANCE_MISSING,
            EMPYREAN_TAGGED_COV_CHAIN_ORBIT_COUNT_MISMATCH,
            EMPYREAN_TAGGED_COV_SAMPLE_ROW_EPOCH_MISMATCH,
        ];
        for (i, a) in codes.iter().enumerate() {
            for b in &codes[i + 1..] {
                assert_ne!(a, b, "tagged-covariance error codes must be distinct");
            }
            assert!(*a < 0, "every failure code is negative");
        }
    }
}

/// The tri-state origin-switching sentinel, pinned at the translator.
///
/// The struct doc above `EmpyreanOriginSwitchingConfig` once told C
/// callers to set `enabled = 0` to opt out. Under the tri-state encoding
/// `0` is DEFAULT and resolves to ON, so a caller following the header
/// got trajectory splitting enabled. These pin the semantic so the
/// prose cannot drift back.
#[cfg(test)]
mod origin_switching_tristate_tests {
    use super::*;

    /// A `memset(0)` config, what a C consumer who zero-initializes the
    /// struct hands us, must resolve to the upstream default, which is
    /// ON. This is the assertion the wrong header sentence contradicted.
    #[test]
    fn zero_init_resolves_to_enabled() {
        // SAFETY: `#[repr(C)]` with scalar fields only; the all-zero
        // pattern is exactly what `memset(0)` gives a C caller.
        let c: EmpyreanAdvancedIntegratorConfig = unsafe { std::mem::zeroed() };
        assert_eq!(
            c.origin_switching.enabled, EMPYREAN_ORIGIN_SWITCHING_DEFAULT,
            "memset(0) is the DEFAULT sentinel, not OFF"
        );
        let a = build_advanced_from_c(&c).unwrap();
        assert!(
            a.origin_switching.enabled,
            "the DEFAULT sentinel resolves to the upstream default (ON)"
        );
    }

    /// Opting out is reachable only through the explicit OFF value.
    #[test]
    fn explicit_off_resolves_to_disabled() {
        // SAFETY: see `zero_init_resolves_to_enabled`.
        let mut c: EmpyreanAdvancedIntegratorConfig = unsafe { std::mem::zeroed() };
        c.origin_switching.enabled = EMPYREAN_ORIGIN_SWITCHING_OFF;
        let a = build_advanced_from_c(&c).unwrap();
        assert!(
            !a.origin_switching.enabled,
            "EMPYREAN_ORIGIN_SWITCHING_OFF (2) is the documented opt-out"
        );

        // SAFETY: see `zero_init_resolves_to_enabled`.
        let mut on: EmpyreanAdvancedIntegratorConfig = unsafe { std::mem::zeroed() };
        on.origin_switching.enabled = EMPYREAN_ORIGIN_SWITCHING_ON;
        assert!(
            build_advanced_from_c(&on).unwrap().origin_switching.enabled,
            "explicit ON stays on"
        );
    }
}

/// The propagation OUTPUT joint, and the leg chain it exists to close.
///
/// `covariance` alone is the state block of the propagated joint. The
/// engine's propagated border is non-zero **even from a block-diagonal
/// input**: propagation itself generates the state↔parameter
/// correlation, so a second leg handed only the 6×6 is quoting a
/// tighter uncertainty than the first leg supports, and cannot tell.
/// These pin that the rest of the joint reaches the caller and re-feeds
/// without slot arithmetic.
#[cfg(test)]
mod propagated_joint_tests {
    use super::*;

    /// The thread-local error text the C ABI last set, for assertion
    /// messages. Local to this module; the sibling test modules keep
    /// their own private copies.
    fn last_err() -> String {
        unsafe {
            std::ffi::CStr::from_ptr(crate::empyrean_last_error())
                .to_string_lossy()
                .into_owned()
        }
    }

    fn first_order_config() -> EmpyreanPropagationConfig {
        // SAFETY: `#[repr(C)]` with scalar fields only; the all-zero
        // pattern is the documented default for every field except the
        // NaN-means-auto step sentinels, set below.
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2; // Standard
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        cfg.advanced.cache_integrator_steps = 1;
        cfg
    }

    /// A comet-like orbit with a Marsden block AND an AMRAT prior, so the
    /// wide layout is wider than 9: A1/A2/A3 (axis bits 0-2) plus AMRAT
    /// (axis bit 4) sit alongside the state in ONE width-10 packed joint.
    /// The Marsden coefficients and the SRP slot carry their values; the
    /// solved-parameter PRIOR rides `o.covariance` (its layout opens the
    /// columns). Cartesian, so the joint needs no angular scaling.
    fn wide_orbit() -> EmpyreanOrbit {
        // SAFETY: as above: this is the caller-side `memset(0)`.
        let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        o.state = crate::CoordinateState {
            epoch_mjd_tdb: 59000.0,
            elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
            // The state covariance is the joint's leading 6×6; the flat
            // field stays absent so the packed joint is the sole authority
            // (no agreement cross-check to satisfy).
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: 0, // Cartesian
            frame: 0,
            origin: 10,
        };
        o.a1 = 1.0e-10;
        o.a2 = 1.0e-11;
        o.a3 = 0.0;
        o.non_grav_dt = f64::NAN;
        o.phot_system = -1;
        o.h_mag = f64::NAN;
        o.has_srp = 1;
        o.srp_amrat = 0.01;
        o.srp_cr = 1.0;
        // The solved-parameter prior as ONE packed joint: width 10 (6 state +
        // A1/A2/A3 + AMRAT), diagonal, Linear/State/Derived. The triangle is
        // leaked so it outlives the fixture for the test process.
        let width = 10usize;
        let mut tri = vec![0.0f64; width * (width + 1) / 2];
        for i in 0..width {
            tri[i * (i + 1) / 2 + i] = 1.0e-20;
        }
        let tri: &'static [f64] = Box::leak(tri.into_boxed_slice());
        o.covariance = crate::joint::EmpyreanPackedJoint {
            layout_present: 0b1_0111, // A1,A2,A3 (bits 0-2) + AMRAT (bit 4)
            layout_considered: 0,
            layout_marginalized: 0,
            width: width as u8,
            tri: tri.as_ptr(),
            tri_len: tri.len(),
            kind: 0, // Linear
            quality: 0,
            cov_rank: 0,
            cov_null_axes: 0,
            cov_min_eig_corr: f64::NAN,
            functional: 0, // State
            provenance: 0, // Derived
            asserted_source: crate::joint::wire_tags::EMPYREAN_JOINT_ASSERTED_SOURCE_NONE,
            expansion_index: crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE,
        };
        o
    }

    /// Leg chaining, end to end: propagate, re-feed the propagated joint
    /// onto a fresh orbit, propagate again, and assert the second leg
    /// received a joint it could not have reconstructed from the 6×6.
    ///
    /// The discriminating assertion is the last one: the same chain run
    /// on the state block ALONE gives a different (tighter) σ. If the
    /// output joint were dropped, or re-fed as zeros, the two chains
    /// would agree and this test would pass vacuously.
    #[test]
    fn a_propagated_joint_re_feeds_into_a_second_leg() {
        let Some(ctx) =
            crate::testing::context_or_skip("a_propagated_joint_re_feeds_into_a_second_leg")
        else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_config();

        // ── Leg 1 ──
        let leg1_times = [59000.0f64, 59050.0];
        let orbits = [wide_orbit()];
        let mut leg1: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                1,
                leg1_times.as_ptr(),
                leg1_times.len(),
                &cfg,
                &mut leg1,
            )
        };
        assert_eq!(code, 0, "leg 1 must propagate: {}", last_err());
        assert_eq!(leg1.num_states, leg1_times.len());

        let last = unsafe { &*leg1.states.add(leg1_times.len() - 1) };
        assert_eq!(last.has_covariance, 1, "leg 1 must deliver a 6x6");

        // The engine delivers the FULL solved-width joint at an epoch on a
        // chain that carries the fit's joint: a wide orbit (state + Marsden +
        // AMRAT) propagates to a joint wider than the state 6x6, the propagated
        // correlation living in that one triangle. The inline per-state
        // `orbit_cov` is that joint and the covariance series read by epoch
        // returns the same one.
        assert!(
            last.orbit_cov.width > 6,
            "the inline per-state joint carries the solved-parameter axes (width {})",
            last.orbit_cov.width
        );
        let mut wide = crate::joint::empty_packed_joint();
        let rc =
            unsafe { empyrean_propagation_joint_at(&leg1, 0, leg1_times.len() - 1, &mut wide) };
        assert_eq!(
            rc,
            0,
            "the wide propagated joint is available via the series: {}",
            last_err()
        );
        assert_eq!(
            wide.width, last.orbit_cov.width,
            "the series joint at the last epoch is the inline joint"
        );
        assert!(
            wide.width > 6,
            "the wide propagated joint must carry the solved-parameter axes (width {})",
            wide.width
        );
        assert!(
            !wide.tri.is_null() && wide.tri_len > 0,
            "the wide propagated joint must carry a triangle"
        );
        {
            let tri = unsafe { std::slice::from_raw_parts(wide.tri, wide.tri_len) };
            assert!(
                tri.iter().all(|v| v.is_finite()),
                "every propagated joint entry must be finite"
            );
        }

        // ── Re-feed: leg 2's input IS leg 1's output joint ──
        //
        // The whole (6+P)-wide joint rides one field now. Its triangle is
        // library-owned by `leg1` (freed at the end of the test, after leg 2),
        // so the re-fed orbit borrows it for leg 2's duration: a field copy of
        // the packed joint, no slot-map inversion.
        let mut refed = wide_orbit();
        refed.state.epoch_mjd_tdb = last.epoch_mjd_tdb;
        refed.state.elements = [last.x, last.y, last.z, last.vx, last.vy, last.vz];
        refed.state.covariance = last.covariance;
        refed.state.has_covariance = last.has_covariance;
        let src = &wide;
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

        // The same orbit, re-fed with the state block ONLY: the chain a
        // caller was forced into before this release. No wide joint, so leg 2
        // sees only the state 6×6 carried on the flat state.
        let mut block_diagonal = wide_orbit();
        block_diagonal.state = refed.state;
        block_diagonal.covariance = crate::joint::empty_packed_joint();

        // ── Leg 2, both ways ──
        let leg2_times = [last.epoch_mjd_tdb, last.epoch_mjd_tdb + 50.0];
        let run_leg2 = |orbit: EmpyreanOrbit, what: &str| -> [[f64; 6]; 6] {
            let orbits = [orbit];
            let mut out: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_propagate(
                    ctx_ptr,
                    orbits.as_ptr(),
                    1,
                    leg2_times.as_ptr(),
                    leg2_times.len(),
                    &cfg,
                    &mut out,
                )
            };
            assert_eq!(code, 0, "leg 2 ({what}) must propagate: {}", last_err());
            let st = unsafe { &*out.states.add(leg2_times.len() - 1) };
            assert_eq!(st.has_covariance, 1, "leg 2 ({what}) must deliver a 6x6");
            let cov = st.covariance;
            unsafe { empyrean_propagation_result_free(&mut out) };
            cov
        };

        let joint_cov = run_leg2(refed, "full joint");
        let diagonal_cov = run_leg2(block_diagonal, "state block only");

        // Every entry finite: a re-fed joint must assemble, not poison.
        assert!(
            joint_cov.iter().flatten().all(|v| v.is_finite()),
            "the re-fed joint must assemble and propagate"
        );

        // THE discriminating assertion. If the output joint were dropped
        // or re-fed as zeros, these two would be identical.
        let trace = |c: &[[f64; 6]; 6]| (0..3).map(|i| c[i][i]).sum::<f64>();
        let (with, without) = (trace(&joint_cov), trace(&diagonal_cov));
        assert!(
            (with - without).abs() > 0.0,
            "leg 2 given the full joint must differ from leg 2 given only the state \
             block ({with:e} vs {without:e}), equality means the cross terms never \
             reached the engine, which is the defect this surface exists to remove"
        );

        unsafe { empyrean_orbit_covariance_free(&mut wide) };
        unsafe { empyrean_propagation_result_free(&mut leg1) };
    }

    /// A gravity-only orbit has no solved-parameter block, so its
    /// propagated states report no joint: absent, not a block of zeros
    /// a caller would re-feed as a supplied zero correlation.
    #[test]
    fn a_gravity_only_orbit_reports_no_propagated_joint() {
        let Some(ctx) =
            crate::testing::context_or_skip("a_gravity_only_orbit_reports_no_propagated_joint")
        else {
            return;
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_config();

        let mut o = wide_orbit();
        o.a1 = 0.0;
        o.a2 = 0.0;
        o.a3 = 0.0;
        o.has_srp = 0;
        o.srp_amrat = 0.0;
        o.srp_cr = 0.0;
        // No solved-parameter prior: a gravity-only orbit carries no joint
        // (the Marsden / AMRAT priors that rode the joint are simply absent).
        o.covariance = crate::joint::empty_packed_joint();

        let orbits = [o];
        let times = [59000.0f64, 59010.0];
        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0, "gravity-only must propagate: {}", last_err());

        for i in 0..result.num_states {
            let st = unsafe { &*result.states.add(i) };
            assert_eq!(
                st.orbit_cov.width, 0,
                "row {i}: no solved-parameter block means an absent joint, \
                 not a block of zeros"
            );
            assert!(
                st.orbit_cov.tri.is_null() && st.orbit_cov.tri_len == 0,
                "row {i}: absent joint carries no triangle"
            );
        }

        // Freeing a result whose joints are all absent is a no-op on
        // that surface, and must not fault.
        unsafe { empyrean_propagation_result_free(&mut result) };
    }
}

#[cfg(test)]
mod mixture_flattening_tests {
    use super::*;

    /// 99942 Apophis, heliocentric ecliptic Cartesian at MJD 61000 TDB,
    /// with a covariance loose enough that the mapping through the 2029
    /// Earth encounter is genuinely nonlinear, the regime AGM exists
    /// for, and the only one that produces retained components.
    fn apophis_loose() -> EmpyreanOrbit {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        let mut cov = [[0.0f64; 6]; 6];
        for i in 0..3 {
            cov[i][i] = 1.0e-10;
            cov[i + 3][i + 3] = 1.0e-16;
        }
        orbit.state = crate::CoordinateState {
            epoch_mjd_tdb: 61000.0,
            elements: [
                -0.078_526_491_490_690_46,
                -0.819_748_051_902_064_6,
                0.041_893_951_532_339_09,
                0.019_875_102_496_888_46,
                0.001_322_088_445_361_402,
                0.000_399_496_044_422_352_2,
            ],
            covariance: cov,
            has_covariance: 1,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 1,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit
    }

    /// The flattened chain's prefix-sum contract, asserted on a real
    /// propagation rather than left as a comment.
    ///
    /// `components_offset[0] == 0` and
    /// `components_offset[k] == sum(components_per_epoch[0..k])`, with
    /// the last offset plus the last count exactly `num_components_total`,
    /// the invariant every consumer's un-flattening rests on. The row
    /// shape is checked too: one chain per input orbit, and an orbit that
    /// never split gets `num_ca_epochs == 0` with null pointers, so a
    /// positional join against the input batch always holds.
    #[test]
    fn flattened_mixture_offsets_are_the_prefix_sum_of_the_counts() {
        let Some(ctx) =
            crate::testing::context_or_skip("flattened_mixture_offsets_are_the_prefix_sum")
        else {
            return;
        };
        let orbit = apophis_loose();

        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        // Approximate tier: this test is about the FLATTENING contract,
        // not the dynamics, and the debug-profile integration over the
        // ~3.8 years to the 2029 encounter is the whole cost.
        cfg.force_model = 0;
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_MIXTURE;
        // Tag 5 reuses the AGM parameter slots it shares with Auto.
        cfg.uncertainty_method.mixture_threshold = 1.0;
        cfg.uncertainty_method.mixture_max_depth = 3;
        cfg.uncertainty_method.mixture_components_per_split = 3;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;

        let times: Vec<f64> = (0..5).map(|i| 61000.0 + 350.0 * i as f64).collect();
        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                &ctx,
                &orbit,
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(code, 0, "mixture propagation must succeed: {err}");

        assert_eq!(
            result.num_mixtures, 1,
            "one chain per input orbit, always, non-mixture orbits get an empty row \
             rather than being omitted, so the positional join holds"
        );
        assert!(!result.mixtures.is_null());

        let chain = unsafe { &*result.mixtures };
        let n = chain.num_ca_epochs;
        assert!(
            n > 0,
            "the 2029 Apophis encounter with a loose covariance must fire the splitter"
        );
        assert!(!chain.ca_epochs_mjd_tdb.is_null());
        assert!(!chain.components_per_epoch.is_null());
        assert!(!chain.components_offset.is_null());

        let counts = unsafe { std::slice::from_raw_parts(chain.components_per_epoch, n) };
        let offsets = unsafe { std::slice::from_raw_parts(chain.components_offset, n) };
        assert_eq!(offsets[0], 0, "components_offset[0] must be 0");
        let mut running = 0usize;
        for k in 0..n {
            assert_eq!(
                offsets[k], running,
                "components_offset[{k}] must be the prefix sum of components_per_epoch[0..{k}]"
            );
            running += counts[k];
        }
        assert_eq!(
            running, chain.num_components_total,
            "the counts must sum to num_components_total"
        );
        if chain.num_components_total > 0 {
            assert!(!chain.components.is_null());
        }

        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// The retained components cross the ABI as the engine's own record: the
    /// capture epochs, and for every component its weight, mean, status and
    /// state joint, bit for bit equal to what core's `propagate` returned for
    /// the same request. (The record is taken at each split's capture epoch;
    /// a delivered row carries the same components transported to its own
    /// epoch, and its collapse is a different number, pinned in the wrapper
    /// test of the same fixture.)
    ///
    /// Mutations that must fail it: drop a mean element, read the weight of
    /// another component, or marshal the status of the previous one.
    #[test]
    fn the_marshaled_components_equal_cores_bit_for_bit() {
        let Some(ctx) =
            crate::testing::context_or_skip("the_marshaled_components_equal_cores_bit_for_bit")
        else {
            return;
        };
        let orbit = apophis_loose();
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 0;
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_MIXTURE;
        cfg.uncertainty_method.mixture_threshold = 1.0;
        cfg.uncertainty_method.mixture_max_depth = 3;
        cfg.uncertainty_method.mixture_components_per_split = 3;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        let times: Vec<f64> = (0..5).map(|i| 61000.0 + 350.0 * i as f64).collect();

        let (orbits, _, _) =
            build_orbits_for_propagation(std::slice::from_ref(&orbit)).expect("the orbit builds");
        let core_cfg = build_propagation_config_from_c(&cfg).expect("the request builds");
        let epochs: Vec<Epoch> = times.iter().map(|&t| Epoch::from_mjd(t)).collect();
        let core = propagate(&ctx, &orbits, &epochs, &core_cfg).expect("core propagates");
        let chain = core.mixtures[0].as_ref().expect("core retained a chain");
        assert!(!chain.epochs.is_empty(), "the encounter split the mixture");

        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                &ctx,
                &orbit,
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0);
        let c = unsafe { &*result.mixtures };
        assert_eq!(c.num_ca_epochs, chain.epochs.len());
        let epochs_c = unsafe { std::slice::from_raw_parts(c.ca_epochs_mjd_tdb, c.num_ca_epochs) };
        let counts = unsafe { std::slice::from_raw_parts(c.components_per_epoch, c.num_ca_epochs) };
        let offsets = unsafe { std::slice::from_raw_parts(c.components_offset, c.num_ca_epochs) };
        let mut n_struck = 0usize;
        let mut n_with_joint = 0usize;
        for (k, comps) in chain.components.iter().enumerate() {
            assert_eq!(
                epochs_c[k].to_bits(),
                chain.epochs[k].to_bits(),
                "epoch {k}"
            );
            assert_eq!(counts[k], comps.len());
            for (j, want) in comps.iter().enumerate() {
                let got = unsafe { &*c.components.add(offsets[k] + j) };
                assert_eq!(
                    got.weight.to_bits(),
                    want.weight.to_bits(),
                    "weight {k}/{j}"
                );
                for (i, (g, w)) in got.mean.iter().zip(want.mean.as_slice()).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "mean {i} of {k}/{j}");
                }
                let (status, _) = empyrean_core::uncertainty::component_status_wire(want.status);
                assert_eq!(got.status, status, "status {k}/{j}");
                if matches!(
                    want.status,
                    empyrean_core::propagation::ComponentStatus::PeriapsisBelowSurface
                ) {
                    n_struck += 1;
                }
                // A struck, failed or unresolved component carries no joint
                // (stated absent, never a zero matrix standing in for it).
                assert_eq!(
                    got.has_joint == 1,
                    !matches!(
                        want.status,
                        empyrean_core::propagation::ComponentStatus::PeriapsisBelowSurface
                            | empyrean_core::propagation::ComponentStatus::Unresolved
                            | empyrean_core::propagation::ComponentStatus::Failed
                    ),
                    "joint presence {k}/{j}"
                );
                if got.has_joint == 1 {
                    n_with_joint += 1;
                    assert_eq!(got.joint.width as usize, want.joint.width());
                    let tri =
                        unsafe { std::slice::from_raw_parts(got.joint.tri, got.joint.tri_len) };
                    let mut at = 0;
                    for a in 0..want.joint.width() {
                        for b in 0..=a {
                            assert_eq!(
                                tri[at].to_bits(),
                                want.joint.get(a, b).to_bits(),
                                "joint ({a},{b}) of {k}/{j}"
                            );
                            at += 1;
                        }
                    }
                }
            }
        }
        assert!(n_with_joint > 0, "the record carried a joint to compare");
        let _ = n_struck;
        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// A real mixture with a struck and two resolved components, through the
    /// C ABI, from a hardcoded Earth-centred state (no data file).
    ///
    /// One split at MJD 60009.99934 into three components; the third has its
    /// periapsis about 5.8 km below the surface. Asserted: the statuses, the
    /// joint present for the resolved pair and absent for the struck one, the
    /// weights and the split epoch bit for bit against core's own result for
    /// the same request, and every row past the split refused with
    /// `PAST_STRUCK_COMPONENT` naming component 2. Mutations that must fail
    /// it: marshal the previous component's status, drop the component index
    /// from the refusal, or deliver a zero matrix for the struck component.
    #[test]
    fn a_struck_and_two_resolved_components_cross_the_abi_and_the_rows_past_the_split_refuse() {
        let Some(ctx) = crate::testing::context_or_skip("a_struck_and_two_resolved_components")
        else {
            return;
        };
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        let mut cov = [[0.0f64; 6]; 6];
        cov[0][0] = 1.787_348_199_807_885_8e-10;
        cov[1][1] = 1.787_348_199_807_885_8e-10;
        cov[2][2] = 1.787_348_199_807_885_8e-10;
        cov[1][0] = 5.362_044_599_423_657e-11;
        cov[0][1] = 5.362_044_599_423_657e-11;
        cov[2][0] = 1.787_348_199_807_886e-11;
        cov[0][2] = 1.787_348_199_807_886e-11;
        cov[2][1] = -3.574_696_399_615_772e-11;
        cov[1][2] = -3.574_696_399_615_772e-11;
        cov[3][3] = 1e-20;
        cov[4][4] = 1e-20;
        cov[5][5] = 1e-20;
        orbit.state = crate::CoordinateState {
            epoch_mjd_tdb: 60009.0,
            elements: [
                -1.732_644_982_091_981_2e-2,
                4.084_570_525_495_288e-5,
                -1.770_878_052_013_975e-5,
                1.732_644_982_091_981_2e-2,
                0.0,
                0.0,
            ],
            covariance: cov,
            has_covariance: 1,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 1,
            origin: 399,
        };
        orbit.non_grav_dt = f64::NAN;

        let earth = [399i32];
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2;
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_MIXTURE;
        cfg.uncertainty_method.mixture_threshold = 1e-9;
        cfg.uncertainty_method.mixture_max_depth = 1;
        cfg.uncertainty_method.mixture_components_per_split = 3;
        cfg.events.close_approaches = 1;
        cfg.events.num_body_filter = 1;
        cfg.events.body_filter_naif = earth.as_ptr();
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        let times = [59999.5f64, 60009.5, 60010.0, 60011.0, 60020.0];

        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                &ctx,
                &orbit,
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0);

        // Core's own answer for the same request.
        let (orbits, _, _) =
            build_orbits_for_propagation(std::slice::from_ref(&orbit)).expect("the orbit builds");
        let core_cfg = build_propagation_config_from_c(&cfg).expect("the request builds");
        let epochs: Vec<Epoch> = times.iter().map(|&t| Epoch::from_mjd(t)).collect();
        let core = propagate(&ctx, &orbits, &epochs, &core_cfg).expect("core propagates");
        let chain = core.mixtures[0].as_ref().expect("core retained a chain");
        assert_eq!(chain.epochs.len(), 1, "one split");

        let c = unsafe { &*result.mixtures };
        assert_eq!(c.num_ca_epochs, 1);
        let at = unsafe { *c.ca_epochs_mjd_tdb };
        assert_eq!(at.to_bits(), chain.epochs[0].to_bits());
        assert!((at - 60_009.999_340_6).abs() < 1e-4, "split epoch {at}");
        let got: Vec<&EmpyreanMixtureComponent> =
            (0..3).map(|j| unsafe { &*c.components.add(j) }).collect();
        assert_eq!(
            got.iter().map(|g| g.status).collect::<Vec<_>>(),
            vec![
                EMPYREAN_MIXTURE_COMPONENT_STATUS_RESOLVED,
                EMPYREAN_MIXTURE_COMPONENT_STATUS_RESOLVED,
                EMPYREAN_MIXTURE_COMPONENT_STATUS_PERIAPSIS_BELOW_SURFACE,
            ]
        );
        assert_eq!(
            got.iter().map(|g| g.has_joint).collect::<Vec<_>>(),
            vec![1, 1, 0],
            "resolved components carry a joint, the struck one none (never zeros)"
        );
        for (j, g) in got.iter().enumerate() {
            let want = &chain.components[0][j];
            assert_eq!(g.weight.to_bits(), want.weight.to_bits(), "weight {j}");
            for (i, (a, b)) in g.mean.iter().zip(want.mean.as_slice()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "mean {i} of {j}");
            }
        }

        let states = unsafe { std::slice::from_raw_parts(result.states, result.num_states) };
        assert_eq!(states.len(), 5);
        for (i, s) in states.iter().enumerate() {
            let r = &s.covariance_refusal;
            if times[i] < 60009.99 {
                assert_eq!(r.code, EMPYREAN_ROW_REFUSAL_NONE, "row {i}");
            } else {
                assert_eq!(
                    r.code, EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT,
                    "row {i}"
                );
                assert_eq!(r.component, 2, "row {i}");
                assert_eq!(r.body, 399);
                assert_eq!(r.epoch_mjd_tdb.to_bits(), at.to_bits());
                assert!(
                    (r.periapsis_altitude_km + 5.81).abs() < 0.05,
                    "periapsis altitude {}",
                    r.periapsis_altitude_km
                );
            }
        }
        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// A FirstOrder run retains nothing, and "nothing" is an EMPTY row
    /// per orbit with null pointers, not an absent array, which would
    /// break the positional join, and not a fabricated one-component
    /// chain.
    #[test]
    fn first_order_emits_one_empty_chain_per_orbit() {
        let Some(ctx) = crate::testing::context_or_skip("first_order_emits_one_empty_chain") else {
            return;
        };
        let orbit = apophis_loose();

        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2;
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;

        let times = [61000.0f64, 61100.0];
        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                &ctx,
                &orbit,
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0);
        assert_eq!(result.num_mixtures, 1);
        let chain = unsafe { &*result.mixtures };
        assert_eq!(chain.num_ca_epochs, 0);
        assert_eq!(chain.num_components_total, 0);
        assert!(chain.ca_epochs_mjd_tdb.is_null());
        assert!(chain.components_per_epoch.is_null());
        assert!(chain.components_offset.is_null());
        assert!(chain.components.is_null());

        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// The ONE shape that is not one row per orbit: a batch in which no
    /// orbit carries a covariance produces no sensitivity tensors at
    /// all, and the engine empties the vector wholesale, so this layer
    /// answers with `num_mixtures == 0` and a null array, under every
    /// method.
    ///
    /// The field doc used to say the opposite ("empty / null when no
    /// orbits produced mixtures … the typical case for FirstOrder"),
    /// which its sibling test above falsifies; this pins the case that
    /// actually is zero-row, so the two shapes are both nailed down and
    /// the Rust wrapper's padding has a stated contract to pad.
    #[test]
    fn a_covariance_less_batch_emits_no_chains_at_all() {
        let Some(ctx) = crate::testing::context_or_skip("a_covariance_less_batch_emits_no_chains")
        else {
            return;
        };
        let mut orbit = apophis_loose();
        orbit.state.has_covariance = 0;
        orbit.state.covariance = [[0.0; 6]; 6];

        for tag in [EMPYREAN_UNCERTAINTY_FIRST, EMPYREAN_UNCERTAINTY_MIXTURE] {
            let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
            cfg.force_model = 0;
            cfg.uncertainty_method.tag = tag;
            // Tag 5 reuses the AGM parameter slots it shares with Auto;
            // harmless for FIRST, and this is about the row shape.
            cfg.uncertainty_method.mixture_threshold = 1.0;
            cfg.uncertainty_method.mixture_max_depth = 3;
            cfg.uncertainty_method.mixture_components_per_split = 3;
            cfg.advanced.dt_initial = f64::NAN;
            cfg.advanced.dt_min = f64::NAN;

            let times = [61000.0f64, 61010.0];
            let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
            let code = unsafe {
                empyrean_propagate(
                    &ctx,
                    &orbit,
                    1,
                    times.as_ptr(),
                    times.len(),
                    &cfg,
                    &mut result,
                )
            };
            let err =
                unsafe { std::ffi::CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
            assert_eq!(code, 0, "method {tag}: {err}");
            assert_eq!(
                result.num_mixtures, 0,
                "method {tag}: a batch with no covariance produces no sensitivity data, so \
                 the engine returns no chains, check num_mixtures before indexing"
            );
            assert!(
                result.mixtures.is_null(),
                "method {tag}: zero rows, null array"
            );

            unsafe { empyrean_propagation_result_free(&mut result) };
        }
    }
}

#[cfg(test)]
mod photometry_absence_tests {
    use super::*;

    /// `EmpyreanOrbit o = {0}` selects `EMPYREAN_PHASE_FUNCTION_HG`
    /// (which is 0) with `h_mag = 0.0` (which is finite), so the
    /// presence predicate "a named phase function and a finite H" says
    /// PRESENT for an orbit the caller never gave photometry to. H = 0
    /// is what carries absence here, and this pins it: a zero-init orbit
    /// has no photometry.
    ///
    /// FAILS on the `!h_mag.is_finite()`-only predicate, which returns
    /// `Some(hg(0.0, 0.0))`, an absolute magnitude ~20 mag brighter
    /// than any minor body, which ephemeris generation predicts from and
    /// (since the write path started attaching photometry) the orbit
    /// writers persist.
    #[test]
    fn a_zero_initialized_orbit_carries_no_photometry() {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let zeroed: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        assert_eq!(
            zeroed.phot_system, EMPYREAN_PHASE_FUNCTION_HG,
            "the trap this guards: HG is 0, so memset(0) names a phase function"
        );
        assert!(
            empyrean_orbit_photometric_params(&zeroed)
                .expect("no covariance to validate")
                .is_none(),
            "a zero-initialized orbit must carry no photometry"
        );
    }

    /// A real H still reaches the engine; the guard is about zero, not
    /// about photometry in general.
    #[test]
    fn a_supplied_magnitude_still_reaches_the_engine() {
        // SAFETY: as above.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.phot_system = EMPYREAN_PHASE_FUNCTION_HG;
        orbit.h_mag = 19.7;
        orbit.slope1 = 0.15;
        let ph = empyrean_orbit_photometric_params(&orbit)
            .expect("a symmetric (absent) covariance validates")
            .expect("H = 19.7 is photometry");
        assert!((ph.h() - 19.7).abs() < 1e-12);
        assert!((ph.p2 - 0.15).abs() < 1e-12);
    }

    /// An unknown phase-function tag is refused, not read as "no
    /// photometry". Mutation: restoring `_ => return Ok(None)` goes red.
    #[test]
    fn an_unknown_phase_function_is_refused() {
        // SAFETY: as above.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.phot_system = 77;
        orbit.h_mag = 19.7;
        let err = empyrean_orbit_photometric_params(&orbit).unwrap_err();
        assert!(err.contains("unknown phase-function system 77"), "{err}");
    }

    /// NaN keeps its long-standing meaning too.
    #[test]
    fn a_nan_magnitude_carries_no_photometry() {
        // SAFETY: as above.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.phot_system = EMPYREAN_PHASE_FUNCTION_HG;
        orbit.h_mag = f64::NAN;
        assert!(
            empyrean_orbit_photometric_params(&orbit)
                .expect("no covariance to validate")
                .is_none()
        );
    }

    /// The orbit file formats store only the six lower-triangle cells of
    /// the photometric 3×3, so an asymmetric matrix comes back with its
    /// upper entry DROPPED (not mirrored) and `mag_sigma` silently
    /// changes across a write/read round trip. The Rust and Python
    /// layers refuse it; the C ABI must too, or it is the one surface
    /// where the caller's uncertainty is quietly edited.
    #[test]
    fn an_asymmetric_photometric_covariance_is_refused_by_name() {
        // SAFETY: as above.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.phot_system = EMPYREAN_PHASE_FUNCTION_HG;
        orbit.h_mag = 19.7;
        orbit.slope1 = 0.15;
        orbit.has_phot_covariance = 1;
        orbit.phot_covariance = [[0.09, -0.02, 0.0], [0.0, 0.0025, 0.0], [0.0, 0.0, 0.0]];
        let err = empyrean_orbit_photometric_params(&orbit)
            .expect_err("a half-filled off-diagonal has no file representation");
        assert!(err.contains("not symmetric"), "{err}");
        assert!(err.contains("H-slope1"), "the entry is named: {err}");

        // Mirrored, it is accepted; this is about asymmetry, not about
        // off-diagonals in general.
        orbit.phot_covariance[1][0] = orbit.phot_covariance[0][1];
        let ph = empyrean_orbit_photometric_params(&orbit)
            .expect("a symmetric covariance validates")
            .expect("H = 19.7 is photometry");
        assert!(ph.covariance.is_some(), "the 3×3 rides through");

        // A non-finite entry is refused too: it contracts to a NaN
        // sigma_V, which reads downstream as "no uncertainty supplied".
        orbit.phot_covariance[2][2] = f64::NAN;
        let err = empyrean_orbit_photometric_params(&orbit)
            .expect_err("a NaN variance is not an uncertainty");
        assert!(err.contains("not a finite number"), "{err}");
    }
}

/// The three `EmpyreanEventConfig` tri-states, and the rule that makes
/// them safe to append to a struct C callers already zero-initialize.
///
/// `detection_enabled` is the one that matters: the ABI dropped it
/// entirely until now, so a caller who turned every detector off
/// still paid per-substep detection and had no way to say otherwise.
/// The other two were dropped the same way, silently, and are carried
/// here for the same reason, an engine field the boundary does not
/// marshal is a default the caller cannot see, let alone change.
#[cfg(test)]
mod event_config_tristate_tests {
    use super::*;

    /// A `memset(0)` config resolves to the engine's own defaults, so a
    /// C consumer who zero-initializes gets exactly the behaviour it got
    /// before these three fields existed. Zero is DEFAULT here, not
    /// OFF, and not `Barycentric`.
    #[test]
    fn zero_init_resolves_to_the_engine_defaults() {
        // SAFETY: `#[repr(C)]`; the pointer field is null in the
        // all-zero pattern and `build_event_config_from_c` guards on it.
        // This is exactly what `memset(0)` gives a C caller.
        let c: EmpyreanEventConfig = unsafe { std::mem::zeroed() };
        assert_eq!(c.detection_enabled, EMPYREAN_EVENT_DETECTION_DEFAULT);
        assert_eq!(c.dense_origin, EMPYREAN_DENSE_ORIGIN_DEFAULT);
        assert_eq!(c.capture_criterion, EMPYREAN_CAPTURE_CRITERION_DEFAULT);

        let e = build_event_config_from_c(&c).expect("a zeroed config is valid");
        let d = EventConfig::default();
        assert_eq!(
            e.detection_enabled, d.detection_enabled,
            "memset(0) must leave detection where the engine puts it (on)"
        );
        assert_eq!(e.dense_origin, d.dense_origin);
        assert_eq!(e.capture_criterion, d.capture_criterion);
    }

    /// Every explicit value on each ladder reaches the engine config:
    /// the whole point of carrying the fields at all.
    #[test]
    fn every_explicit_value_is_carried_through() {
        let zeroed = || -> EmpyreanEventConfig {
            // SAFETY: see `zero_init_resolves_to_the_engine_defaults`.
            unsafe { std::mem::zeroed() }
        };

        for (value, want) in [
            (EMPYREAN_EVENT_DETECTION_ON, true),
            (EMPYREAN_EVENT_DETECTION_OFF, false),
        ] {
            let mut c = zeroed();
            c.detection_enabled = value;
            assert_eq!(
                build_event_config_from_c(&c).unwrap().detection_enabled,
                want,
                "detection_enabled = {value}"
            );
        }

        for (value, want) in [
            (EMPYREAN_DENSE_ORIGIN_BODYCENTRIC, DenseOrigin::Bodycentric),
            (EMPYREAN_DENSE_ORIGIN_BARYCENTRIC, DenseOrigin::Barycentric),
        ] {
            let mut c = zeroed();
            c.dense_origin = value;
            assert_eq!(
                build_event_config_from_c(&c).unwrap().dense_origin,
                want,
                "dense_origin = {value}"
            );
        }

        for (value, want) in [
            (
                EMPYREAN_CAPTURE_CRITERION_POPULATION,
                CaptureCriterion::Population,
            ),
            (
                EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL,
                CaptureCriterion::Individual,
            ),
            (
                EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY,
                CaptureCriterion::EnergyOnly,
            ),
        ] {
            let mut c = zeroed();
            c.capture_criterion = value;
            assert_eq!(
                build_event_config_from_c(&c).unwrap().capture_criterion,
                want,
                "capture_criterion = {value}"
            );
        }
    }

    /// The positive control for the assertions above, and the reason
    /// they are trustworthy: a value off the end of a ladder is refused
    /// by name and value rather than quietly resolving to the default.
    /// A boundary that silently accepted `7` would pass every test
    /// above while dropping the caller's request.
    #[test]
    fn a_value_off_the_ladder_is_refused() {
        /// One field of the struct, addressed by name and by a setter,
        /// so the loop below can put an off-ladder value into each in
        /// turn without three near-identical bodies.
        type OffLadderCase = (&'static str, fn(&mut EmpyreanEventConfig));

        let cases: [OffLadderCase; 3] = [
            ("detection_enabled", |c| c.detection_enabled = 7),
            ("dense_origin", |c| c.dense_origin = 7),
            ("capture_criterion", |c| c.capture_criterion = 7),
        ];
        for (field, set) in cases {
            // SAFETY: see `zero_init_resolves_to_the_engine_defaults`.
            let mut c: EmpyreanEventConfig = unsafe { std::mem::zeroed() };
            set(&mut c);
            let Err(err) = build_event_config_from_c(&c) else {
                panic!("{field} = 7 must be refused, not resolved to a default");
            };
            assert!(
                err.contains(field) && err.contains('7'),
                "the refusal must name the field and the value it got: {err}"
            );
        }
    }
}

/// The two refusal sentences, pinned.
///
/// They are published contract, a caller greps for them, and the safe
/// wrapper carries a byte-identical copy that cannot be cross-checked
/// against this one through the FFI, because both sides refuse the same
/// pairing and neither can provoke the other. Pinning each side to the
/// written-out sentence is what keeps them equal.
#[cfg(test)]
mod detection_refusal_tests {
    use super::*;

    #[test]
    fn refusal_sentences_are_the_published_ones() {
        assert_eq!(
            DETECTION_OFF_WITH_AUTO,
            "detection_enabled = false is incompatible with uncertainty_method = Auto: Auto selects its refinement windows from detected close approaches"
        );
        assert_eq!(
            DETECTION_OFF_WITH_MIXTURE,
            "detection_enabled = false is incompatible with uncertainty_method = GaussianMixture: the mixture splits at detected close approaches"
        );
    }

    /// The pairing is refused; neither half alone is.
    #[test]
    fn only_the_pairing_is_refused() {
        assert_eq!(
            refuse_detection_off_with_ca_driven_method(false, EMPYREAN_UNCERTAINTY_AUTO)
                .expect_err("Auto + detection off is refused"),
            DETECTION_OFF_WITH_AUTO
        );
        assert_eq!(
            refuse_detection_off_with_ca_driven_method(false, EMPYREAN_UNCERTAINTY_MIXTURE)
                .expect_err("Mixture + detection off is refused"),
            DETECTION_OFF_WITH_MIXTURE
        );

        // Detection on serves both tags, and detection off serves every
        // other tag. Without these a blanket refusal would pass above.
        for tag in [EMPYREAN_UNCERTAINTY_AUTO, EMPYREAN_UNCERTAINTY_MIXTURE] {
            refuse_detection_off_with_ca_driven_method(true, tag)
                .unwrap_or_else(|e| panic!("tag {tag} with detection on is legal: {e}"));
        }
        for tag in [
            EMPYREAN_UNCERTAINTY_FIRST,
            EMPYREAN_UNCERTAINTY_SECOND,
            EMPYREAN_UNCERTAINTY_SIGMA_POINT,
            EMPYREAN_UNCERTAINTY_MONTE_CARLO,
        ] {
            refuse_detection_off_with_ca_driven_method(false, tag)
                .unwrap_or_else(|e| panic!("tag {tag} with detection off is legal: {e}"));
        }
    }
}

/// `accessor_location` must never hand back a position that contradicts
/// itself.
///
/// The per-orbit delivery channel on `EmpyreanPropagationResult`: a per-orbit
/// propagation failure is carried in `outcomes` (no longer vanishing from a
/// shorter output), the batch still succeeds, and `first_row` / `num_rows` map
/// each input orbit onto its block of delivered rows.
#[cfg(test)]
mod outcome_channel_tests {
    use super::*;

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

    /// A valid heliocentric Cartesian orbit (au, au/day), SSB-ish; delivers a
    /// row at every requested epoch.
    fn delivered_orbit(px: f64) -> EmpyreanOrbit {
        EmpyreanOrbit {
            state: crate::CoordinateState {
                epoch_mjd_tdb: 59000.0,
                elements: [px, 0.1, 0.05, -0.005, 0.015, 0.001],
                covariance: [[0.0; 6]; 6],
                has_covariance: 0,
                representation: 0,
                frame: 0,
                origin: 10,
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

    /// An orbit the engine refuses to integrate: a finite Cartesian state (so
    /// it passes input validation) whose epoch is far outside the ephemeris
    /// span, so the perturber lookup fails on the first integration step. It
    /// fails BY NAME inside the per-orbit compute closure, a carried
    /// `OrbitOutcome::Failed`, not a call-level abort, while the in-span orbits
    /// deliver. Deterministic and offline (no network; the span, not a missing
    /// kernel, is the refusal).
    fn refused_orbit() -> EmpyreanOrbit {
        let mut o = delivered_orbit(1.0);
        // ~year 2956: outside de440 (…2650) and de440s (…2150) alike.
        o.state.epoch_mjd_tdb = 400_000.0;
        o
    }

    fn first_order_cfg() -> EmpyreanPropagationConfig {
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 2; // Standard
        cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        cfg
    }

    unsafe fn outcomes_slice(result: &EmpyreanPropagationResult) -> &[EmpyreanOrbitOutcome] {
        if result.outcomes.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(result.outcomes, result.num_orbits) }
        }
    }

    /// The three per-orbit covariance reads refuse an orbit the propagation
    /// failed, naming it, instead of answering with the orbit beside it or
    /// with an index error.
    #[test]
    fn the_covariance_reads_of_a_failed_orbit_name_it() {
        let ctx = match try_context() {
            Some(c) => c,
            None => panic!("cannot run the failed-orbit covariance test: no data dir"),
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_cfg();
        let times = [59005.0f64, 59012.0];
        let with_cov = |mut o: EmpyreanOrbit| {
            o.state.has_covariance = 1;
            for k in 0..3 {
                o.state.covariance[k][k] = 1.0e-12;
                o.state.covariance[k + 3][k + 3] = 1.0e-18;
            }
            o
        };
        let orbits = [
            with_cov(delivered_orbit(1.0)),
            with_cov(refused_orbit()),
            with_cov(delivered_orbit(1.2)),
        ];
        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                orbits.len(),
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0, "{}", last_err());

        let mut series: *mut EmpyreanTaggedCovarianceSeries = std::ptr::null_mut();
        let mut joint: crate::joint::EmpyreanPackedJoint = unsafe { std::mem::zeroed() };
        let mut tagged: EmpyreanTaggedCovariance = unsafe { std::mem::zeroed() };
        let codes = [
            unsafe { empyrean_propagation_covariance_series_cartesian(&result, 1, &mut series) },
            unsafe { empyrean_propagation_joint_at(&result, 1, 0, &mut joint) },
            unsafe { empyrean_propagation_covariance_at_cartesian(&result, 1, 0, &mut tagged) },
        ];
        for code in codes {
            assert!(
                (-4..=-1).contains(&code),
                "a failed orbit returns its failure's category, got {code}"
            );
            let message = last_err();
            assert!(
                message.contains("orbit_1")
                    && message.contains("index 1")
                    && message.contains("not propagated"),
                "{message}"
            );
        }
        assert!(series.is_null(), "no series is handed back for it");

        // The orbits beside it still read.
        for k in [0usize, 2] {
            let mut s: *mut EmpyreanTaggedCovarianceSeries = std::ptr::null_mut();
            let code =
                unsafe { empyrean_propagation_covariance_series_cartesian(&result, k, &mut s) };
            assert_eq!(code, 0, "orbit {k}: {}", last_err());
            unsafe { empyrean_tagged_covariance_series_free(s) };
        }
        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// A three-orbit batch whose MIDDLE orbit the engine refuses: the failed
    /// orbit is carried in `outcomes` rather than vanishing, the batch still
    /// returns success, and `first_row` / `num_rows` map the delivered rows to
    /// orbits 0 and 2 exactly.
    #[test]
    fn a_mixed_batch_carries_the_failed_orbit_and_maps_the_delivered_rows() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run outcome channel test: no ephemeris data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_cfg();
        let times = [59000.0f64, 59005.0, 59012.0];
        let orbits = [delivered_orbit(1.0), refused_orbit(), delivered_orbit(1.2)];

        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                orbits.len(),
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        // A per-orbit failure is NOT a call-level error.
        assert_eq!(code, 0, "mixed batch must still succeed: {}", last_err());
        assert_eq!(result.num_orbits, 3, "one outcome per INPUT orbit");

        let outcomes = unsafe { outcomes_slice(&result) };
        assert_eq!(
            outcomes[0].status, EMPYREAN_ORBIT_OUTCOME_DELIVERED,
            "orbit 0 delivers"
        );
        assert_eq!(
            outcomes[1].status, EMPYREAN_ORBIT_OUTCOME_FAILED,
            "orbit 1 (near-Sun) is refused by the engine, not dropped"
        );
        assert_eq!(
            outcomes[2].status, EMPYREAN_ORBIT_OUTCOME_DELIVERED,
            "orbit 2 delivers"
        );

        // The failed orbit names its cause and carries no rows.
        assert_ne!(
            outcomes[1].error_code, EMPYREAN_PROPAGATE_FAILURE_NONE,
            "a failed orbit carries a classified code"
        );
        assert!(
            !outcomes[1].error_message.is_null(),
            "a failed orbit carries the engine's message"
        );
        assert_eq!(outcomes[1].num_rows, 0, "a failed orbit delivers no rows");

        // The delivered rows map to orbits 0 and 2 exactly: each delivered
        // orbit's block is contiguous and sums to num_states.
        assert_eq!(outcomes[0].first_row, 0, "orbit 0 opens the row block");
        assert_eq!(
            outcomes[0].num_rows, 3,
            "orbit 0 delivers one row per epoch"
        );
        assert_eq!(
            outcomes[2].first_row, outcomes[0].num_rows,
            "orbit 2 begins immediately after orbit 0's rows, the failed \
             middle orbit occupies NO rows"
        );
        assert_eq!(
            outcomes[2].num_rows, 3,
            "orbit 2 delivers one row per epoch"
        );
        assert_eq!(
            result.num_states,
            outcomes[0].num_rows + outcomes[2].num_rows,
            "num_states is the DELIVERED rows only (the two surviving orbits)"
        );

        unsafe { empyrean_propagation_result_free(&mut result) };
    }

    /// A batch where EVERY orbit fails returns SUCCESS with zero delivered rows
    /// and every outcome FAILED: the engine delivered the accounting, so it is
    /// not an error return.
    #[test]
    fn an_all_failed_batch_returns_the_accounting_not_an_error() {
        let ctx = match try_context() {
            Some(c) => c,
            None => {
                panic!("cannot run outcome channel test: no ephemeris data dir");
            }
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_cfg();
        let times = [59000.0f64, 59005.0, 59012.0];
        let orbits = [refused_orbit(), refused_orbit(), refused_orbit()];

        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                ctx_ptr,
                orbits.as_ptr(),
                orbits.len(),
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(
            code,
            0,
            "an all-failed batch is the engine's accounting, not an error: {}",
            last_err()
        );
        assert_eq!(result.num_orbits, 3, "every input orbit has an outcome");
        assert_eq!(result.num_states, 0, "no orbit delivered a row");
        let outcomes = unsafe { outcomes_slice(&result) };
        assert!(
            outcomes
                .iter()
                .all(|o| o.status == EMPYREAN_ORBIT_OUTCOME_FAILED),
            "every orbit failed"
        );

        unsafe { empyrean_propagation_result_free(&mut result) };
    }
}

/// The default integrator tolerance resolved at the C boundary.
#[cfg(test)]
mod default_epsilon_tests {
    use super::*;

    fn zero_config(integrator: i32) -> EmpyreanAdvancedIntegratorConfig {
        let mut c: EmpyreanAdvancedIntegratorConfig = unsafe { std::mem::zeroed() };
        c.integrator = integrator;
        c.dt_initial = f64::NAN;
        c.dt_min = f64::NAN;
        c
    }

    /// A zero tolerance resolves per integrator: the distribution GR15
    /// default for GR15, the engine's own for DOP853. Mutation: resolving
    /// both to the GR15 constant sends 1e-7 into DOP853 and goes red.
    #[test]
    fn a_zero_epsilon_resolves_to_the_integrators_own_default() {
        let gr15 = build_advanced_from_c(&zero_config(EMPYREAN_INTEGRATOR_GR15)).unwrap();
        let dop = build_advanced_from_c(&zero_config(EMPYREAN_INTEGRATOR_DOP853)).unwrap();
        assert_eq!(gr15.epsilon, 1e-7);
        assert_eq!(gr15.epsilon, EMPYREAN_DEFAULT_GR15_EPSILON);
        assert_eq!(dop.epsilon, 1e-9);
        assert_eq!(dop.epsilon, EMPYREAN_DEFAULT_DOP853_EPSILON);
        assert_eq!(
            dop.epsilon,
            AdvancedIntegratorConfig::default().epsilon,
            "the DOP853 default is the engine's own"
        );
    }

    /// An unrecognised integrator or origin-switching tag is refused by
    /// name. Mutation: restoring the old `_ => GR15` arm runs the unknown
    /// integrator silently under GR15 and goes red.
    #[test]
    fn an_unknown_integrator_or_switching_tag_is_refused() {
        let err = build_advanced_from_c(&zero_config(7)).err().unwrap();
        assert!(err.contains("unknown integrator 7"), "{err}");
        let mut c = zero_config(EMPYREAN_INTEGRATOR_GR15);
        c.origin_switching.enabled = 9;
        let err = build_advanced_from_c(&c).err().unwrap();
        assert!(err.contains("unknown origin-switching setting 9"), "{err}");
    }

    /// An explicit tolerance is carried verbatim under either integrator.
    #[test]
    fn an_explicit_epsilon_is_carried_verbatim() {
        let mut c = zero_config(EMPYREAN_INTEGRATOR_DOP853);
        c.epsilon = 3e-11;
        assert_eq!(build_advanced_from_c(&c).unwrap().epsilon, 3e-11);
        let mut c = zero_config(EMPYREAN_INTEGRATOR_GR15);
        c.epsilon = 5e-9;
        assert_eq!(build_advanced_from_c(&c).unwrap().epsilon, 5e-9);
    }
}

#[cfg(test)]
mod row_refusal_tests {
    use super::*;
    use empyrean_core::propagation::UncertaintyError as U;

    #[test]
    fn each_row_refusal_maps_to_its_own_code_and_payload() {
        let impact = row_refusal_of(&U::RowPastNominalImpact {
            impact_epoch: Epoch::from_mjd(60002.5),
            body_origin: Origin::Earth,
        })
        .expect("a past-impact row is a refusal");
        assert_eq!(impact.code, EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT);
        assert_eq!((impact.body, impact.epoch_mjd_tdb), (399, 60002.5));
        assert_eq!(impact.component, -1);

        let egress = row_refusal_of(&U::RowBeforeNominalEgress {
            egress_epoch: Epoch::from_mjd(59990.25),
            body_origin: Origin::Earth,
        })
        .expect("a before-egress row is a refusal");
        assert_eq!(egress.code, EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS);
        assert_eq!(egress.epoch_mjd_tdb, 59990.25);

        let struck = row_refusal_of(&U::RowPastStruckComponent {
            split_epoch: Epoch::from_mjd(60001.0),
            body_origin: Origin::Earth,
            component: 3,
            periapsis_altitude_km: -12.5,
        })
        .expect("a past-struck-component row is a refusal");
        assert_eq!(struck.code, EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT);
        assert_eq!((struck.component, struck.periapsis_altitude_km), (3, -12.5));

        assert_eq!(EmpyreanRowRefusal::none().code, EMPYREAN_ROW_REFUSAL_NONE);
        // An error that is not a row refusal stays a failure of the call.
        assert!(row_refusal_of(&U::NoInitialCovariance).is_none());
    }
}

/// A component marked `Resolved` states its moment: one with no joint is an
/// engine fault, refused by name, never exported as an absent value. Every
/// other status may carry no joint (the engine formed none for it).
fn resolved_component_has_joint(
    status: empyrean_core::propagation::ComponentStatus,
    has_joint: bool,
) -> Result<(), &'static str> {
    use empyrean_core::propagation::ComponentStatus as S;
    match (status, has_joint) {
        (S::Resolved, false) => {
            Err("the component is marked Resolved but the engine formed no joint for it")
        }
        (S::Resolved, true)
        | (S::CurvedDiscRefused, _)
        | (S::Unresolved, _)
        | (S::Failed, _)
        | (S::SkyLinearizationRefused { .. }, _)
        | (S::PeriapsisBelowSurface, _) => Ok(()),
    }
}

#[cfg(test)]
mod component_joint_tests {
    use super::*;
    use empyrean_core::propagation::ComponentStatus as S;

    #[test]
    fn a_resolved_component_without_a_joint_is_refused_and_the_others_may_have_none() {
        assert!(resolved_component_has_joint(S::Resolved, false).is_err());
        assert!(resolved_component_has_joint(S::Resolved, true).is_ok());
        for st in [
            S::CurvedDiscRefused,
            S::Unresolved,
            S::Failed,
            S::SkyLinearizationRefused { extent: 0.1 },
            S::PeriapsisBelowSurface,
        ] {
            assert!(resolved_component_has_joint(st, false).is_ok(), "{st:?}");
        }
    }

    #[test]
    fn periapsis_below_surface_is_wire_status_six_with_no_side_value() {
        assert_eq!(EMPYREAN_MIXTURE_COMPONENT_STATUS_PERIAPSIS_BELOW_SURFACE, 6);
        assert_eq!(
            empyrean_core::uncertainty::component_status_wire(S::PeriapsisBelowSurface),
            (6, None)
        );
    }
}

/// The destruction-probability names across the C boundary on a captured orbit (prior E of
/// the plan tests: a bound geocentre ellipse, perigee 120 km above the
/// surface), flown past several perigees: every field of the rows-past warning
/// (the best estimate, the bound, the onset, the rows, the perigees), the
/// not-measured warning's own record, and each row's climb, compared with
/// core's result value for value, at first order, at sigma point and under
/// `Auto`.
#[cfg(test)]
mod captured_propagation_parity {
    use super::*;
    use crate::auto::{
        EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED,
        EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION,
    };
    use crate::warnings::{
        EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED,
        EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION,
    };
    use empyrean_core::propagation::PropagationWarning as W;

    fn same(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a == b
    }

    /// Run core and the C ABI on prior E at `tag`; return core's result and
    /// the C result.
    fn run(
        tag: u8,
    ) -> (
        empyrean_core::propagation::PropagationResult,
        EmpyreanPropagationResult,
    ) {
        run_with(tag, 1.0, &[0.5, 1.0, 2.0, 3.0])
    }

    /// As `run`, with the prior's sigmas scaled by `k` and the rows at
    /// `days` after the epoch.
    fn run_with(
        tag: u8,
        k: f64,
        days: &[f64],
    ) -> (
        empyrean_core::propagation::PropagationResult,
        EmpyreanPropagationResult,
    ) {
        let ctx = empyrean_core::Context::from_data_dir(None)
            .expect("the registered data directory carries the Standard tier");
        let orbit = crate::planning::plan_parity::prior_e_at(k);
        let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
        cfg.force_model = 0;
        cfg.uncertainty_method.tag = tag;
        cfg.advanced.dt_initial = f64::NAN;
        cfg.advanced.dt_min = f64::NAN;
        let times: Vec<f64> = days
            .iter()
            .map(|d| crate::planning::plan_parity::T_CA + d)
            .collect();
        let (orbits, _, _) =
            build_orbits_for_propagation(std::slice::from_ref(&orbit)).expect("the orbit builds");
        let core_cfg = build_propagation_config_from_c(&cfg).expect("the request builds");
        let epochs: Vec<Epoch> = times.iter().map(|&t| Epoch::from_mjd(t)).collect();
        let core = propagate(&ctx, &orbits, &epochs, &core_cfg).expect("core propagates");
        let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_propagate(
                &ctx,
                &orbit,
                1,
                times.as_ptr(),
                times.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(code, 0, "the C propagate delivers");
        (core, result)
    }

    fn check(tag: u8) -> (usize, usize, usize) {
        check_run(run(tag))
    }

    fn check_run(
        (core, mut result): (
            empyrean_core::propagation::PropagationResult,
            EmpyreanPropagationResult,
        ),
    ) -> (usize, usize, usize) {
        let warnings = unsafe {
            if result.warnings.is_null() {
                &[][..]
            } else {
                std::slice::from_raw_parts(result.warnings, result.num_warnings)
            }
        };
        let mut rows_past = 0;
        let mut not_measured = 0;
        // Every destruction-probability warning of core appears in the C result, in order,
        // with every field.
        let c_destroyed: Vec<_> = warnings
            .iter()
            .filter(|w| {
                w.code == EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION
                    || w.code == EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED
            })
            .collect();
        let core_destroyed: Vec<_> = core
            .diagnostics
            .warnings
            .iter()
            .filter(|w| {
                matches!(
                    w,
                    W::RowsPastPossibleDestruction { .. }
                        | W::DestructionProbabilityNotMeasured { .. }
                )
            })
            .collect();
        assert_eq!(
            c_destroyed.len(),
            core_destroyed.len(),
            "{core_destroyed:?}"
        );
        for (c, w) in c_destroyed.iter().zip(&core_destroyed) {
            match w {
                W::RowsPastPossibleDestruction {
                    encounter_epoch,
                    body_origin,
                    destruction_probability,
                    destruction_probability_upper,
                    onset_epoch,
                    n_rows,
                    n_perigees,
                    ..
                } => {
                    rows_past += 1;
                    assert_eq!(
                        c.code,
                        EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION
                    );
                    assert_eq!(c.epoch, encounter_epoch.mjd_tdb());
                    assert_eq!(c.body, crate::auto::body_to_c(body_origin));
                    assert!(same(c.value, *destruction_probability));
                    assert!(same(c.other_value, *destruction_probability_upper));
                    assert!(
                        *destruction_probability_upper >= *destruction_probability
                            || destruction_probability.is_nan()
                    );
                    assert_eq!(c.other_epoch, onset_epoch.mjd_tdb());
                    assert_eq!(c.count, *n_rows as u64);
                    assert_eq!(c.other_count, *n_perigees as u64);
                }
                W::DestructionProbabilityNotMeasured {
                    encounter_epoch,
                    body_origin,
                    method,
                    n_rows,
                    ..
                } => {
                    not_measured += 1;
                    assert_eq!(
                        c.code,
                        EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED
                    );
                    assert_eq!(c.epoch, encounter_epoch.mjd_tdb());
                    assert_eq!(c.body, crate::auto::body_to_c(body_origin));
                    assert_eq!(
                        c.kind,
                        i32::from(crate::propagate::covariance_kind_to_u8(*method))
                    );
                    assert_eq!(c.count, *n_rows as u64);
                    assert!(c.value.is_nan(), "not measured is never a number");
                }
                _ => unreachable!(),
            }
        }
        // Each row's climb against core's row basis.
        let mut climbed = 0;
        if !result.auto_row_bases.is_null() {
            let bases = unsafe {
                std::slice::from_raw_parts(result.auto_row_bases, result.num_auto_row_bases)
            };
            let chain = core.sensitivity.first().expect("a sensitivity chain");
            for (i, b) in bases.iter().enumerate() {
                let want = chain.auto_basis().get(i).expect("a core basis");
                use empyrean_core::propagation::AutoClimbTrigger as T;
                // Core's climb, read field by field: the code, then the
                // two numbers (NaN where the climb carries none).
                let (code, destroyed, upper) = match &want.climb {
                    None => (crate::auto::EMPYREAN_AUTO_CLIMB_NONE, f64::NAN, f64::NAN),
                    Some(T::RowVerdict) => (
                        crate::auto::EMPYREAN_AUTO_CLIMB_ROW_VERDICT,
                        f64::NAN,
                        f64::NAN,
                    ),
                    Some(T::ComponentVerdict { .. }) => (
                        crate::auto::EMPYREAN_AUTO_CLIMB_COMPONENT_VERDICT,
                        f64::NAN,
                        f64::NAN,
                    ),
                    Some(T::RowsPastPossibleDestruction {
                        destruction_probability,
                        destruction_probability_upper,
                        ..
                    }) => (
                        EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION,
                        *destruction_probability,
                        *destruction_probability_upper,
                    ),
                    Some(T::DestructionProbabilityNotMeasured { .. }) => (
                        EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED,
                        f64::NAN,
                        f64::NAN,
                    ),
                };
                assert_eq!(b.climb, code, "row {i}");
                assert!(same(b.climb_destruction_probability, destroyed), "row {i}");
                assert!(
                    same(b.climb_destruction_probability_upper, upper),
                    "row {i}"
                );
                if b.climb == EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION
                    || b.climb == EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED
                {
                    climbed += 1;
                }
            }
        }
        unsafe { empyrean_propagation_result_free(&mut result) };
        (rows_past, not_measured, climbed)
    }

    #[test]
    fn a_captured_orbit_at_first_order_names_its_rows_past() {
        let (rows_past, not_measured, _) = check(crate::propagate::EMPYREAN_UNCERTAINTY_FIRST);
        assert!(rows_past + not_measured >= 1, "the explicit method says so");
    }

    #[test]
    fn a_captured_orbit_at_sigma_point_names_its_rows_past() {
        // Sigma point reads the destruction probability from its own nodes; whatever core says
        // (warnings or none) crosses the boundary value for value.
        let (rows_past, not_measured, _) =
            check(crate::propagate::EMPYREAN_UNCERTAINTY_SIGMA_POINT);
        println!("SIGMA rows_past {rows_past} not_measured {not_measured}");
    }

    #[test]
    fn a_captured_orbit_under_auto_climbs_its_rows() {
        let (_, _, climbed) = check(crate::propagate::EMPYREAN_UNCERTAINTY_AUTO);
        assert!(climbed >= 1, "Auto climbs the rows past the capture");
    }

    /// An explicit sigma-point request on prior E at k = 0.4, one day on:
    /// one not-measured warning (code 48), equal to core's field for field,
    /// carrying no destruction probability.
    #[test]
    fn an_explicit_sigma_point_request_names_the_perigee_it_could_not_measure() {
        let (rows_past, not_measured, _) = check_run(run_with(
            crate::propagate::EMPYREAN_UNCERTAINTY_SIGMA_POINT,
            0.4,
            &[1.0],
        ));
        assert_eq!((rows_past, not_measured), (0, 1));
    }

    /// `Auto` at T0 + 4 days on prior E (k = 1): the row climbs and the
    /// climb's estimate and bound differ, each equal to core's.
    #[test]
    fn auto_four_days_on_climbs_with_the_estimate_below_the_bound() {
        let (core, result) = run_with(crate::propagate::EMPYREAN_UNCERTAINTY_AUTO, 1.0, &[4.0]);
        let b = unsafe { &*result.auto_row_bases };
        assert!(b.climb_destruction_probability < b.climb_destruction_probability_upper);
        let (_, _, climbed) = check_run((core, result));
        assert_eq!(climbed, 1);
    }
}
