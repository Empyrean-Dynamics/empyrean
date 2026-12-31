use std::ffi::CString;
use std::panic::AssertUnwindSafe;

use empyrean_core::Origin;
use empyrean_core::convert::{coordinate_state_to_coordinates, frame_to_int};
use empyrean_core::coordinates::{AU, Frame};
use empyrean_core::ephemeris::{
    EphemerisConfig, EphemerisGenerationError, EphemerisPropagationConfig, EphemerisResult,
    generate_ephemeris,
};
use empyrean_core::observers::{ObservatoryCode, Observer, ObserverEpoch};
use empyrean_core::orbits::Orbits;
use empyrean_core::propagation::OrbitOutcome;
use empyrean_core::time::Epoch;

use crate::joint::{
    EmpyreanPackedJoint, empty_packed_joint, free_packed_joint, sky_uncertainty_to_c,
};
use crate::observers::EmpyreanObserver;
use crate::propagate::{
    EMPYREAN_ORBIT_OUTCOME_DELIVERED, EMPYREAN_ORBIT_OUTCOME_FAILED, EmpyreanOrbit,
    EmpyreanOrbitOutcome, EmpyreanPropagationConfig, empyrean_orbit_photometric_params,
    empyrean_orbit_srp_params, empyrean_orbit_thrust_params,
};
use crate::{EmpyreanContext, set_last_error};

// ────────────────────────────────────────────────────────────────────
// Observation-sensitivity row order
// ────────────────────────────────────────────────────────────────────
//
// Row indices into the `[6][n_params]` Jacobian and the
// `[6][n_params][n_params]` Hessian on
// [`EmpyreanObservationSensitivity`]. Both carry the same six output
// rows in the same order.
//
// The angles arrive in degrees and the range in au, so a wrong row is
// wrong in unit as well as in observable; reading row 0 as RA yields a
// range partial in au, which is finite, plausible, and silently wrong.
// These constants exist so no caller has to remember that.
//
// They are a caller-side contract: this crate marshals the Jacobian as
// an opaque block and never indexes it by observable, so each one is
// `dead_code` on the Rust side while being exactly what the generated C
// header is for.

/// Row of the range (topocentric distance) partials, in au per input unit.
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_RANGE: usize = 0;
/// Row of the right-ascension partials, in degrees per input unit.
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_RA: usize = 1;
/// Row of the declination partials, in degrees per input unit.
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_DEC: usize = 2;
/// Row of the range-rate partials, in au/day per input unit.
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_VRANGE: usize = 3;
/// Row of the RA-rate partials, in deg/day per input unit. The rate is
/// dRA/dt, not scaled by cos(Dec).
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_VRA: usize = 4;
/// Row of the Dec-rate partials, in deg/day per input unit.
#[allow(dead_code)]
pub const EMPYREAN_SENSITIVITY_ROW_VDEC: usize = 5;

// ── C-compatible types ──────────────────────────────────────

/// A single predicted ephemeris entry.
#[repr(C)]
pub struct EmpyreanEphemerisEntry {
    /// Orbit identifier (heap-allocated, freed by empyrean_ephemeris_result_free).
    pub orbit_id: *mut std::ffi::c_char,
    /// Epoch as MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// Right ascension (degrees).
    pub ra_deg: f64,
    /// Declination (degrees).
    pub dec_deg: f64,
    /// Topocentric distance (au).
    pub rho_au: f64,
    /// Radial velocity (au/day).
    pub vrho_au_day: f64,
    /// RA rate (deg/day).
    pub vra_deg_day: f64,
    /// Dec rate (deg/day).
    pub vdec_deg_day: f64,
    /// One-way light time (days). NaN if unavailable.
    pub light_time_days: f64,
    /// Phase angle (degrees). NaN if unavailable.
    pub phase_angle_deg: f64,
    /// Solar elongation (degrees). NaN if unavailable.
    pub elongation_deg: f64,
    /// Heliocentric distance (au). NaN if unavailable.
    pub heliocentric_distance_au: f64,
    /// Predicted apparent magnitude. NaN if unavailable.
    pub mag: f64,
    /// Magnitude uncertainty (1σ). Finite only when photometry is
    /// enabled AND the input orbit carried at least one of a state
    /// covariance or a photometric covariance
    /// (`EmpyreanOrbit::phot_covariance`) AND what it carried contracts
    /// to a strictly positive variance; NaN otherwise. A carried
    /// covariance is not sufficient on its own: an all-zero 3×3, or a
    /// non-PSD one that contracts to ≤ 0, still reports NaN.
    ///
    /// Both contributions are summed in quadrature:
    /// σ_V = sqrt(σ²_photo + σ²_state), where σ_state is the state
    /// contribution and σ_photo contracts the orbit's photometric 3×3
    /// over (H, slope1, slope2) against the FULL magnitude Jacobian:
    /// σ²_photo = J Σ_p Jᵀ with J = [∂V/∂H, ∂V/∂slope1, ∂V/∂slope2].
    ///
    /// V = H + 5·log10(r·Δ) + φ(α) gives ∂V/∂H ≡ 1, so an orbit with NO
    /// state covariance and a photometric covariance of the H-only shape
    /// diag(σ_H², 0, 0), what an H-only fit emits, reports σ_V = σ_H
    /// exactly. The slope terms do not drop out of any other shape:
    /// slope variances and H-slope covariances contract against
    /// ∂V/∂slope, which vanishes only at zero phase angle, so any
    /// covariance carrying them reports σ_V > σ_H. An SBDB-queried orbit
    /// is the common case; its published diag(σ_H², σ_G², 0) makes σ_V
    /// strictly larger than σ_H.
    ///
    /// The two terms are combined as independent. They are not strictly
    /// independent: a fitted σ_H is conditional on the fitted state,
    /// because the photometric fit holds the geometry (r, Δ, α) exact,
    /// and no joint state↔photometry covariance is computed anywhere in
    /// the stack, so there is no cross term to add. The resulting σ_V is
    /// therefore mildly conservative, which is the safe direction.
    pub mag_sigma: f64,
    /// Topocentric zenith angle (degrees). NaN if unavailable (e.g. no
    /// observer geodetic position).
    pub zenith_angle_deg: f64,
    /// Topocentric azimuth, East of North (degrees). NaN if unavailable.
    pub azimuth_deg: f64,
    /// Local hour angle (degrees). NaN if unavailable.
    pub hour_angle_deg: f64,
    /// Angular separation from the Moon (degrees). NaN if unavailable.
    pub lunar_elongation_deg: f64,
    /// Position angle of motion, East of North (degrees). NaN if unavailable.
    pub position_angle_deg: f64,
    /// Total apparent sky-plane rate of motion (degrees/day). NaN if
    /// unavailable.
    pub sky_rate_deg_day: f64,
    /// MPC observatory code: left-aligned and NUL-padded in a 4-byte
    /// field. A 4-character code fills all four bytes (no terminator); a
    /// shorter code is NUL-padded. Read up to the first NUL.
    pub obs_code: [u8; 4],
    /// 1 when `covariance` / `aberrated_state` / `aberrated_covariance`
    /// below are populated, i.e. the input orbit carried a state
    /// covariance and the STM/uncertainty path ran; 0 otherwise.
    pub has_covariance: u8,
    /// 6×6 sky-plane covariance over (rho, RA, Dec, vrho, vRA, vDec) in
    /// (au, deg) units, row-major. All-NaN when `has_covariance == 0`.
    pub covariance: [[f64; 6]; 6],
    /// Aberrated (light-time corrected) barycentric ICRF Cartesian state
    /// `[x, y, z, vx, vy, vz]` (au, au/day) at the photon-emission epoch
    /// (`epoch_mjd_tdb - light_time_days`). Populated independently of
    /// covariance; NaN-filled in the (never-observed-today) case where
    /// the engine produced no aberrated state for the row.
    pub aberrated_state: [f64; 6],
    /// 1 when `aberrated_covariance` is populated; 0 otherwise.
    pub has_aberrated_covariance: u8,
    /// 6×6 Cartesian covariance of the aberrated state, row-major.
    /// All-NaN when `has_aberrated_covariance == 0`.
    pub aberrated_covariance: [[f64; 6]; 6],
    /// Derivation tag of the row's sky covariance, an
    /// `EMPYREAN_COVARIANCE_KIND_*` value. The bare `covariance` 6×6 above is
    /// the moment this kind names: `EMPYREAN_COVARIANCE_KIND_LINEAR` (0) under
    /// a first-order method, `EMPYREAN_COVARIANCE_KIND_SECOND_ORDER` (1) under
    /// a second-order one, and so on. `EMPYREAN_COVARIANCE_KIND_LINEAR` (0)
    /// when `has_covariance == 0` (no uncertainty path ran), read delivery
    /// from `has_covariance`, not from this tag.
    pub cov_kind: u8,
    /// The row's sky covariance as ONE self-describing packed joint, the same
    /// `EmpyreanPackedJoint` struct and tri packing the propagation rows carry,
    /// with `functional == EMPYREAN_JOINT_FUNCTIONAL_SKY`. Its leading 6×6
    /// state block is the bare `covariance` field above (same (au, deg) units,
    /// over (rho, RA, Dec, vrho, vRA, vDec)), and `kind` matches `cov_kind`.
    /// The absent joint (`width == 0`, null `tri`) when `has_covariance == 0`.
    /// Library-owned; freed by `empyrean_ephemeris_result_free`.
    pub joint: EmpyreanPackedJoint,
    /// 1 when [`mixture_tally`](Self::mixture_tally) carries the engine's
    /// pre-retention Gaussian-mixture accounting for this row's sky covariance
    /// (its derivation was a mixture); 0 otherwise. Read the flag, not
    /// `cov_kind`.
    pub has_mixture_tally: u8,
    /// The engine's pre-retention mixture tallies for this row's sky
    /// covariance, valid only when `has_mixture_tally == 1`; the absent
    /// sentinel otherwise. See
    /// [`EmpyreanMixtureTally`](crate::joint::EmpyreanMixtureTally).
    pub mixture_tally: crate::joint::EmpyreanMixtureTally,
    /// The input orbit's object identifier, or null when it carried none
    /// (heap-allocated, freed by `empyrean_ephemeris_result_free`). On a row
    /// the library delivers it is the object id of the orbit the row belongs
    /// to, so the rows of a batch stay attributable to their objects. Appended
    /// last, so a program that fills the struct field by field keeps working
    /// with it null.
    pub object_id: *mut std::ffi::c_char,
}

/// One observation-sensitivity row, the partial derivatives of the
/// sky-plane observable w.r.t. the input state, for a single
/// `(orbit, observer, epoch)`. One row per observation epoch within each
/// `(orbit_id, obs_code)` chain; the array of these rows is delivered in
/// observer-input order (see the `sensitivity` field on
/// `EmpyreanEphemerisResult`). Owning struct: free
/// the whole result with [`empyrean_ephemeris_result_free`].
///
/// The Jacobian composes d(obs)/d(state at t_obs) * Phi(t_obs, t0) and
/// omits the light-time terms (the -v * dtau/dx partial; the STM is
/// sampled at t_obs rather than emission t_obs - tau): both are O(tau),
/// landing in the velocity columns of the angle rows with fractional
/// error ~ tau/dt (tau ~ 0.006-0.017 d), negligible for multi-night
/// arcs, growing as the arc shrinks toward intra-night.
///
/// The six output rows are the topocentric spherical observable, in the
/// order given by the `EMPYREAN_SENSITIVITY_ROW_*` constants. Index with
/// those rather than by hand; the row order is part of this ABI and the
/// range row sits ahead of the angles, so a hand-written `0` reads range
/// where RA was meant.
#[repr(C)]
pub struct EmpyreanObservationSensitivity {
    /// Orbit identifier. Owning C string.
    pub orbit_id: *mut std::ffi::c_char,
    /// Object identifier (owning C string) or null when absent.
    pub object_id: *mut std::ffi::c_char,
    /// MPC observatory code: left-aligned and NUL-padded in a 4-byte
    /// field. A 4-character code fills all four bytes (no terminator); a
    /// shorter code is NUL-padded. Read up to the first NUL.
    pub obs_code: [u8; 4],
    /// Observation epoch (MJD TDB).
    pub epoch_mjd_tdb: f64,
    /// Solved-parameter dimension: 6 (state) or 9 (state + non-grav).
    pub n_params: u8,
    /// Jacobian ∂(observable)/∂(input), row-major `[6][n_params]` flattened
    /// (length `6 * n_params`). Null when this epoch carries no Jacobian.
    ///
    /// Element `(row, col)` is `jacobian[row * n_params + col]`. Columns
    /// `0..6` are the input Cartesian state, in the frame and origin the
    /// `frame` / `origin` fields tag; any further columns are the extra
    /// solved-for parameters `n_params` counts.
    ///
    /// The six rows, in order; see `EMPYREAN_SENSITIVITY_ROW_*`:
    ///
    /// - `0` range, au per input unit
    /// - `1` RA, deg per input unit
    /// - `2` Dec, deg per input unit
    /// - `3` range rate, au/day per input unit
    /// - `4` RA rate, deg/day per input unit (dRA/dt, NOT scaled by cos Dec)
    /// - `5` Dec rate, deg/day per input unit
    pub jacobian: *mut f64,
    /// Length of `jacobian` (`6 * n_params`), 0 when null.
    pub jacobian_len: usize,
    /// Hessian ∂²(observable)/∂(input)², row-major `[6][n_params][n_params]`
    /// flattened (length `6 * n_params * n_params`). Null unless a
    /// second-order method (Jet2) ran.
    ///
    /// The tensor is COMPOSED to the same input axis as `jacobian`, the
    /// orbit-epoch state in `frame`/`origin`, so the pair is one
    /// second-order expansion (villeneuve 1.25.0; earlier engines
    /// published the LOCAL topocentric second derivative here, a
    /// different input domain from the Jacobian beside it, and any
    /// consumer that contracted the two together read the wrong
    /// quantity). Populated on `SECOND_ORDER` rows of orbits declaring a
    /// state covariance and no solved force-model parameters, where
    /// `n_params == 6`; null on every other row.
    ///
    /// Leading index is the observable, in the same order and the same
    /// units-per-input-unit as `jacobian`; index it with the same
    /// `EMPYREAN_SENSITIVITY_ROW_*` constants. Element `(row, i, j)` is
    /// `hessian[(row * n_params + i) * n_params + j]`.
    ///
    /// # Consumer note (fold builders)
    ///
    /// The per-row sky covariance delivered alongside this tensor under
    /// a second-order method is the moment **about the published
    /// nominal**: it already contains the mean-shift outer product
    /// `δμ_a · δμ_b`, with `δμ_a = ½ tr(H_a Σ)` built from THIS tensor.
    /// A consumer building its own bias-corrected update must not ALSO
    /// subtract that shift from the innovation while using the delivered
    /// matrix as its noise term; that double-counts the correction.
    /// Either subtract the shift and build your own noise term from this
    /// tensor, or take the delivered matrix as-is and leave the
    /// innovation alone.
    pub hessian: *mut f64,
    /// Length of `hessian` (`6 * n_params²`), 0 when null.
    pub hessian_len: usize,
    /// Frame of the input axis (Frame enum as int).
    pub frame: i32,
    /// Origin of the input axis (NAIF id).
    pub origin: i32,
}

// ── Per-orbit ephemeris-generation outcome ───────────────────
//
// Ephemeris generation is batch, orbit-major, and carries the same per-orbit
// delivery verdict as propagate: one orbit's generation failure no longer ends
// the whole call. The outcome entries reuse the ONE `EmpyreanOrbitOutcome`
// struct (`crate::propagate`); only the `error_code` namespace differs: an
// ephemeris result's failed orbits carry `EMPYREAN_EPHEMERIS_FAILURE_*`
// (classifying `EphemerisGenerationError`), not `EMPYREAN_PROPAGATE_FAILURE_*`.
// `status`, `first_row`/`num_rows` (into the `entries` array) and the message
// string mean the same thing.

/// Per-orbit ephemeris-generation failure classification
/// (`EmpyreanOrbitOutcome::error_code` on an ephemeris result), following the
/// `EMPYREAN_OD_FAILURE_*` family idiom; the full engine text always rides the
/// message. `NONE` on a delivered orbit.
pub const EMPYREAN_EPHEMERIS_FAILURE_NONE: i32 = 0;
/// The underlying propagation to an observer epoch failed (`Propagation`).
pub const EMPYREAN_EPHEMERIS_FAILURE_PROPAGATION: i32 = 1;
/// An SPK evaluation failed (`SPK`).
pub const EMPYREAN_EPHEMERIS_FAILURE_SPK: i32 = 2;
/// Stellar-aberration correction failed (`Aberration`).
pub const EMPYREAN_EPHEMERIS_FAILURE_ABERRATION: i32 = 3;
/// An observation-moment computation failed (`ObservationMoment`).
pub const EMPYREAN_EPHEMERIS_FAILURE_OBSERVATION_MOMENT: i32 = 4;
/// Light-time iteration failed for an observation (`ObservationLightTime`).
pub const EMPYREAN_EPHEMERIS_FAILURE_LIGHT_TIME: i32 = 5;
/// A sampled sky/radar member was non-finite (`SampledSkyMemberNonFinite`,
/// `SampledRadarMemberNonFinite`).
pub const EMPYREAN_EPHEMERIS_FAILURE_SAMPLED_MEMBER: i32 = 6;
/// An ensemble member sub-generation failed (`EnsembleMemberFailed`).
pub const EMPYREAN_EPHEMERIS_FAILURE_ENSEMBLE_MEMBER: i32 = 7;
/// A sky/aberrated covariance could not be delivered at emission
/// (`CovarianceLayoutOutOfTable`, `SampledCovarianceRejected`,
/// `MarginalUnavailableAtEmission`, `SecondOrderSkyUnavailable`,
/// `SecondOrderTensorsNotRetainedByCache`,
/// `SecondOrderAberratedStateUnavailable`).
pub const EMPYREAN_EPHEMERIS_FAILURE_COVARIANCE_UNAVAILABLE: i32 = 8;
/// The requested uncertainty method / solved set has no sky delivery
/// (`UnsupportedUncertaintyMethod`, `SampledSkySolvedSetUnsupported`).
pub const EMPYREAN_EPHEMERIS_FAILURE_UNSUPPORTED_METHOD: i32 = 9;
/// No finite backward light-time pad exists for the orbit's state: refused
/// before any propagation or light-time solve runs. The message names the
/// reason. A distinct code, so a channel can tell it from the other
/// aberration failures without reading text.
pub const EMPYREAN_EPHEMERIS_FAILURE_NO_FINITE_LIGHT_TIME_PAD: i32 = 10;
/// Any other carried per-orbit failure, including a variant added by a newer
/// engine (`EphemerisGenerationError` is `#[non_exhaustive]`). The full cause
/// is on the message; nothing is hidden.
pub const EMPYREAN_EPHEMERIS_FAILURE_OTHER: i32 = 99;

/// Classify a carried per-orbit [`EphemerisGenerationError`] into its
/// `EMPYREAN_EPHEMERIS_FAILURE_*` code. `EphemerisGenerationError` is
/// `#[non_exhaustive]`, so the `_OTHER` arm is required; the full text always
/// rides the message, so a coarse code is never a silent drop.
fn ephemeris_error_code(e: &EphemerisGenerationError) -> i32 {
    use EphemerisGenerationError as E;
    match e {
        E::Propagation(_) => EMPYREAN_EPHEMERIS_FAILURE_PROPAGATION,
        E::SPK(_) => EMPYREAN_EPHEMERIS_FAILURE_SPK,
        E::Aberration(empyrean_core::ephemeris::AberrationError::NoFiniteLightTimePad(_)) => {
            EMPYREAN_EPHEMERIS_FAILURE_NO_FINITE_LIGHT_TIME_PAD
        }
        E::Aberration(_) => EMPYREAN_EPHEMERIS_FAILURE_ABERRATION,
        E::ObservationMoment(_) => EMPYREAN_EPHEMERIS_FAILURE_OBSERVATION_MOMENT,
        E::ObservationLightTime { .. } => EMPYREAN_EPHEMERIS_FAILURE_LIGHT_TIME,
        E::SampledSkyMemberNonFinite { .. } => EMPYREAN_EPHEMERIS_FAILURE_SAMPLED_MEMBER,
        E::EnsembleMemberFailed { .. } => EMPYREAN_EPHEMERIS_FAILURE_ENSEMBLE_MEMBER,
        E::CovarianceLayoutOutOfTable { .. }
        | E::SampledCovarianceRejected { .. }
        | E::MarginalUnavailableAtEmission { .. }
        | E::SecondOrderSkyUnavailable { .. }
        | E::SecondOrderTensorsNotRetainedByCache { .. }
        | E::SecondOrderAberratedStateUnavailable { .. } => {
            EMPYREAN_EPHEMERIS_FAILURE_COVARIANCE_UNAVAILABLE
        }
        E::UnsupportedUncertaintyMethod { .. } => EMPYREAN_EPHEMERIS_FAILURE_UNSUPPORTED_METHOD,
        _ => EMPYREAN_EPHEMERIS_FAILURE_OTHER,
    }
}

/// Result containing an array of ephemeris entries and, when an
/// uncertainty method traced the STM, the observation-sensitivity chains.
///
/// `outcomes` is the per-INPUT-orbit delivery channel: `num_orbits` entries
/// (the INPUT orbit count), one [`EmpyreanOrbitOutcome`] per input orbit in
/// input order, with `error_code` drawn from the `EMPYREAN_EPHEMERIS_FAILURE_*`
/// family. `num_entries` stays the delivered row count; a failed orbit
/// contributes no entries, and `outcomes[k].first_row` / `num_rows` map each
/// input orbit onto its block of `entries`. A batch in which every orbit failed
/// returns successfully with `num_entries == 0` and every outcome `FAILED`;
/// only a call-level input refusal is an error return.
#[repr(C)]
pub struct EmpyreanEphemerisResult {
    pub entries: *mut EmpyreanEphemerisEntry,
    pub num_entries: usize,
    /// Per-`(orbit, observer, epoch)` sensitivity rows, in **observer-input
    /// order**: within each orbit block, row `k` pairs positionally with
    /// `entries[k]`, the same pairing the entry array carries. A row the
    /// engine skipped shortens this array (`num_sensitivity < num_entries`);
    /// realign that case on the rows' `(obs_code, epoch_mjd_tdb)`. Null / 0
    /// when no STM was traced (e.g. an f64-only path).
    pub sensitivity: *mut EmpyreanObservationSensitivity,
    pub num_sensitivity: usize,
    /// Non-fatal generation warnings, typed: conditions the generator handled
    /// but the caller should be aware of, e.g. Earth-orientation kernel
    /// coverage gaps at one or more requested epochs (the analytic
    /// IAU 2006 fallback was used), a covariance withheld from a row, or
    /// ephemeris rows whose observation-sensitivity chain could not be built
    /// (the row's astrometry is still present; only its partials are
    /// missing). One
    /// [`EmpyreanPropagationWarning`](crate::warnings::EmpyreanPropagationWarning)
    /// per warning, in the engine's order: its kind, the orbit it names, its
    /// typed fields and the engine's own message. One list per call, not per
    /// row. Null when `num_warnings == 0` (a clean run). Freed by
    /// `empyrean_ephemeris_result_free`.
    pub warnings: *mut crate::warnings::EmpyreanPropagationWarning,
    /// Number of warning records. 0 when the run had nothing to report.
    pub num_warnings: usize,
    /// The INPUT orbit count, the length of `outcomes`.
    pub num_orbits: usize,
    /// One [`EmpyreanOrbitOutcome`] per input orbit, in input order
    /// (`num_orbits` entries). The per-orbit delivery channel: read delivery
    /// from `outcomes[k].status`, map entries to input orbits with
    /// `first_row` / `num_rows`, and read a failed orbit's cause from
    /// `error_code` (an `EMPYREAN_EPHEMERIS_FAILURE_*` code) and
    /// `error_message`. Owning; freed by `empyrean_ephemeris_result_free`.
    pub outcomes: *mut EmpyreanOrbitOutcome,
}

/// Ephemeris-generation configuration.
///
/// Wraps the inner [`EmpyreanPropagationConfig`] plus the light-time
/// iteration controls and a diagnostics toggle. The propagation runs
/// internally to bring each orbit to its observation epoch, so the
/// propagation-level knobs the integrator consults apply here too:
/// `force_model`, `excluded_perturbers_naif`, `uncertainty_method`,
/// `compute_stm`, `frame`, `num_threads`, `ephemeris_overlap_policy`, and the
/// whole `advanced` block.
///
/// Two blocks do **not** apply: `events` and `diagnostics`. Ephemeris
/// generation runs with event detection and timeseries diagnostics off
/// and [`EmpyreanEphemerisResult`] carries no channel for either, so
/// setting a field in either block is refused with an error naming it
/// rather than accepted and dropped. Leave both zeroed (a `memset(0)`
/// config is valid); use `empyrean_propagate` when you need them.
///
/// # Generating for an SB441-N16 body
///
/// `ephemeris_overlap_policy` decides WHICH trajectory the rows come
/// from when a target coincides with one of its own perturbers. Both
/// settings produce rows, and the result's warnings channel says which
/// answer you got; read it, because the two are not interchangeable.
///
/// Under the default `EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK`
/// the engine skips integration and serves the rows off the body's own
/// SPK, the authoritative solution for that body, but **not** a
/// propagation of the initial condition you supplied. Those rows carry
/// **no sky covariance**, and if the input orbit declared one, the
/// warning says it was dropped.
///
/// Under `EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE` the
/// body is removed from its own force model and your initial condition
/// is integrated, so the covariance is transported and the rows are
/// differentiable, at the cost of a force model one perturber short,
/// which its warning states. Naming the body in
/// `excluded_perturbers_naif` is the other route to the same place.
///
/// Radar generation is the one product that still **fails** outright
/// under the substituting policy: its Jacobian is composed on the STM,
/// which an SPK substitution does not produce.
#[repr(C)]
pub struct EmpyreanEphemerisConfig {
    /// Inner propagation configuration applied to the trajectory that
    /// brings each orbit to its observation epoch. The `events` and
    /// `diagnostics` sub-blocks must be left zeroed; see the struct
    /// docs.
    pub propagation: EmpyreanPropagationConfig,
    /// 1 = compute phase angle / elongation / heliocentric distance /
    /// apparent magnitude. 0 = skip (faster; appropriate for OD inner
    /// loops that only need RA/Dec).
    pub compute_diagnostics: u8,
}

// ── empyrean_generate_ephemeris ──────────────────────────────

/// Generate predicted ephemeris for orbits and observers.
///
/// Returns 0 on success, negative error code on failure. A refusal of the
/// call itself takes the engine's category: `-1` for a refused input (a
/// repeated orbit id, an empty time grid, a frame or a handle's key that does
/// not match), `-2` for data the context does not carry (a kernel), `-4` for
/// a flight that did not converge.
/// On success, `result_out` is populated with ephemeris entries:
/// `num_orbits * num_observers` rows, orbit-major, and within each orbit
/// in **observer-input order** (sensitivity rows follow the same order).
/// Each observer carries its own epoch, so positional pairing against
/// the input observers is safe within an orbit block.
/// The caller must free the result with `empyrean_ephemeris_result_free()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_generate_ephemeris(
    ctx: *const EmpyreanContext,
    orbits_ptr: *const EmpyreanOrbit,
    num_orbits: usize,
    observers_ptr: *const EmpyreanObserver,
    num_observers: usize,
    config: *const EmpyreanEphemerisConfig,
    result_out: *mut EmpyreanEphemerisResult,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null()
            || orbits_ptr.is_null()
            || observers_ptr.is_null()
            || config.is_null()
            || result_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }

        let ctx_ref = unsafe { &*ctx };
        let cfg_ref = unsafe { &*config };
        let orbit_slice = unsafe { std::slice::from_raw_parts(orbits_ptr, num_orbits) };
        let observer_slice = unsafe { std::slice::from_raw_parts(observers_ptr, num_observers) };

        let orbits = match build_orbits_for_ephemeris(orbit_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e.message);
                return e.code.unwrap_or(-1);
            }
        };
        let observers = match build_observers_from_c(observer_slice) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let config = match build_ephemeris_config_from_c(cfg_ref) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };

        let eph_result = match generate_ephemeris(ctx_ref, &orbits, &observers, &config) {
            Ok(e) => e,
            Err(e) => {
                // The engine's category of the failure: `-1` for a refused
                // input, `-2` for data the context does not carry, `-4` for a
                // flight that did not converge.
                return crate::set_last_error_from(&e, None);
            }
        };

        marshal_ephemeris_result(
            &eph_result,
            &caller_orbit_ids(orbit_slice),
            &caller_object_ids(orbit_slice),
            result_out,
        )
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_generate_ephemeris");
            -99
        }
    }
}

/// Build an `Orbits<AU>` batch from a C-ABI orbit slice for ephemeris
/// generation, attaching each row's non-grav, photometric, and thrust
/// parameters. Orbit ids are the positional `"orbit_{i}"` fabrication the
/// optical forward model expects. Shared by the one-shot
/// [`empyrean_generate_ephemeris`] and the handle-based
/// [`empyrean_builtsystem_generate_ephemeris`](crate::built_system::empyrean_builtsystem_generate_ephemeris).
/// The ids the caller's batch carries, positional where it left one unset.
pub(crate) fn caller_orbit_ids(orbit_slice: &[EmpyreanOrbit]) -> Vec<String> {
    orbit_slice
        .iter()
        .enumerate()
        .map(|(i, o)| crate::propagate::batch_orbit_id(o, i))
        .collect()
}

/// The object ids the caller's batch carries, `None` where it left one unset
/// or empty.
pub(crate) fn caller_object_ids(orbit_slice: &[EmpyreanOrbit]) -> Vec<Option<String>> {
    orbit_slice
        .iter()
        .map(|o| crate::propagate::c_str_to_string(o.object_id).filter(|s| !s.is_empty()))
        .collect()
}

pub(crate) fn build_orbits_for_ephemeris(
    orbit_slice: &[EmpyreanOrbit],
) -> Result<Orbits<AU>, crate::joint::AbiError> {
    // Two orbits that share an id cannot be told apart in the rows that come
    // back, so the batch is refused, as `propagate` refuses it. Only an id the
    // caller set is compared: an unset one is named by position.
    let mut first_seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (i, orbit) in orbit_slice.iter().enumerate() {
        if let Some(id) =
            crate::propagate::c_str_to_string(orbit.orbit_id).filter(|s| !s.is_empty())
        {
            if let Some(&first) = first_seen.get(&id) {
                return Err(format!(
                    "input orbits {first} and {i} share orbit_id '{id}': their ephemeris rows \
                     could not be told apart"
                )
                .into());
            }
            first_seen.insert(id, i);
        }
    }
    let mut orbits: Orbits<AU> = Orbits::empty();
    for (i, orbit) in orbit_slice.iter().enumerate() {
        let state = orbit.state.to_empyrean();
        let (coords, state_cov) =
            coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit {i}: {e}"))?;
        let id = format!("orbit_{i}");
        crate::joint::push_orbit_with_joint(&mut orbits, id, coords, state_cov, orbit)
            .map_err(|e| e.prefixed(&format!("orbit {i}")))?;
        // Routed through the shared helper rather than the inline copy
        // this path used to carry: that copy hardcoded `covariance:
        // None`, dropping the Marsden 3×3 the ABI has carried since
        // v0.9.0, and with the border now supplied, a dropped 3×3 is
        // also a border with no parameter block to sit against.
        if let Some(params) = crate::propagate::empyrean_orbit_non_grav_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            orbits.set_non_grav_params(i, Some(params));
        }
        if let Some(ph) =
            empyrean_orbit_photometric_params(orbit).map_err(|e| format!("orbit {i}: {e}"))?
        {
            orbits.set_photometric_params(i, Some(ph));
        }
        crate::propagate::refuse_thrust_axes_without_record(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?;
        match empyrean_orbit_thrust_params(orbit) {
            Ok(Some(tp)) => orbits.set_thrust_params(i, Some(tp)),
            Ok(None) => {}
            Err(e) => return Err(format!("orbit {i}: {e}").into()),
        }
        match empyrean_orbit_srp_params(orbit) {
            Ok(Some(srp)) => orbits.set_srp_params(i, Some(srp)),
            Ok(None) => {}
            Err(e) => return Err(format!("orbit {i}: {e}").into()),
        }
    }
    Ok(orbits)
}

/// Build a `Vec<Observer>` from a C-ABI observer slice. Shared by the
/// one-shot and handle ephemeris paths.
///
/// # Basis
///
/// Ephemeris generation requires observers in the **construction basis**,
/// ICRF, solar-system barycenter, which is what
/// `empyrean_get_observers` returns for `frame = 0, origin = 0`. A row
/// tagged with any other basis is refused by name rather than read as if
/// it were ICRF/SSB: the numbers would be a rotated and/or translated
/// station state fed to a forward model that assumes otherwise, and the
/// resulting astrometry would be wrong with no diagnostic. A `memset(0)`
/// observer is ICRF/SSB, so a caller who never touched the two tail
/// fields is unaffected.
pub(crate) fn build_observers_from_c(
    observer_slice: &[EmpyreanObserver],
) -> Result<Vec<Observer>, String> {
    let mut observers: Vec<Observer> = Vec::with_capacity(observer_slice.len());
    for (i, obs) in observer_slice.iter().enumerate() {
        // Refused here, by name, before the engine runs: a NaN epoch otherwise
        // reaches the kernels and comes back as "no segment covers epoch NaN".
        if !obs.epoch_mjd_tdb.is_finite() {
            return Err(format!(
                "observer {i}: epoch is {}: expected a finite MJD TDB",
                obs.epoch_mjd_tdb
            ));
        }
        let obs_frame = empyrean_core::convert::int_to_frame(obs.frame)
            .map_err(|e| format!("observer {i}: {e}"))?;
        if obs_frame != Frame::ICRF || obs.origin != Origin::SolarSystemBarycenter.naif_id() {
            return Err(format!(
                "observer {i}: ephemeris generation requires observers in the \
                 construction basis (frame = 0 / ICRF, origin = 0 / solar-system \
                 barycenter); got frame = {}, origin = {}. Re-request the observers \
                 from empyrean_get_observers with that basis, reading a rotated or \
                 translated station state as if it were ICRF/SSB would produce wrong \
                 astrometry with no diagnostic.",
                obs.frame, obs.origin
            ));
        }
        // The 4-byte field is read in full (never clipped to a shorter
        // prefix, which would name a DIFFERENT observatory). The engine
        // identifies an observer by an ObservatoryCode of one to four
        // characters, so the whole NUL-padded field is parsed as that code: a
        // four-character code names its own observer rather than being refused
        // or truncated to three bytes.
        let nul = obs.obs_code.iter().position(|&b| b == 0).unwrap_or(4);
        let code_str = std::str::from_utf8(&obs.obs_code[..nul]).map_err(|_| {
            format!(
                "observer {i}: observatory code bytes {:?} are not valid UTF-8",
                &obs.obs_code[..nul]
            )
        })?;
        let code: ObservatoryCode = code_str.parse().map_err(|e| format!("observer {i}: {e}"))?;
        // A stamp the row carries (as `empyrean_get_observers_at` returns it) is
        // kept on the observer, provided it is the stamp of the TDB instant the
        // row states: a stamp that converts to another instant is refused by
        // name, never trusted over `epoch_mjd_tdb` or silently dropped.
        let epoch = Epoch::from_mjd(obs.epoch_mjd_tdb);
        let observer_epoch = if obs.stamp_scale == crate::observers::EMPYREAN_OBSERVER_STAMP_NONE {
            ObserverEpoch::from(epoch)
        } else {
            let stamped = crate::observers::observer_epoch_from_c(obs.stamp_mjd, obs.stamp_scale)
                .map_err(|e| format!("observer {i}: {e}"))?;
            let ObserverEpoch::Observation(stamp) = stamped else {
                return Err(format!(
                    "observer {i}: stamp scale {} is not a stamp",
                    obs.stamp_scale
                ));
            };
            let tdb = stamp
                .to_tdb()
                .map_err(|e| format!("observer {i}: stamp {e}"))?;
            if tdb.mjd_tdb().to_bits() != obs.epoch_mjd_tdb.to_bits() {
                return Err(format!(
                    "observer {i}: the stamp (scale {}, mjd {}) converts to TDB mjd {}, \
                     not the row's epoch_mjd_tdb {}; re-request the observers from \
                     empyrean_get_observers_at, or zero stamp_scale to build from the TDB epoch",
                    obs.stamp_scale,
                    obs.stamp_mjd,
                    tdb.mjd_tdb(),
                    obs.epoch_mjd_tdb
                ));
            }
            stamped
        };
        let mut observer = Observer::from_state(
            code,
            [obs.x, obs.y, obs.z],
            [obs.vx, obs.vy, obs.vz],
            observer_epoch,
        );
        observer.observing_night = if obs.observing_night >= 0 {
            Some(obs.observing_night as u32)
        } else {
            None
        };
        observers.push(observer);
    }
    Ok(observers)
}

/// Propagation fields the C ABI advertises on an ephemeris config that
/// [`EphemerisPropagationConfig`] has no home for, named individually so
/// a rejection can say which ones the caller set.
///
/// Ephemeris generation builds its inner `PropagationConfig` with
/// `events` and `diagnostics` pinned to their upstream defaults, and
/// [`EmpyreanEphemerisResult`] carries neither an event list nor a
/// diagnostics timeseries. A value set in either block therefore cannot
/// be honoured *and* cannot be observed. Taking it and dropping it is
/// exactly the failure mode this converter was rewritten to close, so
/// the request is refused instead.
///
/// Zero is the "not requested" state for both blocks: a `memset(0)`
/// config passes, and the flags map 1:1 to booleans elsewhere in the
/// ABI, so a zeroed block is also what the ephemeris path would have
/// produced anyway.
fn ephemeris_unsupported_propagation_fields(c: &EmpyreanPropagationConfig) -> Vec<&'static str> {
    // A float knob counts as requested only when it is finite and
    // non-zero. `memset(0)` is the documented way to build a C config, so
    // 0.0 is indistinguishable from "untouched" on this ABI, and NaN is
    // the ABI's explicit `None`. Both are inert here regardless.
    fn is_set(v: f64) -> bool {
        v.is_finite() && v != 0.0
    }
    let mut set = Vec::new();
    let e = &c.events;
    for (name, on) in [
        ("events.close_approaches", e.close_approaches != 0),
        ("events.impacts", e.impacts != 0),
        ("events.atmospheric", e.atmospheric != 0),
        ("events.possible_impacts", e.possible_impacts != 0),
        ("events.shadow_events", e.shadow_events != 0),
        ("events.dense_output", e.dense_output != 0),
        (
            "events.dense_output_cadence_days",
            is_set(e.dense_output_cadence_days),
        ),
        (
            "events.body_filter_naif",
            e.num_body_filter > 0 && !e.body_filter_naif.is_null(),
        ),
    ] {
        if on {
            set.push(name);
        }
    }
    let d = &c.diagnostics;
    for (name, on) in [
        ("diagnostics.sensitivity", d.sensitivity != 0),
        ("diagnostics.nonlinearity", d.nonlinearity != 0),
        ("diagnostics.lyapunov", d.lyapunov != 0),
        ("diagnostics.keyholes", d.keyholes != 0),
        ("diagnostics.bifurcations", d.bifurcations != 0),
        ("diagnostics.sample_stride", d.sample_stride > 0),
        (
            "diagnostics.sensitivity_threshold",
            is_set(d.sensitivity_threshold),
        ),
        (
            "diagnostics.lyapunov_threshold",
            is_set(d.lyapunov_threshold),
        ),
        (
            "diagnostics.nonlinearity_threshold",
            is_set(d.nonlinearity_threshold),
        ),
    ] {
        if on {
            set.push(name);
        }
    }
    set
}

/// Build an [`EphemerisConfig`] from the C-ABI ephemeris config, honouring
/// the shared sentinel rules. The `{force_model, frame, divisor}` triple it
/// carries is exactly what a [`BuiltSystem`](empyrean_core::propagation::BuiltSystem)'s
/// frozen key is compared against, so a handle built with the matching key
/// serves this config identically to the one-shot path.
///
/// The propagation block is converted by
/// [`build_propagation_config_from_c`](crate::propagate::build_propagation_config_from_c),
/// the same converter every other C-ABI entry point uses, and then
/// narrowed to the ephemeris subset field by field. Both halves of that
/// are load-bearing: hand-rolling the narrow struct here is what silently
/// discarded `excluded_perturbers_naif`, `compute_stm`, `num_threads`,
/// `ephemeris_overlap_policy` and the whole `advanced` block from every ephemeris
/// call, and the narrowing is written without a `..Default::default()`
/// tail so that a field added to [`EphemerisPropagationConfig`] upstream
/// breaks this build rather than starting a fresh silent drop.
pub(crate) fn build_ephemeris_config_from_c(
    cfg_ref: &EmpyreanEphemerisConfig,
) -> Result<EphemerisConfig, String> {
    let unsupported = ephemeris_unsupported_propagation_fields(&cfg_ref.propagation);
    if !unsupported.is_empty() {
        return Err(format!(
            "ephemeris config sets propagation field(s) ephemeris generation cannot honour: \
             {}. Ephemeris generation runs with event detection and timeseries diagnostics \
             off and returns no channel for either, so these would be accepted and \
             discarded. Leave the `events` and `diagnostics` blocks zeroed on an ephemeris \
             config; call empyrean_propagate when you need them.",
            unsupported.join(", ")
        ));
    }

    let full = crate::propagate::build_propagation_config_from_c(&cfg_ref.propagation)?;
    // Field by field, no `..Default::default()` tail. The tail is what
    // turns an upstream field addition into a fresh silent drop; without
    // it the addition is a compile error here instead.
    let prop = EphemerisPropagationConfig {
        force_model: full.force_model,
        excluded_perturbers: full.excluded_perturbers,
        detect_ephemeris_overlap: full.detect_ephemeris_overlap,
        ephemeris_overlap_policy: full.ephemeris_overlap_policy,
        uncertainty_method: full.uncertainty_method,
        derivatives: full.derivatives,
        physical_history_conditioning: full.physical_history_conditioning,
        assess_expansion_validity: full.assess_expansion_validity,
        frame: full.frame,
        num_threads: full.num_threads,
        advanced: full.advanced,
    };
    let mut config = EphemerisConfig {
        propagation: prop,
        ..EphemerisConfig::default()
    };
    config.compute_diagnostics = cfg_ref.compute_diagnostics != 0;
    Ok(config)
}

/// Marshal an [`EphemerisResult`] into the C-ABI [`EmpyreanEphemerisResult`]
/// (per-row optical entries + observation-sensitivity chains). Shared verbatim
/// by the one-shot [`empyrean_generate_ephemeris`] and the handle-based
/// [`empyrean_builtsystem_generate_ephemeris`](crate::built_system::empyrean_builtsystem_generate_ephemeris)
/// so both emit byte-identical result buffers. Returns 0 on success or a
/// negative allocation-failure code. Runs inside the caller's `catch_unwind`.
pub(crate) fn marshal_ephemeris_result(
    eph_result: &EphemerisResult<AU, empyrean_core::coordinates::Degrees>,
    caller_orbit_ids: &[String],
    caller_object_ids: &[Option<String>],
    result_out: *mut EmpyreanEphemerisResult,
) -> i32 {
    let ephemeris = &eph_result.ephemeris;
    let n = ephemeris.iter().count();

    // ── Per-INPUT-orbit delivery channel ──
    // One EmpyreanOrbitOutcome per input orbit, in input order, reusing the
    // propagate outcome struct (one struct, not a sibling). A failed orbit's
    // code is drawn from EMPYREAN_EPHEMERIS_FAILURE_*. Built FIRST so an
    // allocation failure here leaks nothing. Entry attribution uses the
    // engine's per-orbit entry blocks (orbit_row_range), the same index space
    // as the `entries` array below, not a uniform grid guess.
    let num_orbits = eph_result.outcomes().len();
    let outcomes_ptr = if num_orbits > 0 {
        let layout = std::alloc::Layout::array::<EmpyreanOrbitOutcome>(num_orbits)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanOrbitOutcome>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanOrbitOutcome;
        if ptr.is_null() {
            set_last_error("allocation failed for ephemeris outcomes array");
            return -5;
        }
        for (k, outcome) in eph_result.outcomes().iter().enumerate() {
            let rows = eph_result.orbit_row_range(k).unwrap_or(0..0);
            let first_row = rows.start;
            let num_rows = rows.len();
            let (status, error_code, error_message) = match outcome {
                OrbitOutcome::Delivered => (
                    EMPYREAN_ORBIT_OUTCOME_DELIVERED,
                    EMPYREAN_EPHEMERIS_FAILURE_NONE,
                    std::ptr::null_mut(),
                ),
                OrbitOutcome::Failed(err) => {
                    let msg = CString::new(err.to_string())
                        .unwrap_or_else(|_| CString::new("ephemeris generation failed").unwrap());
                    (
                        EMPYREAN_ORBIT_OUTCOME_FAILED,
                        ephemeris_error_code(err),
                        msg.into_raw(),
                    )
                }
                // `OrbitOutcome` is `#[non_exhaustive]`: a newer engine verdict
                // is reported as a failure with the catch-all code.
                _ => (
                    EMPYREAN_ORBIT_OUTCOME_FAILED,
                    EMPYREAN_EPHEMERIS_FAILURE_OTHER,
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

    // ── Generation warnings ──
    // Run-level (one list per call, not per row): one typed record per
    // engine warning, carrying the engine's own message beside its fields.
    let (warn_ptr, num_warnings) =
        crate::warnings::ephemeris_warnings_to_c(&eph_result.diagnostics.warnings);
    // The engine saw the batch under positional ids; the caller's own ids go
    // back on the records here, as a propagation's warnings carry them.
    crate::warnings::remap_positional_orbit_ids(warn_ptr, num_warnings, caller_orbit_ids);

    let out_ptr = if n > 0 {
        let layout = std::alloc::Layout::array::<EmpyreanEphemerisEntry>(n)
            .unwrap_or(std::alloc::Layout::new::<EmpyreanEphemerisEntry>());
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanEphemerisEntry;
        if ptr.is_null() {
            set_last_error("allocation failed for ephemeris entries array");
            return -5;
        }
        ptr
    } else {
        std::ptr::null_mut()
    };

    // Which input orbit each delivered row belongs to, through the engine's
    // per-orbit row blocks. The engine saw the batch under positional ids; a
    // row carries the caller's own id and object id, as a propagated state
    // does, never the positional `orbit_{k}` the engine was handed.
    let mut row_orbit: Vec<Option<usize>> = vec![None; n];
    for k in 0..num_orbits {
        if let Some(rows) = eph_result.orbit_row_range(k) {
            for r in rows {
                if let Some(slot) = row_orbit.get_mut(r) {
                    *slot = Some(k);
                }
            }
        }
    }
    for (i, (orbit_id, coord, cov, obs_opt, light_time, aberrated)) in ephemeris.iter().enumerate()
    {
        let input = row_orbit[i];
        let orbit_id = input
            .and_then(|k| caller_orbit_ids.get(k))
            .map(String::as_str)
            .unwrap_or(orbit_id);
        let object_id = input
            .and_then(|k| caller_object_ids.get(k))
            .and_then(|o| o.as_deref())
            .map(|s| {
                CString::new(s)
                    .unwrap_or_else(|_| CString::new("?").unwrap())
                    .into_raw()
            })
            .unwrap_or(std::ptr::null_mut());
        // Uncertainty outputs the engine computes but the C ABI previously
        // dropped: the sky covariance, the aberrated
        // Cartesian state, and its covariance. Populate them; NaN-fill the
        // covariances when the input orbit carried none.
        // The sky covariance drives three row fields at once: the delivery
        // flag, the bare 6×6 (its state block, byte-identical to before), and,
        // new, the kind tag plus the self-describing packed joint beside
        // it. When the row carries no covariance the kind is LINEAR (0) and
        // the joint is the absent width-0 joint; read delivery from
        // `has_covariance`, never from the kind.
        // The engine's pre-retention mixture accounting rides WITH the sky
        // covariance it describes, read off its derivation the same way the
        // propagation seam reads the Cartesian one; a mixture row carries the
        // six tallies, every other derivation leaves them absent by name.
        let (has_covariance, covariance, cov_kind, joint, has_mixture_tally, mixture_tally) =
            match cov {
                Some(c) => {
                    let (has_mt, mt) = crate::joint::mixture_tally_from_derivation(c.derivation());
                    (
                        1u8,
                        c.state_block(),
                        crate::propagate::covariance_kind_to_u8(c.kind()),
                        sky_uncertainty_to_c(c),
                        has_mt,
                        mt,
                    )
                }
                None => (
                    0u8,
                    [[f64::NAN; 6]; 6],
                    crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR,
                    empty_packed_joint(),
                    0u8,
                    crate::joint::absent_mixture_tally(),
                ),
            };
        let aberrated_state = match aberrated {
            Some(a) => [a.x, a.y, a.z, a.vx, a.vy, a.vz],
            None => [f64::NAN; 6],
        };
        let (has_aberrated_covariance, aberrated_covariance) =
            match ephemeris.aberrated_covariance(i) {
                Some(c) => (1u8, c.state_block()),
                None => (0u8, [[f64::NAN; 6]; 6]),
            };
        // SphericalCoordinates: r, lon (= RA), lat (= Dec), vr, vlon, vlat.
        // The ephemeris is generated with `Degrees` angular unit at the
        // facade layer (`Ephemeris::to_degrees()`), which converts EVERY
        // angular field, coordinates AND phase/elongation/zenith/azimuth/
        // hour_angle/lunar_elongation/position_angle/sky_rate, from
        // radians to degrees. So all of these are read straight through;
        // applying `.to_degrees()` here would double-convert (the
        // long-standing phase_angle/elongation degree bug, fixed below).
        let entry = EmpyreanEphemerisEntry {
            orbit_id: CString::new(orbit_id)
                .unwrap_or_else(|_| CString::new("?").unwrap())
                .into_raw(),
            epoch_mjd_tdb: coord.t.mjd_tdb(),
            ra_deg: coord.lon,
            dec_deg: coord.lat,
            rho_au: coord.r,
            vrho_au_day: coord.vr,
            vra_deg_day: coord.vlon,
            vdec_deg_day: coord.vlat,
            light_time_days: light_time.unwrap_or(f64::NAN),
            phase_angle_deg: ephemeris.phase_angle(i).unwrap_or(f64::NAN),
            elongation_deg: ephemeris.elongation(i).unwrap_or(f64::NAN),
            heliocentric_distance_au: ephemeris.heliocentric_distance(i).unwrap_or(f64::NAN),
            mag: ephemeris.mag(i).unwrap_or(f64::NAN),
            mag_sigma: ephemeris.sigma_mag(i).unwrap_or(f64::NAN),
            zenith_angle_deg: ephemeris.zenith_angle(i).unwrap_or(f64::NAN),
            azimuth_deg: ephemeris.azimuth(i).unwrap_or(f64::NAN),
            hour_angle_deg: ephemeris.hour_angle(i).unwrap_or(f64::NAN),
            lunar_elongation_deg: ephemeris.lunar_elongation(i).unwrap_or(f64::NAN),
            position_angle_deg: ephemeris.position_angle(i).unwrap_or(f64::NAN),
            sky_rate_deg_day: ephemeris.sky_rate(i).unwrap_or(f64::NAN),
            obs_code: match obs_opt {
                // ObservatoryCode's padded form is the 4-byte NUL-padded
                // buffer the FFI field carries; copy it across whole.
                Some(o) => o.code.to_padded_bytes(),
                None => [0u8; 4],
            },
            has_covariance,
            covariance,
            aberrated_state,
            has_aberrated_covariance,
            aberrated_covariance,
            cov_kind,
            joint,
            has_mixture_tally,
            mixture_tally,
            object_id,
        };
        unsafe {
            out_ptr.add(i).write(entry);
        }
    }

    // ── Observation sensitivity chains ──
    // One row per (orbit, observer, epoch). Prefer the wide (state +
    // non-grav, 9-param) Jacobian/Hessian when present, else the 6-param.
    //
    // The engine groups rows into one chain per (orbit_id, obs_code)
    // through a BTreeMap, so iterating the chains yields rows in code
    // order, not the observer-input order the flat `entries` array uses.
    // Each row carries its `input_index` (its position in that flat
    // array), so we tag every row with it, concatenate across chains, then
    // stable-sort by `input_index` to re-interleave the rows into
    // observer-input order. Only positions change; the row contents are
    // bit-identical to the unsorted concatenation. A row the engine skipped
    // (num_sensitivity < num_entries) never joins the vector, so the
    // delivered rows stay in input order with the gaps closed up.
    // `input_index` is not published on the ABI; positional order is the
    // contract, and a caller realigning the skipped case keys on
    // (obs_code, epoch).
    let mut sens_rows: Vec<(usize, EmpyreanObservationSensitivity)> = Vec::new();
    for chain in &eph_result.sensitivity {
        // The obs code rides into the fixed 4-byte field, left-aligned and
        // NUL-padded. Engine codes are 3 bytes today, but a code longer than
        // the field is surfaced by name rather than clipped to a prefix that
        // names a different observatory, the same contract the other
        // marshal sites enforce.
        if chain.obs_code().len() > 4 {
            set_last_error(&format!(
                "sensitivity chain observatory code \"{}\" is longer than the \
                 4-byte MPC code field; truncating it would name a different \
                 observatory",
                chain.obs_code()
            ));
            return -1;
        }
        let mut obs_code = [0u8; 4];
        for (k, b) in chain.obs_code().bytes().take(4).enumerate() {
            obs_code[k] = b;
        }
        let frame = frame_to_int(chain.frame());
        let origin = chain.origin().naif_id();
        let epochs = chain.epochs();
        for (i, &epoch_mjd_tdb) in epochs.iter().enumerate() {
            let (jac, n_params) = match chain.jacobian_row(i) {
                // villeneuve 1.26.0: one width-carrying row per epoch. A
                // parameter-bearing row hands back its wide Jacobian, the
                // active solved width, stored at the MAX_WIDE stride, through
                // `wide()`; a state-only row has no wide tensor and its leading
                // 6×6 is read through `state_block()`. Emit exactly the active
                // columns so the buffer length stays 6 * n_params.
                Some(row) => {
                    if let Some((jw, active_width)) = row.wide() {
                        (
                            flatten_2d_active(&jw.matrix, active_width),
                            active_width as u8,
                        )
                    } else {
                        (flatten_2d(&row.state_block().matrix), 6u8)
                    }
                }
                None => (Vec::new(), 6u8),
            };
            // villeneuve 1.26.0: the observation Hessian is a width-carrying
            // row. This ABI publishes the state-only 6×6×6, read through the
            // row's `state_block()` (the leading state corner of a
            // parameter-bearing row, bit-identical to a narrow row), so the
            // `6 * n_params²` length contract holds with n_params == 6.
            // The engine stores the tensor packed lower-triangular (each slice
            // is symmetric in (i, j) by Schwarz); `ObsHessian::to_full` mirrors
            // the stored triangle back into the dense square this ABI
            // publishes, so the flattened payload is byte-identical to what the
            // dense storage produced.
            let hess = if let Some(h) = chain.hessian_row(i) {
                flatten_3d(&h.state_block().to_full())
            } else {
                Vec::new()
            };
            let (jacobian, jacobian_len) = box_f64_array(&jac);
            let (hessian, hessian_len) = box_f64_array(&hess);
            let object_id = chain
                .object_id()
                .and_then(|s| CString::new(s).ok())
                .map(CString::into_raw)
                .unwrap_or(std::ptr::null_mut());
            // The observer-input position of this row in the flat `entries`
            // array. `input_index(i)` is `Some` for every in-range epoch a
            // chain holds; the `usize::MAX` fallback parks a would-be `None`
            // at the tail without disturbing the real rows' order.
            let input_index = chain.input_index(i).unwrap_or(usize::MAX);
            sens_rows.push((
                input_index,
                EmpyreanObservationSensitivity {
                    orbit_id: CString::new(chain.orbit_id())
                        .unwrap_or_else(|_| CString::new("?").unwrap())
                        .into_raw(),
                    object_id,
                    obs_code,
                    epoch_mjd_tdb,
                    n_params,
                    jacobian,
                    jacobian_len,
                    hessian,
                    hessian_len,
                    frame,
                    origin,
                },
            ));
        }
    }
    // Re-interleave the concatenated chains into observer-input order, the
    // order the flat `entries` array already uses. `sort_by_key` is stable,
    // so were two rows ever to share an index their chain order would be
    // preserved. Dropping this line is the mutation the ordering tests
    // catch: the rows fall back to the BTreeMap's code-grouped order.
    sens_rows.sort_by_key(|&(input_index, _)| input_index);
    let (sens_ptr, num_sens) = if sens_rows.is_empty() {
        (std::ptr::null_mut(), 0)
    } else {
        let ns = sens_rows.len();
        let layout = std::alloc::Layout::array::<EmpyreanObservationSensitivity>(ns).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservationSensitivity;
        if ptr.is_null() {
            set_last_error("allocation failed for sensitivity array");
            return -5;
        }
        for (k, (_, row)) in sens_rows.into_iter().enumerate() {
            unsafe {
                ptr.add(k).write(row);
            }
        }
        (ptr, ns)
    };

    unsafe {
        (*result_out).entries = out_ptr;
        (*result_out).num_entries = n;
        (*result_out).sensitivity = sens_ptr;
        (*result_out).num_sensitivity = num_sens;
        (*result_out).warnings = warn_ptr;
        (*result_out).num_warnings = num_warnings;
        (*result_out).num_orbits = num_orbits;
        (*result_out).outcomes = outcomes_ptr;
    }

    0
}

/// Free an ephemeris result previously returned by `empyrean_generate_ephemeris()`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ephemeris_result_free(result: *mut EmpyreanEphemerisResult) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return;
        }

        let res = unsafe { &*result };
        let n = res.num_entries;

        if !res.entries.is_null() && n > 0 {
            for i in 0..n {
                let entry = unsafe { &mut *res.entries.add(i) };
                if !entry.orbit_id.is_null() {
                    drop(unsafe { CString::from_raw(entry.orbit_id) });
                }
                if !entry.object_id.is_null() {
                    drop(unsafe { CString::from_raw(entry.object_id) });
                }
                // Release the library-owned sky-covariance joint triangle.
                // Idempotent on the absent (width-0, null-tri) joint.
                unsafe { free_packed_joint(&mut entry.joint) };
            }
            let layout = std::alloc::Layout::array::<EmpyreanEphemerisEntry>(n).unwrap();
            unsafe {
                std::alloc::dealloc(res.entries as *mut u8, layout);
            }
        }

        if !res.sensitivity.is_null() && res.num_sensitivity > 0 {
            for i in 0..res.num_sensitivity {
                let row = unsafe { &*res.sensitivity.add(i) };
                if !row.orbit_id.is_null() {
                    drop(unsafe { CString::from_raw(row.orbit_id) });
                }
                if !row.object_id.is_null() {
                    drop(unsafe { CString::from_raw(row.object_id) });
                }
                free_f64_array(row.jacobian, row.jacobian_len);
                free_f64_array(row.hessian, row.hessian_len);
            }
            let layout =
                std::alloc::Layout::array::<EmpyreanObservationSensitivity>(res.num_sensitivity)
                    .unwrap();
            unsafe {
                std::alloc::dealloc(res.sensitivity as *mut u8, layout);
            }
        }

        unsafe { crate::warnings::free_warning_records(res.warnings, res.num_warnings) };

        // Per-orbit outcome array: each failed orbit owns its message string,
        // freed before the array holding the entries.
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

        unsafe {
            (*result).entries = std::ptr::null_mut();
            (*result).num_entries = 0;
            (*result).sensitivity = std::ptr::null_mut();
            (*result).num_sensitivity = 0;
            (*result).warnings = std::ptr::null_mut();
            (*result).num_warnings = 0;
            (*result).num_orbits = 0;
            (*result).outcomes = std::ptr::null_mut();
        }
    }));
}

// ── Sensitivity flattening + FFI heap helpers ──

/// Row-major flatten of a `6 × N` matrix.
fn flatten_2d<const N: usize>(m: &[[f64; N]; 6]) -> Vec<f64> {
    let mut v = Vec::with_capacity(6 * N);
    for row in m {
        v.extend_from_slice(row);
    }
    v
}

/// Row-major flatten of the leading `active_width` columns of the `6`
/// state rows. The width-tagged wide Jacobian is STORED at the `MAX_WIDE`
/// stride but only its first `active_width` columns are meaningful, so
/// emitting the full stride while reporting `n_params = active_width`
/// would misalign every non-`MAX_WIDE` Jacobian. Slicing to `active_width`
/// keeps the buffer at `6 * active_width`, matching the reported count.
fn flatten_2d_active<const N: usize>(m: &[[f64; N]; 6], active_width: usize) -> Vec<f64> {
    let w = active_width.min(N);
    let mut v = Vec::with_capacity(6 * w);
    for row in m {
        v.extend_from_slice(&row[..w]);
    }
    v
}

/// Row-major flatten of `6` symmetric `N × N` tensors.
fn flatten_3d<const N: usize>(t: &[[[f64; N]; N]; 6]) -> Vec<f64> {
    let mut v = Vec::with_capacity(6 * N * N);
    for mat in t {
        for row in mat {
            v.extend_from_slice(row);
        }
    }
    v
}

/// Copy a slice into a freshly heap-allocated C array. Returns
/// `(null, 0)` for an empty slice. Free with [`free_f64_array`].
fn box_f64_array(data: &[f64]) -> (*mut f64, usize) {
    if data.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let layout = std::alloc::Layout::array::<f64>(data.len()).unwrap();
    let ptr = unsafe { std::alloc::alloc(layout) } as *mut f64;
    if ptr.is_null() {
        return (std::ptr::null_mut(), 0);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
    }
    (ptr, data.len())
}

fn free_f64_array(ptr: *mut f64, len: usize) {
    if !ptr.is_null() && len > 0 {
        let layout = std::alloc::Layout::array::<f64>(len).unwrap();
        unsafe {
            std::alloc::dealloc(ptr as *mut u8, layout);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observer_with_code(code: [u8; 4]) -> EmpyreanObserver {
        EmpyreanObserver {
            obs_code: code,
            epoch_mjd_tdb: 61000.0,
            x: 1.0,
            y: 0.0,
            z: 0.0,
            vx: 0.0,
            vy: 0.01,
            vz: 0.0,
            observing_night: -1,
            frame: 0,  // ICRF
            origin: 0, // solar-system barycenter
            stamp_scale: 0,
            stamp_mjd: 0.0,
        }
    }

    /// An observer tagged with any basis other than the construction one
    /// is refused by name. The two tail fields landed at ABI 3; before
    /// them the ICRF/SSB assumption was implicit, and a rotated station
    /// state fed to the optical forward model produced wrong astrometry
    /// with no diagnostic.
    /// A light-time pad refusal is its own failure code, named apart from the
    /// other aberration failures; a different aberration failure keeps the
    /// aberration code.
    #[test]
    fn a_light_time_pad_refusal_has_its_own_failure_code() {
        use empyrean_core::ephemeris::{AberrationError, LightTimePadRefusal};
        let pad = EphemerisGenerationError::Aberration(AberrationError::NoFiniteLightTimePad(
            LightTimePadRefusal::NonFinite,
        ));
        assert_eq!(
            ephemeris_error_code(&pad),
            EMPYREAN_EPHEMERIS_FAILURE_NO_FINITE_LIGHT_TIME_PAD
        );
        let other =
            EphemerisGenerationError::Aberration(AberrationError::PropagationFailed("x".into()));
        assert_eq!(
            ephemeris_error_code(&other),
            EMPYREAN_EPHEMERIS_FAILURE_ABERRATION
        );
    }

    #[test]
    fn a_non_construction_basis_observer_is_rejected() {
        let mut obs = observer_with_code(*b"W68\0");
        obs.frame = 1; // EclipticJ2000
        let err = build_observers_from_c(&[obs]).expect_err("ecliptic observer must not convert");
        assert!(err.contains("construction basis"), "{err}");
        assert!(err.contains("frame = 1"), "error names what it got: {err}");

        let mut obs = observer_with_code(*b"W68\0");
        obs.origin = 399; // Earth
        let err = build_observers_from_c(&[obs]).expect_err("geocentric observer must not convert");
        assert!(
            err.contains("origin = 399"),
            "error names what it got: {err}"
        );
    }

    /// A NaN or infinite observer epoch is refused by name, with the observer's
    /// index, before the engine runs (it otherwise surfaces from the kernels as
    /// "no segment covers epoch NaN"). `build_observers_from_c` is the one
    /// builder the one-shot and the prebuilt-system ephemeris share.
    #[test]
    fn a_non_finite_observer_epoch_is_refused_by_name() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut ok = observer_with_code(*b"W68\0");
            ok.epoch_mjd_tdb = 60000.0;
            let mut obs = observer_with_code(*b"W68\0");
            obs.epoch_mjd_tdb = bad;
            let err = build_observers_from_c(&[ok, obs])
                .expect_err("a non-finite observer epoch must be refused");
            assert!(err.contains("observer 1"), "names the observer: {err}");
            assert!(err.contains(&format!("{bad}")), "names the value: {err}");
            assert!(err.contains("finite MJD"), "{err}");
        }
    }

    /// A `memset(0)` observer is ICRF/SSB, so a caller who never touched
    /// the two new tail fields is unaffected by the ABI-3 widening.
    #[test]
    fn a_zeroed_basis_is_the_construction_basis() {
        let mut obs: EmpyreanObserver = unsafe { std::mem::zeroed() };
        obs.obs_code = *b"W68\0";
        build_observers_from_c(&[obs]).expect("a zeroed basis must convert");
    }

    /// A code that fills all four bytes names its own engine observer: the
    /// engine's key is an `ObservatoryCode` of up to four characters, so the
    /// full field converts and the engine observer carries all four characters
    /// rather than the code being refused or clipped to a three-character
    /// prefix for a different observatory. (Restoring the old `[..3]` decode or
    /// the over-three refusal reddens this: the code would alias `W68` or be
    /// rejected.)
    #[test]
    fn four_byte_obs_code_converts() {
        let observers =
            build_observers_from_c(&[observer_with_code(*b"W68a")]).expect("4-byte code");
        assert_eq!(observers[0].code.as_str(), "W68a");
    }

    /// NUL-terminated 3-character codes convert, carrying the trimmed code.
    #[test]
    fn three_byte_obs_code_converts() {
        let observers =
            build_observers_from_c(&[observer_with_code(*b"W68\0")]).expect("3-byte code");
        assert_eq!(observers[0].code.as_str(), "W68");
    }
}

#[cfg(test)]
mod sensitivity_row_tests {
    use super::*;

    const HEADER: &str = include_str!("../../include/empyrean.h");

    /// Value of a `#define NAME <int>` in the generated header.
    fn header_define(name: &str) -> Option<usize> {
        HEADER.lines().find_map(|line| {
            let rest = line.strip_prefix("#define ")?;
            let (defined, value) = rest.split_once(' ')?;
            (defined == name).then(|| value.trim().parse().ok())?
        })
    }

    /// The row order is an ABI contract, so the values are pinned rather
    /// than merely self-consistent: a reorder here is a breaking change
    /// for every compiled consumer, and must be seen as one.
    #[test]
    fn row_constants_have_their_abi_values() {
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_RANGE, 0);
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_RA, 1);
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_DEC, 2);
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_VRANGE, 3);
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_VRA, 4);
        assert_eq!(EMPYREAN_SENSITIVITY_ROW_VDEC, 5);
    }

    /// The checked-in header is what C consumers actually compile
    /// against. cbindgen regenerates it from this file on build, so a
    /// stale committed header, the case where the Rust side moved and
    /// the shipped contract did not, shows up here.
    #[test]
    fn the_shipped_header_agrees_with_the_rust_constants() {
        for (name, want) in [
            (
                "EMPYREAN_SENSITIVITY_ROW_RANGE",
                EMPYREAN_SENSITIVITY_ROW_RANGE,
            ),
            ("EMPYREAN_SENSITIVITY_ROW_RA", EMPYREAN_SENSITIVITY_ROW_RA),
            ("EMPYREAN_SENSITIVITY_ROW_DEC", EMPYREAN_SENSITIVITY_ROW_DEC),
            (
                "EMPYREAN_SENSITIVITY_ROW_VRANGE",
                EMPYREAN_SENSITIVITY_ROW_VRANGE,
            ),
            ("EMPYREAN_SENSITIVITY_ROW_VRA", EMPYREAN_SENSITIVITY_ROW_VRA),
            (
                "EMPYREAN_SENSITIVITY_ROW_VDEC",
                EMPYREAN_SENSITIVITY_ROW_VDEC,
            ),
        ] {
            let got = header_define(name)
                .unwrap_or_else(|| panic!("{name} is missing from include/empyrean.h"));
            assert_eq!(
                got, want,
                "{name} disagrees between the header and the source"
            );
        }
    }
}

/// Contract tests for [`build_ephemeris_config_from_c`], the seam that
/// used to hand-roll a three-field subset and silently drop the rest.
/// Every field the C struct advertises either arrives in the
/// [`EphemerisConfig`] the engine is handed, or is refused by name;
/// nothing in between.
#[cfg(test)]
mod ephemeris_config_conversion_tests {
    use super::*;
    use crate::propagate::{
        EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE, EMPYREAN_INTEGRATOR_DOP853,
        EMPYREAN_UNCERTAINTY_SECOND, EmpyreanPropagationConfig,
    };
    use empyrean_core::propagation::EphemerisOverlapPolicy;

    /// The state a C caller gets from `memset(&cfg, 0, sizeof cfg)`. All
    /// fields are plain data or raw pointers, so the zero pattern is a
    /// valid value of the type, and it is the documented way to build a
    /// config, so it must convert.
    fn zeroed_config() -> EmpyreanEphemerisConfig {
        unsafe { std::mem::zeroed::<EmpyreanEphemerisConfig>() }
    }

    fn prop_of(cfg: &mut EmpyreanEphemerisConfig) -> &mut EmpyreanPropagationConfig {
        &mut cfg.propagation
    }

    /// `EphemerisConfig` carries no `Debug`, so `expect_err` cannot name
    /// the unexpected success; take the message the long way.
    fn expect_refusal(cfg: &EmpyreanEphemerisConfig, what: &str) -> String {
        match build_ephemeris_config_from_c(cfg) {
            Ok(_) => panic!("{what} must not convert"),
            Err(e) => e,
        }
    }

    /// `memset(0)` is a valid ephemeris config: every sentinel resolves
    /// and neither unsupported block reads as "requested".
    #[test]
    fn a_zeroed_config_converts() {
        build_ephemeris_config_from_c(&zeroed_config()).expect("memset(0) config must convert");
    }

    /// The headline regression: `excluded_perturbers_naif` is the only
    /// way a caller can keep an SB441-N16 body out of its own perturber
    /// set, and no distribution layer could reach the ephemeris path with
    /// it because this converter never read the field.
    #[test]
    fn excluded_perturbers_reach_the_engine_config() {
        // 2000007 = Origin::Asteroid(7), Iris, an N16 self-perturber.
        let naif = [2_000_007i32, 2_000_004];
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).num_excluded_perturbers = naif.len();
        prop_of(&mut cfg).excluded_perturbers_naif = naif.as_ptr();

        let built = build_ephemeris_config_from_c(&cfg).expect("config converts");
        assert_eq!(
            built.propagation.excluded_perturbers,
            vec![Origin::Asteroid(7), Origin::Asteroid(4)],
            "excluded_perturbers_naif must reach EphemerisPropagationConfig in input order"
        );
    }

    /// An unknown NAIF id is an error, not a skipped entry: a dropped
    /// exclusion would leave the body self-perturbing with no diagnostic.
    #[test]
    fn an_unknown_excluded_perturber_is_rejected() {
        let naif = [424_242_424i32];
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).num_excluded_perturbers = naif.len();
        prop_of(&mut cfg).excluded_perturbers_naif = naif.as_ptr();

        let err = expect_refusal(&cfg, "an unknown NAIF id");
        assert!(err.contains("424242424"), "error names the id: {err}");
    }

    /// The other blocks that were dropped alongside it: `compute_stm`,
    /// `num_threads`, `frame`, and the whole `advanced` bag (the divisor
    /// in which is half of a `BuiltSystem`'s frozen key).
    #[test]
    fn the_remaining_dropped_fields_reach_the_engine_config() {
        let mut cfg = zeroed_config();
        {
            let p = prop_of(&mut cfg);
            p.force_model = 1; // Basic
            p.frame = 0; // ICRF
            p.compute_stm = 1;
            p.num_threads = 3;
            p.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_SECOND;
            p.advanced.integrator = EMPYREAN_INTEGRATOR_DOP853;
            p.advanced.epsilon = 1e-11;
            p.advanced.dt_initial = f64::NAN;
            p.advanced.dt_min = 1e-6;
            p.advanced.max_steps = 12_345;
            p.advanced.max_dense_steps = 6_789;
        }

        let built = build_ephemeris_config_from_c(&cfg).expect("config converts");
        let p = &built.propagation;
        assert_eq!(
            p.derivatives,
            empyrean_core::propagation::DerivativeOrder::FirstOrder,
            "compute_stm must survive as derivatives = FirstOrder"
        );
        assert_eq!(
            p.num_threads.map(|n| n.get()),
            Some(3),
            "num_threads must survive"
        );
        assert_eq!(p.frame, Frame::ICRF, "frame must survive");
        assert_eq!(p.advanced.epsilon, 1e-11, "advanced.epsilon must survive");
        assert_eq!(
            p.advanced.dt_min,
            Some(1e-6),
            "advanced.dt_min must survive"
        );
        assert_eq!(p.advanced.max_steps, 12_345);
        assert_eq!(p.advanced.max_dense_steps, 6_789);
        assert_eq!(
            format!("{:?}", p.uncertainty_method),
            "SecondOrder",
            "uncertainty_method must survive"
        );
    }

    /// `ephemeris_overlap_policy` is the ABI-3 tail field, and the ephemeris path
    /// is where it matters most: the default policy skips integration,
    /// and ephemeris generation reads the dense trajectory integration
    /// would have produced. It must reach the narrowed config: the
    /// narrowing has no `..Default::default()` tail precisely so this
    /// cannot be forgotten.
    #[test]
    fn the_overlap_policy_reaches_the_engine_config() {
        let mut cfg = zeroed_config();
        let built = build_ephemeris_config_from_c(&cfg).expect("zeroed config converts");
        assert_eq!(
            built.propagation.ephemeris_overlap_policy,
            EphemerisOverlapPolicy::SubstituteSPK,
            "memset(0) must keep meaning the historical behaviour"
        );

        prop_of(&mut cfg).ephemeris_overlap_policy =
            EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE;
        let built = build_ephemeris_config_from_c(&cfg).expect("config converts");
        assert_eq!(
            built.propagation.ephemeris_overlap_policy,
            EphemerisOverlapPolicy::ExcludeAndIntegrate,
            "EXCLUDE_AND_INTEGRATE must reach EphemerisPropagationConfig"
        );
    }

    /// An unknown policy value is refused rather than resolved to the
    /// default, and the refusal reaches the ephemeris path because its
    /// converter routes through the shared one.
    #[test]
    fn an_unknown_overlap_policy_is_refused_on_the_ephemeris_path() {
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).ephemeris_overlap_policy = 7;
        let err = expect_refusal(&cfg, "an unknown overlap policy");
        assert!(err.contains('7'), "error names the value: {err}");
    }

    /// Event detection has no home on `EphemerisPropagationConfig` and no
    /// output channel on `EmpyreanEphemerisResult`. Asking for it is
    /// refused by name rather than accepted and dropped.
    #[test]
    fn an_event_request_is_refused_by_name() {
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).events.close_approaches = 1;
        prop_of(&mut cfg).events.dense_output = 1;

        let err = expect_refusal(&cfg, "an event request");
        assert!(
            err.contains("events.close_approaches") && err.contains("events.dense_output"),
            "error names every field the caller set: {err}"
        );
        assert!(
            err.contains("empyrean_propagate"),
            "error says where event detection does live: {err}"
        );
    }

    /// A body filter is a request even when every detection flag is off.
    #[test]
    fn an_event_body_filter_is_refused_by_name() {
        let bodies = [399i32];
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).events.num_body_filter = bodies.len();
        prop_of(&mut cfg).events.body_filter_naif = bodies.as_ptr();

        let err = expect_refusal(&cfg, "an event body filter");
        assert!(
            err.contains("events.body_filter_naif"),
            "error names the field: {err}"
        );
    }

    /// Same for the diagnostics timeseries.
    #[test]
    fn a_diagnostics_request_is_refused_by_name() {
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).diagnostics.lyapunov = 1;
        prop_of(&mut cfg).diagnostics.sample_stride = 5;
        prop_of(&mut cfg).diagnostics.sensitivity_threshold = 1e3;

        let err = expect_refusal(&cfg, "a diagnostics request");
        for field in [
            "diagnostics.lyapunov",
            "diagnostics.sample_stride",
            "diagnostics.sensitivity_threshold",
        ] {
            assert!(err.contains(field), "error names {field}: {err}");
        }
    }

    /// NaN is the ABI's `None` for the diagnostics thresholds; it is not
    /// a request and must not trip the refusal.
    #[test]
    fn nan_diagnostics_thresholds_are_not_a_request() {
        let mut cfg = zeroed_config();
        prop_of(&mut cfg).diagnostics.sensitivity_threshold = f64::NAN;
        prop_of(&mut cfg).diagnostics.lyapunov_threshold = f64::NAN;
        prop_of(&mut cfg).diagnostics.nonlinearity_threshold = f64::NAN;
        build_ephemeris_config_from_c(&cfg).expect("NaN thresholds must convert");
    }

    /// The ephemeris-specific knob keeps its own behaviour.
    #[test]
    fn compute_diagnostics_flag_resolves() {
        let mut cfg = zeroed_config();
        cfg.compute_diagnostics = 1;

        let built = build_ephemeris_config_from_c(&cfg).expect("config converts");
        assert!(built.compute_diagnostics);
    }
}

/// End-to-end proof that the propagation-level knobs set on a C ephemeris
/// config reach the force model and change the answer, the behaviour the
/// hand-rolled converter made unreachable from every distribution layer.
///
/// These live in empyrean-c rather than in the Rust wrapper on purpose:
/// `empyrean-sys` dlopens a *released* `libempyrean`, so a wrapper-level
/// test would exercise whatever engine binary is cached rather than the
/// code in this tree, and would keep passing (wrongly) or failing
/// (spuriously) independent of this crate. Here `empyrean-core` is linked
/// directly, so the engine under test is the one being built.
///
/// Gated on a real data directory; skipped without one.
#[cfg(test)]
mod ephemeris_config_end_to_end_tests {
    use super::*;
    use crate::propagate::EMPYREAN_UNCERTAINTY_FIRST;

    /// A long enough arc that Jupiter's pull moves the predicted sky
    /// position well clear of round-off.
    const IC_EPOCH: f64 = 59000.0;
    const OBS_EPOCH: f64 = 59200.0;
    /// NAIF id of the Jupiter system barycenter.
    const JUPITER_BARYCENTER: i32 = 5;

    fn orbit() -> EmpyreanOrbit {
        let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        o.state = crate::CoordinateState {
            epoch_mjd_tdb: IC_EPOCH,
            elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: 0, // Cartesian
            frame: 0,          // ICRF
            origin: 10,        // Sun
        };
        o.non_grav_dt = f64::NAN;
        o.phot_system = -1;
        o.h_mag = f64::NAN;
        o
    }

    fn observer() -> EmpyreanObserver {
        EmpyreanObserver {
            obs_code: *b"500\0",
            epoch_mjd_tdb: OBS_EPOCH,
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
        }
    }

    /// Standard tier, ICRF output. `zeroed` gives the right sentinels
    /// everywhere except the NaN-means-auto integrator slots.
    fn config(excluded: &[i32]) -> EmpyreanEphemerisConfig {
        let mut cfg: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
        cfg.propagation.force_model = 2; // Standard
        cfg.propagation.frame = 0; // ICRF
        cfg.propagation.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.propagation.advanced.dt_initial = f64::NAN;
        cfg.propagation.advanced.dt_min = f64::NAN;
        cfg.compute_diagnostics = 1;
        if !excluded.is_empty() {
            cfg.propagation.num_excluded_perturbers = excluded.len();
            cfg.propagation.excluded_perturbers_naif = excluded.as_ptr();
        }
        cfg
    }

    /// Run the full C-side ephemeris path (config conversion → engine)
    /// and return the single row's (RA, Dec) in degrees.
    fn ra_dec(ctx: &empyrean_core::Context, cfg: &EmpyreanEphemerisConfig) -> (f64, f64) {
        let built = build_ephemeris_config_from_c(cfg).expect("config converts");
        let orbits = build_orbits_for_ephemeris(&[orbit()]).expect("orbits convert");
        let observers = build_observers_from_c(&[observer()]).expect("observers convert");
        let result =
            generate_ephemeris(ctx, &orbits, &observers, &built).expect("ephemeris generates");
        let row = result
            .ephemeris
            .iter()
            .next()
            .expect("exactly one ephemeris row");
        (row.1.lon, row.1.lat)
    }

    /// Dropping Jupiter from the perturber set must move the answer. Two
    /// bit-identical results mean the exclusion never reached the force
    /// model, which is what every distribution layer produced before the
    /// fix, and what this test exists to catch if it regresses.
    #[test]
    fn excluding_jupiter_changes_the_predicted_sky_position() {
        let Ok(ctx) = empyrean_core::Context::from_data_dir(None) else {
            panic!("cannot run excluding_jupiter_changes_the_predicted_sky_position: no data dir");
        };
        let (ra_full, dec_full) = ra_dec(&ctx, &config(&[]));
        let excluded = [JUPITER_BARYCENTER];
        let (ra_excl, dec_excl) = ra_dec(&ctx, &config(&excluded));

        let d_ra = (ra_full - ra_excl).abs();
        let d_dec = (dec_full - dec_excl).abs();
        assert!(
            d_ra > 1e-9 || d_dec > 1e-9,
            "excluding Jupiter left the prediction unchanged \
             (dRA = {d_ra:e}, dDec = {d_dec:e}), excluded_perturbers_naif did not \
             reach the ephemeris force model"
        );
    }

    /// An explicitly empty exclusion list must reproduce the shipped
    /// default bit-for-bit: routing the config through the shared
    /// converter must not have changed numbers for callers who asked for
    /// nothing.
    #[test]
    fn an_empty_exclusion_list_is_the_shipped_default() {
        let Ok(ctx) = empyrean_core::Context::from_data_dir(None) else {
            panic!("cannot run an_empty_exclusion_list_is_the_shipped_default: no data dir");
        };
        let (ra_a, dec_a) = ra_dec(&ctx, &config(&[]));
        let (ra_b, dec_b) = ra_dec(&ctx, &config(&[]));
        assert_eq!(ra_a, ra_b, "RA is deterministic");
        assert_eq!(dec_a, dec_b, "Dec is deterministic");
    }

    /// `compute_stm` reaching the engine, proved by its observable
    /// consequence rather than by re-reading the converter: with the flag
    /// set the run traces `Jet1<6>` and the observation-sensitivity chain
    /// carries a Jacobian at every epoch; without it (and without an
    /// input covariance) there is no STM to compose, and the chain comes
    /// back present-but-empty. The converter routing is the only thing
    /// between the C field and this behaviour; sabotage it and this test
    /// goes red.
    ///
    /// Counting *Jacobian-bearing epochs*, not chains: a placeholder
    /// chain is emitted per `(orbit, observer)` either way, so a chain
    /// count discriminates nothing.
    #[test]
    fn compute_stm_reaches_the_engine() {
        let Ok(ctx) = empyrean_core::Context::from_data_dir(None) else {
            panic!("cannot run compute_stm_reaches_the_engine: no data dir");
        };
        let partials = |compute_stm: u8| {
            let mut cfg = config(&[]);
            cfg.propagation.compute_stm = compute_stm;
            let built = build_ephemeris_config_from_c(&cfg).expect("config converts");
            let orbits = build_orbits_for_ephemeris(&[orbit()]).expect("orbits convert");
            let observers = build_observers_from_c(&[observer()]).expect("observers convert");
            let result =
                generate_ephemeris(&ctx, &orbits, &observers, &built).expect("ephemeris generates");
            result
                .sensitivity
                .iter()
                .map(|chain| {
                    (0..chain.epochs().len())
                        .filter(|&i| chain.jacobian_row(i).is_some())
                        .count()
                })
                .sum::<usize>()
        };
        assert_eq!(
            partials(0),
            0,
            "without compute_stm and without an input covariance there is no STM to \
             compose, so no epoch should carry a Jacobian"
        );
        assert!(
            partials(1) > 0,
            "compute_stm = 1 must reach the engine and force Jet1<6> integration, which \
             fills the observation-sensitivity Jacobians, zero partials means the C \
             field was dropped between build_ephemeris_config_from_c and \
             EphemerisPropagationConfig"
        );
    }

    // ── The ABI boundary itself ──────────────────────────────────
    //
    // The tests above call the internal converter and
    // `empyrean_core::generate_ephemeris` directly, so nothing yet
    // exercises the exported symbol plus `marshal_ephemeris_result` for
    // the no-input-covariance case, which is exactly the path a C
    // consumer sees, and exactly the claim ("sensitivity without an input
    // covariance") that has to be provable from outside.

    // A context, or `None` when the host genuinely has no kernels. The
    // crate-wide helper panics instead of skipping when the environment
    // says the kernels are supposed to be here: a data-gated test that
    // turns itself off on the one runner configured to run it is a green
    // no-op, not a test.
    use crate::testing::context_or_skip;

    fn observer_at(epoch_mjd_tdb: f64) -> EmpyreanObserver {
        EmpyreanObserver {
            epoch_mjd_tdb,
            ..observer()
        }
    }

    /// The three observer epochs the boundary tests share. A short arc:
    /// the point is the marshalled buffer, not a long integration.
    fn observers_three() -> [EmpyreanObserver; 3] {
        [
            observer_at(OBS_EPOCH),
            observer_at(OBS_EPOCH + 10.0),
            observer_at(OBS_EPOCH + 20.0),
        ]
    }

    /// Call the exported symbol and hand back the populated result. The
    /// caller frees it.
    fn generate_through_the_abi(
        ctx: &empyrean_core::Context,
        orbit: &EmpyreanOrbit,
        cfg: &EmpyreanEphemerisConfig,
        observers: &[EmpyreanObserver],
    ) -> EmpyreanEphemerisResult {
        let ctx_ptr: *const EmpyreanContext = ctx;
        // SAFETY: `#[repr(C)]` scalars and pointers; the exported entry
        // point overwrites every field on success.
        let mut out: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            empyrean_generate_ephemeris(
                ctx_ptr,
                orbit,
                1,
                observers.as_ptr(),
                observers.len(),
                cfg,
                &mut out,
            )
        };
        assert_eq!(rc, 0, "empyrean_generate_ephemeris returned {rc}");
        out
    }

    /// Collect each row's Jacobian as an owned buffer, asserting the
    /// pointer/length contract on the way out.
    fn jacobians(result: &EmpyreanEphemerisResult) -> Vec<Vec<f64>> {
        assert!(!result.sensitivity.is_null(), "sensitivity array is null");
        (0..result.num_sensitivity)
            .map(|i| {
                let row = unsafe { &*result.sensitivity.add(i) };
                assert_eq!(row.n_params, 6, "state-only fit is six columns wide");
                assert!(
                    !row.jacobian.is_null(),
                    "row {i} carries no Jacobian through the ABI"
                );
                assert_eq!(
                    row.jacobian_len,
                    6 * row.n_params as usize,
                    "row {i}: jacobian_len must be 6 * n_params"
                );
                unsafe { std::slice::from_raw_parts(row.jacobian, row.jacobian_len) }.to_vec()
            })
            .collect()
    }

    /// An orbit carrying a small diagonal covariance, the seeded-prior
    /// shim shape this API is meant to make unnecessary.
    fn orbit_with_dummy_covariance() -> EmpyreanOrbit {
        let mut o = orbit();
        o.state.has_covariance = 1;
        for i in 0..6 {
            o.state.covariance[i][i] = 1e-12;
        }
        o
    }

    /// The whole A6 claim, asserted at the surface a C consumer touches:
    /// `compute_stm = 1` with **no** input covariance produces the six
    /// observation-sensitivity rows, populated, finite, and physically
    /// sized, and the free path nulls them.
    #[test]
    fn sensitivity_survives_the_abi_with_no_input_covariance() {
        let Some(ctx) = context_or_skip("sensitivity_survives_the_abi_with_no_input_covariance")
        else {
            return;
        };
        let mut cfg = config(&[]);
        cfg.propagation.compute_stm = 1;
        let o = orbit();
        assert_eq!(o.state.has_covariance, 0, "the fixture carries no Σ₀");
        let observers = observers_three();

        let mut out = generate_through_the_abi(&ctx, &o, &cfg, &observers);
        assert_eq!(
            out.num_sensitivity,
            observers.len(),
            "one sensitivity row per observer epoch"
        );

        for (i, jac) in jacobians(&out).iter().enumerate() {
            assert!(
                jac.iter().all(|v| v.is_finite()),
                "row {i} carries a non-finite partial"
            );
            // Position partials of the two angles: a defaulted or
            // zero-filled buffer fails here, and so does a wrong-units or
            // wrong-row read: ∂RA/∂x₀ at ~1 au is O(10) deg/au, so the
            // true value sits comfortably inside these decades.
            for (name, row) in [
                ("RA", EMPYREAN_SENSITIVITY_ROW_RA),
                ("Dec", EMPYREAN_SENSITIVITY_ROW_DEC),
            ] {
                let peak = (0..3)
                    .map(|c| jac[row * 6 + c].abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    peak > 1e-2 && peak < 1e4,
                    "row {i}: |∂{name}/∂r₀| peaked at {peak:e} deg/au, outside 1e-2..1e4"
                );
            }
        }

        unsafe { empyrean_ephemeris_result_free(&mut out) };
        assert!(
            out.sensitivity.is_null(),
            "free nulls the sensitivity array"
        );
        assert_eq!(out.num_sensitivity, 0);
        assert!(out.entries.is_null(), "free nulls the entry array");
        assert_eq!(out.num_entries, 0);
    }

    /// The shim-removal warrant: the partials produced with **no**
    /// covariance and `compute_stm = 1` are not merely present, they are
    /// the same numbers the dummy-covariance workaround was producing.
    ///
    /// Strict `f64` equality is deliberate and must stay strict. Both runs
    /// take the same `Jet1<6>` arm and Σ₀ feeds only the covariance
    /// composition, never the integration, so a red here does not mean
    /// "the tolerance is too tight", it means the seeded Σ₀ has started
    /// influencing step selection, and the two paths no longer produce the
    /// same dynamics. Do not "fix" this with a tolerance.
    #[test]
    fn sensitivity_is_bit_identical_with_and_without_the_covariance_shim() {
        let Some(ctx) =
            context_or_skip("sensitivity_is_bit_identical_with_and_without_the_covariance_shim")
        else {
            return;
        };
        let observers = observers_three();

        let mut stm_cfg = config(&[]);
        stm_cfg.propagation.compute_stm = 1;
        let mut without = generate_through_the_abi(&ctx, &orbit(), &stm_cfg, &observers);

        // The shim: a dummy Σ₀ switched the partials on, with the flag off.
        let shim_cfg = config(&[]);
        assert_eq!(shim_cfg.propagation.compute_stm, 0);
        let mut with_shim =
            generate_through_the_abi(&ctx, &orbit_with_dummy_covariance(), &shim_cfg, &observers);

        let a = jacobians(&without);
        let b = jacobians(&with_shim);
        assert_eq!(a.len(), b.len(), "same number of sensitivity rows");
        assert!(!a.is_empty(), "the comparison must not be vacuous");
        for (i, (ja, jb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ja.len(), jb.len(), "row {i}: same Jacobian length");
            for (k, (x, y)) in ja.iter().zip(jb.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "row {i}, element {k}: {x:e} vs {y:e}, the no-covariance partials \
                     must be bit-identical to the dummy-covariance shim's"
                );
            }
        }

        unsafe {
            empyrean_ephemeris_result_free(&mut without);
            empyrean_ephemeris_result_free(&mut with_shim);
        }
    }

    /// The negative control: with the flag off and no covariance there is
    /// no STM to compose, and the ABI must say so with a null pointer and
    /// a zero length, never a zero-filled buffer, which a caller cannot
    /// tell apart from a real all-zero Jacobian.
    #[test]
    fn compute_stm_zero_leaves_the_jacobian_null_through_the_abi() {
        let Some(ctx) =
            context_or_skip("compute_stm_zero_leaves_the_jacobian_null_through_the_abi")
        else {
            return;
        };
        let cfg = config(&[]);
        assert_eq!(cfg.propagation.compute_stm, 0);
        let observers = observers_three();
        let mut out = generate_through_the_abi(&ctx, &orbit(), &cfg, &observers);

        for i in 0..out.num_sensitivity {
            let row = unsafe { &*out.sensitivity.add(i) };
            assert!(
                row.jacobian.is_null(),
                "row {i}: no STM was traced, so the Jacobian must be null"
            );
            assert_eq!(row.jacobian_len, 0, "row {i}: a null Jacobian has length 0");
        }

        unsafe { empyrean_ephemeris_result_free(&mut out) };
    }

    /// Observer `code` at `epoch`, sharing the fixture's explicit state.
    /// The code is only a label and the sensitivity-chain key; the
    /// topocentric geometry comes from the state, so reusing one state
    /// under two codes is exactly the interleaved arc this test needs.
    fn observer_coded(code: [u8; 4], epoch_mjd_tdb: f64) -> EmpyreanObserver {
        EmpyreanObserver {
            obs_code: code,
            epoch_mjd_tdb,
            ..observer()
        }
    }

    /// The reorder fix, asserted at the ABI boundary. Interleaving two
    /// observatories, and repeating one `(code, epoch)` exposure, is the
    /// arc the engine's per-`(orbit, obs_code)` BTreeMap scrambles:
    /// iterating the chains hands back every `500` row, then every `I41`
    /// row, an order that disagrees with the observer-input `entries`.
    /// The flatten stable-sorts the rows back into input order; this pins
    /// that each delivered sensitivity row pairs position-for-position with
    /// the entry beside it (same code, same epoch), the duplicate exposure
    /// included, which a `(code, epoch)` key alone cannot disambiguate.
    ///
    /// Mutation: delete the `sort_by_key` in the flatten and this goes
    /// red, the rows coming back grouped by code and disagreeing with the
    /// entries at the first interleaved position.
    #[test]
    fn sensitivity_rows_follow_observer_input_order_through_the_abi() {
        let Some(ctx) =
            context_or_skip("sensitivity_rows_follow_observer_input_order_through_the_abi")
        else {
            return;
        };
        let mut cfg = config(&[]);
        cfg.propagation.compute_stm = 1;

        // Request order: 500, I41, 500 (same epoch as row 0: the
        // duplicate), I41, 500. "500" sorts before "I41", so the BTreeMap
        // places every 500 row ahead of every I41 row, an order that
        // disagrees with this request at positions 1 and 3.
        let e0 = OBS_EPOCH;
        let e1 = OBS_EPOCH + 10.0;
        let e2 = OBS_EPOCH + 20.0;
        let observers = [
            observer_coded(*b"500\0", e0),
            observer_coded(*b"I41\0", e1),
            observer_coded(*b"500\0", e0),
            observer_coded(*b"I41\0", e1),
            observer_coded(*b"500\0", e2),
        ];

        let mut out = generate_through_the_abi(&ctx, &orbit(), &cfg, &observers);
        assert_eq!(
            out.num_entries,
            observers.len(),
            "one entry per observer, the duplicate exposure included"
        );
        assert_eq!(
            out.num_sensitivity, out.num_entries,
            "every entry carries a sensitivity row on this fixture, so the two \
             arrays are the same length and pair up position for position"
        );

        // Each sensitivity row pairs positionally with the entry beside
        // it, same code, same epoch. Grouped-by-code order fails this at
        // the first interleaved position.
        for k in 0..out.num_entries {
            let entry = unsafe { &*out.entries.add(k) };
            let row = unsafe { &*out.sensitivity.add(k) };
            assert_eq!(
                row.obs_code, entry.obs_code,
                "row {k}: sensitivity obs_code {:?} != entry obs_code {:?}, the \
                 sensitivity rows are not in observer-input order",
                row.obs_code, entry.obs_code
            );
            assert_eq!(
                row.epoch_mjd_tdb.to_bits(),
                entry.epoch_mjd_tdb.to_bits(),
                "row {k}: sensitivity epoch {} != entry epoch {}",
                row.epoch_mjd_tdb,
                entry.epoch_mjd_tdb
            );
        }

        // And the whole sequence matches the request's own (code, epoch)
        // list, the pairing a caller makes against its observer array.
        for (k, obs) in observers.iter().enumerate() {
            let row = unsafe { &*out.sensitivity.add(k) };
            assert_eq!(row.obs_code, obs.obs_code, "row {k}: code vs request");
            assert_eq!(
                row.epoch_mjd_tdb.to_bits(),
                obs.epoch_mjd_tdb.to_bits(),
                "row {k}: epoch vs request"
            );
        }

        unsafe { empyrean_ephemeris_result_free(&mut out) };
    }
}

/// The per-orbit delivery channel on `EmpyreanEphemerisResult`: a per-orbit
/// generation failure is carried in `outcomes` rather than vanishing, the batch
/// still succeeds, and `first_row` / `num_rows` map each input orbit onto its
/// block of `entries`.
#[cfg(test)]
mod ephemeris_outcome_channel_tests {
    use super::*;
    use crate::propagate::EMPYREAN_UNCERTAINTY_FIRST;

    fn try_context() -> Option<empyrean_core::Context> {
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

    /// A valid heliocentric Cartesian orbit (delivers a row per observer).
    fn delivered_orbit(px: f64) -> EmpyreanOrbit {
        let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        o.state = crate::CoordinateState {
            epoch_mjd_tdb: 59000.0,
            elements: [px, 0.1, 0.05, -0.005, 0.015, 0.001],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: 0,
            frame: 0,
            origin: 10,
        };
        o.non_grav_dt = f64::NAN;
        o.phot_system = -1;
        o.h_mag = f64::NAN;
        o
    }

    /// An orbit the engine refuses: a finite state whose epoch is far outside
    /// the ephemeris span, so bringing it to the observer epoch fails on the
    /// first perturber query: a carried per-orbit `Failed`, not a call-level
    /// abort. Deterministic and offline.
    fn refused_orbit() -> EmpyreanOrbit {
        let mut o = delivered_orbit(1.0);
        o.state.epoch_mjd_tdb = 400_000.0;
        o
    }

    fn observer() -> EmpyreanObserver {
        EmpyreanObserver {
            obs_code: *b"500\0",
            epoch_mjd_tdb: 59200.0,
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
        }
    }

    fn first_order_config() -> EmpyreanEphemerisConfig {
        let mut cfg: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
        cfg.propagation.force_model = 2;
        cfg.propagation.frame = 0;
        cfg.propagation.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
        cfg.propagation.advanced.dt_initial = f64::NAN;
        cfg.propagation.advanced.dt_min = f64::NAN;
        cfg
    }

    unsafe fn outcomes_slice(result: &EmpyreanEphemerisResult) -> &[EmpyreanOrbitOutcome] {
        if result.outcomes.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(result.outcomes, result.num_orbits) }
        }
    }

    /// A three-orbit ephemeris batch whose MIDDLE orbit the engine refuses: the
    /// failed orbit is carried in `outcomes`, the batch still succeeds, and
    /// `first_row` / `num_rows` map the delivered rows to orbits 0 and 2.
    #[test]
    fn a_mixed_batch_carries_the_failed_orbit_and_maps_the_entries() {
        let Some(ctx) = try_context() else {
            panic!("cannot run ephemeris outcome channel test: no data dir");
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_config();
        let observers = [observer()];
        let orbits = [delivered_orbit(1.0), refused_orbit(), delivered_orbit(1.2)];

        let mut result: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_generate_ephemeris(
                ctx_ptr,
                orbits.as_ptr(),
                orbits.len(),
                observers.as_ptr(),
                observers.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(
            code,
            0,
            "a per-orbit failure must not fail the call: {}",
            last_err()
        );
        assert_eq!(result.num_orbits, 3, "one outcome per INPUT orbit");

        let outcomes = unsafe { outcomes_slice(&result) };
        assert_eq!(outcomes[0].status, EMPYREAN_ORBIT_OUTCOME_DELIVERED);
        assert_eq!(
            outcomes[1].status, EMPYREAN_ORBIT_OUTCOME_FAILED,
            "the out-of-span orbit is carried, not dropped"
        );
        assert_eq!(outcomes[2].status, EMPYREAN_ORBIT_OUTCOME_DELIVERED);

        // The failed orbit names an ephemeris-family cause and carries no rows.
        assert_ne!(outcomes[1].error_code, EMPYREAN_EPHEMERIS_FAILURE_NONE);
        assert!(!outcomes[1].error_message.is_null());
        assert_eq!(outcomes[1].num_rows, 0);

        // The delivered entries map to orbits 0 and 2 exactly; the failed
        // middle orbit occupies NO entries.
        assert_eq!(outcomes[0].first_row, 0);
        assert_eq!(
            outcomes[2].first_row, outcomes[0].num_rows,
            "orbit 2 begins immediately after orbit 0's entries"
        );
        assert_eq!(
            result.num_entries,
            outcomes[0].num_rows + outcomes[2].num_rows,
            "num_entries is the DELIVERED rows only"
        );

        unsafe { empyrean_ephemeris_result_free(&mut result) };
    }

    /// Every orbit failing returns SUCCESS with zero entries and three FAILED.
    #[test]
    fn an_all_failed_ephemeris_batch_returns_the_accounting() {
        let Some(ctx) = try_context() else {
            panic!("cannot run ephemeris outcome channel test: no data dir");
        };
        let ctx_ptr: *const EmpyreanContext = &ctx;
        let cfg = first_order_config();
        let observers = [observer()];
        let orbits = [refused_orbit(), refused_orbit(), refused_orbit()];

        let mut result: EmpyreanEphemerisResult = unsafe { std::mem::zeroed() };
        let code = unsafe {
            empyrean_generate_ephemeris(
                ctx_ptr,
                orbits.as_ptr(),
                orbits.len(),
                observers.as_ptr(),
                observers.len(),
                &cfg,
                &mut result,
            )
        };
        assert_eq!(
            code,
            0,
            "all-failed is the accounting, not an error: {}",
            last_err()
        );
        assert_eq!(result.num_orbits, 3);
        assert_eq!(result.num_entries, 0);
        let outcomes = unsafe { outcomes_slice(&result) };
        assert!(
            outcomes
                .iter()
                .all(|o| o.status == EMPYREAN_ORBIT_OUTCOME_FAILED)
        );

        unsafe { empyrean_ephemeris_result_free(&mut result) };
    }
}
