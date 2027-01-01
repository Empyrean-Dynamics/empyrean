//! Observation planning: how much would a candidate observation tighten
//! the orbit?
//!
//! [`Context::evaluate_plan`] takes an orbit that carries a covariance (the
//! information prior), in any representation, frame and origin, plus a
//! list of candidate observations, and reports what each one buys: the
//! prior and posterior covariance metrics, and a per-candidate marginal
//! information gain.
//!
//! Candidates are optical (RA/Dec astrometry from a registered
//! observatory) or radar. Radar folds a predicted delay (range) and/or
//! Doppler (range-rate) measurement, the line-of-sight information that
//! angles-only optical cannot supply. Its measurement σ is the
//! Cramér-Rao bound set by the waveform bandwidth and the effective SNR:
//! either supply the SNR directly ([`RadarPlanSpec::given`]) or let the
//! engine derive it from a link budget over the target's physical
//! properties ([`RadarPlanSpec::link_budget`]). The link-budget path
//! never silently defaults a missing property: whatever it had to
//! assume comes back on
//! [`CandidateKind::Radar::provenance`](CandidateKind::Radar).
//!
//! # Example: is one more night worth it?
//!
//! ```no_run
//! use empyrean::{Context, Epoch, PlannedObservation, PlanningConfig};
//!
//! let ctx = Context::from_data_dir(None)?;
//! let batch = empyrean::query_sbdb(&["99942"], None)?;
//!
//! // The planner restates the orbit as Cartesian about the barycentre itself.
//! let orbit = &batch.orbits[0];
//!
//! // Two nights at Pan-STARRS 1 (F51), 0.2" per axis.
//! let t0 = orbit.state.epoch.mjd_tdb()?;
//! let planned = vec![
//!     PlannedObservation::optical("F51", [0.2, 0.2], Epoch::from_mjd_tdb(t0 + 30.0)),
//!     PlannedObservation::optical("F51", [0.2, 0.2], Epoch::from_mjd_tdb(t0 + 31.0)),
//! ];
//!
//! let plan = ctx.evaluate_plan(orbit, None, &planned, &PlanningConfig::default())?;
//! println!(
//!     "position σ {:.1} km → {:.1} km",
//!     plan.prior.position_sigma_km, plan.posterior.position_sigma_km,
//! );
//! for c in &plan.candidates {
//!     println!(
//!         "{}: {:.1}% position improvement",
//!         c.obs_code,
//!         100.0 * c.marginal_position_improvement,
//!     );
//! }
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! # Reading the result
//!
//! - [`PlanResult::prior`] / [`PlanResult::posterior`] bracket the
//!   campaign: the covariance before any of the candidates and after all
//!   of them. A candidate reported unobservable is **still folded**:
//!   `observable` does not gate the fold; see
//!   [`PlanCandidate::observable`].
//! - [`PlanCandidate::cumulative`] is the running covariance after that
//!   candidate and every one the engine folded before it, so the
//!   sequence shows where the campaign saturates.
//! - [`PlanCandidate::marginal_volume_reduction`] and
//!   [`PlanCandidate::marginal_position_improvement`] are what that one
//!   observation adds **given the ones already folded before it**, not a
//!   standalone score. Rank on either, but see the ordering note below.
//! - [`PlanCandidate::observable`] carries an engine verdict on an
//!   optical row and is always `true` on a radar row; the filters are
//!   engine-set and not caller-configurable. Read the per-kind detail on
//!   the field before using it as a feasibility gate.
//!
//! Ordering, conditional marginals, and the deliberate subsetting are
//! documented on [`Context::evaluate_plan`], where rustdoc renders them;
//! this module is private, so this block is not part of the public docs.

use crate::context::Context;
use crate::error::{Error, Result};
use crate::orbit::Orbit;
use crate::plan_survival::{
    DestructionProbability, DetectionInformation, EscalationTrigger, PlanBranchGain, PlanSurvival,
    PlanningWarning, SurvivalCensus, SurvivalWindow,
};
use crate::propagate::ForceModelTier;
use crate::time::Epoch;
use std::ffi::{CStr, CString};

// ── Input types ─────────────────────────────────────────────────────

/// A radar dish the planner can schedule against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RadarStation {
    /// Goldstone DSS-14, the 70 m transmit/receive antenna.
    GoldstoneDSS14,
    /// The Green Bank Telescope, receive-only (bistatic with a
    /// transmitting dish).
    GreenBank,
    /// Arecibo. Collapsed in 2020; accepted here only so a historical
    /// plan can be described; scheduling it is rejected by the engine.
    Arecibo,
}

impl RadarStation {
    fn to_ffi(self) -> u8 {
        match self {
            RadarStation::GoldstoneDSS14 => 0,
            RadarStation::GreenBank => 1,
            RadarStation::Arecibo => 2,
        }
    }
}

/// Which radar observable(s) a candidate would measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RadarMode {
    /// Round-trip delay only: a range measurement.
    Delay,
    /// Doppler shift only: a range-rate measurement.
    Doppler,
    /// Both delay and Doppler.
    Both,
}

impl RadarMode {
    fn to_ffi(self) -> u8 {
        match self {
            RadarMode::Delay => 0,
            RadarMode::Doppler => 1,
            RadarMode::Both => 2,
        }
    }

    fn from_ffi(tag: i32) -> Option<Self> {
        match tag {
            0 => Some(RadarMode::Delay),
            1 => Some(RadarMode::Doppler),
            2 => Some(RadarMode::Both),
            _ => None,
        }
    }
}

/// Target physical properties the radar link budget needs to predict an
/// SNR. Every field is optional; `None` means "not known".
///
/// The link budget refuses rather than substitutes: it will not invent a
/// value for a property it needs, and any property it *derived* from the
/// others is reported on
/// [`CandidateKind::Radar::provenance`](CandidateKind::Radar). Only
/// [`RadarPlanSpec::link_budget`] reads these; a spec built with
/// [`RadarPlanSpec::given`] carries its SNR directly.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TargetRadarProperties {
    /// Absolute magnitude \\(H\\) (mag).
    pub h_mag: Option<f64>,
    /// Visual geometric albedo \\(p_V\\).
    pub visual_albedo: Option<f64>,
    /// Radar (OC) albedo.
    pub radar_albedo: Option<f64>,
    /// Effective diameter (km).
    pub diameter_km: Option<f64>,
    /// Rotation period (hours). Caps the coherent integration time.
    pub spin_period_hours: Option<f64>,
}

/// The radar measurement a candidate would make: the link (transmit and
/// receive dishes), the waveform, and how the effective SNR is sourced.
///
/// Build with [`given`](Self::given) when the SNR is already known (from
/// a scheduling tool or a previous apparition), or
/// [`link_budget`](Self::link_budget) to have it derived from the
/// target's physical properties.
#[derive(Debug, Clone, PartialEq)]
pub struct RadarPlanSpec {
    /// Transmitting dish.
    pub transmit_station: RadarStation,
    /// Receiving dish. Equal to `transmit_station` for a monostatic
    /// observation.
    pub receive_station: RadarStation,
    /// Which observable(s) to measure.
    pub mode: RadarMode,
    /// Waveform bandwidth (Hz): sets the delay (range) σ. Must be
    /// positive for [`RadarMode::Delay`] or [`RadarMode::Both`].
    pub bandwidth_hz: f64,
    /// Doppler frequency resolution (Hz): sets the range-rate σ. Must be
    /// positive for [`RadarMode::Doppler`] or [`RadarMode::Both`].
    pub freq_resolution_hz: f64,
    /// Effective SNR as a linear power ratio, not dB. `None` derives it
    /// from the link budget over [`target`](Self::target) and
    /// [`integration_s`](Self::integration_s).
    pub snr: Option<f64>,
    /// Target properties for the link budget. **Refused** alongside a
    /// supplied [`snr`](Self::snr) rather than ignored: the two are
    /// different requests, and the supplied-SNR path has nowhere to
    /// carry them.
    pub target: TargetRadarProperties,
    /// Coherent integration time (s) for the link budget. **Refused**
    /// alongside a supplied [`snr`](Self::snr), like
    /// [`target`](Self::target).
    pub integration_s: f64,
}

impl RadarPlanSpec {
    /// A radar candidate whose effective SNR is supplied by the caller.
    pub fn given(
        transmit_station: RadarStation,
        receive_station: RadarStation,
        mode: RadarMode,
        bandwidth_hz: f64,
        freq_resolution_hz: f64,
        snr: f64,
    ) -> Self {
        Self {
            transmit_station,
            receive_station,
            mode,
            bandwidth_hz,
            freq_resolution_hz,
            snr: Some(snr),
            target: TargetRadarProperties::default(),
            integration_s: 0.0,
        }
    }

    /// A radar candidate whose effective SNR is derived from the link
    /// budget over the target's physical properties.
    pub fn link_budget(
        transmit_station: RadarStation,
        receive_station: RadarStation,
        target: TargetRadarProperties,
        integration_s: f64,
        mode: RadarMode,
        bandwidth_hz: f64,
        freq_resolution_hz: f64,
    ) -> Self {
        Self {
            transmit_station,
            receive_station,
            mode,
            bandwidth_hz,
            freq_resolution_hz,
            snr: None,
            target,
            integration_s,
        }
    }
}

/// The measurement a [`PlannedObservation`] would make.
#[derive(Debug, Clone, PartialEq)]
pub enum PlannedObservationKind {
    /// Optical astrometry from a registered observatory.
    Optical {
        /// Registered MPC observatory code.
        optical_code: String,
        /// Assumed 1σ `(RA·cosδ, Dec)` astrometric uncertainty (arcsec).
        optical_sigma_arcsec: [f64; 2],
        /// The star catalogue the observation will be reduced with, as its
        /// ADES `astCat` code (`"Gaia3"`, `"UCAC4"`). [`PlannedObservation::optical`]
        /// states [`DEFAULT_PLANNED_CATALOG`]; `None` states no catalogue and the
        /// candidate is weighted as a fit weights a row that states none. A code
        /// the MPC's list does not name is refused by name.
        catalog: Option<String>,
        /// The MPC program code (two characters, `"02"`); `None` states none.
        program: Option<String>,
    },
    /// Radar delay and/or Doppler.
    Radar(Box<RadarPlanSpec>),
}

/// The star catalogue [`PlannedObservation::optical`] states: the engine's
/// default for a planned row, `"Gaia3"`.
pub const DEFAULT_PLANNED_CATALOG: &str = "Gaia3";

/// One candidate observation: when it would be taken and what it would
/// measure.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedObservation {
    /// Planned epoch: the receive epoch for a radar candidate.
    pub epoch: Epoch,
    /// Optical or radar, with that kind's parameters.
    pub kind: PlannedObservationKind,
}

impl PlannedObservation {
    /// An optical candidate at a registered observatory, with the
    /// assumed 1σ `(RA·cosδ, Dec)` astrometric uncertainty in arcsec.
    pub fn optical(
        optical_code: impl Into<String>,
        optical_sigma_arcsec: [f64; 2],
        epoch: Epoch,
    ) -> Self {
        Self {
            epoch,
            kind: PlannedObservationKind::Optical {
                optical_code: optical_code.into(),
                optical_sigma_arcsec,
                catalog: Some(DEFAULT_PLANNED_CATALOG.to_string()),
                program: None,
            },
        }
    }

    /// State the star catalogue an optical candidate is reduced with (`None`
    /// states none). Has no effect on a radar candidate.
    #[must_use]
    pub fn with_catalog(mut self, catalog: Option<String>) -> Self {
        if let PlannedObservationKind::Optical { catalog: c, .. } = &mut self.kind {
            *c = catalog;
        }
        self
    }

    /// State the MPC program code of an optical candidate (`None` states none).
    /// Has no effect on a radar candidate.
    #[must_use]
    pub fn with_program(mut self, program: Option<String>) -> Self {
        if let PlannedObservationKind::Optical { program: p, .. } = &mut self.kind {
            *p = program;
        }
        self
    }

    /// A radar candidate at the given receive epoch.
    pub fn radar(spec: RadarPlanSpec, epoch: Epoch) -> Self {
        Self {
            epoch,
            kind: PlannedObservationKind::Radar(Box::new(spec)),
        }
    }
}

/// Per-site astrometric assumptions and observability filters.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservatoryConfig {
    /// MPC observatory code.
    pub obs_code: String,
    /// Assumed 1σ `(RA·cosδ, Dec)` uncertainty (arcsec).
    pub sigma_arcsec: [f64; 2],
    /// Limiting apparent magnitude.
    pub max_apparent_mag: f64,
    /// Minimum solar elongation (degrees).
    pub min_elongation_deg: f64,
    /// Minimum geometric elevation of the target above the site's local
    /// horizon (degrees), ignoring atmospheric refraction.
    ///
    /// `0.0` is the geometric horizon and the engine's default, the
    /// least-opinionated statement the geometry can make, not an
    /// observing recommendation: airmass there is ≈ 38, and real
    /// programs cut between 20° and 30°.
    pub min_elevation_deg: f64,
    /// Solar altitude at or below which the site counts as dark
    /// (degrees). `None` takes the engine's default of −18°,
    /// astronomical twilight.
    ///
    /// An `Option` rather than a bare `f64` because `0.0` is a legal
    /// solar altitude (the Sun's centre on the geometric horizon) so a
    /// defaulted zero would quietly plan a campaign in daylight. The
    /// other conventions are civil (−6°) and nautical (−12°); above
    /// +90° disables the gate.
    pub max_sun_altitude_deg: Option<f64>,
    /// The four twilight thresholds that structure the [night
    /// product](Context::compute_visibility), or `None` for the engine's
    /// defaults (−0.833° / −6° / −12° / −18°).
    ///
    /// All-or-nothing: the engine validates the four as a group (they must
    /// strictly descend), so they are set together or not at all. `None`
    /// takes the engine defaults, and is the only choice that affects
    /// [`Context::evaluate_plan`] in no way (that seam reads none of them).
    pub twilight_thresholds: Option<TwilightThresholds>,
    /// A caller-supplied UTC epoch for the
    /// [`AnchorPolicy::ExplicitUTC`] anchor, or `None` for the three
    /// site-derived anchors only. Every night whose noon-to-noon span
    /// contains it also carries an explicit anchor there.
    pub explicit_anchor_utc: Option<Epoch>,
}

/// The four Sun-altitude thresholds the [night
/// product](Context::compute_visibility) reports crossings of, in degrees.
/// Must strictly descend (sunset > civil > nautical > astronomical) or the
/// survey refuses the observatory by name; the field names mirror the
/// engine's `ObservatoryConfig` one for one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwilightThresholds {
    /// Sunset/sunrise on the refraction-corrected visible horizon
    /// (default −0.833°).
    pub sunset_sun_altitude_deg: f64,
    /// Civil twilight (default −6°).
    pub civil_twilight_sun_altitude_deg: f64,
    /// Nautical twilight (default −12°).
    pub nautical_twilight_sun_altitude_deg: f64,
    /// Astronomical twilight (default −18°).
    pub astronomical_twilight_sun_altitude_deg: f64,
}

/// Configuration for [`Context::evaluate_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlanningConfig {
    /// Force-model tier for the planning propagation.
    pub force_model: ForceModelTier,
    /// Adaptive integrator truncation-error tolerance. Default
    /// [`GR15_DEFAULT_EPSILON`](crate::GR15_DEFAULT_EPSILON) (1e-7).
    pub epsilon: f64,
    /// Per-site astrometric assumptions.
    ///
    /// **Not consulted by** [`Context::evaluate_plan`], which reads each
    /// optical candidate's σ from that candidate's own
    /// [`PlannedObservation`] and applies engine-set observability
    /// filters that no field here reaches. A non-empty list is rejected
    /// rather than accepted and ignored. The field exists because it is
    /// part of the shared planning configuration; it becomes live if a
    /// surface that reads it is exposed.
    pub observatories: Vec<ObservatoryConfig>,
    /// Worker threads. `None` uses every available core.
    ///
    /// **Not consulted by** [`Context::evaluate_plan`], which evaluates
    /// one orbit and does not shard the work. Any value other than
    /// `None` is rejected rather than accepted and ignored.
    pub num_threads: Option<usize>,
    /// Uncertainty method for the covariance fold. The default
    /// [`UncertaintyMethod::FirstOrder`](crate::UncertaintyMethod::FirstOrder)
    /// is the single-linearization Gaussian fold; the planner also honours
    /// `SecondOrder`, `SigmaPoint`, `MonteCarlo` and `Auto`, each reported
    /// on [`PlanResult::resolved_method`] in the covariance-kind
    /// vocabulary. `Mixture` is refused by name.
    pub uncertainty_method: crate::UncertaintyMethod,
    /// Form the expansion index of the sky rows a planning call publishes (the
    /// visibility survey's and the plan's own ephemeris), under every method.
    /// Default `false`: only `Auto` forms it, so a default call does not pay for
    /// a second-order run. A method that propagates no curvature cannot form
    /// the index from its own flight, so asking for it costs one extra
    /// second-order propagation of the orbit; without it such a row reads "no
    /// curvature propagated". The switch never changes a delivered value.
    pub assess_expansion_validity: bool,
    /// How a planned optical observation is weighted: the fit's own weight
    /// computation, so the plan predicts a fit run under the same
    /// configuration. Default [`WeightingConfig::default`](crate::od::WeightingConfig::default), the empyrean
    /// weighting (the VFCC2017 station floors and the nightly law). A
    /// candidate's catalogue and program code
    /// ([`PlannedObservationKind::Optical`]) are what the station rules read.
    pub weighting: crate::od::WeightingConfig,
}

impl Default for PlanningConfig {
    fn default() -> Self {
        Self {
            force_model: ForceModelTier::Standard,
            epsilon: crate::GR15_DEFAULT_EPSILON,
            observatories: Vec::new(),
            num_threads: None,
            uncertainty_method: crate::UncertaintyMethod::FirstOrder,
            assess_expansion_validity: false,
            weighting: crate::od::WeightingConfig::default(),
        }
    }
}

// ── Output types ────────────────────────────────────────────────────

/// Why a [`CovarianceMetrics::log_det`] is `None`: the nonlinear
/// transport that made the absolute determinant ill-posed, named rather
/// than left a bare `None`. Mirrors `empyrean_core::planning::LogDetWithheld`
/// variant for variant.
///
/// Carried (`Some`) on [`CovarianceMetrics::log_det_withheld`] exactly
/// when [`CovarianceMetrics::log_det`] is `None`; a prior-epoch metric and
/// a report-epoch metric under the single-linearization transport deliver
/// `log_det` and leave this `None`. The two are complementary: exactly
/// one is `Some`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogDetWithheld {
    /// Reached by the closed-form second-order moment transport: the
    /// about-nominal second moment of a curved cloud carries no
    /// epoch-invariant determinant identity.
    SecondOrderMoment,
    /// Reached by a sampled transport whose products are flown-member
    /// sample moments, named by the sampled kind that produced them
    /// ([`SigmaPoint`](crate::CovarianceKind::SigmaPoint) or
    /// [`MonteCarlo`](crate::CovarianceKind::MonteCarlo)).
    SampledMoment {
        /// The sampled transport kind.
        method: crate::CovarianceKind,
    },
    /// Reached by a Gaussian-mixture moment transport. Not produced by
    /// this planning surface (the single-linearization fold runs), but
    /// named so the withholding vocabulary is complete.
    MixtureMoment,
}

/// Summary metrics for a state covariance: the prior, the posterior, or
/// a candidate's running total.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovarianceMetrics {
    /// RSS position 1σ (km), at the last planned observation (every metric
    /// of this struct is the covariance propagated to the last planned
    /// observation, not the covariance at the orbit's epoch).
    pub position_sigma_km: f64,
    /// RSS velocity 1σ (m/s) at the last planned observation.
    pub velocity_sigma_m_s: f64,
    /// Semi-major axis of the 1σ position ellipsoid (km).
    pub semi_major_km: f64,
    /// Semi-minor axis of the 1σ position ellipsoid (km).
    pub semi_minor_km: f64,
    /// \\(\\ln \\det \\Sigma\\) over the 6×6 state covariance, the
    /// absolute D-optimality criterion. `Some` at the prior epoch and at a
    /// report epoch reached under the single-linearization transport,
    /// the only transport [`Context::evaluate_plan`] runs, so it is
    /// `Some` on every result this crate returns today. `None` only when
    /// [`log_det_withheld`](Self::log_det_withheld) names a nonlinear
    /// transport that made the absolute determinant ill-posed (never a
    /// `None` without a reason beside it). The epoch-invariant
    /// [`PlanResult::log_det_gain`] stays available on every rung.
    ///
    /// **In au and au·day⁻¹** when present, unlike the four fields above,
    /// which are rescaled to km and m/s. A log-determinant is dimensional,
    /// so the absolute value depends on that choice: the same covariance
    /// expressed in km and m/s gives a value larger by
    /// \\(6\\ln(\\mathrm{km/au}) + 6\\ln(\\mathrm{(m/s)/(au/day)}) \\approx
    /// 199.13\\). Differences between two `log_det` values on this
    /// surface are unit-invariant and can be compared directly.
    pub log_det: Option<f64>,
    /// Why [`log_det`](Self::log_det) is `None`, when it is. `None`
    /// whenever `log_det` is `Some`: the two are complementary, exactly
    /// one carries the state.
    pub log_det_withheld: Option<LogDetWithheld>,
}

/// One predicted sky position from the plan's optical ephemeris.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanEphemerisPoint {
    /// Epoch of the prediction.
    pub epoch: Epoch,
    /// Predicted topocentric right ascension (degrees, ICRF).
    pub ra_deg: f64,
    /// Predicted topocentric declination (degrees, ICRF).
    pub dec_deg: f64,
}

/// What a candidate turned out to be, with the fields only that kind
/// reports.
#[derive(Debug, Clone, PartialEq)]
pub enum CandidateKind {
    /// Optical astrometry. The sky-plane geometry on
    /// [`PlanCandidate`] applies.
    Optical,
    /// Radar delay and/or Doppler. The sky-plane geometry on
    /// [`PlanCandidate`] does not apply and is reported as `None`.
    Radar {
        /// Observable(s) measured.
        mode: RadarMode,
        /// Effective SNR the measurement σ was derived from (linear
        /// power ratio, not dB): either the supplied value or the one
        /// the link budget produced.
        snr: f64,
        /// One-way topocentric range to the target at the receive epoch
        /// (km), from the predicted round-trip delay.
        range_km: f64,
        /// Assumptions the link budget had to make to reach the SNR,
        /// for example a diameter derived from \\(H\\) and \\(p_V\\), or
        /// coherent integration left uncapped because the spin period
        /// is unknown, or an integration capped by a known spin period.
        /// Empty only when the SNR was supplied, or when every input was
        /// given *and* the requested integration already fit inside the
        /// speckle-decorrelation time.
        provenance: Vec<String>,
    },
}

/// What one candidate observation would buy.
///
/// The sky-plane geometry fields are `None` on a radar candidate: radar
/// measures line-of-sight range and range-rate, not a sky-plane
/// position, so there is no on-sky ellipse to report and a numeric zero
/// there would read as a measured zero.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanCandidate {
    /// This candidate's row in [`PlanResult::ephemeris`] for an optical
    /// candidate; its rank among the radar candidates, ordered by epoch,
    /// for a radar one.
    ///
    /// A radar row carries no epoch of its own, so this rank is the only
    /// key back to the input: sort the radar candidates you submitted by
    /// epoch and the *n*-th is the row with `index == n`.
    pub index: usize,
    /// Observatory code (optical) or receive-station code (radar).
    pub obs_code: String,
    /// Optical or radar, with that kind's reported fields.
    pub kind: CandidateKind,
    /// Whether the candidate passes its observability filters, with a
    /// different meaning per kind, so branch on
    /// [`kind`](Self::kind) before using it as a gate.
    ///
    /// On an **optical** row this is a real engine verdict, and today it
    /// is a solar-elongation test and nothing else: the limiting
    /// magnitude the engine would also apply cannot fire, because the
    /// target's absolute magnitude does not reach the planner. On a
    /// **radar** row it is always `true`: no radar feasibility test
    /// runs on this entry point, so `true` here means "not assessed",
    /// not "checked and cleared". In particular no antenna-elevation or
    /// horizon test is applied, so a track below the horizon still
    /// reports `true`.
    ///
    /// The filters are engine-set and not caller-configurable. An
    /// unobservable candidate is reported rather than dropped, **and is
    /// still folded** into [`cumulative`](Self::cumulative) and
    /// [`PlanResult::posterior`]: this flag does not gate the fold. Only
    /// a candidate whose observation partials the engine could not
    /// compute leaves the covariance untouched, and that shows as a
    /// [`marginal_volume_reduction`](Self::marginal_volume_reduction) of
    /// exactly 1.
    pub observable: bool,
    /// Prior along-track 1σ on the sky plane (arcsec), in the frame of
    /// the predicted sky motion. Optical only.
    ///
    /// "Prior" is literal: the campaign prior mapped to this candidate's
    /// epoch with **no** candidate folded, not even this one. Its
    /// partner [`post_along_track_sigma_arcsec`](Self::post_along_track_sigma_arcsec)
    /// is cumulative, so the pair is not a single-observation bracket.
    pub along_track_sigma_arcsec: Option<f64>,
    /// Prior cross-track 1σ on the sky plane (arcsec). Same "no
    /// candidate folded" basis as
    /// [`along_track_sigma_arcsec`](Self::along_track_sigma_arcsec).
    /// Optical only.
    ///
    /// Along- and cross-track are a projection onto the sky-motion
    /// frame, not the principal axes of the sky covariance, so
    /// cross-track may legitimately exceed along-track.
    pub cross_track_sigma_arcsec: Option<f64>,
    /// Prior RA·cosδ 1σ (arcsec), no candidate folded. Optical only.
    pub ra_sigma_arcsec: Option<f64>,
    /// Prior Dec 1σ (arcsec), no candidate folded. Optical only.
    pub dec_sigma_arcsec: Option<f64>,
    /// Position angle of the predicted **sky motion** (degrees, east of
    /// north), the axis the along/cross-track σ above are projected
    /// onto. Optical only.
    ///
    /// This is kinematic and does not depend on the covariance: it is
    /// not the orientation of the sky-plane uncertainty ellipse. The
    /// range is \\((-180, 180]\\); add 360 **to negative values**
    /// (equivalently `pa.rem_euclid(360.0)`) for the conventional
    /// \\([0, 360)\\) position-angle convention.
    pub position_angle_deg: Option<f64>,
    /// Per-dimension generalized-variance ratio from this one
    /// observation, \\((\\det \\Sigma_\\text{post} / \\det
    /// \\Sigma_\\text{prior})^{1/6}\\) over the 6×6 state covariance
    /// (≤ 1): a D-optimality score normalized to one dimension, so it
    /// reads as a linear scale factor and is comparable across plans.
    ///
    /// The 1σ ellipsoid *volume* ratio is this value **cubed**, and the
    /// raw determinant ratio is it to the **sixth** power. The value is
    /// conditional on the candidates folded before this one; see
    /// "Ordering, and what the marginals are conditional on" on
    /// [`Context::evaluate_plan`].
    pub marginal_volume_reduction: f64,
    /// Fractional position-σ improvement from this one observation,
    /// in \\([0, 1]\\). Conditional on the candidates folded before it,
    /// like [`marginal_volume_reduction`](Self::marginal_volume_reduction).
    pub marginal_position_improvement: f64,
    /// Along-track 1σ after folding this observation **and every one
    /// folded before it** (arcsec). Optical only.
    ///
    /// Cumulative, on the same basis as [`cumulative`](Self::cumulative),
    /// not the far end of a single-observation bracket against
    /// [`along_track_sigma_arcsec`](Self::along_track_sigma_arcsec),
    /// which folds nothing.
    pub post_along_track_sigma_arcsec: Option<f64>,
    /// Cross-track 1σ after folding this observation and every one
    /// folded before it (arcsec). Cumulative, like
    /// [`post_along_track_sigma_arcsec`](Self::post_along_track_sigma_arcsec).
    /// Optical only.
    pub post_cross_track_sigma_arcsec: Option<f64>,
    /// Covariance metrics after folding this observation and every one
    /// folded before it, including any reported unobservable, since the
    /// fold does not consult [`observable`](Self::observable).
    pub cumulative: CovarianceMetrics,
    /// Width of the solve-for set this candidate folded into. 6 for an
    /// orbit that declares no parameter, and 6 plus its declared axes
    /// otherwise; see [`Context::evaluate_plan`].
    pub active_width: usize,
    /// The destruction probability before this candidate's epoch, when an encounter may
    /// have destroyed the object with a probability too large for a Gaussian:
    /// `destruction_probability` is the best estimate and `destruction_probability_upper`
    /// the bound the decisions read (equal to it unless the object is captured, or an
    /// encounter's target-plane covariance is stretched so far that its determinant is
    /// rounding error and the bound also covers the minor axis the rounding hides). On a
    /// Monte Carlo plan the census, with the candidate folded over the survivors; on a
    /// moment rung the largest probability and the largest bound through the encounters
    /// whose onset precedes the candidate, with the candidate's products pure beside it.
    /// `None` on a candidate past no such encounter: never a zero probability.
    pub destruction_probability: Option<DestructionProbability>,
    /// The sky mean shift of this candidate's predicted position under the
    /// prior support, per observed axis (longitude times cosine of
    /// latitude, latitude), in arcseconds: the curvature bias of the
    /// predicted observable, a diagnostic that never enters the posterior.
    /// Under [`UncertaintyMethod::SecondOrder`](crate::UncertaintyMethod) it
    /// is \\( \\tfrac12 \\operatorname{tr}(H \\Sigma_0) \\); under the
    /// sampled methods it is the weighted mean of the flown members' sky
    /// displacement minus the nominal prediction. `None` under the first-order
    /// method and on a radar candidate: not measured, never zero.
    pub sky_mean_shift_arcsec: Option<[f64; 2]>,
    /// The curvature index of this candidate's predicted observable under the
    /// prior covariance, per observed axis (optical: longitude times cosine
    /// of latitude, latitude; radar: delay, Doppler): the ratio of the
    /// curvature 1 sigma to the linear 1 sigma, dimensionless. A
    /// prior-support validity number, not an error ranking. `None` unless
    /// the plan ran the second-order method: not measured, never zero.
    pub curvature_index: Option<[f64; 2]>,
    /// How this candidate was weighted: the σ it states, the σ the fold used
    /// and the rule between them. `Some` on an optical candidate; `None` on a
    /// radar candidate, which is weighted at its own Cramér-Rao σ.
    pub weighting: Option<CandidateWeighting>,
}

/// How one planned optical candidate was weighted.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateWeighting {
    /// The RA·cosδ 1σ the candidate states (arcsec).
    pub sigma_ra_stated_arcsec: f64,
    /// The Dec 1σ the candidate states (arcsec).
    pub sigma_dec_stated_arcsec: f64,
    /// The RA·cosδ 1σ the fold weighted the candidate with (arcsec).
    pub sigma_ra_used_arcsec: f64,
    /// The Dec 1σ the fold weighted the candidate with (arcsec).
    pub sigma_dec_used_arcsec: f64,
    /// Which branch of the weighting supplied the base σ.
    pub sigma_source: crate::od::SigmaSource,
    /// The factor the base σ was inflated by to reach the σ used.
    pub sigma_scale_applied: f64,
    /// The catalogue the row stated to the weighting; `None` when it states none.
    pub catalog: Option<String>,
    /// The program code the row stated; `None` when it states none.
    pub program: Option<String>,
}

/// The result of evaluating an observation plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanResult {
    /// Orbit identifier the plan was evaluated for.
    pub orbit_id: String,
    /// Covariance metrics before any of the candidates.
    pub prior: CovarianceMetrics,
    /// Covariance metrics after **every** candidate submitted.
    ///
    /// Not the observable subset: the fold does not consult
    /// [`PlanCandidate::observable`], so a candidate reported
    /// unobservable still contributes here. To price the observable
    /// subset, drop those candidates from `planned` and evaluate again.
    ///
    /// What *does* gate the fold is whether the engine could compute the
    /// candidate's observation partials. A candidate for which it could
    /// not leaves the covariance untouched, and its signature is a
    /// [`PlanCandidate::marginal_volume_reduction`] of exactly 1 with
    /// [`PlanCandidate::cumulative`] unchanged from the previous row.
    pub posterior: CovarianceMetrics,
    /// Epoch-invariant prior→posterior change in the absolute 6×6
    /// state-block \\(\\ln \\det \\Sigma\\) (nats), formed once at the
    /// prior's epoch where both are well-posed: negative when the planned
    /// observations shrink the covariance volume, and
    /// \\(\\exp(\\text{gain}/6)\\) is the whole-plan 1σ-volume ratio.
    /// Always finite: it is reached before any transport, so it stays
    /// available even when [`prior`](Self::prior) /
    /// [`posterior`](Self::posterior) withhold their `log_det` past a
    /// nonlinear transport. In the unit-invariant au/au·day⁻¹ convention
    /// of [`CovarianceMetrics::log_det`], though as a *difference* it is
    /// the same in any consistent unit choice.
    ///
    /// The score is the expectation over the outcomes: the sum, over
    /// [`branch_gains`](Self::branch_gains), of each branch's weight times its
    /// gain. A plan with no encounter that may destroy the object has one
    /// branch of weight 1 and the score is that branch's gain; past an
    /// encounter that may have destroyed it the object may be destroyed before
    /// a candidate, and the score weighs what each outcome would have taught.
    /// The information in whether the object is seen at all is not counted
    /// ([`detection_information`](Self::detection_information) bounds it).
    ///
    /// For an object the Earth captures, the score under
    /// [`UncertaintyMethod::FirstOrder`](crate::UncertaintyMethod::FirstOrder)
    /// is an approximation, because each branch's own gain is first order's;
    /// plan such an object with `Auto` or Monte Carlo. On the captured orbit of
    /// this crate's plan tests (a geocentric ellipse of 120 km perigee altitude
    /// and 100,000 km apogee, one optical observation a day after the epoch)
    /// first order scores -19.86 nats, `Auto` scores -19.28 (it resolves to
    /// Monte Carlo) and Monte Carlo with 2000 samples scores -19.28; the branch
    /// that survives gains -22.05 nats at first order and -21.45 under Monte
    /// Carlo.
    pub log_det_gain: f64,
    /// Per-candidate analysis, in ascending epoch order rather than the
    /// order the candidates were supplied in.
    pub candidates: Vec<PlanCandidate>,
    /// Width of the solve-for set. 6 for an orbit that declares no
    /// parameter, and 6 plus its declared axes otherwise; see
    /// [`Context::evaluate_plan`].
    pub active_width: usize,
    /// Predicted sky position for each optical candidate, in
    /// chronological order. An optical candidate's
    /// [`PlanCandidate::index`] is its row here. Empty for a radar-only
    /// plan.
    pub ephemeris: Vec<PlanEphemerisPoint>,
    /// The covariance kind the fold resolved to and reported the prior /
    /// posterior / cumulative metrics under. `FirstOrder` resolves to
    /// [`CovarianceKind::Linear`](crate::CovarianceKind::Linear),
    /// `SecondOrder` / `SigmaPoint` / `MonteCarlo` to their own kinds;
    /// [`UncertaintyMethod::auto`](crate::UncertaintyMethod::auto) is
    /// reported as the kind it ran, never as `Auto`. It is the box the
    /// search is sized to, so a sampled transport's
    /// [`CovarianceMetrics::log_det_withheld`] reads under this same kind.
    pub resolved_method: crate::CovarianceKind,
    /// The rung the report-epoch products were read under, which can sit above
    /// [`resolved_method`](Self::resolved_method) (the fold's own kind): an
    /// `Auto` plan that landed on Monte Carlo for a destruction probability reports it here.
    pub resolved_report_method: crate::CovarianceKind,
    /// What the plan's encounters may have destroyed of the object:
    /// `destruction_probability` is the best estimate and `destruction_probability_upper`
    /// is the bound decisions read, equal to it unless the object is captured, or an
    /// encounter's target-plane covariance is stretched so far that its determinant is
    /// rounding error and the bound also covers the minor axis the rounding hides. `None`
    /// for a plan with no encounter that may have destroyed the object with a probability
    /// too large for a Gaussian (a clean plan); never a zero probability.
    pub survival: Option<PlanSurvival>,
    /// Every certifier that condemned a cheaper rung for an `Auto` plan,
    /// never only the first. Empty under an explicit method.
    pub escalation_triggers: Vec<EscalationTrigger>,
    /// The epochs a survival-conditioned set was conditioned through; `None`
    /// when no set was conditioned.
    pub conditioned_through: Option<SurvivalWindow>,
    /// The census of the set the posterior was folded over, when one was
    /// taken.
    pub posterior_support_census: Option<SurvivalCensus>,
    /// The outcomes [`log_det_gain`](Self::log_det_gain) is the expectation
    /// over: the survivors' branch and one per encounter that may have
    /// destroyed the object (one branch of weight 1 on a plan with no such
    /// encounter).
    pub branch_gains: Vec<PlanBranchGain>,
    /// What observing whether the object survived would add: not modelled
    /// without a detection model, published as its bound.
    pub detection_information: DetectionInformation,
    /// What the plan qualified on the posterior it published, each with its
    /// words.
    pub planning_warnings: Vec<PlanningWarning>,
    /// The engine's propagation warnings that qualify the plan's input or a
    /// sampled product it published, in the engine's order, typed as
    /// [`Context::propagate`](crate::Context::propagate)'s are: a member set
    /// drawn through the clamped eigen square root of a covariance with no
    /// Cholesky factor
    /// ([`MonteCarloMembersFromEigenFactor`](crate::PropagationWarningKind::MonteCarloMembersFromEigenFactor),
    /// [`SigmaPointNodesFromEigenFactor`](crate::PropagationWarningKind::SigmaPointNodesFromEigenFactor)),
    /// or an input that carried a first moment
    /// ([`InputRecentredOnFirstMoment`](crate::PropagationWarningKind::InputRecentredOnFirstMoment)).
    /// Empty when the engine raised none. The plan's own destruction-probability statements are not here: they are
    /// [`survival`](Self::survival) and
    /// [`planning_warnings`](Self::planning_warnings).
    pub warnings: Vec<crate::PropagationWarning>,
    /// The epoch the covariance-bearing fields (the prior, the posterior and
    /// every candidate's cumulative metrics) are reported at, in TDB.
    pub report_epoch: Epoch,
    /// The prior's own epoch, in TDB, so a transport is visible from the
    /// result alone; equal to [`report_epoch`](Self::report_epoch) when no
    /// transport ran.
    pub prior_epoch: Epoch,
    /// The prior 1 sigma on the transverse Yarkovsky coefficient A2
    /// (\\( \\mathrm{au/day^2} \\)). `None` for a state-only plan, where
    /// A2 is not in the solve-for set (`active_width == 6`): not zero.
    pub prior_sigma_a2: Option<f64>,
    /// The posterior 1 sigma on A2 after every planned observation
    /// (\\( \\mathrm{au/day^2} \\)). `None` for a state-only plan.
    pub posterior_sigma_a2: Option<f64>,
}

// ── FFI marshaling ──────────────────────────────────────────────────

unsafe fn cstr_to_string(p: *mut std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// `Option` → the NaN sentinel the C ABI reads for "absent".
fn nan_from_opt(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

/// Sky-plane geometry is meaningful only for an optical candidate. A
/// radar row carries a structural placeholder there; surfacing it as a
/// number would read as a measured zero.
///
/// The candidate kind alone decides applicability. A non-finite value on
/// a row where the geometry *does* apply is passed through as
/// `Some(NaN)` rather than folded into the same `None` that means "not
/// applicable", so a Rust caller can tell the two apart. The Python
/// surface collapses them into one arrow null by its own convention that
/// a nullable float column carries nulls rather than NaN; it documents
/// the collapse and disambiguates on the `kind` column.
fn optical_only(is_optical: bool, v: f64) -> Option<f64> {
    if is_optical { Some(v) } else { None }
}

/// Reject a non-finite value a caller supplied for a slot where the C ABI
/// reads NaN as a *discriminant* rather than as a number.
///
/// `None` is the only spelling of "absent" / "derive it" on this surface.
/// Letting `Some(NaN)` through would silently re-interpret a caller-side
/// arithmetic bug as a different request.
fn reject_non_finite(value: Option<f64>, what: &str, index: usize) -> Result<()> {
    if let Some(v) = value
        && !v.is_finite()
    {
        return Err(Error::invalid_input(format!(
            "planned observation {index}: {what} must be finite, got {v}; pass None to leave it \
             absent"
        )));
    }
    Ok(())
}

fn metrics_from_ffi(m: empyrean_sys::EmpyreanCovarianceMetrics) -> Result<CovarianceMetrics> {
    // No `..` rest pattern, so a new C-ABI field is a compile error here.
    let empyrean_sys::EmpyreanCovarianceMetrics {
        position_sigma_km,
        velocity_sigma_m_s,
        semi_major_km,
        semi_minor_km,
        log_det,
        log_det_withheld,
        log_det_withheld_method,
    } = m;
    // The reason tag is authoritative: `_NONE` delivers `log_det` (a
    // finite number), every other code withholds it and names the
    // transport. An unknown code from a newer engine is refused by name
    // rather than mapped to a silent "delivered" or "none".
    let (log_det, withheld) = match u32::from(log_det_withheld) {
        empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_NONE => (Some(log_det), None),
        empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_SECOND_ORDER_MOMENT => {
            (None, Some(LogDetWithheld::SecondOrderMoment))
        }
        empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_SAMPLED_MOMENT => (
            None,
            Some(LogDetWithheld::SampledMoment {
                method: crate::CovarianceKind::from_u8(log_det_withheld_method)?,
            }),
        ),
        empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_MIXTURE_MOMENT => {
            (None, Some(LogDetWithheld::MixtureMoment))
        }
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned an unknown log-det withheld code: {other}"
            )));
        }
    };
    Ok(CovarianceMetrics {
        position_sigma_km,
        velocity_sigma_m_s,
        semi_major_km,
        semi_minor_km,
        log_det,
        log_det_withheld: withheld,
    })
}

/// Keepalive for the `CString`s the planned-observation and observatory
/// FFI structs borrow as `*const c_char`. Must outlive the FFI call.
struct PlanFfiKeep {
    optical_codes: Vec<CString>,
    /// Per candidate: the catalogue and program strings the FFI row points at
    /// (`None` is a null pointer; an empty catalogue states none).
    optical_catalogs: Vec<Option<CString>>,
    optical_programs: Vec<Option<CString>>,
    /// Keepalive: the FFI weighting config points at these layers.
    _weighting_layers: Vec<empyrean_sys::EmpyreanWeightingLayer>,
    obs_codes: Vec<CString>,
    orbit_id: Option<CString>,
}

/// Refuse the [`PlanningConfig`] fields the plan-evaluation path does
/// not read.
///
/// A knob that accepts a value and silently does nothing is the failure
/// mode this crate refuses everywhere else, and both of these would
/// otherwise be quietly dropped somewhere below the FFI boundary. Delete
/// the corresponding arm here, and the field's doc caveat, if a
/// release ever wires one of them through.
fn reject_unread_config_knobs(config: &PlanningConfig) -> Result<()> {
    if !config.observatories.is_empty() {
        return Err(Error::invalid_input(format!(
            "PlanningConfig::observatories is not consulted by evaluate_plan (got {} \
             entries); each optical candidate's σ comes from its own PlannedObservation. \
             Observability filters are engine-set on this entry point and are not \
             caller-configurable.",
            config.observatories.len()
        )));
    }
    if let Some(n) = config.num_threads {
        return Err(Error::invalid_input(format!(
            "PlanningConfig::num_threads is not consulted by evaluate_plan (got {n}); it \
             evaluates a single orbit and does not shard the work. Leave it as None."
        )));
    }
    Ok(())
}

/// Pick the label a plan result carries: the caller's argument, else the
/// orbit's own identifier, else `None` so the engine assigns one.
///
/// Extracted so the fallback is testable without a [`Context`]; an
/// empty string is treated as absent at both levels, matching the C
/// ABI's "id absent" sentinel.
fn resolve_orbit_id<'a>(arg: Option<&'a str>, orbit_id: Option<&'a str>) -> Option<&'a str> {
    [arg, orbit_id]
        .into_iter()
        .flatten()
        .find(|id| !id.is_empty())
}

/// Refuse link-budget inputs supplied alongside an explicit SNR.
///
/// The engine's radar spec is a sum type: its supplied-SNR arm carries
/// neither the target properties nor the integration time, so the C ABI
/// drops all six on the floor. Refusing here keeps the Rust channel from
/// silently accepting a program Python rejects.
fn reject_link_budget_inputs_with_given_snr(spec: &RadarPlanSpec, index: usize) -> Result<()> {
    if spec.snr.is_none() {
        return Ok(());
    }
    let mut unused: Vec<String> = Vec::new();
    for (name, value) in [
        ("h_mag", spec.target.h_mag),
        ("visual_albedo", spec.target.visual_albedo),
        ("radar_albedo", spec.target.radar_albedo),
        ("diameter_km", spec.target.diameter_km),
        ("spin_period_hours", spec.target.spin_period_hours),
    ] {
        if let Some(v) = value {
            unused.push(format!("target.{name}={v}"));
        }
    }
    if spec.integration_s != 0.0 {
        unused.push(format!("integration_s={}", spec.integration_s));
    }
    if unused.is_empty() {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "planned observation {index}: snr is supplied, so the link budget never runs and {} would \
         be dropped. Set snr to None to derive the SNR from those properties, or remove them.",
        unused.join(", ")
    )))
}

fn cstring_for(value: &str, what: &str) -> Result<CString> {
    CString::new(value).map_err(|_| {
        Error::invalid_input(format!("{what} contains an interior nul byte: {value:?}"))
    })
}

impl Context {
    /// Evaluate an observation plan: how much would each candidate
    /// observation tighten this orbit's covariance?
    ///
    /// `orbit` must carry a covariance, in any representation, frame and
    /// origin: the engine restates it as Cartesian about the Solar System
    /// barycenter, in its own frame, with the transform
    /// [`Context::transform_orbits`] runs, the whole packed joint
    /// included, so a heliocentric fit goes in as it is. `orbit_id` labels the result; `None` uses the orbit's
    /// own [`Orbit::orbit_id`], or an engine-assigned label if it has
    /// none. `planned` is the candidate list, and must not be empty.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] when [`PlanningConfig::observatories`] or
    /// [`PlanningConfig::num_threads`] is set (neither is consulted on
    /// this entry point), when the orbit has no covariance, a singular
    /// one, when the orbit cannot be restated about the barycenter, when a candidate is
    /// invalid or infeasible (an
    /// unregistered observatory code, a defunct radar dish, a
    /// non-positive bandwidth for a delay measurement, a link budget
    /// missing a property it needs), or when the planning propagation
    /// fails.
    ///
    /// # Ordering, and what the marginals are conditional on
    ///
    /// The engine evaluates candidates in ascending epoch order
    /// regardless of the order they were supplied in, and folds each one
    /// into the covariance that already contains every earlier
    /// candidate. Two consequences:
    ///
    /// - A candidate's marginal gain depends on its position in that
    ///   sequence. Two identical observations do not score identically:
    ///   the later one is measured against a tighter covariance and
    ///   scores smaller. Ranking compares conditional contributions
    ///   **within one campaign**; to compare candidates head to head,
    ///   evaluate a separate one-candidate plan for each.
    /// - A row does not carry its input epoch. Join an optical candidate
    ///   to its predicted sky position, and hence its epoch, through
    ///   [`PlanCandidate::index`], its row in [`PlanResult::ephemeris`].
    ///
    /// # What this entry point does not expose
    ///
    /// Deliberate subsetting, recorded so the omissions are not mistaken
    /// for oversights. The engine also offers a non-gravitational
    /// planning variant that solves over state ⊕ (A1, A2, A3) and
    /// reports the σ(A2) tightening a radar campaign buys, a visibility
    /// survey over a time window, batch evaluation across many orbits,
    /// and an encounter-B-plane characterization. None of them is
    /// reachable from this crate.
    ///
    /// An orbit carrying fitted parameters (a Yarkovsky fit, say) goes through
    /// this one entry, with the weighting, catalogue and program of the
    /// candidates. The solve-for set is the joint's: the fold carries every
    /// axis the orbit's covariance declares ([`PlanResult::active_width`]
    /// reports the width), a declared A2 publishes its prior and posterior σ
    /// ([`PlanResult::prior_sigma_a2`], [`PlanResult::posterior_sigma_a2`]),
    /// and the state's posterior is its marginal over them.
    ///
    /// # On the name
    ///
    /// This method is the **single-object** form, while `evaluate_plan`
    /// is the batch name one layer down in the engine. That is
    /// deliberate: the C symbol `empyrean_evaluate_plan` has carried
    /// single-object semantics since v0.7.0 and is frozen, and this
    /// crate mirrors the C ABI it wraps. If a batch form is exposed
    /// later it follows the migration precedent
    /// [`Context::transform_coordinates`] set: the batch takes the
    /// plain name and the single-object form gains a `_single` suffix,
    /// rather than renaming this method out from under callers now.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use empyrean::{
    ///     Context, Epoch, PlannedObservation, PlanningConfig, RadarMode, RadarPlanSpec,
    ///     RadarStation,
    /// };
    ///
    /// let ctx = Context::from_data_dir(None)?;
    /// let orbit = &empyrean::query_sbdb(&["99942"], None)?.orbits[0];
    /// let t0 = orbit.state.epoch.mjd_tdb()?;
    ///
    /// // One optical night, then a Goldstone delay+Doppler run at a
    /// // known SNR.
    /// let planned = vec![
    ///     PlannedObservation::optical("F51", [0.2, 0.2], Epoch::from_mjd_tdb(t0 + 30.0)),
    ///     PlannedObservation::radar(
    ///         RadarPlanSpec::given(
    ///             RadarStation::GoldstoneDSS14,
    ///             RadarStation::GoldstoneDSS14,
    ///             RadarMode::Both,
    ///             1.0e5,
    ///             0.1,
    ///             50.0,
    ///         ),
    ///         Epoch::from_mjd_tdb(t0 + 45.0),
    ///     ),
    /// ];
    ///
    /// let plan = ctx.evaluate_plan(orbit, Some("apophis"), &planned, &PlanningConfig::default())?;
    /// assert!(plan.posterior.position_sigma_km <= plan.prior.position_sigma_km);
    /// # Ok::<(), empyrean::Error>(())
    /// ```
    pub fn evaluate_plan(
        &self,
        orbit: &Orbit,
        orbit_id: Option<&str>,
        planned: &[PlannedObservation],
        config: &PlanningConfig,
    ) -> Result<PlanResult> {
        reject_unread_config_knobs(config)?;

        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;

        // Every borrowed string must outlive the call; build them all
        // before any pointer is captured.
        let mut optical_codes: Vec<CString> = Vec::with_capacity(planned.len());
        for p in planned {
            let cs = match &p.kind {
                PlannedObservationKind::Optical { optical_code, .. } => {
                    cstring_for(optical_code, "optical station code")?
                }
                PlannedObservationKind::Radar(_) => CString::default(),
            };
            optical_codes.push(cs);
        }
        let mut obs_codes: Vec<CString> = Vec::with_capacity(config.observatories.len());
        for o in &config.observatories {
            obs_codes.push(cstring_for(&o.obs_code, "observatory code")?);
        }
        let orbit_id_cstr = match resolve_orbit_id(orbit_id, orbit.orbit_id.as_deref()) {
            Some(id) => Some(cstring_for(id, "orbit_id")?),
            None => None,
        };
        let mut optical_catalogs: Vec<Option<CString>> = Vec::with_capacity(planned.len());
        let mut optical_programs: Vec<Option<CString>> = Vec::with_capacity(planned.len());
        for p in planned {
            let (catalog, program) = match &p.kind {
                PlannedObservationKind::Optical {
                    catalog, program, ..
                } => (
                    // The ABI reads NULL as the engine's default catalogue and
                    // an empty string as "states none"; the wrapper always
                    // states which.
                    Some(cstring_for(catalog.as_deref().unwrap_or(""), "catalog")?),
                    program
                        .as_deref()
                        .map(|p| cstring_for(p, "program"))
                        .transpose()?,
                ),
                PlannedObservationKind::Radar(_) => (None, None),
            };
            optical_catalogs.push(catalog);
            optical_programs.push(program);
        }
        let (ffi_weighting, weighting_layers) = crate::od::weighting_to_ffi(&config.weighting)?;
        let keep = PlanFfiKeep {
            optical_catalogs,
            optical_programs,
            _weighting_layers: weighting_layers,
            optical_codes,
            obs_codes,
            orbit_id: orbit_id_cstr,
        };

        let ffi_planned: Vec<empyrean_sys::EmpyreanPlannedObservation> = planned
            .iter()
            .zip(keep.optical_codes.iter())
            .zip(
                keep.optical_catalogs
                    .iter()
                    .zip(keep.optical_programs.iter()),
            )
            .enumerate()
            .map(|(i, ((p, code), (catalog, program)))| {
                planned_to_ffi(p, code, catalog.as_ref(), program.as_ref(), i)
            })
            .collect::<Result<Vec<_>>>()?;

        let ffi_observatories: Vec<empyrean_sys::EmpyreanObservatoryConfig> = config
            .observatories
            .iter()
            .zip(keep.obs_codes.iter())
            .map(|(o, code)| observatory_to_ffi(o, code))
            .collect::<Result<Vec<_>>>()?;

        let ffi_config = empyrean_sys::EmpyreanPlanningConfig {
            force_model: config.force_model as i32,
            epsilon: config.epsilon,
            observatories: if ffi_observatories.is_empty() {
                std::ptr::null()
            } else {
                ffi_observatories.as_ptr()
            },
            num_observatories: ffi_observatories.len(),
            // C ABI convention: -1 = every available core.
            num_threads: match config.num_threads {
                None => -1,
                Some(n) => i32::try_from(n).map_err(|_| {
                    Error::invalid_input(format!("num_threads {n} exceeds the C ABI's i32 range"))
                })?,
            },
            uncertainty_method: config.uncertainty_method.to_ffi(),
            assess_expansion_validity: u8::from(config.assess_expansion_validity),
            weighting: ffi_weighting,
        };

        let mut ffi_result = empyrean_sys::EmpyreanPlanResult::default();
        let code = unsafe {
            empyrean_sys::empyrean_evaluate_plan(
                self.as_raw(),
                &ffi_orbit,
                keep.orbit_id
                    .as_ref()
                    .map_or(std::ptr::null(), |c| c.as_ptr()),
                ffi_planned.as_ptr(),
                ffi_planned.len(),
                &ffi_config,
                &mut ffi_result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }

        // Copy every field out of the C result BEFORE releasing it. The
        // copy is fallible (unknown enum tags from a newer engine), so it
        // runs in a closure whose error propagates only after the free:
        // an early `?` here would leak the result's interiors.
        let copied = plan_result_from_ffi(&ffi_result);
        unsafe { empyrean_sys::empyrean_plan_result_free(&mut ffi_result) };
        drop(keep);
        copied
    }

    /// Survey this orbit's observability over a time window from a set of
    /// observatories: the per-epoch gates, the observable windows, and the
    /// local-night product.
    ///
    /// For each observatory in [`PlanningConfig::observatories`] the survey
    /// steps the orbit across `[start, end]` on a `step_days` grid and reports
    /// an [`ObservatoryVisibility`]: the per-epoch [`VisibilityPoint`]s (each
    /// with the four gate flags and the Moon's altitude, azimuth and
    /// illuminated fraction), the contiguous observable [`VisibilityWindow`]s,
    /// and, for a ground site, the [`Night`] product: the twilight epochs,
    /// the local solar midnight, the per-night observable intervals, and the
    /// [`Anchor`]s (a chosen epoch and its [`AnchorCircumstances`] under each
    /// [`AnchorPolicy`]).
    ///
    /// The observatory's gates and the night-product twilight thresholds come
    /// from each [`ObservatoryConfig`], unlike [`Context::evaluate_plan`],
    /// which reads neither the elevation/darkness gates nor the thresholds,
    /// this survey reads them all.
    ///
    /// `orbit` is surveyed as one object (the single-object form, like
    /// [`evaluate_plan`](Self::evaluate_plan); the batch C ABI underneath is
    /// called with one orbit). `orbit_id` labels the result; `None` uses the
    /// orbit's own [`Orbit::orbit_id`], or a positional label.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] when the time window or step is invalid, when no
    /// observatory is configured, when an observatory's twilight thresholds do
    /// not strictly descend, when a station code is unresolvable, or when the
    /// survey propagation fails. A [`PlanningConfig::observatories`] entry whose
    /// twilight thresholds are invalid is refused by that observatory's code.
    pub fn compute_visibility(
        &self,
        orbit: &Orbit,
        orbit_id: Option<&str>,
        start: Epoch,
        end: Epoch,
        step_days: f64,
        config: &PlanningConfig,
    ) -> Result<VisibilityResult> {
        // No Cartesian/SSB pre-check: unlike `evaluate_plan`, a visibility
        // survey folds no covariance prior: it propagates the orbit and reads
        // ephemeris circumstances, which the engine handles in any frame or
        // origin. The engine validates the orbit and surfaces its own error.
        if config.observatories.is_empty() {
            return Err(Error::invalid_input(
                "compute_visibility needs at least one observatory in PlanningConfig::observatories",
            ));
        }

        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;
        let mut obs_codes: Vec<CString> = Vec::with_capacity(config.observatories.len());
        for o in &config.observatories {
            obs_codes.push(cstring_for(&o.obs_code, "observatory code")?);
        }
        let orbit_id_cstr = match resolve_orbit_id(orbit_id, orbit.orbit_id.as_deref()) {
            Some(id) => Some(cstring_for(id, "orbit_id")?),
            None => None,
        };
        // The batch C ABI keys each orbit by its own id, carried on the orbit.
        let mut ffi_orbit = ffi_orbit;
        ffi_orbit.orbit_id = orbit_id_cstr
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr());

        let ffi_observatories: Vec<empyrean_sys::EmpyreanObservatoryConfig> = config
            .observatories
            .iter()
            .zip(obs_codes.iter())
            .map(|(o, code)| observatory_to_ffi(o, code))
            .collect::<Result<Vec<_>>>()?;

        // A visibility survey weights nothing; the configuration still carries
        // the plan's weighting so one config serves both calls.
        let (visibility_weighting, _visibility_layers) =
            crate::od::weighting_to_ffi(&config.weighting)?;
        let ffi_config = empyrean_sys::EmpyreanPlanningConfig {
            force_model: config.force_model as i32,
            epsilon: config.epsilon,
            observatories: ffi_observatories.as_ptr(),
            num_observatories: ffi_observatories.len(),
            num_threads: match config.num_threads {
                None => -1,
                Some(n) => i32::try_from(n).map_err(|_| {
                    Error::invalid_input(format!("num_threads {n} exceeds the C ABI's i32 range"))
                })?,
            },
            uncertainty_method: config.uncertainty_method.to_ffi(),
            assess_expansion_validity: u8::from(config.assess_expansion_validity),
            weighting: visibility_weighting,
        };

        let start_mjd = start.mjd_tdb()?;
        let end_mjd = end.mjd_tdb()?;

        let mut batch = empyrean_sys::EmpyreanVisibilityBatch::default();
        let code = unsafe {
            empyrean_sys::empyrean_compute_visibility(
                self.as_raw(),
                &ffi_orbit,
                1,
                start_mjd,
                end_mjd,
                step_days,
                &ffi_config,
                &mut batch,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }

        // Copy out of the C batch BEFORE releasing it: the copy is fallible
        // (an unknown enum tag from a newer engine, or a per-orbit refusal),
        // so it runs to completion and the result's interiors are freed
        // regardless of whether it was delivered or refused.
        let copied = visibility_result_from_batch(&batch);
        unsafe { empyrean_sys::empyrean_visibility_result_free(&mut batch) };
        drop(obs_codes);
        drop(orbit_id_cstr);
        copied
    }
}

/// Marshal one wrapper [`ObservatoryConfig`] into the C struct. The explicit
/// anchor epoch conversion is fallible, so the whole thing returns a
/// [`Result`]; the twilight thresholds ride behind the single
/// `has_twilight_thresholds` flag (all-or-nothing, as the engine validates
/// them).
fn observatory_to_ffi(
    o: &ObservatoryConfig,
    code: &CString,
) -> Result<empyrean_sys::EmpyreanObservatoryConfig> {
    let (has_twilight_thresholds, t) = match o.twilight_thresholds {
        Some(t) => (1u8, t),
        None => (
            0u8,
            TwilightThresholds {
                sunset_sun_altitude_deg: 0.0,
                civil_twilight_sun_altitude_deg: 0.0,
                nautical_twilight_sun_altitude_deg: 0.0,
                astronomical_twilight_sun_altitude_deg: 0.0,
            },
        ),
    };
    let (has_explicit_anchor_utc, explicit_anchor_utc_mjd_tdb) = match o.explicit_anchor_utc {
        Some(e) => (1u8, e.mjd_tdb()?),
        None => (0u8, 0.0),
    };
    Ok(empyrean_sys::EmpyreanObservatoryConfig {
        obs_code: code.as_ptr(),
        sigma_ra_arcsec: o.sigma_arcsec[0],
        sigma_dec_arcsec: o.sigma_arcsec[1],
        max_apparent_mag: o.max_apparent_mag,
        min_elongation_deg: o.min_elongation_deg,
        min_elevation_deg: o.min_elevation_deg,
        has_max_sun_altitude_deg: u8::from(o.max_sun_altitude_deg.is_some()),
        max_sun_altitude_deg: o.max_sun_altitude_deg.unwrap_or(0.0),
        has_twilight_thresholds,
        sunset_sun_altitude_deg: t.sunset_sun_altitude_deg,
        civil_twilight_sun_altitude_deg: t.civil_twilight_sun_altitude_deg,
        nautical_twilight_sun_altitude_deg: t.nautical_twilight_sun_altitude_deg,
        astronomical_twilight_sun_altitude_deg: t.astronomical_twilight_sun_altitude_deg,
        has_explicit_anchor_utc,
        explicit_anchor_utc_mjd_tdb,
    })
}

fn planned_to_ffi(
    p: &PlannedObservation,
    optical_code: &CString,
    optical_catalog: Option<&CString>,
    optical_program: Option<&CString>,
    index: usize,
) -> Result<empyrean_sys::EmpyreanPlannedObservation> {
    let epoch_mjd_tdb = p.epoch.mjd_tdb()?;
    // A non-finite epoch reaches the engine's chronological sort and
    // panics its comparator, which comes back as an opaque internal-panic
    // code. Refuse it here, where the message can name the candidate.
    if !epoch_mjd_tdb.is_finite() {
        return Err(Error::invalid_input(format!(
            "planned observation {index}: epoch must be a finite MJD TDB, got {epoch_mjd_tdb}"
        )));
    }
    if let PlannedObservationKind::Radar(spec) = &p.kind {
        // Green Bank cannot transmit. On the link-budget path its zero
        // transmit power makes the engine refuse, but a supplied SNR
        // skips the link budget entirely, so the impossible link would
        // otherwise be accepted.
        if spec.transmit_station == RadarStation::GreenBank {
            return Err(Error::invalid_input(format!(
                "planned observation {index}: Green Bank is receive-only and cannot be the \
                 transmit station; pair it with a transmitting dish for a bistatic observation"
            )));
        }
        reject_link_budget_inputs_with_given_snr(spec, index)?;
        reject_non_finite(spec.snr, "radar snr", index)?;
        reject_non_finite(spec.target.h_mag, "radar target h_mag", index)?;
        reject_non_finite(
            spec.target.visual_albedo,
            "radar target visual_albedo",
            index,
        )?;
        reject_non_finite(spec.target.radar_albedo, "radar target radar_albedo", index)?;
        reject_non_finite(spec.target.diameter_km, "radar target diameter_km", index)?;
        reject_non_finite(
            spec.target.spin_period_hours,
            "radar target spin_period_hours",
            index,
        )?;
    }
    Ok(match &p.kind {
        PlannedObservationKind::Optical {
            optical_sigma_arcsec,
            ..
        } => empyrean_sys::EmpyreanPlannedObservation {
            epoch_mjd_tdb,
            kind: 0,
            optical_code: optical_code.as_ptr(),
            optical_sigma_ra_arcsec: optical_sigma_arcsec[0],
            optical_sigma_dec_arcsec: optical_sigma_arcsec[1],
            // Radar slot unused for an optical candidate; the C side
            // reads it only when `kind == 1`.
            radar_transmit_station: 0,
            radar_receive_station: 0,
            radar_mode: 0,
            radar_bandwidth_hz: 0.0,
            radar_freq_resolution_hz: 0.0,
            radar_snr: f64::NAN,
            radar_target_h_mag: f64::NAN,
            radar_target_visual_albedo: f64::NAN,
            radar_target_radar_albedo: f64::NAN,
            radar_target_diameter_km: f64::NAN,
            radar_target_spin_period_hours: f64::NAN,
            radar_integration_s: 0.0,
            optical_catalog: optical_catalog.map_or(std::ptr::null(), |c| c.as_ptr()),
            optical_program: optical_program.map_or(std::ptr::null(), |c| c.as_ptr()),
        },
        PlannedObservationKind::Radar(spec) => empyrean_sys::EmpyreanPlannedObservation {
            epoch_mjd_tdb,
            kind: 1,
            // Optical slot unused for a radar candidate; the empty
            // CString keeps the pointer non-null, as every other C-ABI
            // string slot does.
            optical_code: optical_code.as_ptr(),
            optical_sigma_ra_arcsec: 0.0,
            optical_sigma_dec_arcsec: 0.0,
            radar_transmit_station: spec.transmit_station.to_ffi(),
            radar_receive_station: spec.receive_station.to_ffi(),
            radar_mode: spec.mode.to_ffi(),
            radar_bandwidth_hz: spec.bandwidth_hz,
            radar_freq_resolution_hz: spec.freq_resolution_hz,
            // NaN is the C ABI's "derive it from the link budget"
            // discriminant, not a missing value.
            radar_snr: nan_from_opt(spec.snr),
            radar_target_h_mag: nan_from_opt(spec.target.h_mag),
            radar_target_visual_albedo: nan_from_opt(spec.target.visual_albedo),
            radar_target_radar_albedo: nan_from_opt(spec.target.radar_albedo),
            radar_target_diameter_km: nan_from_opt(spec.target.diameter_km),
            radar_target_spin_period_hours: nan_from_opt(spec.target.spin_period_hours),
            radar_integration_s: spec.integration_s,
            optical_catalog: std::ptr::null(),
            optical_program: std::ptr::null(),
        },
    })
}

fn plan_result_from_ffi(ffi: &empyrean_sys::EmpyreanPlanResult) -> Result<PlanResult> {
    // Destructured with no `..` rest pattern so a new C-ABI field
    // becomes a compile error here, at the marshal boundary, instead of
    // a silent per-field drop.
    let empyrean_sys::EmpyreanPlanResult {
        orbit_id,
        prior,
        posterior,
        log_det_gain,
        candidates,
        num_candidates,
        active_width,
        ephemeris,
        num_ephemeris,
        resolved_method,
        has_survival: _,
        survival_destruction_probability: _,
        survival_destruction_probability_upper: _,
        survival_conditioned: _,
        survival_encounters: _,
        num_survival_encounters: _,
        survival_census: _,
        support_census: _,
        has_conditioned_through: _,
        has_conditioned_forward: _,
        conditioned_forward_mjd_tdb: _,
        has_conditioned_backward: _,
        conditioned_backward_mjd_tdb: _,
        triggers: _,
        num_triggers: _,
        branch_gains: _,
        num_branch_gains: _,
        detection_bound_nats: _,
        resolved_report_method: _,
        planning_warnings: _,
        num_planning_warnings: _,
        warnings: _,
        num_warnings: _,
        report_epoch_mjd_tdb,
        prior_epoch_mjd_tdb,
        prior_sigma_a2,
        posterior_sigma_a2,
    } = *ffi;
    let fields = crate::plan_survival::PlanDestructionFields::from_ffi(ffi)?;

    let mut out_candidates = Vec::with_capacity(num_candidates);
    if !candidates.is_null() && num_candidates > 0 {
        for i in 0..num_candidates {
            out_candidates.push(candidate_from_ffi(unsafe { &*candidates.add(i) })?);
        }
    }

    let mut out_ephemeris = Vec::with_capacity(num_ephemeris);
    if !ephemeris.is_null() && num_ephemeris > 0 {
        for i in 0..num_ephemeris {
            let empyrean_sys::EmpyreanPlanEphemerisPoint {
                epoch_mjd_tdb,
                ra_deg,
                dec_deg,
            } = unsafe { *ephemeris.add(i) };
            out_ephemeris.push(PlanEphemerisPoint {
                epoch: Epoch::from_mjd_tdb(epoch_mjd_tdb),
                ra_deg,
                dec_deg,
            });
        }
    }

    Ok(PlanResult {
        orbit_id: unsafe { cstr_to_string(orbit_id) },
        prior: metrics_from_ffi(prior)?,
        posterior: metrics_from_ffi(posterior)?,
        log_det_gain,
        candidates: out_candidates,
        active_width,
        ephemeris: out_ephemeris,
        resolved_method: crate::CovarianceKind::from_u8(resolved_method)?,
        resolved_report_method: fields.resolved_report_method,
        survival: fields.survival,
        escalation_triggers: fields.escalation_triggers,
        conditioned_through: fields.conditioned_through,
        posterior_support_census: fields.posterior_support_census,
        branch_gains: fields.branch_gains,
        detection_information: fields.detection_information,
        planning_warnings: fields.planning_warnings,
        warnings: fields.warnings,
        report_epoch: Epoch::from_mjd_tdb(report_epoch_mjd_tdb),
        prior_epoch: Epoch::from_mjd_tdb(prior_epoch_mjd_tdb),
        prior_sigma_a2: (!prior_sigma_a2.is_nan()).then_some(prior_sigma_a2),
        posterior_sigma_a2: (!posterior_sigma_a2.is_nan()).then_some(posterior_sigma_a2),
    })
}

/// A pair the C ABI marks absent with NaN in both slots. A pair with one NaN
/// is not a state the engine writes, and is refused rather than read.
fn opt_pair(v: [f64; 2], what: &str) -> Result<Option<[f64; 2]>> {
    match (v[0].is_nan(), v[1].is_nan()) {
        (true, true) => Ok(None),
        (false, false) => Ok(Some(v)),
        _ => Err(Error::invalid_input(format!(
            "C ABI returned {what} with one axis absent and the other present"
        ))),
    }
}

fn candidate_from_ffi(c: &empyrean_sys::EmpyreanPlanCandidate) -> Result<PlanCandidate> {
    // Same no-`..` destructuring contract as `plan_result_from_ffi`.
    let empyrean_sys::EmpyreanPlanCandidate {
        index,
        obs_code,
        kind,
        observable,
        along_track_sigma_arcsec,
        cross_track_sigma_arcsec,
        ra_sigma_arcsec,
        dec_sigma_arcsec,
        position_angle_deg,
        marginal_volume_reduction,
        marginal_position_improvement,
        post_along_track_sigma_arcsec,
        post_cross_track_sigma_arcsec,
        cumulative,
        active_width,
        radar_snr,
        radar_range_km,
        radar_provenance,
        num_radar_provenance,
        radar_mode,
        has_destruction_probability,
        destruction_probability,
        destruction_probability_upper,
        destruction_probability_rung,
        destruction_probability_conditioned,
        sky_mean_shift_arcsec,
        curvature_index,
        has_weighting,
        sigma_ra_stated_arcsec,
        sigma_dec_stated_arcsec,
        sigma_ra_used_arcsec,
        sigma_dec_used_arcsec,
        sigma_source,
        sigma_scale_applied,
        weighting_catalog,
        weighting_program,
    } = *c;

    let out_kind = match kind {
        0 => CandidateKind::Optical,
        1 => {
            let mode = RadarMode::from_ffi(radar_mode).ok_or_else(|| {
                Error::invalid_input(format!(
                    "C ABI returned an unknown radar mode tag for a radar candidate: {radar_mode}"
                ))
            })?;
            let mut provenance = Vec::with_capacity(num_radar_provenance);
            if !radar_provenance.is_null() {
                for j in 0..num_radar_provenance {
                    provenance.push(unsafe { cstr_to_string(*radar_provenance.add(j)) });
                }
            }
            CandidateKind::Radar {
                mode,
                snr: radar_snr,
                range_km: radar_range_km,
                provenance,
            }
        }
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned an unknown plan-candidate kind: {other}"
            )));
        }
    };
    let is_optical = matches!(out_kind, CandidateKind::Optical);

    Ok(PlanCandidate {
        index,
        obs_code: unsafe { cstr_to_string(obs_code) },
        kind: out_kind,
        observable: observable != 0,
        along_track_sigma_arcsec: optical_only(is_optical, along_track_sigma_arcsec),
        cross_track_sigma_arcsec: optical_only(is_optical, cross_track_sigma_arcsec),
        ra_sigma_arcsec: optical_only(is_optical, ra_sigma_arcsec),
        dec_sigma_arcsec: optical_only(is_optical, dec_sigma_arcsec),
        position_angle_deg: optical_only(is_optical, position_angle_deg),
        marginal_volume_reduction,
        marginal_position_improvement,
        post_along_track_sigma_arcsec: optical_only(is_optical, post_along_track_sigma_arcsec),
        post_cross_track_sigma_arcsec: optical_only(is_optical, post_cross_track_sigma_arcsec),
        cumulative: metrics_from_ffi(cumulative)?,
        active_width,
        destruction_probability: DestructionProbability::from_ffi(
            has_destruction_probability,
            destruction_probability,
            destruction_probability_upper,
            destruction_probability_rung,
            destruction_probability_conditioned,
        )?,
        sky_mean_shift_arcsec: opt_pair(sky_mean_shift_arcsec, "a sky mean shift")?,
        curvature_index: opt_pair(curvature_index, "a curvature index")?,
        weighting: (has_weighting != 0).then(|| CandidateWeighting {
            sigma_ra_stated_arcsec,
            sigma_dec_stated_arcsec,
            sigma_ra_used_arcsec,
            sigma_dec_used_arcsec,
            sigma_source: crate::od::SigmaSource::from_int(sigma_source),
            sigma_scale_applied,
            catalog: (!weighting_catalog.is_null())
                .then(|| unsafe { cstr_to_string(weighting_catalog) }),
            program: (!weighting_program.is_null())
                .then(|| unsafe { cstr_to_string(weighting_program) }),
        }),
    })
}

// ── Visibility output types (mirror empyrean_core::planning) ─────────

/// Which of the four gates (or the end of the night) closed a
/// [`VisibilityWindow`]. Mirrors `empyrean_core::planning::Gate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// Solar elongation fell below the configured minimum.
    Elongation,
    /// Apparent magnitude rose above the configured limit.
    Magnitude,
    /// Target altitude fell below the configured minimum elevation.
    Elevation,
    /// The Sun rose above the configured darkness threshold (dawn).
    Darkness,
    /// No gate closed it: the window ran to the end of its night (or span).
    EndOfNight,
}

impl Gate {
    fn from_ffi(code: u8) -> Result<Option<Self>> {
        Ok(match code as u32 {
            empyrean_sys::EMPYREAN_GATE_NONE => None,
            empyrean_sys::EMPYREAN_GATE_ELONGATION => Some(Gate::Elongation),
            empyrean_sys::EMPYREAN_GATE_MAGNITUDE => Some(Gate::Magnitude),
            empyrean_sys::EMPYREAN_GATE_ELEVATION => Some(Gate::Elevation),
            empyrean_sys::EMPYREAN_GATE_DARKNESS => Some(Gate::Darkness),
            empyrean_sys::EMPYREAN_GATE_END_OF_NIGHT => Some(Gate::EndOfNight),
            other => {
                return Err(Error::invalid_input(format!(
                    "unknown closing-gate code {other} from the engine"
                )));
            }
        })
    }
}

/// How a night's anchor epoch was chosen. Mirrors
/// `empyrean_core::planning::AnchorPolicy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnchorPolicy {
    /// The observable epoch nearest the local solar midnight.
    NearestObservableToMidnight,
    /// The local solar midnight itself, observable or not.
    Midnight,
    /// The target's transit, its maximum altitude while the site is dark.
    Transit,
    /// A caller-supplied UTC epoch (the carried epoch is the request).
    ExplicitUTC(Epoch),
}

/// How many survey epochs each Earth-orientation realization answered.
/// Mirrors `empyrean_core::planning::EarthOrientationSummary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EarthOrientationSummary {
    /// Epochs resolved from the Earth-orientation kernels (measured EOP).
    pub bpc_epochs: usize,
    /// Epochs served by the analytic IAU 2006 model, below the 1962-02-01
    /// mandate floor: **non-zero means degraded site geometry** (UT1 ≈ TT,
    /// up to ~15 km of site position by 1960).
    pub analytic_iau_2006_epochs: usize,
}

/// The circumstances at a night anchor epoch, read off the ephemeris row
/// there. Mirrors `empyrean_core::planning::AnchorCircumstances`.
#[derive(Debug, Clone)]
pub struct AnchorCircumstances {
    /// Target altitude above the horizon (degrees, geocentric vertical).
    pub altitude_deg: f64,
    /// Target azimuth (degrees, East of North, geocentric vertical).
    pub azimuth_deg: f64,
    /// Sun altitude at the site (degrees, geodetic vertical).
    pub sun_altitude_deg: f64,
    /// Solar elongation (degrees).
    pub solar_elongation_deg: f64,
    /// Solar phase angle (degrees).
    pub phase_angle_deg: f64,
    /// Target-observer-Moon angle (degrees).
    pub lunar_elongation_deg: f64,
    /// Moon altitude (degrees, geocentric vertical); `None` for a horizonless
    /// observer.
    pub moon_altitude_deg: Option<f64>,
    /// Moon illuminated fraction ([0, 1]).
    pub moon_illuminated_fraction: Option<f64>,
    /// Predicted apparent magnitude; `None` when the orbit has no photometry.
    pub mag: Option<f64>,
    /// 1σ magnitude uncertainty.
    pub sigma_mag: Option<f64>,
    /// Total on-sky angular rate (degrees/day).
    pub sky_rate: Option<f64>,
    /// Position angle of motion (degrees, East of North).
    pub position_angle_deg: Option<f64>,
    /// Hour angle (degrees); `None` for a horizonless observer.
    pub hour_angle: Option<f64>,
    /// The derivation tag of [`sky_covariance`](Self::sky_covariance), when
    /// present: the covariance method the row carries.
    pub sky_covariance_kind: Option<crate::CovarianceKind>,
    /// The row's sky covariance as one packed joint (lower-triangular, the
    /// same [`PackedJoint`](crate::PackedJoint) the ephemeris rows carry);
    /// `None` when the orbit carries no covariance.
    pub sky_covariance: Option<crate::PackedJoint>,
}

/// A night anchor. Mirrors `empyrean_core::planning::Anchor`.
#[derive(Debug, Clone)]
pub struct Anchor {
    /// The policy that chose [`epoch`](Self::epoch).
    pub policy: AnchorPolicy,
    /// The chosen epoch, or `None` when the policy has no epoch this night.
    pub epoch: Option<Epoch>,
    /// Whether the target passes all four gates at the anchor epoch.
    pub observable: bool,
    /// The circumstances at the anchor epoch; `None` when there is no epoch.
    pub circumstances: Option<AnchorCircumstances>,
}

/// A contiguous window of observability. Mirrors
/// `empyrean_core::planning::VisibilityWindow`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityWindow {
    /// Window start.
    pub start_epoch: Epoch,
    /// Window end.
    pub end_epoch: Epoch,
    /// Peak solar elongation during the window (degrees).
    pub peak_elongation_deg: f64,
    /// Brightest predicted magnitude during the window.
    pub brightest_mag: Option<f64>,
    /// Length of the window in hours.
    pub hours_observable: f64,
    /// Maximum target altitude in the window (degrees, geodetic vertical).
    pub max_altitude_deg: Option<f64>,
    /// Epoch of [`max_altitude_deg`](Self::max_altitude_deg).
    pub max_altitude_epoch: Option<Epoch>,
    /// The gate that closed the window, or `None` when the engine reported
    /// none.
    pub closing_gate: Option<Gate>,
}

/// The structure of one local night at one observatory. Mirrors
/// `empyrean_core::planning::Night`.
#[derive(Debug, Clone)]
pub struct Night {
    /// The site's local civil date `(year, month, day)`.
    pub local_date: (i64, u32, u32),
    /// Local solar noon that opens the night.
    pub noon_start: Epoch,
    /// Local solar noon that closes the night.
    pub noon_end: Epoch,
    /// Evening sunset crossing.
    pub sunset: Option<Epoch>,
    /// Evening civil-twilight crossing.
    pub civil_dusk: Option<Epoch>,
    /// Evening nautical-twilight crossing.
    pub nautical_dusk: Option<Epoch>,
    /// Evening astronomical-twilight crossing.
    pub astronomical_dusk: Option<Epoch>,
    /// Local solar midnight (Sun-altitude minimum).
    pub local_solar_midnight: Option<Epoch>,
    /// Morning astronomical-twilight crossing.
    pub astronomical_dawn: Option<Epoch>,
    /// Morning nautical-twilight crossing.
    pub nautical_dawn: Option<Epoch>,
    /// Morning civil-twilight crossing.
    pub civil_dawn: Option<Epoch>,
    /// Morning sunrise crossing.
    pub sunrise: Option<Epoch>,
    /// Observable intervals within the night (boundaries refined to one
    /// second).
    pub intervals: Vec<VisibilityWindow>,
    /// Anchors under each policy.
    pub anchors: Vec<Anchor>,
    /// Edge annotations (which thresholds are absent and why); `None` when
    /// every threshold was found.
    pub note: Option<String>,
}

/// A single epoch's visibility from one observatory. Mirrors
/// `empyrean_core::planning::VisibilityPoint`. The four `*_ok` flags are the
/// individual gates and [`observable`](Self::observable) is their
/// conjunction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityPoint {
    /// Epoch.
    pub epoch: Epoch,
    /// Solar elongation (degrees).
    pub solar_elongation_deg: f64,
    /// Target elevation above the local horizon (degrees, geodetic zenith,
    /// refraction ignored); `None` for a horizonless observer.
    pub elevation_deg: Option<f64>,
    /// Sun altitude (degrees); `None` for a horizonless observer.
    pub sun_altitude_deg: Option<f64>,
    /// Whether all four gates pass.
    pub observable: bool,
    /// Solar-elongation gate.
    pub elongation_ok: bool,
    /// Predicted apparent magnitude; `None` when the orbit has no photometry,
    /// the magnitude gate is then not applicable.
    pub mag: Option<f64>,
    /// Magnitude gate (`false`, never a vacuous pass, when `mag` is `None`).
    pub magnitude_ok: bool,
    /// Elevation gate (vacuously true for a horizonless observer).
    pub elevation_ok: bool,
    /// Darkness gate (vacuously true for a horizonless observer).
    pub darkness_ok: bool,
    /// Moon altitude above the local horizon (degrees, geocentric vertical);
    /// `None` for a horizonless observer.
    pub moon_altitude_deg: Option<f64>,
    /// Moon azimuth (degrees, East of North); `None` for a horizonless
    /// observer.
    pub moon_azimuth_deg: Option<f64>,
    /// Moon illuminated fraction ([0, 1]).
    pub moon_illuminated_fraction: Option<f64>,
    /// Target-observer-Moon angle (degrees).
    pub lunar_elongation_deg: f64,
    /// The kind of the sky covariance this row was delivered with, or `None`
    /// when the row carries none (an orbit without a covariance, or one the
    /// engine withheld). Under `Auto` each row is certified on its own, so the
    /// kinds of one survey can differ by row.
    pub covariance_kind: Option<crate::CovarianceKind>,
    /// The destruction probability before this row's emission epoch, when an
    /// encounter may have destroyed the object with a probability too large
    /// for a Gaussian: the best estimate and the bound the decisions read.
    /// `None` on a row past no such encounter: never a zero probability.
    pub destruction_probability: Option<DestructionProbability>,
}

/// Per-observatory visibility data. Mirrors
/// `empyrean_core::planning::ObservatoryVisibility`.
#[derive(Debug, Clone)]
pub struct ObservatoryVisibility {
    /// Observatory code.
    pub obs_code: String,
    /// Per-epoch observability detail.
    pub points: Vec<VisibilityPoint>,
    /// Contiguous observable windows across the whole surveyed span.
    pub windows: Vec<VisibilityWindow>,
    /// One night per local night the surveyed span overlaps; empty for a
    /// horizonless observer (with the reason in [`note`](Self::note)).
    pub nights: Vec<Night>,
    /// Why [`nights`](Self::nights) is empty, when it is for a structural
    /// reason; `None` on a ground site whose nights were built normally.
    pub note: Option<String>,
}

/// One orbit's visibility survey. Mirrors
/// `empyrean_core::planning::VisibilityResult`.
#[derive(Debug, Clone)]
pub struct VisibilityResult {
    /// Orbit identifier.
    pub orbit_id: String,
    /// Per-observatory visibility detail.
    pub observatory_visibility: Vec<ObservatoryVisibility>,
    /// Which Earth-orientation realization(s) placed the site zenith, or
    /// `None` when no observatory in the survey had a local horizon.
    pub earth_orientation: Option<EarthOrientationSummary>,
    /// The covariance method every sky search box was produced under (never
    /// `Auto`).
    pub resolved_method: crate::CovarianceKind,
}

/// `Some(v)` when the flag is set, else `None`.
fn opt_f64(has: u8, v: f64) -> Option<f64> {
    (has != 0).then_some(v)
}

/// An optional epoch from a `has_*` flag + MJD TDB value.
fn opt_epoch(has: u8, mjd_tdb: f64) -> Option<Epoch> {
    (has != 0).then(|| Epoch::from_mjd_tdb(mjd_tdb))
}

/// `Some(String)` for a non-null C string, `None` for null.
fn opt_string(p: *mut std::os::raw::c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() })
    }
}

fn point_from_ffi(p: &empyrean_sys::EmpyreanVisibilityPoint) -> Result<VisibilityPoint> {
    Ok(VisibilityPoint {
        epoch: Epoch::from_mjd_tdb(p.epoch_mjd_tdb),
        solar_elongation_deg: p.solar_elongation_deg,
        elevation_deg: opt_f64(p.has_elevation_deg, p.elevation_deg),
        sun_altitude_deg: opt_f64(p.has_sun_altitude_deg, p.sun_altitude_deg),
        observable: p.observable != 0,
        elongation_ok: p.elongation_ok != 0,
        mag: opt_f64(p.has_mag, p.mag),
        magnitude_ok: p.magnitude_ok != 0,
        elevation_ok: p.elevation_ok != 0,
        darkness_ok: p.darkness_ok != 0,
        moon_altitude_deg: opt_f64(p.has_moon_altitude_deg, p.moon_altitude_deg),
        moon_azimuth_deg: opt_f64(p.has_moon_azimuth_deg, p.moon_azimuth_deg),
        moon_illuminated_fraction: opt_f64(
            p.has_moon_illuminated_fraction,
            p.moon_illuminated_fraction,
        ),
        lunar_elongation_deg: p.lunar_elongation_deg,
        covariance_kind: if p.covariance_kind < 0 {
            None
        } else {
            let tag = u8::try_from(p.covariance_kind).map_err(|_| {
                Error::invalid_input(format!(
                    "C ABI returned an unknown covariance kind for a visibility point: {}",
                    p.covariance_kind
                ))
            })?;
            Some(crate::CovarianceKind::from_u8(tag)?)
        },
        destruction_probability: DestructionProbability::from_ffi(
            p.has_destruction_probability,
            p.destruction_probability,
            p.destruction_probability_upper,
            p.destruction_probability_rung,
            p.destruction_probability_conditioned,
        )?,
    })
}

fn window_from_ffi(w: &empyrean_sys::EmpyreanVisibilityWindow) -> Result<VisibilityWindow> {
    Ok(VisibilityWindow {
        start_epoch: Epoch::from_mjd_tdb(w.start_epoch_mjd_tdb),
        end_epoch: Epoch::from_mjd_tdb(w.end_epoch_mjd_tdb),
        peak_elongation_deg: w.peak_elongation_deg,
        brightest_mag: opt_f64(w.has_brightest_mag, w.brightest_mag),
        hours_observable: w.hours_observable,
        max_altitude_deg: opt_f64(w.has_max_altitude_deg, w.max_altitude_deg),
        max_altitude_epoch: opt_epoch(w.has_max_altitude_epoch, w.max_altitude_epoch_mjd_tdb),
        closing_gate: Gate::from_ffi(w.closing_gate)?,
    })
}

fn circ_from_ffi(c: &empyrean_sys::EmpyreanAnchorCircumstances) -> Result<AnchorCircumstances> {
    let sky_covariance = unsafe { crate::PackedJoint::from_ffi(&c.sky_covariance) }?;
    let sky_covariance_kind = if c.has_sky_covariance != 0 {
        Some(crate::CovarianceKind::from_u8(c.sky_covariance_kind)?)
    } else {
        None
    };
    Ok(AnchorCircumstances {
        altitude_deg: c.altitude_deg,
        azimuth_deg: c.azimuth_deg,
        sun_altitude_deg: c.sun_altitude_deg,
        solar_elongation_deg: c.solar_elongation_deg,
        phase_angle_deg: c.phase_angle_deg,
        lunar_elongation_deg: c.lunar_elongation_deg,
        moon_altitude_deg: opt_f64(c.has_moon_altitude_deg, c.moon_altitude_deg),
        moon_illuminated_fraction: opt_f64(
            c.has_moon_illuminated_fraction,
            c.moon_illuminated_fraction,
        ),
        mag: opt_f64(c.has_mag, c.mag),
        sigma_mag: opt_f64(c.has_sigma_mag, c.sigma_mag),
        sky_rate: opt_f64(c.has_sky_rate, c.sky_rate),
        position_angle_deg: opt_f64(c.has_position_angle_deg, c.position_angle_deg),
        hour_angle: opt_f64(c.has_hour_angle, c.hour_angle),
        sky_covariance_kind,
        sky_covariance,
    })
}

fn anchor_from_ffi(a: &empyrean_sys::EmpyreanAnchor) -> Result<Anchor> {
    let epoch = opt_epoch(a.has_epoch, a.epoch_mjd_tdb);
    let policy = match a.policy as u32 {
        empyrean_sys::EMPYREAN_ANCHOR_POLICY_NEAREST_OBSERVABLE_TO_MIDNIGHT => {
            AnchorPolicy::NearestObservableToMidnight
        }
        empyrean_sys::EMPYREAN_ANCHOR_POLICY_MIDNIGHT => AnchorPolicy::Midnight,
        empyrean_sys::EMPYREAN_ANCHOR_POLICY_TRANSIT => AnchorPolicy::Transit,
        // The ExplicitUTC request epoch is the anchor's own epoch.
        empyrean_sys::EMPYREAN_ANCHOR_POLICY_EXPLICIT_UTC => {
            AnchorPolicy::ExplicitUTC(Epoch::from_mjd_tdb(a.epoch_mjd_tdb))
        }
        other => {
            return Err(Error::invalid_input(format!(
                "unknown anchor-policy code {other} from the engine"
            )));
        }
    };
    let circumstances = if a.has_circumstances != 0 {
        Some(circ_from_ffi(&a.circumstances)?)
    } else {
        None
    };
    Ok(Anchor {
        policy,
        epoch,
        observable: a.observable != 0,
        circumstances,
    })
}

fn night_from_ffi(n: &empyrean_sys::EmpyreanNight) -> Result<Night> {
    let intervals = ffi_slice(n.intervals, n.num_intervals)
        .iter()
        .map(window_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    let anchors = ffi_slice(n.anchors, n.num_anchors)
        .iter()
        .map(anchor_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    Ok(Night {
        local_date: (n.local_date_year, n.local_date_month, n.local_date_day),
        noon_start: Epoch::from_mjd_tdb(n.noon_start_mjd_tdb),
        noon_end: Epoch::from_mjd_tdb(n.noon_end_mjd_tdb),
        sunset: opt_epoch(n.has_sunset, n.sunset_mjd_tdb),
        civil_dusk: opt_epoch(n.has_civil_dusk, n.civil_dusk_mjd_tdb),
        nautical_dusk: opt_epoch(n.has_nautical_dusk, n.nautical_dusk_mjd_tdb),
        astronomical_dusk: opt_epoch(n.has_astronomical_dusk, n.astronomical_dusk_mjd_tdb),
        local_solar_midnight: opt_epoch(n.has_local_solar_midnight, n.local_solar_midnight_mjd_tdb),
        astronomical_dawn: opt_epoch(n.has_astronomical_dawn, n.astronomical_dawn_mjd_tdb),
        nautical_dawn: opt_epoch(n.has_nautical_dawn, n.nautical_dawn_mjd_tdb),
        civil_dawn: opt_epoch(n.has_civil_dawn, n.civil_dawn_mjd_tdb),
        sunrise: opt_epoch(n.has_sunrise, n.sunrise_mjd_tdb),
        intervals,
        anchors,
        note: opt_string(n.note),
    })
}

fn obs_vis_from_ffi(
    ov: &empyrean_sys::EmpyreanObservatoryVisibility,
) -> Result<ObservatoryVisibility> {
    let points = ffi_slice(ov.points, ov.num_points)
        .iter()
        .map(point_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    let windows = ffi_slice(ov.windows, ov.num_windows)
        .iter()
        .map(window_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    let nights = ffi_slice(ov.nights, ov.num_nights)
        .iter()
        .map(night_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    Ok(ObservatoryVisibility {
        obs_code: opt_string(ov.obs_code).unwrap_or_default(),
        points,
        windows,
        nights,
        note: opt_string(ov.note),
    })
}

/// Borrow a C array as a slice, treating a null pointer / zero length as
/// empty.
fn ffi_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// Decode the single-orbit survey out of the batch the C ABI returns. A
/// per-orbit refusal (the engine's own `PlanningError`) becomes an [`Error`]
/// carrying the engine's typed message, the planning error code, and the
/// orbit id.
fn visibility_result_from_batch(
    batch: &empyrean_sys::EmpyreanVisibilityBatch,
) -> Result<VisibilityResult> {
    let results = ffi_slice(
        batch.results as *const empyrean_sys::EmpyreanVisibilityResult,
        batch.num_results,
    );
    let r = results.first().ok_or_else(|| {
        Error::invalid_input("compute_visibility returned no result for the surveyed orbit")
    })?;
    let orbit_id = opt_string(r.orbit_id).unwrap_or_default();
    if r.delivered == 0 {
        return Err(Error {
            code: r.error_code,
            message: opt_string(r.error_message).unwrap_or_default(),
            missing_data_files: Vec::new(),
            orbit_index: Some(0),
            orbit_id: Some(orbit_id),
            epoch_mjd_tdb: None,
            split: None,
            ades: None,
        });
    }
    let observatory_visibility = ffi_slice(r.observatories, r.num_observatories)
        .iter()
        .map(obs_vis_from_ffi)
        .collect::<Result<Vec<_>>>()?;
    let earth_orientation = (r.has_earth_orientation != 0).then_some(EarthOrientationSummary {
        bpc_epochs: r.earth_orientation_bpc_epochs,
        analytic_iau_2006_epochs: r.earth_orientation_analytic_iau_2006_epochs,
    });
    Ok(VisibilityResult {
        orbit_id,
        observatory_visibility,
        earth_orientation,
        resolved_method: crate::CovarianceKind::from_u8(r.resolved_method)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_expansion_switch_is_off_by_default() {
        assert!(!PlanningConfig::default().assess_expansion_validity);
    }

    // ── Visibility from_ffi round-trips (no engine) ──────────────────

    #[test]
    fn gate_from_ffi_maps_every_byte_and_refuses_the_unknown() {
        assert_eq!(Gate::from_ffi(0).unwrap(), None);
        assert_eq!(Gate::from_ffi(1).unwrap(), Some(Gate::Elongation));
        assert_eq!(Gate::from_ffi(2).unwrap(), Some(Gate::Magnitude));
        assert_eq!(Gate::from_ffi(3).unwrap(), Some(Gate::Elevation));
        assert_eq!(Gate::from_ffi(4).unwrap(), Some(Gate::Darkness));
        assert_eq!(Gate::from_ffi(5).unwrap(), Some(Gate::EndOfNight));
        assert!(
            Gate::from_ffi(99).is_err(),
            "an unknown gate byte is refused"
        );
    }

    #[test]
    fn point_from_ffi_decodes_has_flags_as_options() {
        let mut p = empyrean_sys::EmpyreanVisibilityPoint {
            epoch_mjd_tdb: 61000.5,
            solar_elongation_deg: 120.0,
            observable: 1,
            elongation_ok: 1,
            magnitude_ok: 0,
            elevation_ok: 1,
            darkness_ok: 1,
            lunar_elongation_deg: 45.0,
            ..Default::default()
        };
        // Horizon present → elevation / sun altitude / moon measured.
        p.has_elevation_deg = 1;
        p.elevation_deg = 33.9;
        p.has_sun_altitude_deg = 1;
        p.sun_altitude_deg = -20.0;
        p.has_moon_altitude_deg = 1;
        p.moon_altitude_deg = -5.0;
        p.has_moon_illuminated_fraction = 1;
        p.moon_illuminated_fraction = 0.12;
        // No magnitude → the gate is not applicable, not a vacuous pass.
        p.has_mag = 0;
        let out = point_from_ffi(&p).unwrap();
        assert_eq!(out.elevation_deg, Some(33.9));
        assert_eq!(out.sun_altitude_deg, Some(-20.0));
        assert_eq!(out.moon_altitude_deg, Some(-5.0));
        assert_eq!(out.moon_illuminated_fraction, Some(0.12));
        assert_eq!(out.mag, None, "has_mag == 0 decodes to None");
        assert!(!out.magnitude_ok, "no magnitude is not a vacuous pass");
        assert!(out.observable);
        assert_eq!(out.moon_azimuth_deg, None, "has flag off → None");
    }

    #[test]
    fn point_from_ffi_decodes_the_destruction_probability_estimate_and_bound() {
        let p = empyrean_sys::EmpyreanVisibilityPoint {
            has_destruction_probability: 1,
            destruction_probability: 0.125,
            destruction_probability_upper: 0.5,
            destruction_probability_rung: 0,
            covariance_kind: 0,
            ..Default::default()
        };
        let m = point_from_ffi(&p)
            .unwrap()
            .destruction_probability
            .expect("a destruction probability");
        assert_eq!(
            (m.destruction_probability, m.destruction_probability_upper),
            (0.125, 0.5)
        );
        let p = empyrean_sys::EmpyreanVisibilityPoint {
            destruction_probability: f64::NAN,
            destruction_probability_upper: f64::NAN,
            covariance_kind: 0,
            ..Default::default()
        };
        assert!(
            point_from_ffi(&p)
                .unwrap()
                .destruction_probability
                .is_none()
        );
    }

    #[test]
    fn window_from_ffi_decodes_closing_gate_and_optional_extrema() {
        let w = empyrean_sys::EmpyreanVisibilityWindow {
            start_epoch_mjd_tdb: 61000.4,
            end_epoch_mjd_tdb: 61000.6,
            peak_elongation_deg: 150.0,
            has_brightest_mag: 1,
            brightest_mag: 20.3,
            hours_observable: 4.8,
            has_max_altitude_deg: 1,
            max_altitude_deg: 61.2,
            has_max_altitude_epoch: 1,
            max_altitude_epoch_mjd_tdb: 61000.5,
            closing_gate: 4, // EMPYREAN_GATE_DARKNESS
        };
        let out = window_from_ffi(&w).unwrap();
        assert_eq!(out.brightest_mag, Some(20.3));
        assert_eq!(out.max_altitude_deg, Some(61.2));
        assert_eq!(
            out.max_altitude_epoch.map(|e| e.mjd_tdb().unwrap()),
            Some(61000.5)
        );
        assert_eq!(out.closing_gate, Some(Gate::Darkness));
    }

    #[test]
    fn anchor_from_ffi_decodes_policy_and_absent_circumstances() {
        // ExplicitUTC carries the anchor's own epoch as its request.
        let a = empyrean_sys::EmpyreanAnchor {
            policy: 3, // EMPYREAN_ANCHOR_POLICY_EXPLICIT_UTC
            has_epoch: 1,
            epoch_mjd_tdb: 61000.25,
            observable: 0,
            has_circumstances: 0,
            circumstances: empyrean_sys::EmpyreanAnchorCircumstances::default(),
        };
        let out = anchor_from_ffi(&a).unwrap();
        match out.policy {
            AnchorPolicy::ExplicitUTC(e) => assert_eq!(e.mjd_tdb().unwrap(), 61000.25),
            other => panic!("expected ExplicitUTC, got {other:?}"),
        }
        assert_eq!(out.epoch.map(|e| e.mjd_tdb().unwrap()), Some(61000.25));
        assert!(!out.observable);
        assert!(out.circumstances.is_none(), "has_circumstances == 0 → None");
    }

    #[test]
    fn circ_from_ffi_decodes_options_and_absent_sky_covariance() {
        let c = empyrean_sys::EmpyreanAnchorCircumstances {
            altitude_deg: 33.9,
            azimuth_deg: 180.0,
            sun_altitude_deg: -19.0,
            solar_elongation_deg: 130.0,
            phase_angle_deg: 40.0,
            lunar_elongation_deg: 60.0,
            has_moon_altitude_deg: 1,
            moon_altitude_deg: 12.0,
            has_mag: 1,
            mag: 19.4,
            has_sky_rate: 1,
            sky_rate: 0.5,
            has_sky_covariance: 0,
            ..Default::default()
        };
        let out = circ_from_ffi(&c).unwrap();
        assert_eq!(out.altitude_deg, 33.9);
        assert_eq!(out.moon_altitude_deg, Some(12.0));
        assert_eq!(out.mag, Some(19.4));
        assert_eq!(out.sky_rate, Some(0.5));
        assert_eq!(out.sigma_mag, None, "has flag off → None");
        assert!(out.sky_covariance.is_none(), "absent packed joint → None");
        assert!(out.sky_covariance_kind.is_none());
    }

    #[test]
    fn optical_constructor_carries_code_and_sigma() {
        let p = PlannedObservation::optical("F51", [0.25, 0.3], Epoch::from_mjd_tdb(61000.0));
        match &p.kind {
            PlannedObservationKind::Optical {
                optical_code,
                optical_sigma_arcsec,
                catalog,
                program,
            } => {
                assert_eq!(optical_code, "F51");
                assert_eq!(*optical_sigma_arcsec, [0.25, 0.3]);
                assert_eq!(catalog.as_deref(), Some(DEFAULT_PLANNED_CATALOG));
                assert_eq!(*program, None);
            }
            other => panic!("expected an optical candidate, got {other:?}"),
        }
    }

    #[test]
    fn given_snr_and_link_budget_specs_are_distinguishable() {
        let given = RadarPlanSpec::given(
            RadarStation::GoldstoneDSS14,
            RadarStation::GreenBank,
            RadarMode::Both,
            1.0e5,
            0.1,
            42.0,
        );
        assert_eq!(given.snr, Some(42.0));
        assert_eq!(given.target, TargetRadarProperties::default());

        let budget = RadarPlanSpec::link_budget(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            TargetRadarProperties {
                h_mag: Some(19.7),
                visual_albedo: Some(0.23),
                ..TargetRadarProperties::default()
            },
            600.0,
            RadarMode::Delay,
            1.0e5,
            0.1,
        );
        assert_eq!(budget.snr, None);
        assert_eq!(budget.integration_s, 600.0);
        assert_eq!(budget.target.h_mag, Some(19.7));
    }

    #[test]
    fn absent_link_budget_properties_lower_to_nan() {
        let spec = RadarPlanSpec::link_budget(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            TargetRadarProperties {
                diameter_km: Some(0.34),
                ..TargetRadarProperties::default()
            },
            600.0,
            RadarMode::Both,
            1.0e5,
            0.1,
        );
        let p = PlannedObservation::radar(spec, Epoch::from_mjd_tdb(61000.0));
        let code = CString::default();
        let ffi = planned_to_ffi(&p, &code, None, None, 0).expect("radar candidate lowers");
        assert_eq!(ffi.kind, 1);
        assert!(ffi.radar_snr.is_nan(), "absent SNR must lower to NaN");
        assert_eq!(ffi.radar_target_diameter_km, 0.34);
        assert!(ffi.radar_target_h_mag.is_nan());
        assert!(ffi.radar_target_spin_period_hours.is_nan());
    }

    #[test]
    fn radar_mode_tags_round_trip() {
        for mode in [RadarMode::Delay, RadarMode::Doppler, RadarMode::Both] {
            let tag = i32::from(mode.to_ffi());
            assert_eq!(RadarMode::from_ffi(tag), Some(mode));
        }
        // -1 is the C ABI's optical sentinel, never a radar mode.
        assert_eq!(RadarMode::from_ffi(-1), None);
        assert_eq!(RadarMode::from_ffi(3), None);
    }

    #[test]
    fn default_config_matches_the_engine_defaults() {
        let cfg = PlanningConfig::default();
        assert_eq!(cfg.num_threads, None);
        assert_eq!(cfg.epsilon, 1e-7);
        assert_eq!(cfg.epsilon, crate::GR15_DEFAULT_EPSILON);
        assert_eq!(cfg.force_model, ForceModelTier::Standard);
        assert!(cfg.observatories.is_empty());
        // The default must be the one config the guard below accepts.
        assert!(reject_unread_config_knobs(&cfg).is_ok());
    }

    #[test]
    fn config_knobs_the_planner_never_reads_are_refused() {
        // Both fields ride the shared planning config but are unread on
        // this entry point; accepting them silently would be a dead knob
        // carried across three layers.
        let mut cfg = PlanningConfig {
            observatories: vec![ObservatoryConfig {
                obs_code: "F51".to_string(),
                sigma_arcsec: [0.2, 0.2],
                max_apparent_mag: 22.0,
                min_elongation_deg: 45.0,
                min_elevation_deg: 0.0,
                max_sun_altitude_deg: None,
                twilight_thresholds: None,
                explicit_anchor_utc: None,
            }],
            ..PlanningConfig::default()
        };
        let err = reject_unread_config_knobs(&cfg).expect_err("observatories must be refused");
        assert!(err.message.contains("observatories"), "{}", err.message);
        assert!(
            err.message.contains("PlannedObservation"),
            "the refusal must name the alternative: {}",
            err.message
        );

        cfg = PlanningConfig {
            num_threads: Some(4),
            ..PlanningConfig::default()
        };
        let err = reject_unread_config_knobs(&cfg).expect_err("num_threads must be refused");
        assert!(err.message.contains("num_threads"), "{}", err.message);
    }

    #[test]
    fn sky_plane_geometry_is_none_on_a_radar_row() {
        assert_eq!(optical_only(true, 1.5), Some(1.5));
        // Radar rows carry a structural placeholder, not a measurement.
        assert_eq!(optical_only(false, 0.0), None);
        // A non-finite value on a row where the geometry DOES apply is a
        // different failure from "not applicable", so at this layer it
        // survives as Some(NaN). (Python collapses both to one arrow
        // null by convention and says so in the column docs.)
        assert!(
            optical_only(true, f64::NAN).is_some_and(f64::is_nan),
            "a NaN on an optical row must not collapse into the not-applicable None"
        );
    }
    /// Build a default optical candidate for the marshal-guard tests.
    fn optical_at(mjd: f64) -> PlannedObservation {
        PlannedObservation::optical("F51", [0.2, 0.2], Epoch::from_mjd_tdb(mjd))
    }

    #[test]
    fn a_non_finite_candidate_epoch_is_refused_before_the_engine() {
        // The engine sorts candidates chronologically with a partial_cmp
        // unwrap; a NaN epoch panics that comparator and returns an
        // opaque internal-panic code instead of naming the candidate.
        let code = CString::default();
        let err = planned_to_ffi(&optical_at(f64::NAN), &code, None, None, 3)
            .expect_err("a NaN epoch must be refused");
        assert!(err.message.contains("epoch"), "{}", err.message);
        assert!(
            err.message.contains('3'),
            "the message must name the candidate: {}",
            err.message
        );
    }

    #[test]
    fn green_bank_is_refused_as_a_transmit_station() {
        // Receive-only: zero transmit power. The link-budget path fails
        // engine-side on the resulting non-positive SNR, but a supplied
        // SNR skips the link budget, so only this guard catches it.
        let spec = RadarPlanSpec::given(
            RadarStation::GreenBank,
            RadarStation::GoldstoneDSS14,
            RadarMode::Both,
            1.0e5,
            0.1,
            50.0,
        );
        let p = PlannedObservation::radar(spec, Epoch::from_mjd_tdb(61000.0));
        let code = CString::default();
        let err = planned_to_ffi(&p, &code, None, None, 0).expect_err("Green Bank cannot transmit");
        assert!(err.message.contains("receive-only"), "{}", err.message);
    }

    #[test]
    fn a_non_finite_radar_value_is_refused_rather_than_read_as_absent() {
        // NaN is the C ABI's "absent" / "derive it" discriminant, so
        // Some(NaN) would silently become a different request.
        let code = CString::default();
        let mut spec = RadarPlanSpec::given(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            RadarMode::Both,
            1.0e5,
            0.1,
            f64::NAN,
        );
        let p = PlannedObservation::radar(spec.clone(), Epoch::from_mjd_tdb(61000.0));
        let err =
            planned_to_ffi(&p, &code, None, None, 1).expect_err("Some(NaN) snr must be refused");
        assert!(err.message.contains("snr"), "{}", err.message);

        spec.snr = Some(50.0);
        spec.target.h_mag = Some(f64::INFINITY);
        let p = PlannedObservation::radar(spec, Epoch::from_mjd_tdb(61000.0));
        let err =
            planned_to_ffi(&p, &code, None, None, 1).expect_err("a non-finite H must be refused");
        assert!(err.message.contains("h_mag"), "{}", err.message);
    }

    #[test]
    fn an_unknown_candidate_kind_from_the_c_abi_is_refused() {
        // A newer engine could add a candidate kind; relabelling it would
        // put a row of the wrong shape into the result.
        let c = empyrean_sys::EmpyreanPlanCandidate {
            kind: 2,
            ..Default::default()
        };
        let err = candidate_from_ffi(&c).expect_err("an unknown kind must be refused");
        assert!(err.message.contains("kind"), "{}", err.message);
    }

    #[test]
    fn an_unknown_radar_mode_from_the_c_abi_is_refused() {
        let c = empyrean_sys::EmpyreanPlanCandidate {
            kind: 1,
            radar_mode: 7,
            ..Default::default()
        };
        let err = candidate_from_ffi(&c).expect_err("an unknown radar mode must be refused");
        assert!(err.message.contains("radar mode"), "{}", err.message);
    }

    #[test]
    fn an_interior_nul_in_a_borrowed_string_is_refused() {
        let err = cstring_for("F5\0 1", "optical station code")
            .expect_err("an interior nul must be refused");
        assert!(
            err.message.contains("optical station code"),
            "{}",
            err.message
        );
    }
    #[test]
    fn the_result_label_falls_back_to_the_orbits_own_id() {
        assert_eq!(
            resolve_orbit_id(Some("explicit"), Some("orbit")),
            Some("explicit")
        );
        assert_eq!(resolve_orbit_id(None, Some("orbit")), Some("orbit"));
        // Empty is the C ABI's "id absent" sentinel at both levels, so it
        // falls through rather than labelling a result with "".
        assert_eq!(resolve_orbit_id(Some(""), Some("orbit")), Some("orbit"));
        assert_eq!(resolve_orbit_id(None, None), None);
        assert_eq!(resolve_orbit_id(Some(""), Some("")), None);
    }

    #[test]
    fn link_budget_inputs_are_refused_alongside_a_supplied_snr() {
        // The engine's spec is a sum type whose supplied-SNR arm carries
        // no target and no integration time, so the C ABI drops all six.
        // Python already refuses this program; the Rust channel must too.
        let mut spec = RadarPlanSpec::given(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            RadarMode::Both,
            1.0e5,
            0.1,
            50.0,
        );
        spec.target.h_mag = Some(19.7);
        spec.integration_s = 600.0;
        let err = reject_link_budget_inputs_with_given_snr(&spec, 2)
            .expect_err("link-budget inputs beside a supplied snr must be refused");
        assert!(err.message.contains("target.h_mag"), "{}", err.message);
        assert!(err.message.contains("integration_s"), "{}", err.message);
        assert!(
            err.message.contains("snr to None"),
            "the refusal must name the fix: {}",
            err.message
        );

        // The link-budget spec itself is untouched by the guard.
        let budget = RadarPlanSpec::link_budget(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            TargetRadarProperties {
                h_mag: Some(19.7),
                ..TargetRadarProperties::default()
            },
            600.0,
            RadarMode::Both,
            1.0e5,
            0.1,
        );
        assert!(reject_link_budget_inputs_with_given_snr(&budget, 0).is_ok());
    }

    #[test]
    fn metrics_from_ffi_decodes_the_log_det_contract() {
        // Delivered: a finite value and no withheld reason (the two are
        // complementary, exactly one carries the state).
        let delivered = empyrean_sys::EmpyreanCovarianceMetrics {
            log_det: -221.0,
            log_det_withheld: empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_NONE as u8,
            log_det_withheld_method: empyrean_sys::EMPYREAN_COVARIANCE_KIND_UNKNOWN as u8,
            ..Default::default()
        };
        let m = metrics_from_ffi(delivered).expect("a delivered metric decodes");
        assert_eq!(m.log_det, Some(-221.0));
        assert_eq!(m.log_det_withheld, None);

        // Withheld under the second-order transport: no value, the reason
        // named, never a bare None without a reason beside it.
        let second = empyrean_sys::EmpyreanCovarianceMetrics {
            log_det: f64::NAN,
            log_det_withheld: empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_SECOND_ORDER_MOMENT as u8,
            log_det_withheld_method: empyrean_sys::EMPYREAN_COVARIANCE_KIND_UNKNOWN as u8,
            ..Default::default()
        };
        let m = metrics_from_ffi(second).expect("a withheld metric decodes");
        assert_eq!(m.log_det, None);
        assert_eq!(m.log_det_withheld, Some(LogDetWithheld::SecondOrderMoment));

        // Sampled: the transport kind rides through in the CovarianceKind
        // vocabulary.
        let sampled = empyrean_sys::EmpyreanCovarianceMetrics {
            log_det: f64::NAN,
            log_det_withheld: empyrean_sys::EMPYREAN_LOG_DET_WITHHELD_SAMPLED_MOMENT as u8,
            log_det_withheld_method: empyrean_sys::EMPYREAN_COVARIANCE_KIND_SIGMA_POINT as u8,
            ..Default::default()
        };
        let m = metrics_from_ffi(sampled).expect("a sampled metric decodes");
        assert_eq!(m.log_det, None);
        assert_eq!(
            m.log_det_withheld,
            Some(LogDetWithheld::SampledMoment {
                method: crate::CovarianceKind::SigmaPoint,
            })
        );
    }

    #[test]
    fn an_unknown_log_det_withheld_code_is_refused() {
        // A newer engine could add a withholding reason; mapping it to
        // "delivered" would read a NaN as a real log-det.
        let bad = empyrean_sys::EmpyreanCovarianceMetrics {
            log_det: f64::NAN,
            log_det_withheld: 7,
            ..Default::default()
        };
        let err = metrics_from_ffi(bad).expect_err("an unknown withheld code must be refused");
        assert!(err.message.contains("withheld"), "{}", err.message);
    }

    #[test]
    fn plan_result_from_ffi_carries_the_log_det_gain() {
        // The epoch-invariant gain rides the result beside the metrics; a
        // zero-init plan decodes its prior/posterior as delivered.
        let ffi = empyrean_sys::EmpyreanPlanResult {
            log_det_gain: -12.5,
            ..Default::default()
        };
        let plan = plan_result_from_ffi(&ffi).expect("a zero-init plan decodes");
        assert_eq!(plan.log_det_gain, -12.5);
        assert_eq!(plan.prior.log_det_withheld, None);
        assert_eq!(plan.posterior.log_det_withheld, None);
    }

    /// The engine's NaN pair is an absent value, a full pair is present, and
    /// half a pair is refused rather than read.
    #[test]
    fn a_candidate_pair_is_absent_present_or_refused() {
        let absent = empyrean_sys::EmpyreanPlanCandidate {
            sky_mean_shift_arcsec: [f64::NAN; 2],
            curvature_index: [f64::NAN; 2],
            ..Default::default()
        };
        let c = candidate_from_ffi(&absent).unwrap();
        assert_eq!((c.sky_mean_shift_arcsec, c.curvature_index), (None, None));
        let present = empyrean_sys::EmpyreanPlanCandidate {
            sky_mean_shift_arcsec: [0.25, -0.5],
            curvature_index: [0.0, 1.5],
            ..Default::default()
        };
        let c = candidate_from_ffi(&present).unwrap();
        assert_eq!(c.sky_mean_shift_arcsec, Some([0.25, -0.5]));
        // A curvature index of exactly zero on an axis is a measurement.
        assert_eq!(c.curvature_index, Some([0.0, 1.5]));
        let half = empyrean_sys::EmpyreanPlanCandidate {
            sky_mean_shift_arcsec: [0.25, f64::NAN],
            curvature_index: [f64::NAN; 2],
            ..Default::default()
        };
        assert!(candidate_from_ffi(&half).is_err());
    }

    /// The plan's epochs and A2 sigmas decode; an absent sigma is `None`.
    #[test]
    fn plan_result_from_ffi_decodes_epochs_and_the_a2_prior() {
        let state_only = empyrean_sys::EmpyreanPlanResult {
            report_epoch_mjd_tdb: 60100.5,
            prior_epoch_mjd_tdb: 60000.25,
            prior_sigma_a2: f64::NAN,
            posterior_sigma_a2: f64::NAN,
            ..Default::default()
        };
        let plan = plan_result_from_ffi(&state_only).unwrap();
        assert_eq!(plan.report_epoch, Epoch::from_mjd_tdb(60100.5));
        assert_eq!(plan.prior_epoch, Epoch::from_mjd_tdb(60000.25));
        assert_eq!((plan.prior_sigma_a2, plan.posterior_sigma_a2), (None, None));
        let nine = empyrean_sys::EmpyreanPlanResult {
            prior_sigma_a2: 2.0e-14,
            posterior_sigma_a2: 1.0e-14,
            ..state_only
        };
        let plan = plan_result_from_ffi(&nine).unwrap();
        assert_eq!(plan.prior_sigma_a2, Some(2.0e-14));
        assert_eq!(plan.posterior_sigma_a2, Some(1.0e-14));
    }

    #[test]
    fn plan_result_from_ffi_decodes_resolved_method() {
        // A zero-init plan's resolved kind is Linear (the first-order fold);
        // a SecondOrder tag decodes to SecondOrder. Mutation guard: hard-coding
        // the decode to Linear fails the second case.
        let zero = empyrean_sys::EmpyreanPlanResult::default();
        assert_eq!(
            plan_result_from_ffi(&zero)
                .expect("zero-init decodes")
                .resolved_method,
            crate::CovarianceKind::Linear
        );
        let ffi = empyrean_sys::EmpyreanPlanResult {
            resolved_method: empyrean_sys::EMPYREAN_COVARIANCE_KIND_SECOND_ORDER as u8,
            ..Default::default()
        };
        assert_eq!(
            plan_result_from_ffi(&ffi)
                .expect("second-order plan decodes")
                .resolved_method,
            crate::CovarianceKind::SecondOrder
        );
    }
}
