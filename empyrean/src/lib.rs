//! # empyrean
//!
//! High-precision Solar System dynamics: trajectory propagation,
//! ephemeris generation, orbit determination, and event analysis
//! (close approaches, occultations, eclipses, sphere-of-influence
//! crossings) for real Solar System bodies.
//!
//! Safe Rust wrapper over `empyrean-sys`. Use this crate to propagate
//! orbits, generate ephemerides, and determine orbits from observations
//! without writing `unsafe` code.
//!
//! ## Standard workflow
//!
//! Pull an orbit from JPL SBDB, propagate it forward, generate
//! ephemerides at an observatory, and inspect detected events:
//!
//! ```no_run
//! use empyrean::{Context, EphemerisConfig, Frame, Origin, PropagationConfig};
//!
//! let ctx = Context::from_data_dir(None)?;
//!
//! // 1. Pull Apophis from SBDB (CometaryCoordinates with covariance).
//! let batch = empyrean::query_sbdb(&["99942"], None)?;
//!
//! // 2. Propagate 10 years past the SBDB epoch.
//! let cfg = PropagationConfig::default();
//! let t0 = batch.orbits[0].state.epoch.mjd_tdb()?;
//! let epochs = vec![empyrean::Epoch::from_mjd_tdb(t0 + 10.0 * 365.25)];
//! let result = ctx.propagate(&batch.orbits, &epochs, &cfg)?;
//! println!("{} states, {} events", result.states.len(), result.events.len());
//!
//! // 3. Predict on-sky positions at Mauna Kea (MPC code 568).
//! let observers = ctx.get_observers(&["568"], &epochs, Frame::ICRF, Origin::SSB)?;
//! let eph_cfg = EphemerisConfig::default();
//! let eph = ctx.generate_ephemeris(&batch.orbits, &observers, &eph_cfg)?;
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! For close-approach analysis (impact probability, B-plane geometry),
//! see [`Context::compute_impact_probabilities`] and
//! [`Context::compute_b_planes`]. For OD from astrometric
//! observations, see [`Context::determine`] and the [`Session`] type
//! for interactive masking workflows.
//!
//! ## Coordinate transform
//!
//! ```no_run
//! use empyrean::{Context, CoordinateState, Frame, Origin, Representation};
//!
//! let ctx = Context::from_data_dir(None)?;
//! let input = CoordinateState::cometary(
//!     empyrean::Epoch::from_mjd_tdb(60200.0),
//!     [0.7461, 0.1914, 3.339, 204.446, 126.687, 60159.0],
//!     Frame::EclipticJ2000,
//!     Origin::SUN,
//! );
//! let cart =
//!     ctx.transform_coordinates_single(&input, Representation::Cartesian, Frame::ICRF, Origin::SUN)?;
//! println!("x = {:.6} au", cart.elements[0]);
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! ## Quick reference
//!
//! | You want…                              | API                                              |
//! |----------------------------------------|--------------------------------------------------|
//! | Propagate orbits to target epochs      | [`Context::propagate`]                           |
//! | Predict observations at observatories  | [`Context::generate_ephemeris`]                  |
//! | Fit an orbit to observations           | [`Context::determine`]                           |
//! | Re-fit with a Bayesian prior           | [`Context::refine`]                              |
//! | Residuals only (no fit)               | [`Context::evaluate`]                            |
//! | Stateful, mask-and-refit OD            | [`Session`]                                      |
//! | Impact probability                     | [`Context::compute_impact_probabilities`]        |
//! | B-plane geometry                       | [`Context::compute_b_planes`]                    |
//! | Rank candidate follow-up observations  | [`Context::evaluate_plan`]                       |
//! | Convert between coordinate types       | [`Context::transform_coordinates`] (batch) / [`Context::transform_coordinates_single`] |
//! | Body / observer states                 | [`Context::get_states`] / [`Context::get_observers`] |
//! | Pull an orbit from JPL SBDB            | [`query_sbdb`]                                   |
//! | Pull predicted ephemeris from Horizons | [`query_horizons`]                               |
//! | Pull SSB state vectors from Horizons   | [`query_horizons_vectors`]                       |
//! | Pull observations from MPC             | [`query_observations`]                           |
//! | Pull radar astrometry from JPL         | [`query_radar`]                                  |
//! | Read ADES PSV observations             | [`Context::read_ades`]                           |
//! | Default data directory                 | [`default_data_dir`]                             |
//!
//! ## Conventions
//!
//! - **Distances** in au; **velocities** in au/day; **angles** in
//!   **degrees** at the API boundary (radians internally).
//! - **Epochs** are MJD on the **TDB** scale unless otherwise stated.
//!   See [`time::Epoch`] for time-scale-aware values and
//!   [`time::iso_to_mjd`] / [`time::mjd_to_iso`] for ISO 8601 interop and
//!   [`time::mjd_to_mjd`] for numeric scale conversion.
//! - **Default integrator** is
//!   [`IntegratorChoice::GR15`] (median Horizons error ≈ 35 m).
//!   Switch to [`IntegratorChoice::DOP853`] via
//!   [`AdvancedIntegratorConfig::integrator`] for ~1.4× speed at the
//!   cost of ~10× position error.
//! - **Default frame** for propagation output is
//!   [`Frame::EclipticJ2000`] (the integration frame); set
//!   [`PropagationConfig::frame`] to [`Frame::ICRF`] for ICRF output.
#![warn(missing_docs)]
// Astronomy acronyms are spelled in all caps.
#![allow(clippy::upper_case_acronyms)]
// `Error` carries the call's typed refusals (the split and the observation
// file) beside its message, so it is larger than clippy's 128-byte bound; it
// is the error of every fallible call and is boxed nowhere by design.
#![allow(clippy::result_large_err)]

mod built_system;
mod context;
mod coordinate;
mod encounter;
mod ephemeris;
mod error;
mod impact;
mod io;
mod joint;
mod math;
mod observers;
mod od;
mod orbit;
mod plan_survival;
mod planning;
// Public because [`propagate::MixtureComponent`] cannot be flattened to
// the crate root: [`MixtureComponent`] there is already the
// `split_gaussian` primitive (see the `pub use math::` line below), and
// renaming either one would break the API-parity rule against
// `empyrean_core::propagation::MixtureComponent`. Every other name in
// here is also re-exported at the root, so the module adds exactly the
// two mixture read-back types plus a second path to what the root
// already exposes.
mod auto;
pub mod propagate;
mod query;
mod session;
mod states;
mod thrust;
pub mod time;
mod transform;
mod version;
mod warnings;

pub use built_system::{
    BuiltSystem, BuiltSystemGuardError, KernelKind, KernelProvenance, KernelRecord,
    SystemDescription,
};
pub use context::{
    Context, DataDirOptions, DataTier, EarthOrientationCoverage, EarthOrientationKernelRole,
    default_data_dir, download_data, earth_orientation_kernel_coverage, offline_floor_is_active,
};
pub use coordinate::{
    CoordinateState, Frame, Origin, Representation, frame_to_int, int_to_frame, int_to_rep,
    rep_to_int,
};
pub use encounter::{
    DiscRefusalKind, PlaneRefusal, PlaneRefusalKind, PlaneRegion, PlaneStatePoint, RowRefusal,
};
pub use ephemeris::{
    EphemerisConfig, EphemerisEntry, EphemerisFailure, EphemerisResult, ObservationSensitivity,
    SENSITIVITY_ROW_DEC, SENSITIVITY_ROW_RA, SENSITIVITY_ROW_RANGE, SENSITIVITY_ROW_VDEC,
    SENSITIVITY_ROW_VRA, SENSITIVITY_ROW_VRANGE,
};
pub use error::{
    AdesError, AdesErrorKind, ENGINE_NOT_LOADED, Error, GaussianSplitRefusal, PushError, Result,
};
pub use impact::{
    BPlane, BPlaneUncertaintyStatus, BPlanes, ImpactProbabilities, ImpactProbability, MethodAuto,
    MethodWarning,
};
pub use io::{
    FitSummaryRow, OrbitBatch, read_orbits_csv, read_orbits_json, read_orbits_parquet,
    write_ephemeris_csv, write_ephemeris_json, write_ephemeris_parquet, write_events_csv,
    write_events_json, write_events_parquet, write_fit_summary_csv, write_fit_summary_json,
    write_fit_summary_parquet, write_orbits_csv, write_orbits_json, write_orbits_parquet,
    write_residuals_csv, write_residuals_json, write_residuals_parquet,
};
pub use joint::{
    AssertedSource, AxisLayout, ExpansionIndex, JointFunctional, JointProvenance, JointQuality,
    Nonlinearity, PackedJoint, ParamDisposition,
};
// NAME COLLISION, resolved by module path. This root `MixtureComponent`
// is the `split_gaussian` primitive at t₀ (weight / mean / covariance,
// no basis tags). The AGM *read-back* component, the basis-tagged one
// named after `empyrean_core::propagation::MixtureComponent`, is
// [`propagate::MixtureComponent`] and is deliberately NOT re-exported
// here: flattening both names to the root would need one of them
// renamed away from the core name the parity rule pins.
pub use auto::{
    AutoBase, AutoClimbTrigger, AutoDecision, AutoGate, AutoKappaSource, AutoLegs, AutoMonteCarlo,
    AutoPass2, AutoRowBasis, AutoWholeArcReason, AutoWindow,
};
pub use math::{MixtureComponent, eigenvector_max_6x6, split_gaussian};
pub use observers::{ObservationStamp, Observer, ObserverEpoch};
pub use od::{
    AcceptabilityReport, AcceptabilityThresholds, AlternateOutcome, AlternateSolution,
    AutoEscalationPolicy, BandConversion, BandConversions, BandStat, CovarianceInformation,
    CovarianceRepresentation, CovarianceTrust, DebiasingConfig, DebiasingResolution,
    DeliveredNoiseModel, DeliveredRejectionKind, Delivery, DetermineEntry, DetermineFailure,
    DetermineFailureKind, DetermineResult, DetermineResults, EvaluateResult, FailureCategory,
    GateRecord, IODConfig, IodError, IodObservationFamily, IodSolver, IodValue,
    MAX_THRUST_SEGMENTS, NightlyScheme, NightlyScope, NightlyUsed, NoiseModel, NotDebiased,
    NotDebiasedCount, ODConfig, ODError, ODWarning, ODWarningKind, Observation,
    ObservationResidual, Observations, OdErrorDetail, OriginPolicy, OutputEpoch, PhotometryConfig,
    PhotometryModel, PhotometryResult, PossibleDestruction, RadarMeasurement, RadarObservation,
    RadarResidual, RadarResidualKind, RejectionConfig, RejectionKind, RejectionReason,
    RejectionSchedule, ResidualSummary, SeedGateQuantity, SeedPrior, SigmaPolicy, SigmaScope,
    SigmaSource, SolveFor, SolveForParams, SolvedCovariance, SolverStop, StallDelivery,
    StationBias, StationRADecConfig, TrustGateEvent, TypeReading, WeightingConfig, WeightingLayer,
    WeightingPreset, WeightingTable, WeightingUsed,
};
pub use od::{
    ArcTruncationEscalation, ArcTruncationOutcome, LadderMerge, LadderMergeKind,
    NonGravModelComparison, NonGravModelFamilyScore, NonGravModelSource, NonGravModelVerdict,
    ObservationFamily,
};
pub use od::{
    CandidateModel, CandidateNonConvergence, CandidateOutcome, CandidateRefusal, CaptureCheck,
    CaptureFound, CrAreaToMass, GeodesicDecline, GeodesicDeclines, MagnitudeCheck,
    NonGravCandidate, NonGravSelection, NonGravSignificance, NonGravSignificanceTest,
    NonGravUnscoredCause, NuisanceColumn, NuisanceColumnKind, NuisanceCovariance,
    NuisanceCovarianceRow, NuisanceUnit, OffsetConditioning, PriorOutcome, RadialLaw, RadialTest,
    RejectionScheduleRun, TTMinusUT1Offset, TTMinusUT1OffsetRow, write_nuisance_covariance_csv,
    write_nuisance_covariance_json, write_nuisance_covariance_parquet,
    write_tt_minus_ut1_offsets_csv, write_tt_minus_ut1_offsets_json,
    write_tt_minus_ut1_offsets_parquet,
};
pub use orbit::{Orbit, PhaseFunction};
pub use plan_survival::{
    DestructionProbability, DetectionInformation, EscalationTrigger, PlanBranchGain, PlanLeg,
    PlanPossibleDestruction, PlanProduct, PlanStage, PlanSurvival, PlanningWarning, SurvivalCensus,
    SurvivalWindow,
};
pub use planning::{
    Anchor, AnchorCircumstances, AnchorPolicy, CandidateKind, CandidateWeighting,
    CovarianceMetrics, DEFAULT_PLANNED_CATALOG, EarthOrientationSummary, Gate, LogDetWithheld,
    Night, ObservatoryConfig, ObservatoryVisibility, PlanCandidate, PlanEphemerisPoint, PlanResult,
    PlannedObservation, PlannedObservationKind, PlanningConfig, RadarMode, RadarPlanSpec,
    RadarStation, TargetRadarProperties, TwilightThresholds, VisibilityPoint, VisibilityResult,
    VisibilityWindow,
};
pub use propagate::{
    AdvancedIntegratorConfig, CaptureCriterion, ContactKind, ContactSurface, CovarianceKind,
    DOP853_DEFAULT_EPSILON, DenseOrigin, DiagnosticsConfig, EncounterPoint, EphemerisOverlapPolicy,
    EpisodeProbabilityStatus, Event, EventConfig, ExpansionValidityKind, ForceModelTier,
    GR15_DEFAULT_EPSILON, IntegratorChoice, MixtureTally, OrbitOutcome, OriginSwitchingConfig,
    PropagatedState, PropagationConfig, PropagationResult, SampleMethod, TaggedCovariance,
    UnattributedContactReason, UncertaintyMethod,
};
pub use query::{
    query_horizons, query_horizons_vectors, query_observations, query_radar, query_sbdb,
};
pub use session::{Session, SessionDiff};
pub use states::State;
pub use thrust::{SteeringLaw, ThrustArc, ThrustParams};
pub use time::{Epoch, TimeScale, iso_to_mjd, mjd_to_iso, mjd_to_mjd};
pub use transform::{TransformResult, TransformedCoordinates};
pub use version::{Versions, version_string, versions};
pub use warnings::{
    BisectionExit, CovarianceRefusal, DenseSolveKind, MemberFailure, PropagationWarning,
    PropagationWarningKind, StopEvent, WarningValue,
};

// Compile the Rust examples in both READMEs as doctests under
// `cargo test --doc` so they cannot rot against the public API. The
// `cfg(doctest)` gate keeps these synthetic structs out of the public
// rustdoc; they exist only during doc-test compilation. `../README.md`
// is the crate (crates.io) README; `../../README.md` is the top-level
// workspace README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct CrateReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
struct WorkspaceReadmeDoctests;
