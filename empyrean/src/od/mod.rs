//! Orbit determination: fit an orbit to ADES astrometric observations.
//!
//! Three entry points sit on [`Context`]:
//! [`Context::determine`] (full IOD → DC pipeline),
//! [`Context::evaluate`] (residuals only, no fit), and
//! [`Context::refine`] (Bayesian update against a prior orbit). All
//! three consume an [`Observations`] set and an [`ODConfig`], and
//! return either a [`DetermineResult`] (fit + diagnostics +
//! acceptability verdict) or an [`EvaluateResult`] (residuals only).
//!
//! For interactive workflows where you want to mask observations and
//! compare fits, see [`Session`](crate::Session).
//!
//! # Example: full pipeline with the production hot path
//!
//! ```no_run
//! use empyrean::{Context, ODConfig};
//!
//! let ctx = Context::from_data_dir(None)?;
//! let obs = ctx.read_ades("apophis_2004_2021.psv")?;
//! let cfg = ODConfig::default(); // empyrean weights + EFCC2020 debias + auto-escalate
//!
//! // `determine` fits every object in the arc; `into_single` unwraps
//! // the one-object case and refuses (naming them) if there are more.
//! let fit = ctx.determine(&obs, None, &cfg)?.into_single()?;
//! println!(
//!     "converged={}, χ²_red={:.2}, fit_acceptable={}",
//!     fit.converged, fit.summary.reduced_chi2, fit.acceptability.fit_acceptable,
//! );
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! # Reading the acceptability verdict
//!
//! [`AcceptabilityReport::fit_acceptable`] is the AND of the
//! fit-quality gates (convergence, positive-definite covariance,
//! reduced χ², RMS, AT/CT residual isotropy).
//! [`AcceptabilityReport::extrapolation_acceptable`] is
//! `fit_acceptable` AND the four selection / coverage gates: the
//! fraction of observations the fit retained, the span the *selected*
//! observations still cover, whether the most-recent observations were
//! rejected, and fractional σₐ. Use the first to gate publication; the
//! second to gate forward propagation, ephemeris generation, or
//! impact-risk assessment, and read the individual axes to say *why*
//! a fit did not clear it. Tighten thresholds in
//! [`AcceptabilityThresholds`] for impact-monitoring orbits.
//!
//! # Batches
//!
//! [`Context::determine`] fits every object the observations group
//! into and returns a [`DetermineResults`] table; a failed object is an
//! entry carrying its reason, never a missing one. See that type for
//! iteration, by-object lookup, and the single-object convenience.

mod captured;
mod config;
pub(crate) use config::weighting_to_ffi;
mod debiasing;
mod delivery;
mod fit_path;
mod fit_record;
mod nuisance;
mod observation;
mod rejection;
mod result;
mod weighting;

pub use captured::{
    CandidateModel, CandidateNonConvergence, CandidateOutcome, CandidateRefusal, CaptureCheck,
    CaptureFound, CrAreaToMass, MagnitudeCheck, NonGravCandidate, NonGravSelection, RadialLaw,
    RadialTest,
};
pub use config::{
    AcceptabilityThresholds, AutoEscalationPolicy, BandConversion, BandConversions, IODConfig,
    ODConfig, PhotometryConfig, SeedPrior,
};
pub use debiasing::{DebiasingConfig, DebiasingResolution};
pub use delivery::{Delivery, PossibleDestruction};
pub use fit_path::{
    ArcTruncationEscalation, ArcTruncationOutcome, LadderMerge, LadderMergeKind,
    NonGravModelComparison, NonGravModelFamilyScore, NonGravModelSource, NonGravModelVerdict,
    ObservationFamily,
};
pub use fit_record::{
    GeodesicDecline, GeodesicDeclines, NonGravSignificance, NonGravSignificanceTest,
    NonGravUnscoredCause, NuisanceColumn, NuisanceColumnKind, NuisanceCovariance,
    NuisanceCovarianceRow, NuisanceUnit, OffsetConditioning, PriorOutcome, RejectionScheduleRun,
    TTMinusUT1Offset, TTMinusUT1OffsetRow, write_nuisance_covariance_csv,
    write_nuisance_covariance_json, write_nuisance_covariance_parquet,
    write_tt_minus_ut1_offsets_csv, write_tt_minus_ut1_offsets_json,
    write_tt_minus_ut1_offsets_parquet,
};
pub use nuisance::StationRADecConfig;
pub use observation::{Observation, Observations, RadarMeasurement, RadarObservation};
pub use rejection::{RejectionConfig, RejectionKind, RejectionSchedule};
pub use result::{
    AcceptabilityReport, AlternateOutcome, AlternateSolution, BandStat, CovarianceRepresentation,
    CovarianceTrust, DeliveredNoiseModel, DeliveredRejectionKind, DetermineEntry, DetermineFailure,
    DetermineFailureKind, DetermineResult, DetermineResults, EvaluateResult, FailureCategory,
    GateRecord, IodError, IodObservationFamily, IodSolver, IodValue, MAX_THRUST_SEGMENTS, ODError,
    ODWarning, ODWarningKind, ObservationResidual, OdErrorDetail, OriginPolicy, OutputEpoch,
    PhotometryModel, PhotometryResult, RadarResidual, RadarResidualKind, RejectionReason,
    ResidualSummary, SeedGateQuantity, SigmaSource, SolveFor, SolveForParams, SolvedCovariance,
    SolverStop, StallDelivery, StationBias, TrustGateEvent, TypeReading,
};
pub use result::{NotDebiased, NotDebiasedCount};
pub use weighting::{
    CovarianceInformation, NightlyScheme, NightlyScope, NightlyUsed, NoiseModel, SigmaPolicy,
    SigmaScope, WeightingConfig, WeightingLayer, WeightingPreset, WeightingTable, WeightingUsed,
};

use std::ffi::CString;

use crate::built_system::BuiltSystem;
use crate::context::Context;
use crate::error::{Error, Result};
use crate::orbit::Orbit;
use crate::propagate::ForceModelTier;

impl Context {
    /// Parse ADES PSV / MPC80 observations from a file path or from the
    /// content itself.
    ///
    /// A string with no newline that names an existing file is read from
    /// disk; anything else is parsed as content. No filename can contain
    /// a newline on POSIX or Windows, so inline multi-line PSV never
    /// reaches the filesystem. This matches the Python `read_ades`
    /// resolution rule exactly.
    pub fn read_ades(&self, path_or_content: &str) -> Result<Observations> {
        let _ = self; // reserved for future context-dependent parsing
        // The C ABI's `empyrean_read_ades` parses content, so a path has
        // to be resolved here. Without this the path string itself is
        // handed to the parser and fails as malformed astrometry.
        let owned;
        let input =
            if !path_or_content.contains('\n') && std::path::Path::new(path_or_content).is_file() {
                owned = std::fs::read_to_string(path_or_content).map_err(|e| {
                    Error::invalid_input(format!("failed to read {path_or_content}: {e}"))
                })?;
                owned.as_str()
            } else {
                path_or_content
            };
        let c_input =
            CString::new(input).map_err(|_| Error::invalid_input("input contains a NUL byte"))?;
        let mut ptr: *mut empyrean_sys::EmpyreanObservation = std::ptr::null_mut();
        let mut num: usize = 0;
        let mut radar_ptr: *mut empyrean_sys::EmpyreanRadarObservation = std::ptr::null_mut();
        let mut radar_num: usize = 0;
        let code = unsafe {
            empyrean_sys::empyrean_read_ades(
                c_input.as_ptr(),
                &mut ptr,
                &mut num,
                &mut radar_ptr,
                &mut radar_num,
            )
        };
        if code != 0 {
            let mut e = Error::capture(code);
            // A single line that is no existing file and does not read as
            // observations is, far more often than a one-line record, a path
            // that is not there: say so, with what the parse said.
            if !path_or_content.contains('\n') && !std::path::Path::new(path_or_content).is_file() {
                return Err(Error::invalid_input(format!(
                    "file not found: {path_or_content} (it is not an existing file, and read \
                     as ADES content it failed: {e})"
                )));
            }
            // The typed cause rides beside the message; a failure that is
            // not a refusal of the file (a null pointer, say) has none.
            e.ades = crate::error::AdesError::last().map(Box::new);
            return Err(e);
        }
        Ok(Observations::from_raw_parts(ptr, num, radar_ptr, radar_num))
    }

    /// Run the full orbit-determination pipeline (IOD → differential
    /// correction) over **every object** in `observations`.
    ///
    /// The observations are grouped by ADES object identifier (permID /
    /// provID / trkSub) and each group is fitted independently, so one
    /// call determines a whole batch. The returned
    /// [`DetermineResults`] holds one entry per object, in `object_id`
    /// order, each carrying either the fit or a typed failure: one
    /// object failing never removes the others.
    ///
    /// Fitting a single object is the one-entry case, not a separate
    /// call: use [`DetermineResults::into_single`] to unwrap it, which
    /// refuses (loudly) if the batch turned out to hold more than one.
    ///
    /// Pass `None` for `initial_orbits` to use the internal IOD, or pass
    /// seed orbits to skip IOD and start the differential correction
    /// from the provided states. Seeds that match no observation group
    /// are reported in [`DetermineResults::unmatched_orbit_ids`].
    ///
    /// # Errors
    ///
    /// Returns `Err` only for a batch-level failure: malformed input, or
    /// a configuration the engine rejected before fitting anything. A
    /// batch in which *every* object failed still returns `Ok`: the
    /// per-object failures are the diagnosis, and
    /// [`DetermineResults::all_failed`] reports that state.
    pub fn determine(
        &self,
        observations: &Observations,
        initial_orbits: Option<&[Orbit]>,
        config: &ODConfig,
    ) -> Result<DetermineResults> {
        let mut _orbit_keep: Vec<crate::orbit::OrbitFfiKeep> = Vec::new();
        let ffi_initial: Option<Vec<_>> = match initial_orbits {
            Some(orbs) => {
                _orbit_keep.reserve(orbs.len());
                let v: Vec<_> = orbs
                    .iter()
                    .map(|o| {
                        let (ffi, keep) = o.to_ffi_with_keep()?;
                        _orbit_keep.push(keep);
                        Ok(ffi)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(v)
            }
            None => None,
        };
        let (init_ptr, init_len) = match &ffi_initial {
            Some(v) => (v.as_ptr(), v.len()),
            None => (std::ptr::null(), 0),
        };
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut results = empyrean_sys::EmpyreanDetermineResults::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_determine(
                self.as_raw(),
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                init_ptr,
                init_len,
                &ffi_config,
                &mut results,
            )
        };
        // NONE_DELIVERED still populates (and hands us ownership of) the
        // table; every other nonzero code writes nothing.
        if code != 0 && code != empyrean_sys::EMPYREAN_DETERMINE_NONE_DELIVERED {
            return Err(Error::capture(code));
        }
        let batch = ffi_determine_results_to_rust(&results);
        unsafe { empyrean_sys::empyrean_determine_results_free(&mut results) };
        let mut batch = batch?;
        if let Some(seeds) = initial_orbits {
            for entry in batch.entries_mut() {
                let seed = seeds
                    .iter()
                    .find(|o| o.orbit_id.as_deref() == Some(entry.object_id.as_str()));
                if let (Some(seed), Ok(fit)) = (seed, entry.outcome.as_mut()) {
                    carry_seed_photometry(fit, seed);
                    carry_thrust_record(fit, seed);
                }
            }
        }
        Ok(batch)
    }

    /// Evaluate a candidate orbit against observations without fitting.
    pub fn evaluate(
        &self,
        orbit: &Orbit,
        observations: &Observations,
        config: &ODConfig,
    ) -> Result<EvaluateResult> {
        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut result = empyrean_sys::EmpyreanEvaluateResult::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_evaluate(
                self.as_raw(),
                &ffi_orbit,
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                &ffi_config,
                &mut result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        let residuals = unsafe {
            std::slice::from_raw_parts(result.observations, result.num_observations)
                .iter()
                .map(ObservationResidual::from_ffi)
                .collect()
        };
        let summary = ResidualSummary::from_ffi(&result.summary);
        let warnings = result::od_warnings_from_ffi(result.od_warnings, result.num_od_warnings);
        let not_debiased = result::not_debiased_counts_from_ffi(
            result.not_debiased_counts,
            result.num_not_debiased_counts,
        );
        unsafe { empyrean_sys::empyrean_evaluate_result_free(&mut result) };

        let residuals = residuals_in_observation_scale(residuals)?;
        Ok(EvaluateResult {
            residuals,
            summary,
            warnings: warnings?,
            not_debiased: not_debiased?,
        })
    }

    /// Refine an orbit with observations using a Bayesian prior.
    ///
    /// Requires the input orbit to carry a covariance matrix.
    pub fn refine(
        &self,
        orbit: &Orbit,
        observations: &Observations,
        config: &ODConfig,
    ) -> Result<DetermineResult> {
        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut result = empyrean_sys::EmpyreanODResult::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_refine(
                self.as_raw(),
                &ffi_orbit,
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                &ffi_config,
                &mut result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        let det = ffi_od_result_to_rust(&result);
        unsafe { empyrean_sys::empyrean_od_result_free(&mut result) };
        let mut det = det?;
        carry_seed_photometry(&mut det, orbit);
        carry_thrust_record(&mut det, orbit);
        Ok(det)
    }
}

/// Orbit determination through a pre-built force model.
///
/// The three verbs mirror [`Context::determine`] / [`Context::evaluate`]
/// / [`Context::refine`] argument for argument, with the context passed
/// explicitly because the handle, not the context, is the receiver. A
/// fit through a matching handle is bit-identical to the one-shot; the
/// handle only changes *when* the force model is assembled.
///
/// # Build the handle with [`BuiltSystem::new_for_od`]
///
/// A fit picks its own integration frame and encounter-timescale divisor,
/// and neither is ICRF-shaped: a handle from
/// [`Context::built_system`] with `Frame::ICRF`, which is what every
/// propagation example in this crate builds, is refused here with
/// [`BuiltSystemGuardError::KeyMismatchFrame`](crate::BuiltSystemGuardError::KeyMismatchFrame).
///
/// # The guard refuses; it does not degrade
///
/// A mismatched handle fails the call rather than quietly assembling a
/// per-solve force model. That is deliberate, and it differs from what
/// the engine does with a handle it injected for itself, where a mismatch
/// costs only speed. Here the caller asked to reuse a *specific* frozen
/// force model, and fitting under a different one while reporting success
/// is exactly the silent substitution this crate refuses to make.
/// Classify the axis with
/// [`Error::builtsystem_guard`](crate::Error::builtsystem_guard).
///
/// # `auto_force_model` is refused, not tolerated
///
/// [`ODConfig::auto_force_model`] lets the fit re-pick its own tier
/// part-way through, which no frozen handle can follow: the engine would
/// drop the handle mid-fit and reassemble per solve while the call still
/// returned `Ok`. All three verbs therefore fail with
/// [`BuiltSystemGuardError::ConfigMutatesKey`](crate::BuiltSystemGuardError::ConfigMutatesKey),
/// its own axis, because nothing about the handle is wrong, and a
/// message naming the field. Clear it and freeze the handle at the tier
/// you want, or drop the handle and use [`Context::determine`], which is
/// free to choose the tier.
impl BuiltSystem {
    /// Run the full orbit-determination pipeline over **every object** in
    /// `observations`, reusing this handle for every fit in the batch.
    ///
    /// Parallels [`Context::determine`]; see it for the batch semantics,
    /// the seeding rules, and what `Err` does and does not mean.
    pub fn determine(
        &self,
        ctx: &Context,
        observations: &Observations,
        initial_orbits: Option<&[Orbit]>,
        config: &ODConfig,
    ) -> Result<DetermineResults> {
        let mut _orbit_keep: Vec<crate::orbit::OrbitFfiKeep> = Vec::new();
        let ffi_initial: Option<Vec<_>> = match initial_orbits {
            Some(orbs) => {
                _orbit_keep.reserve(orbs.len());
                let v: Vec<_> = orbs
                    .iter()
                    .map(|o| {
                        let (ffi, keep) = o.to_ffi_with_keep()?;
                        _orbit_keep.push(keep);
                        Ok(ffi)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(v)
            }
            None => None,
        };
        let (init_ptr, init_len) = match &ffi_initial {
            Some(v) => (v.as_ptr(), v.len()),
            None => (std::ptr::null(), 0),
        };
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut results = empyrean_sys::EmpyreanDetermineResults::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_builtsystem_determine(
                self.as_raw(),
                ctx.as_raw(),
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                init_ptr,
                init_len,
                &ffi_config,
                &mut results,
            )
        };
        // NONE_DELIVERED still populates (and hands us ownership of) the
        // table; every other nonzero code writes nothing.
        if code != 0 && code != empyrean_sys::EMPYREAN_DETERMINE_NONE_DELIVERED {
            return Err(Error::capture(code));
        }
        let batch = ffi_determine_results_to_rust(&results);
        unsafe { empyrean_sys::empyrean_determine_results_free(&mut results) };
        let mut batch = batch?;
        if let Some(seeds) = initial_orbits {
            for entry in batch.entries_mut() {
                let seed = seeds
                    .iter()
                    .find(|o| o.orbit_id.as_deref() == Some(entry.object_id.as_str()));
                if let (Some(seed), Ok(fit)) = (seed, entry.outcome.as_mut()) {
                    carry_seed_photometry(fit, seed);
                    carry_thrust_record(fit, seed);
                }
            }
        }
        Ok(batch)
    }

    /// Evaluate a candidate orbit against observations without fitting,
    /// reusing this handle. Parallels [`Context::evaluate`].
    pub fn evaluate(
        &self,
        ctx: &Context,
        orbit: &Orbit,
        observations: &Observations,
        config: &ODConfig,
    ) -> Result<EvaluateResult> {
        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut result = empyrean_sys::EmpyreanEvaluateResult::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_builtsystem_evaluate(
                self.as_raw(),
                ctx.as_raw(),
                &ffi_orbit,
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                &ffi_config,
                &mut result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        let residuals = unsafe {
            std::slice::from_raw_parts(result.observations, result.num_observations)
                .iter()
                .map(ObservationResidual::from_ffi)
                .collect()
        };
        let summary = ResidualSummary::from_ffi(&result.summary);
        let warnings = result::od_warnings_from_ffi(result.od_warnings, result.num_od_warnings);
        let not_debiased = result::not_debiased_counts_from_ffi(
            result.not_debiased_counts,
            result.num_not_debiased_counts,
        );
        unsafe { empyrean_sys::empyrean_evaluate_result_free(&mut result) };

        let residuals = residuals_in_observation_scale(residuals)?;
        Ok(EvaluateResult {
            residuals,
            summary,
            warnings: warnings?,
            not_debiased: not_debiased?,
        })
    }

    /// Refine an orbit with observations using a Bayesian prior, reusing
    /// this handle. Parallels [`Context::refine`], and is the loop this
    /// whole surface exists for: assemble once, refine many.
    pub fn refine(
        &self,
        ctx: &Context,
        orbit: &Orbit,
        observations: &Observations,
        config: &ODConfig,
    ) -> Result<DetermineResult> {
        let (ffi_orbit, _orbit_keep) = orbit.to_ffi_with_keep()?;
        let (obs_ptr, obs_len) = observations.as_ffi_slice();
        let (radar_ptr, radar_len) = observations.as_radar_ffi_slice();

        let mut result = empyrean_sys::EmpyreanODResult::default();
        let (ffi_config, _perturbers_keep) = config.to_ffi_with()?;
        let code = unsafe {
            empyrean_sys::empyrean_builtsystem_refine(
                self.as_raw(),
                ctx.as_raw(),
                &ffi_orbit,
                obs_ptr,
                obs_len,
                radar_ptr,
                radar_len,
                &ffi_config,
                &mut result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        let det = ffi_od_result_to_rust(&result);
        unsafe { empyrean_sys::empyrean_od_result_free(&mut result) };
        let mut det = det?;
        carry_seed_photometry(&mut det, orbit);
        carry_thrust_record(&mut det, orbit);
        Ok(det)
    }
}

/// Marshal the C-ABI batch table into the owned Rust one.
///
/// Reads every slot, delivered and failed, so no object is dropped on
/// the way across.
fn ffi_determine_results_to_rust(
    results: &empyrean_sys::EmpyreanDetermineResults,
) -> Result<DetermineResults> {
    let slots: &[empyrean_sys::EmpyreanODObjectResult] =
        if results.objects.is_null() || results.num_objects == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(results.objects, results.num_objects) }
        };

    let mut entries = Vec::with_capacity(slots.len());
    for slot in slots {
        let object_id = ffi_string(slot.object_id);
        let outcome = if slot.delivered != 0 {
            let mut fit = ffi_od_result_to_rust(&slot.result)?;
            fit.alternate_solutions = Some(ffi_alternates_to_rust(slot)?);
            Ok(fit)
        } else {
            Err(DetermineFailure {
                object_id: object_id.clone(),
                message: ffi_string(slot.error),
                kind: DetermineFailureKind::from_code(slot.error_code),
                od_error: (slot.od_error_code != empyrean_sys::EMPYREAN_OD_ERROR_NONE as i32)
                    .then(|| ODError::from_code(slot.od_error_code)),
                iod_error: IodError::from_ffi(&slot.iod_error, &ffi_string(slot.error)),
                category: FailureCategory::from_ffi(&slot.od_detail),
                od_detail: OdErrorDetail::from_ffi(&slot.od_detail),
            })
        };
        entries.push(DetermineEntry { object_id, outcome });
    }

    let unmatched = if results.unmatched_orbit_ids.is_null() || results.num_unmatched_orbit_ids == 0
    {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(results.unmatched_orbit_ids, results.num_unmatched_orbit_ids)
        }
        .iter()
        .map(|p| ffi_string(*p))
        .collect()
    };

    Ok(DetermineResults::new(entries, unmatched))
}

/// Marshal one slot's alternate solutions, each with its fit when delivered.
fn ffi_alternates_to_rust(
    slot: &empyrean_sys::EmpyreanODObjectResult,
) -> Result<Vec<AlternateSolution>> {
    use empyrean_sys as sys;
    if slot.alternate_solutions.is_null() || slot.num_alternate_solutions == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(slot.alternate_solutions, slot.num_alternate_solutions) }
        .iter()
        .map(|a| {
            let outcome = match a.outcome as u32 {
                sys::EMPYREAN_ALTERNATE_OUTCOME_DELIVERED => AlternateOutcome::Delivered {
                    fit: Box::new(ffi_od_result_to_rust(&a.result)?),
                    delta_chi2: a.delta_chi2,
                },
                sys::EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION => AlternateOutcome::SameSolution {
                    distance2: a.distance2,
                },
                sys::EMPYREAN_ALTERNATE_OUTCOME_REFUSED => AlternateOutcome::Refused {
                    message: ffi_string(a.error),
                    error: (a.od_error_code != sys::EMPYREAN_OD_ERROR_NONE as i32)
                        .then(|| ODError::from_code(a.od_error_code)),
                },
                sys::EMPYREAN_ALTERNATE_OUTCOME_UNRECOGNIZED => AlternateOutcome::Unrecognized,
                other => {
                    return Err(Error::invalid_input(format!(
                        "C ABI returned unknown alternate-solution outcome code: {other}"
                    )));
                }
            };
            let candidate = usize::try_from(a.candidate).map_err(|_| {
                Error::invalid_input("C ABI returned an out-of-range candidate index")
            })?;
            Ok(AlternateSolution { candidate, outcome })
        })
        .collect()
}

/// An owned `String` from a C-ABI string pointer; empty for null.
fn ffi_string(p: *mut std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Internal converter shared with [`crate::session`].
pub(crate) fn ffi_od_result_to_rust_pub(
    result: &empyrean_sys::EmpyreanODResult,
) -> crate::error::Result<DetermineResult> {
    ffi_od_result_to_rust(result)
}

fn ffi_od_result_to_rust(
    result: &empyrean_sys::EmpyreanODResult,
) -> crate::error::Result<DetermineResult> {
    let orbit = ffi_od_result_orbit(result)?;
    let posterior = ffi_od_result_posterior(result)?;
    let delivery = Delivery::from_ffi(result, crate::TimeScale::UTC)?;
    let residuals = unsafe {
        std::slice::from_raw_parts(result.observations, result.num_observations)
            .iter()
            .map(ObservationResidual::from_ffi)
            .collect()
    };
    let residuals = residuals_in_observation_scale(residuals)?;
    let summary = ResidualSummary::from_ffi(&result.summary);
    let acceptability = AcceptabilityReport::from_ffi(&result.acceptability);
    let force_model_used = match result.force_model_used {
        0 => ForceModelTier::Approximate,
        1 => ForceModelTier::Basic,
        2 => ForceModelTier::Standard,
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned unknown force-model tier code: {other}"
            )));
        }
    };
    let station_biases: Vec<StationBias> =
        if result.station_biases.is_null() || result.num_station_biases == 0 {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(result.station_biases, result.num_station_biases)
                    .iter()
                    .map(StationBias::from_ffi)
                    .collect()
            }
        };
    let solved_covariance = (result.has_solved_covariance != 0)
        .then(|| SolvedCovariance::from_ffi(&result.solved_covariance));
    // Both per-segment arrays are DECLARED-indexed and NaN-filled at a
    // segment the fit did not solve, so `None` is read off the NaN
    // rather than inferred from a count. Pairing a solved-order Δv with
    // a declared-order covariance would attribute a burn's correction to
    // another burn's uncertainty.
    let n_declared = result.n_thrust_segments as usize;
    let thrust_delta_m_per_s: Vec<Option<[f64; 3]>> = result.thrust_delta_m_per_s[..n_declared]
        .iter()
        .map(|dv| dv.iter().all(|v| v.is_finite()).then_some(*dv))
        .collect();
    let thrust_correction_covariances: Vec<Option<[[f64; 3]; 3]>> = result
        .thrust_correction_covariances[..n_declared]
        .iter()
        .map(|m| m.iter().flatten().all(|v| v.is_finite()).then_some(*m))
        .collect();
    // dv_frame is only meaningful when a thrust segment was solved: a fit that
    // only considered its burns (or held them) states none, and the record's
    // own frame, the caller's, is the one the corrections are in.
    let any_solved = thrust_delta_m_per_s.iter().any(Option::is_some);
    let dv_frame = if n_declared > 0 {
        match crate::thrust::thrust_frame_from_code(result.dv_frame)? {
            Some(f) => Some(f),
            None if any_solved => {
                return Err(Error::invalid_input(
                    "C ABI returned a solved thrust burn with no frame stated (dv_frame unset)",
                ));
            }
            None => None,
        }
    } else {
        None
    };
    let dispositions = SolveFor::from_ffi(&result.dispositions)?;
    let warnings: Vec<String> = if result.warnings.is_null() || result.num_warnings == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(result.warnings, result.num_warnings) }
            .iter()
            .filter(|p| !p.is_null())
            .map(|p| {
                unsafe { std::ffi::CStr::from_ptr(*p) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    };
    let od_warnings: Vec<ODWarning> = if result.od_warnings.is_null() || result.num_od_warnings == 0
    {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(result.od_warnings, result.num_od_warnings) }
            .iter()
            .map(ODWarning::from_ffi)
            .collect::<crate::error::Result<_>>()?
    };
    if od_warnings.len() != warnings.len() {
        return Err(Error::invalid_input(
            "C ABI returned different numbers of warning strings and typed warnings",
        ));
    }
    let fit_record = fit_record::FitRecord::from_ffi(result)?;
    let fit_path = fit_path::FitPath::from_ffi(result)?;
    let alternate_law_fit = (!result.alternate_law_fit.is_null())
        .then(|| ffi_od_result_to_rust(unsafe { &*result.alternate_law_fit }).map(Box::new))
        .transpose()?;
    let photometry =
        (result.has_photometry != 0).then(|| PhotometryResult::from_ffi(&result.photometry));
    // The trust event is part of the OD result, so its epoch comes back in
    // the observations' scale (UTC), like the residuals and the orbit epoch.
    let covariance_trust = CovarianceTrust::from_ffi(result)
        .map(|ct| ct.into_scale(crate::TimeScale::UTC))
        .transpose()?;
    Ok(DetermineResult {
        orbit,
        posterior,
        posterior_cartesian: [
            result.posterior.x,
            result.posterior.y,
            result.posterior.z,
            result.posterior.vx,
            result.posterior.vy,
            result.posterior.vz,
        ],
        posterior_covariance: result.posterior.covariance,
        fit_epoch: crate::Epoch::from_mjd_tdb(result.fit_epoch_mjd_tdb)
            .to_scale(crate::TimeScale::UTC)?,
        delivery,
        covariance_mean_offset: (result.has_covariance_mean_offset != 0)
            .then_some(result.covariance_mean_offset),
        residuals,
        summary,
        iterations: result.iterations,
        update_norm: result.update_norm,
        converged: result.converged != 0,
        cartesian: [
            result.orbit.x,
            result.orbit.y,
            result.orbit.z,
            result.orbit.vx,
            result.orbit.vy,
            result.orbit.vz,
        ],
        covariance: result.covariance,
        covariance_representation: CovarianceRepresentation::from_int(
            result.covariance_representation,
        ),
        covariance_9x9: (result.has_covariance_9x9 != 0).then_some(result.covariance_9x9),
        non_grav_delta: (result.has_non_grav_delta != 0).then_some(result.non_grav_delta),
        rejection_passes: result.rejection_passes,
        rejection_kind: result::rejection_kind_from_ffi(result.rejection_kind),
        rejection_enabled: result.rejection_enabled != 0,
        weighting_used: WeightingUsed::from_ffi(result)?,
        num_oppositions_fit: result.num_oppositions_fit,
        force_model_used,
        // Reconstruct the solved axes: an Explicit fit's exact set is
        // recovered from the covariance slot tags, not the coarse code.
        solve_for_used: SolveForParams::from_result(
            result.solve_for_used,
            solved_covariance.as_ref(),
        ),
        acceptability,
        station_biases,
        solved_covariance,
        dt_delta: (result.has_dt_delta != 0).then_some(result.dt_delta),
        amrat_delta: (result.has_amrat_delta != 0).then_some(result.amrat_delta),
        thrust_delta_m_per_s,
        dv_frame,
        photometry,
        covariance_trust,
        thrust_correction_covariances,
        dispositions,
        warnings,
        // NaN is the C ABI's absent marker for these two, exactly NaN,
        // so the reconstruction is `!is_nan()`, the marshal's inverse.
        // (`is_finite()` would silently fold a ±∞ reading into "not
        // reported", which is a real value disappearing.)
        termination: SolverStop::from_int(result.termination),
        gn_step_qnorm: (!result.gn_step_qnorm.is_nan()).then_some(result.gn_step_qnorm),
        mu_final: (!result.mu_final.is_nan()).then_some(result.mu_final),
        accepted_steps: result.accepted_steps,
        final_solve_iterations: (result.final_solve_iterations >= 0)
            .then_some(result.final_solve_iterations as usize),
        stall_delivery: StallDelivery::from_ffi(result),
        resolved_method: crate::CovarianceKind::from_u8(result.resolved_method)?,
        od_warnings,
        orbit_dv_corrections: result.orbit_dv_corrections[..result
            .n_orbit_dv_corrections
            .min(result.orbit_dv_corrections.len())]
            .to_vec(),
        not_debiased: result::not_debiased_counts_from_ffi(
            result.not_debiased_counts,
            result.num_not_debiased_counts,
        )?,
        alternate_solutions: None,
        non_grav_significance: fit_record.non_grav_significance,
        geodesic_declines: fit_record.geodesic_declines,
        rejection_schedule: fit_record.rejection_schedule,
        prior_outcome: fit_record.prior_outcome,
        nuisance_covariance: fit_record.nuisance_covariance,
        tt_minus_ut1_offsets: fit_record.tt_minus_ut1_offsets,
        non_grav_selection: fit_record.non_grav_selection,
        cr_area_to_mass: fit_record.cr_area_to_mass,
        non_grav_model_source: fit_path.non_grav_model_source,
        non_grav_model_comparison: fit_path.non_grav_model_comparison,
        gn_rescues: fit_path.gn_rescues,
        ladder_merges: fit_path.ladder_merges,
        truncation_escalation: fit_path.truncation_escalation,
        alternate_law_fit,
    })
}

/// Build the re-feedable fitted [`Orbit`] from a C-ABI OD result: the
/// Cartesian state + covariance from `result.orbit`, plus the **absolute**
/// non-gravitational model from `result.non_grav` (when present). This orbit
/// is what `evaluate` / `refine` / `propagate` /
/// `compute_impact_probabilities` accept directly, no reconstruction, no
/// silently-dropped force model.
/// Re-express residual epochs in the observations' scale.
///
/// Engine residual epochs cross the FFI as MJD TDB; ADES observations are
/// UTC by definition, so an OD result follows that input-table scale: the
/// residual epochs and the fitted orbit epoch alike (parity with the Python
/// OD result). These are requested observation instants, converted once.
fn residuals_in_observation_scale(
    residuals: Vec<ObservationResidual>,
) -> crate::error::Result<Vec<ObservationResidual>> {
    residuals
        .into_iter()
        .map(|mut r| {
            r.epoch = r.epoch.to_scale(crate::TimeScale::UTC)?;
            Ok(r)
        })
        .collect()
}

/// Carry the seed's photometry onto the fitted orbit and its posterior, unless
/// the fit solved photometry of its own. The result of the fit has no
/// photometry slot, so without this the fitted orbit would predict no
/// magnitude, with nothing to say why.
fn carry_seed_photometry(fit: &mut DetermineResult, seed: &Orbit) {
    if fit.photometry.is_some() {
        return;
    }
    for orbit in [&mut fit.orbit, &mut fit.posterior] {
        orbit.phot_system = seed.phot_system;
        orbit.h_mag = seed.h_mag;
        orbit.slope1 = seed.slope1;
        orbit.slope2 = seed.slope2;
        orbit.phot_covariance = seed.phot_covariance;
    }
}

/// Put the burns the fit returns on the orbits it returns. The arcs are the
/// seed's (a fit never changes them); the corrections are the returned record's
/// own, stated in the frame the fit names. A seed with no thrust record has no
/// burns to return, and the fit's orbit carries none.
fn carry_thrust_record(fit: &mut DetermineResult, seed: &Orbit) {
    // The frame the fit names is the solved corrections'; a fit that solved no
    // burn names none, and the record keeps the caller's own.
    let Some(tp) = seed.thrust.as_ref() else {
        return;
    };
    let Some(frame) = fit.dv_frame.or(tp.dv_frame) else {
        return;
    };
    if fit.orbit_dv_corrections.len() != tp.arcs.len() {
        return;
    }
    let mut record = tp.clone();
    record.dv_corrections = fit.orbit_dv_corrections.clone();
    record.dv_frame = Some(frame);
    fit.orbit.thrust = Some(record.clone());
    fit.posterior.thrust = Some(record);
}

fn ffi_od_result_orbit(result: &empyrean_sys::EmpyreanODResult) -> crate::error::Result<Orbit> {
    ffi_orbit_from_state(result, &result.orbit, result.orbit_elements)
}

/// The orbit the fit was solved as, at its own epoch: the posterior record
/// beside the delivered orbit, read the same way.
fn ffi_od_result_posterior(result: &empyrean_sys::EmpyreanODResult) -> crate::error::Result<Orbit> {
    ffi_orbit_from_state(result, &result.posterior, result.posterior_elements)
}

fn ffi_orbit_from_state(
    result: &empyrean_sys::EmpyreanODResult,
    s: &empyrean_sys::EmpyreanPropagatedState,
    elements: [f64; 6],
) -> crate::error::Result<Orbit> {
    use crate::coordinate::Origin;
    let origin = Origin::from_naif_id(s.origin).ok_or_else(|| {
        Error::invalid_input(format!(
            "C ABI returned unknown NAIF id for origin: {}",
            s.origin
        ))
    })?;
    let frame = crate::coordinate::int_to_frame(s.frame)?;
    // The fitted orbit in the representation the config asked for, in the
    // frame it asked for, angles in degrees: the engine's own transform made
    // the elements and the covariance together, so the two describe one
    // basis. The Cartesian state is on the result beside it
    // ([`DetermineResult::cartesian`]).
    let epoch = crate::Epoch::from_mjd_tdb(s.epoch_mjd_tdb).to_scale(crate::TimeScale::UTC)?;
    let mut state = match result.orbit_representation {
        r if r == empyrean_sys::EMPYREAN_REPRESENTATION_CARTESIAN as i32 => {
            crate::CoordinateState::cartesian(epoch, elements, frame, origin)
        }
        r if r == empyrean_sys::EMPYREAN_REPRESENTATION_KEPLERIAN as i32 => {
            crate::CoordinateState::keplerian(epoch, elements, frame, origin)
        }
        r if r == empyrean_sys::EMPYREAN_REPRESENTATION_COMETARY as i32 => {
            crate::CoordinateState::cometary(epoch, elements, frame, origin)
        }
        other => {
            return Err(Error::invalid_input(format!(
                "this fit was delivered in representation {other}, which an orbit cannot \
                 carry (Cartesian, Keplerian and Cometary are the representations a fit is \
                 delivered in)"
            )));
        }
    };
    if s.has_covariance != 0 {
        state = state.with_covariance(s.covariance);
    }
    let mut orbit = Orbit::new(state);
    if result.has_non_grav != 0 {
        let ng = &result.non_grav;
        orbit = orbit.with_nongrav(ng.a1, ng.a2, ng.a3);
        // Any non-zero exponent selects the explicit Marsden-Sekanina g(r).
        // The inverse-square law is stated by its own constants, never left
        // as "no constants": a re-fed orbit whose joint solved A1, A2 or A3
        // from zero states its model, and the engine refuses one that does not.
        if ng.ng_alpha != 0.0
            || ng.ng_r0 != 0.0
            || ng.ng_m != 0.0
            || ng.ng_n != 0.0
            || ng.ng_k != 0.0
        {
            orbit = orbit.with_g_function(ng.ng_alpha, ng.ng_r0, ng.ng_m, ng.ng_n, ng.ng_k);
        } else {
            orbit = orbit.with_g_function(1.0, 1.0, 2.0, 0.0, 0.0);
        }
        if ng.has_dt != 0 {
            orbit = orbit.with_non_grav_dt(Some(ng.non_grav_dt));
        }
    }
    // Carry the fitted/absolute SRP slot so a solved AMRAT orbit re-feeds into
    // propagate / refine without silently dropping its SRP force.
    if result.has_srp != 0 {
        let srp = &result.srp;
        orbit = orbit.with_srp(srp.amrat, srp.cr);
    }
    // The whole fitted posterior rides one packed joint: the state block, the
    // Marsden / DT / AMRAT / thrust diagonal blocks, and every cross term. A
    // re-feed reads one field, so the returned orbit carries the full
    // \\((6+P)\\)-wide matrix the fit made, never a tighter block-diagonal
    // claim. A width-0 joint reads back as `None`.
    orbit.covariance = unsafe { crate::PackedJoint::from_ffi(&s.orbit_cov) }?;
    Ok(orbit)
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod typed_ffi_tests {
    use super::*;
    use empyrean_sys as sys;
    use std::ffi::CString;

    fn blank_warning(code: u32) -> sys::EmpyreanODWarning {
        let mut w = sys::EmpyreanODWarning::default();
        w.code = code as i32;
        w.seed_gate_quantity = sys::EMPYREAN_SEED_GATE_QUANTITY_NOT_APPLICABLE;
        w.index = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        w.count = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        w.other_count = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        w.fractional_sigma = f64::NAN;
        w.threshold = f64::NAN;
        w.statistic = f64::NAN;
        w.bound = f64::NAN;
        // Every warning carries the engine's name for it.
        w.name = c"EngineName".as_ptr() as *mut _;
        w
    }

    /// Every warning code arrives as its own kind with its numbers. A code
    /// this release does not know is refused by name, not read as any kind.
    /// Mutations that must fail it: map a code to another variant; read an
    /// absent count as zero.
    #[test]
    fn every_warning_code_reads_back_as_its_kind() {
        let msg = CString::new("message").unwrap();
        let id = CString::new("o").unwrap();
        let text = CString::new("t").unwrap();
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_MASKED_SLOT_CROSS_DROPPED);
        w.message = msg.as_ptr() as *mut _;
        w.orbit_id = id.as_ptr() as *mut _;
        w.index = 7;
        w.count = 3;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::MaskedSlotCrossDropped {
                orbit_id: "o".into(),
                slot: 7,
                n_terms: 3
            }
        );

        // A required count left absent is a defect of the producer, named.
        w.count = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        assert!(ODWarning::from_ffi(&w).is_err());

        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED);
        w.message = msg.as_ptr() as *mut _;
        w.count = 4;
        w.other_count = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RejectionCapReached {
                removed: 4,
                still_over_gate: 2
            }
        );

        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_ENGINE_WARNING);
        w.message = msg.as_ptr() as *mut _;
        w.stage = text.as_ptr() as *mut _;
        w.kind = text.as_ptr() as *mut _;
        w.detail = text.as_ptr() as *mut _;
        // No orbit named: `None`, not an empty id.
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::EngineWarning {
                stage: "t".into(),
                kind: "t".into(),
                orbit_id: None,
                detail: "t".into()
            }
        );

        // The arc block: its span, its rows and nights, each cause with its
        // rows; a removed row with no rejection decision reads as `None`.
        let reasons = [
            sys::EmpyreanDiscardReason {
                rejection: 1,
                count: 9,
            },
            sys::EmpyreanDiscardReason {
                rejection: sys::EMPYREAN_DISCARD_REASON_NO_DECISION,
                count: 5,
            },
        ];
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_ARC_BLOCK_DISCARDED);
        w.message = msg.as_ptr() as *mut _;
        w.from_mjd_tdb = 60000.5;
        w.to_mjd_tdb = 60100.25;
        w.count = 14;
        w.other_count = 5;
        w.reasons = reasons.as_ptr() as *mut _;
        w.num_reasons = reasons.len();
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::ArcBlockDiscarded {
                from_mjd_tdb: 60000.5,
                to_mjd_tdb: 60100.25,
                rows: 14,
                nights: 5,
                reasons: vec![(Some(RejectionReason::ChiSquared), 9), (None, 5)],
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_CAPTURE_CHECK_FAILED);
        w.message = msg.as_ptr() as *mut _;
        w.kind = text.as_ptr() as *mut _;
        assert!(
            ODWarning::from_ffi(&w).is_err(),
            "a failure without its text is refused"
        );
        w.detail = text.as_ptr() as *mut _;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::CaptureCheckFailed {
                kind: "t".into(),
                detail: "t".into()
            }
        );

        for (code, name) in [
            (
                sys::EMPYREAN_OD_WARNING_OUTPUT_EPOCH_AUTO_RESOLVED_AS_MID_ARC,
                0,
            ),
            (sys::EMPYREAN_OD_WARNING_COVARIANCE_TRUST_NOT_JUDGED, 1),
        ] {
            let mut w = blank_warning(code);
            w.message = msg.as_ptr() as *mut _;
            let orbit = std::ffi::CString::new("o").unwrap();
            w.orbit_id = orbit.as_ptr() as *mut _;
            assert!(
                ODWarning::from_ffi(&w).is_err(),
                "a warning without its detail is refused"
            );
            w.detail = text.as_ptr() as *mut _;
            let kind = ODWarning::from_ffi(&w).unwrap().kind;
            let want = if name == 0 {
                ODWarningKind::OutputEpochAutoResolvedAsMidArc {
                    orbit_id: "o".into(),
                    detail: "t".into(),
                }
            } else {
                ODWarningKind::CovarianceTrustNotJudged {
                    orbit_id: "o".into(),
                    detail: "t".into(),
                }
            };
            assert_eq!(kind, want);
        }

        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED);
        w.message = msg.as_ptr() as *mut _;
        w.seed_gate_quantity = sys::EMPYREAN_SEED_GATE_QUANTITY_NONE as i32;
        w.threshold = 0.5;
        w.count = 3;
        w.other_count = 9;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::SeedGateSoftened {
                quantity: None,
                fractional_sigma: None,
                threshold: 0.5,
                window_rows: 3,
                arc_rows: 9
            }
        );
        w.seed_gate_quantity = sys::EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE as i32;
        w.fractional_sigma = 0.75;
        match ODWarning::from_ffi(&w).unwrap().kind {
            ODWarningKind::SeedGateSoftened {
                quantity: Some(SeedGateQuantity::PerihelionDistance),
                fractional_sigma: Some(f),
                ..
            } => assert_eq!(f, 0.75),
            other => panic!("{other:?}"),
        }

        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS);
        w.message = msg.as_ptr() as *mut _;
        w.count = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::MultipleSolutions { count: 2 }
        );

        // The six radar warnings read back with their rows and numbers.
        let r1 = CString::new("r1").unwrap();
        let r2 = CString::new("r2").unwrap();
        let mut rows = [r1.as_ptr() as *mut std::ffi::c_char, r2.as_ptr() as *mut _];
        let mut others = [r2.as_ptr() as *mut std::ffi::c_char];
        let mut rho = [1.0_f64, 0.97];
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_RADAR_ROW_UNTESTABLE);
        w.message = msg.as_ptr() as *mut _;
        assert!(ODWarning::from_ffi(&w).is_err(), "no row id is refused");
        w.detail = r1.as_ptr() as *mut _;
        w.statistic = 0.999;
        w.bound = f64::INFINITY;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarRowUntestable {
                row: "r1".into(),
                leverage: 0.999,
                minimal_detectable_bias: f64::INFINITY
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_RADAR_MISFIT_NOT_REMOVED);
        w.message = msg.as_ptr() as *mut _;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 2;
        w.statistic = 11.5;
        w.count = 2;
        w.other_count = 3;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarMisfitNotRemoved {
                rows: vec!["r1".into(), "r2".into()],
                worst_q: 11.5,
                strikes: 3,
                tracks: 2
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_RADAR_ROWS_INSEPARABLE);
        w.message = msg.as_ptr() as *mut _;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 2;
        w.values = rho.as_mut_ptr();
        w.num_values = 1;
        w.count = 1;
        assert!(
            ODWarning::from_ffi(&w).is_err(),
            "a correlation per row is required"
        );
        w.num_values = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarRowsInseparable {
                rows: vec!["r1".into(), "r2".into()],
                rho: vec![1.0, 0.97],
                tracks: 1
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_EVERY_RADAR_ROW_REMOVED);
        w.message = msg.as_ptr() as *mut _;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::EveryRadarRowRemoved {
                rows: vec!["r1".into(), "r2".into()]
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_RADAR_BLUNDERS_AMBIGUOUS);
        w.message = msg.as_ptr() as *mut _;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 1;
        w.other_row_ids = others.as_mut_ptr();
        w.num_other_row_ids = 1;
        w.count = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarBlundersAmbiguous {
                removed: vec!["r1".into()],
                coupled: vec!["r2".into()],
                tracks: 2
            }
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE);
        w.message = msg.as_ptr() as *mut _;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 2;
        w.count = 2;
        w.statistic = 21.0;
        w.bound = 9.2;
        w.other_count = 1;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarRemovalsCouldBeMissingForce {
                rows: vec!["r1".into(), "r2".into()],
                tracks: 2,
                chi2_every_row_in: 21.0,
                bar_every_row_in: 9.2,
                refine: true
            }
        );
        w.other_count = 0;
        assert!(matches!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::RadarRemovalsCouldBeMissingForce { refine: false, .. }
        ));
        w.other_count = 2;
        assert!(ODWarning::from_ffi(&w).is_err(), "a refine flag is 0 or 1");
        w.other_count = u64::MAX;
        assert!(
            ODWarning::from_ffi(&w).is_err(),
            "the refine flag is required"
        );
        let mut w = blank_warning(sys::EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED);
        let orbit = std::ffi::CString::new("o1").unwrap();
        w.message = msg.as_ptr() as *mut _;
        w.orbit_id = orbit.as_ptr() as *mut _;
        w.index = 3;
        w.row_ids = rows.as_mut_ptr();
        w.num_row_ids = 2;
        assert_eq!(
            ODWarning::from_ffi(&w).unwrap().kind,
            ODWarningKind::PriorUsedUntested {
                orbit_id: "o1".into(),
                group_index: 3,
                axes_without_prior: vec!["r1".into(), "r2".into()]
            }
        );
        // The engine's name rides every warning, and a warning without it is
        // refused.
        assert_eq!(ODWarning::from_ffi(&w).unwrap().name, "EngineName");
        w.name = std::ptr::null_mut();
        assert!(ODWarning::from_ffi(&w).is_err());

        let mut w = blank_warning(99);
        w.message = msg.as_ptr() as *mut _;
        let err = ODWarning::from_ffi(&w).unwrap_err().to_string();
        assert!(err.contains("unknown warning code: 99"), "{err}");
        // A warning without its message is refused.
        let w = blank_warning(sys::EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS);
        assert!(ODWarning::from_ffi(&w).is_err());
    }

    /// The refused, same-solution and unrecognized alternates read back with
    /// their own fields; an outcome code outside the table is refused.
    #[test]
    fn alternate_outcomes_read_back() {
        let err = CString::new("the cold start was refused").unwrap();
        let mut recs = vec![
            sys::EmpyreanAlternateSolution::default(),
            sys::EmpyreanAlternateSolution::default(),
            sys::EmpyreanAlternateSolution::default(),
        ];
        recs[0].candidate = 2;
        recs[0].outcome = sys::EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION as i32;
        recs[0].distance2 = 3.0e-5;
        recs[1].candidate = 5;
        recs[1].outcome = sys::EMPYREAN_ALTERNATE_OUTCOME_REFUSED as i32;
        recs[1].error = err.as_ptr() as *mut _;
        recs[1].od_error_code = sys::EMPYREAN_OD_ERROR_NOT_CARTESIAN as i32;
        recs[2].candidate = 6;
        recs[2].outcome = sys::EMPYREAN_ALTERNATE_OUTCOME_UNRECOGNIZED as i32;
        let mut slot = sys::EmpyreanODObjectResult::default();
        slot.alternate_solutions = recs.as_mut_ptr();
        slot.num_alternate_solutions = recs.len();
        let got = ffi_alternates_to_rust(&slot).unwrap();
        assert_eq!(
            got,
            vec![
                AlternateSolution {
                    candidate: 2,
                    outcome: AlternateOutcome::SameSolution { distance2: 3.0e-5 }
                },
                AlternateSolution {
                    candidate: 5,
                    outcome: AlternateOutcome::Refused {
                        message: "the cold start was refused".into(),
                        error: Some(ODError::NotCartesian)
                    }
                },
                AlternateSolution {
                    candidate: 6,
                    outcome: AlternateOutcome::Unrecognized
                },
            ]
        );
        recs[2].outcome = 42;
        assert!(ffi_alternates_to_rust(&slot).is_err());
        // No alternates: an empty list, which the caller wraps in `Some`.
        let none = sys::EmpyreanODObjectResult::default();
        assert!(ffi_alternates_to_rust(&none).unwrap().is_empty());
    }
}
