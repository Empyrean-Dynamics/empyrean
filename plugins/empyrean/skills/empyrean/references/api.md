<!-- generated from empyrean-py/docs/api.md by agentdocs.py; do not edit -->

## Pipeline entry points
`propagate(orbits, epochs, config=…, *, force_model=…, uncertainty_method=…, num_threads=…, events=…, tagged_covariance=…, thrust_arcs=…)`
`generate_ephemeris(orbits, observers, config=…, *, force_model=…, uncertainty_method=…)`
`determine(observations, initial_orbits=…, *, radar=…, config=…, thrust_arcs=…)`
`evaluate(orbit, observations, *, radar=…, config=…, thrust_arcs=…)`
`refine(orbit, observations, *, radar=…, config=…, thrust_arcs=…)`
`transform_coordinates(coordinates, target, frame=…, origin=…)`
`transform_orbits(orbits, target, frame=…, origin=…)`
`get_states(target, center, epochs, frame=…)`
`get_observer_states(obs_codes, epochs, frame=…, origin=…)`
`compute_impact_probabilities(orbits, end_epoch, methods, body_filter=…)`
`compute_b_planes(orbits, end_epoch, methods, body_filter=…)`

## I/O helpers
`query_sbdb(names, cache_dir=…)`
`query_horizons(names, observer, epochs, cache_dir=…)`
`query_horizons_vectors(command, epoch, cache_dir=…)`
`query_observations(designations, cache_dir=…)`
`query_radar(designations, cache_dir=…)`
`read_ades(path_or_string)`
`initialize(*, data_dir=…, de440_path=…, gm_path=…, refresh=…, spk=…)`
`download_data(*, data_dir=…)`
`default_data_dir()`
`versions()`
`version_string()`

### Reading and writing result files
`io.read_orbits_parquet(path)`
`io.read_orbits_json(path)`
`io.read_orbits_csv(path)`
`io.read_events_parquet(path, scale=…)`
`io.read_events_json(path, scale=…)`
`io.read_events_csv(path, scale=…)`
`io.write_orbits_parquet(path, orbits)`
`io.write_orbits_json(path, orbits)`
`io.write_orbits_csv(path, orbits)`
`io.write_events_parquet(path, events)`
`io.write_events_json(path, events)`
`io.write_events_csv(path, events)`
`io.write_ephemeris_parquet(path, eph)`
`io.write_ephemeris_json(path, eph)`
`io.write_ephemeris_csv(path, eph)`
`io.write_residuals_parquet(path, residuals)`
`io.write_residuals_json(path, residuals)`
`io.write_residuals_csv(path, residuals)`

## Coordinates & orbits
`CartesianCoordinates` (11 methods): Cartesian state vectors.
`KeplerianCoordinates` (10 methods): Keplerian orbital elements.
`CometaryCoordinates` (11 methods): Cometary orbital elements.
`SphericalCoordinates` (9 methods): Spherical coordinates (topocentric / observer-centric).
`CartesianCovariance` (24 methods): Covariance matrix for Cartesian state [x, y, z, vx, vy, vz].
`KeplerianCovariance` (24 methods): Covariance matrix for Keplerian elements [a, e, i, raan, ap, ma].
`CometaryCovariance` (24 methods): Covariance matrix for cometary elements [q, e, i, raan, ap, tp].
`SphericalCovariance` (24 methods): Covariance matrix for spherical coords [rho, lon, lat, vrho, vlon, vlat].
`CartesianOrbits` (9 methods): Orbits in Cartesian coordinates.
`KeplerianOrbits` (9 methods): Orbits in Keplerian elements.
`CometaryOrbits` (9 methods): Orbits in cometary elements.
`SphericalOrbits` (9 methods): Orbits in spherical coordinates.
`TransformResult`: The result of transform_orbits: the transformed orbits beside the typed warnings the transform raised.
`TransformedCoordinates`: The result of transform_coordinates: the transformed coordinates beside the typed warnings the transform raised.
`NonGravParams` (10 methods): Marsden-Sekanina non-gravitational acceleration parameters.
`PhotometricParams` (covariance, g, g1, g12, g2, h, model): Photometric parameters for apparent magnitude computation.
`SRPParams` (amrat, cr): Solar-radiation-pressure force slot.
`PackedJoint` (from_wire, state_block, to_wire): One packed joint covariance at a single (orbit, epoch).
`PackedJoints` (24 methods): Row-aligned packed joint covariances: the orbit covariance column.
`Epochs` (19 methods): Epochs as Modified Julian Dates with an explicit time scale.
`TimeScale`: Time scale for epoch values.
`Frame`: Reference frame for coordinate states.
`Origin` (asteroid, from_string): Origin (center body) for a coordinate state.

### Continuous thrust
`ThrustParams`: Thrust parameters for one orbit: thrust arcs plus optional targeting corrections.
`ThrustArc`: A single continuous-thrust arc with smooth on/off switching and optional mass depletion.
`SteeringLaw`
`ConstantRTN`: Constant RTN steering angles relative to the arc's central body.
`VelocityTangent`: Thrust aligned with the velocity vector relative to the central body.
`InertialFixed`: Fixed direction in an inertial frame (normalized internally).

## Observers
`Observers` (coordinates, from_code, from_codes, from_stamps, obs_code, observing_night, stamp_mjd, stamp_scale): Precomputed observer states as Cartesian coordinates.

## Propagation
`PropagationConfig`: Configuration for orbit propagation.
`PropagationResult` (from_dir, mixture_chains, rows_for, tagged_covariance_series, to_dir): Result of orbit propagation.
`PropagationWarnings` (119 methods): One row per warning, in the engine's order.
`OrbitStatuses` (error_code, error_message, first_row, num_rows, orbit_id, orbit_index, outcome): One row per input orbit, in input order: a batch's delivery table.
`OrbitOutcome`: Delivery outcome of one input orbit in a batch.
`MixtureChains` (29 methods): Flat per-(orbit, CA epoch, component) AGM component readback.
`ComponentStatus`: How one adaptive-Gaussian-mixture component resolved at a close approach.
`DiagnosticsConfig`: Per-trajectory diagnostic outputs (sensitivity, nonlinearity, Lyapunov, keyhole, bifurcation).
`AdvancedIntegratorConfig`: Integrator-tuning knobs.
`IntegratorChoice`: Integrator backend selector.
`OriginSwitchingConfig`: Trajectory splitting at body acceleration-dominance boundaries (Amato/Baù/Bombardelli 2017 §6).
`EphemerisOverlapPolicy`: What to do when the propagated state coincides with an SB441-N16 perturber's own SPK ephemeris (the self-perturbation case), where a body is both the thing being propagated and one of the forces acting on it.
`ForceModelTier`: Force model tier for propagation.
`UncertaintyMethod`: Uncertainty propagation method: shortcut identifiers for the zero-arg / default-params cases.
`Auto`: Adaptive uncertainty-method selection per row, up to Monte Carlo.
`AutoDecisions` (18 methods): One row per input orbit that ran Auto: what the engine decided.
`AutoRowBases` (17 methods): One row per delivered state row of an Auto orbit: why it carries the rung it does.
`AutoWindows` (12 methods): One row per close-approach window of an Auto orbit, in epoch order.
`SigmaPoint`: Sigma-point (unscented) transform.
`MonteCarlo`: Monte Carlo sampling.
`EventConfig`: Configuration for event detection during propagation.
`Events` (count_by_type, select_orbit): All events detected during propagation, grouped by type.
`EventSummary` (body, epochs, event_type, object_id, orbit_id): One-row-per-event summary across all event types.
`CloseApproachStarts` (body, distance_au, distance_km, epochs, object_id, orbit_id): Close approach zone entry events.
`CloseApproachEnds` (body, distance_au, distance_km, epochs, object_id, orbit_id): Close approach zone exit events.
`Periapses` (13 methods): Periapsis (closest approach) events within a CA zone.
`Impacts` (altitude_km, body, epochs, latitude_deg, longitude_deg, object_id, orbit_id, relative_velocity_au_day): Nominal impact events (body surface intersection).
`PossibleImpacts` (15 methods): Probabilistic impact assessments from covariance analysis.
`AtmosphericEntries` (9 methods): Atmospheric entry events (Karman line inbound crossing).
`AtmosphericExits` (body, distance_au, epochs, object_id, orbit_id): Atmospheric exit events.
`CaptureStarts` (12 methods): Temporary gravitational capture start events.
`CaptureEnds` (13 methods): Temporary gravitational capture end (escape) events.
`ShadowEntries` (body, epochs, illumination, object_id, orbit_id, shadow_fraction): Shadow zone entry events (Sun occluded by a body).
`ShadowExits` (body, epochs, illumination, object_id, orbit_id, shadow_fraction): Shadow zone exit events (Sun no longer occluded).
`CovarianceRegimeChanges` (9 methods): Covariance-regime transitions from UncertaintyMethod.AUTO.
`EncounterPoints` (body, coordinates, distance_km, encounter, object_id, orbit_id): One row per dense point of an encounter.

### Tagged covariance
`TaggedCovariance`: Provenance-tagged covariance at a single (orbit, epoch).
`TaggedCovariances` (51 methods): Per-(orbit, epoch) provenance-tagged covariance readback.
`CovarianceKind`: How a covariance was derived.
`JointQuality`: Definiteness of a packed joint matrix.
`JointFunctional`: The functional a packed joint's second moment describes.
`JointProvenance`: Where a packed joint came from.
`AssertedSource`: Which external source asserted a joint's second moment.
`GaussianMixture`: Adaptive Gaussian mixture (AGM).

### System handles
`build_system(force_model=…, frame=…)`
`od_system(force_model=…)`
`BuiltSystem` (describe, determine, evaluate, generate_ephemeris, propagate, refine): A reusable pre-built force-model handle.
`SystemDescription`: A reproducibility summary of a BuiltSystem's frozen force model plus the kernel-identity manifest it captured.
`KernelRecord`: One entry of the kernel-identity manifest a handle captured at construction.
`KernelKind`: Category of a loaded data file in a handle's kernel manifest.
`KernelProvenance`: Where a kernel in a handle's manifest came from.

## Ephemeris
`Ephemeris` (25 methods): Predicted astrometric ephemeris for observed objects.
`EphemerisConfig`: Configuration for empyrean.generate_ephemeris.
`EphemerisResult` (failure, from_dir, rows_for, to_dir): Result of empyrean.generate_ephemeris.
`EphemerisFailure`: Why one orbit of an ephemeris batch failed.

## Impact probability and B-plane
`ImpactProbabilities` (31 methods): Probabilistic impact assessments tagged by uncertainty method.
`ImpactProbabilityResult`: The result of compute_impact_probabilities: the rows beside the typed warnings the runs raised.
`BPlanes` (21 methods): B-plane geometry breakdowns tagged by uncertainty method.
`BPlaneResult`: The result of compute_b_planes: the rows beside the typed warnings the runs raised.

## Observation planning
`evaluate_plan(orbit, planned, config=…, orbit_id=…)`
`PlanResult`: The result of evaluating an observation plan.
`PlanMetrics` (10 methods): Covariance summary metrics bracketing the campaign: two rows.
`PlanCandidates` (40 methods): Per-candidate information gain: one row per planned observation.
`PlanEphemeris` (dec_deg, epochs, ra_deg): Predicted sky position at each optical candidate's epoch.
`PlanBranchGain`: One outcome of a plan's expected gain.
`PlanSurvival`: What a plan's encounters may have destroyed of the object, in its scope.
`PlanPossibleDestruction`: The destruction probability at one encounter, as a plan counts it.
`PlanProduct`: A product of a plan a warning qualifies: kind is "candidate" (with its candidate_index), "report_pair" or "encounter_block".
`PlanningWarning`: A qualifier the plan raised on a posterior it published itself.
`DetectionInformation`: The information in whether the object is seen at all, beyond the branch gains: not modelled without a detection model, so not counted in PlanResult.log_det_gain.
`SurvivalCensus`: The count of a Monte Carlo census: members drawn, destroyed at a body's loss surface (the body's surface plus its modelled atmosphere) and surviving.
`SurvivalWindow`: The epochs (MJD TDB) a survival-conditioned set was conditioned through, one per leg of the prior's epoch; None for a leg the plan reads nothing on.
`EscalationTrigger`: One certifier that condemned a cheaper rung for an Auto plan.

### Planning configuration
`PlanningConfig`: Configuration for empyrean.evaluate_plan.
`ObservatoryConfig`: Per-site astrometric assumptions and observability filters.
`STAGE_PRIOR`
`STAGE_POSTERIOR`
`PlannedObservation` (optical, radar): One candidate observation: when it would be taken and what it would measure.
`PlannedObservationKind`: What a PlannedObservation would measure.
`RadarMode`: Which radar observable(s) a candidate would measure.
`RadarStation`: A radar dish the planner can schedule against.
`LogDetWithheld`: Why a PlanMetrics.log_det is NaN: the nonlinear transport that made the absolute determinant ill-posed, named rather than left as a bare NaN.

## Visibility
`compute_visibility(orbits, start, end, step_days, config=…)`
`VisibilityResult`: The result of empyrean.compute_visibility: four quivr tables plus the per-observatory survey provenance.
`VisibilityPoints` (21 methods): Per-epoch observability: one row per orbit × observatory × grid epoch.
`VisibilityWindows` (11 methods): Contiguous observable windows.
`Nights` (18 methods): The structure of one local night at one observatory: one row per orbit × observatory × local night.
`VisibilityAnchors` (21 methods): Night anchors: one row per (night, policy).
`ObservatorySummary` (earth_orientation_analytic_iau_2006_epochs, earth_orientation_bpc_epochs, earth_orientation_present, note, obs_code, orbit_id, resolved_method): Per-observatory survey provenance: one row per orbit × observatory.

## Math primitives
`eigenvector_max_6x6(matrix)`
`split_gaussian(mean, covariance, k)`
`MixtureComponent`: One weighted component of a 6D Gaussian mixture.
`GaussianSplitError`: split_gaussian refused its input.
`GaussianSplitRefusal`: What the engine's splitter refused in the input of split_gaussian.

## Sensitivity
`StateSensitivities` (19 methods): Per-(orbit, epoch) state-transition matrices and tensors.
`ObservationSensitivities` (13 methods): Per-(orbit, observer, epoch) observation Jacobians and Hessians.
`SENSITIVITY_ROW_RANGE`
`SENSITIVITY_ROW_RA`
`SENSITIVITY_ROW_DEC`
`SENSITIVITY_ROW_VRANGE`
`SENSITIVITY_ROW_VRA`
`SENSITIVITY_ROW_VDEC`

## Orbit determination
`ADESObservations` (46 methods): ADES optical observations: full schema.
`ADESRadarObservations` (18 methods): ADES radar observations: full schema.
`ODConfig`: Unified orbit-determination configuration.
`DetermineResult`: Result of orbit determination: returned by both empyrean.od.determine.determine (full IOD + DC pipeline) and empyrean.od.determine.refine (Bayesian-prior fit against an existing orbit + covariance).
`DetermineResults` (single): The result of a batch orbit determination: every object the observations grouped into, delivered or not.
`DetermineFailure`: Why one object in a batch produced no orbit.
`DetermineFailedError`: Raised when a failed object's orbit is asked for.
`Delivery`: How DetermineResult.orbit was delivered.
`ODWarning`: One non-fatal condition a fit reports about itself, typed.
`PossibleDestruction`: The destruction probability of a posterior at one encounter on the way to a transported delivery: the probability that the object has already hit a body, or entered that body's modelled atmosphere, before the date, as the engine published it.
`AlternateSolution`: One other solution the initial orbit's window held, flown through the whole arc.
`EvaluateResult`: Result of orbit evaluation (residuals only, no fitting).
`ObservationResults` (59 methods): Per-observation OD results: full upstream surface.
`ResidualSummary`: Aggregate residual statistics over a set of observations.
`FitSummary` (60 methods): One row per input object of a batch orbit determination: delivered or not.
`WeightingUsed`: What weighting a delivered fit used: the engine's record of the chain it weighted by, read back from the fit and not from the request.
`NightlyUsed`: The nightly layer a fit was weighted with.
`AutoRowBasis`: Why an Auto row carries the rung it does: its base rung, the close-approach window it lies in and what climbed it to Monte Carlo.
`BandStat`: Per-band photometric fit statistics.
`AcceptabilityReport` (why_not_acceptable): Structured fit-quality verdict.
`GateRecord`: One model-ladder gate decision from the photometric fit.
`SolvedCovariance`: Full tagged solved-parameter covariance from a wide OD fit.
`StallDelivery`: The numbers behind a fit delivered by the stable-stall acceptance: one whose final solve latched no convergence criterion but was stationary to a small fraction of its own formal σ, with χ² clearing the fit-quality bars.
`CovarianceTrust`: Event-aware trust verdict on the delivered covariance, evaluated over its validity window on the converged orbit.
`TrustGateEvent`: The intervening event named by an encounter_intervenes covariance-trust verdict.
`StationBiases` (10 methods): Per-station fitted nuisance biases.
`ExpansionIndex` (from_wire, to_wire): An expansion or validity index: a value with its kind, or the named reason none was formed.
`NonGravSignificance`: The fit's judgement of whether a wider (non-gravitational) fit was warranted.
`NonGravSignificanceTest`: Which test judged a wider (non-gravitational) fit.
`GeodesicDeclines`: How often the geodesic-acceleration correction was declined, and why last.
`GeodesicDecline`: One reason the geodesic-acceleration correction was declined.
`RejectionScheduleRun`: Which removal schedule the fit's rejection ran.
`PriorOutcome`: What the fit did with the prior it was handed.
`NonGravModelSource`: Where the delivered non-gravitational law of a fit came from.
`NonGravModelComparison`: The two-law comparison an Auto fit ran: per-family scores, the summed scaled difference, the threshold and the verdict.
`NonGravModelFamilyScore`: One observation family's scores in the two-law comparison.
`NonGravModelVerdict`: What a two-law comparison decided, and the law it delivers.
`NonGravSelection`: The record of the captured-object model: the capture check, every candidate beyond gravity, the radial test and the model delivered.
`NonGravCandidate`: A candidate beyond gravity and what came of it.
`CandidateModel`: A model the selection fitted: kind is "gravity_only" or "radial" (the Marsden-Sekanina law alpha, r0, m, n, k are set).
`CaptureCheck`: Whether the fitted orbit is bound to a planet.
`RadialTest`: The test that decided whether the radial candidate stays.
`MagnitudeCheck`: The brightness check that bounds A1.
`CrAreaToMass`: The radiation-pressure coefficient times area over mass the delivered A1 implies (m^2/kg), with its one-sigma uncertainty.
`ObservationFamily`: An observation family a comparison scored.
`LadderMerge`: One merge of the outward ladder's first set: the set held undetermined_rows rows and its solve was refused as rank deficient, so the ladder merged the next group and solved the union.
`LadderMergeKind`: What kind of group the outward ladder merged into an undetermined first set.
`ArcTruncationEscalation`: What the arc-truncation policy read, tried and delivered.
`ArcTruncationOutcome`: What came of the arc-truncation escalation.
`NuisanceCovariance` (cross, matrix): The joint covariance of a fit's nuisance parameters.
`NuisanceCovarianceRows` (column, cov_row, cov_solved, kind, obs_code, orbit_id, unit, window_index): The joint covariance of the nuisance parameters of a fit, one row per nuisance column: the station biases and the TT minus UT1 window offsets.
`NuisanceColumn`: One nuisance parameter of a fit.
`NuisanceColumnKind`: What a nuisance column is.
`NuisanceUnit`: The unit of a nuisance column.
`TTMinusUT1Offset`: The TT minus UT1 offset a fit solved for one window.
`TTMinusUT1Offsets` (17 methods): The TT minus UT1 window offsets a fit solved, one row per window.
`OffsetConditioning`: How the orbit fit treated a TT minus UT1 offset.
`OutputEpoch`: Output epoch for the fitted orbit.
`OutputEpochMode`: How OutputEpoch selects the fitted-orbit epoch.
`Session` (9 methods): Stateful orbit-determination handle.
`SessionDiff`: Pairwise diagnostic between two fits in the same session.

### Post-OD photometry
`PhotometryConfig`: Post-OD photometric-fit configuration.
`PhotometryModel`: Photometric model for the post-OD phase-function fit.
`PhotometryResult`: Post-OD photometric solution: an H/G fit over the arc's magnitudes, run after the orbit is solved.

### OD configuration
`WeightingConfig`: Observation weighting pipeline.
`WeightingLayer`: One element of the weighting pipeline.
`WeightingLayerKind`: Discriminator for WeightingLayer variants.
`NightlyScope`: Which rows a NIGHTLY_DEWEIGHTING layer batches and deweights.
`NightlyScheme`: The law a NIGHTLY_DEWEIGHTING layer deweights a night by.
`SigmaScope`: Which matched rows a station rule's σ applies to.
`WeightingPreset`: Preset selector for WeightingConfig.
`SigmaPolicy`: How a weighting layer's σ combines with the per-observation reported σ.
`DebiasingConfig`: Catalog-bias-correction configuration.
`DebiasingResolution`: Healpix resolution of a debiasing table.
`StationRADecConfig`: Per-station RA/Dec bias-fit configuration.
`RejectionConfig`: Outlier-rejection configuration.
`RejectionKind`: Outlier-rejection strategy selector.
`RejectionSchedule`: The order in which a rejection run removes the rows over their gate.
`NoiseModel` (night_scale, student_t, to_wire): An observation-error law and its degrees of freedom.
`NoiseLaw`: The shape of the observation-error law.
`CovarianceInformation`: Which information matrix the fit inverts for the posterior covariance under a non-Gaussian law.
`SolveForParams`: Parameters to solve for in differential correction.
`SolveFor`: What the fit does with each parameter axis.
`ParamDisposition` (parse): A parameter axis's treatment in a fit.
`IODConfig`: IOD ranging tuning.
`OriginPolicy`: Origin-policy selector for the OD pipeline.
`OriginPolicyMode`: How OriginPolicy selects the central body for IOD + DC.
`AutoEscalationPolicy`: Trigger thresholds for SolveForParams.AUTO escalation.
`AcceptabilityThresholds`: Thresholds for the post-DC fit-acceptability sub-checks.
`CovarianceRepresentation`: Coordinate basis the OD output covariance is reported in.

## Errors
`KernelCoverageError`: A kernel a data package shipped for a slot does not cover the slot.
`AdesParseError`: An observation file the reader refused:.kind,.line,.column and.value say where and why.
`PushError`: A packed-joint wire refusal, tagged with its cause.
`PushErrorVariant`: The cause of a packed-joint wire refusal.
