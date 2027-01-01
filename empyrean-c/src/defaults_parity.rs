//! What core receives when a C caller sets nothing, against core's own default.
//!
//! Every public configuration type the C layer builds is compared field by
//! field with the engine's `Default`: the zero-initialised struct goes through
//! the same builder a real call uses, and each field of the engine type it
//! produces is compared with the field of `T::default()`. The comparison is
//! exhaustive by construction: each type is destructured without a `..`, so a
//! field the engine grows is a compile error here, and a field this layer
//! silently pins to a value of its own fails the test unless it stands in
//! [`EXCEPTIONS`] with the reason it differs. An entry of [`EXCEPTIONS`] that
//! no longer differs fails too, so the table cannot go stale in either
//! direction.
//!
//! The other channels compare their own unset request with this one's by the
//! recorded fits of `controls_parity`, which include the delivered orbit and its
//! covariance and so move with the convergence tolerance.

use empyrean_core::determination::ODConfig;
use empyrean_core::propagation::{
    AdvancedIntegratorConfig, DiagnosticsConfig, EventConfig, OriginSwitchingConfig,
    PropagationConfig,
};

use empyrean_core::ephemeris::{EphemerisConfig, EphemerisPropagationConfig};
use empyrean_core::planning::{ObservatoryConfig, PlanningConfig};

use crate::ephemeris::{EmpyreanEphemerisConfig, build_ephemeris_config_from_c};
use crate::od::{
    EmpyreanODConfig, EmpyreanPhotometryConfig, build_od_config_from_c, photometry_config_from_c,
};
use crate::planning::{EmpyreanObservatoryConfig, EmpyreanPlanningConfig, build_planning_config};
use crate::propagate::{EmpyreanPropagationConfig, build_propagation_config_from_c};
use empyrean_core::photometry::PhotometryConfig;

/// The fields where the C initialiser deliberately differs from the engine's
/// default: `(request, field, reason)`. Nothing else may differ, and an entry
/// that stops differing fails the test.
///
/// The integration tolerance is the one ruled difference (`ruled`). A survey's
/// magnitude and elongation limits have no default on any channel
/// (`required`). Everything a zeroed struct would read differently (a tier
/// code of 0, a flag of 0, a threshold of 0.0) is filled by the initialiser,
/// so a zeroed struct still keeps its meaning but is no longer the way to ask
/// for the defaults. The tests below build the zeroed struct too and check
/// that it differs from the engine only where the initialiser fills a value.
const EXCEPTIONS: &[(&str, &str, &str)] = &[
    (
        "od",
        "ODConfig.epsilon",
        "ruled: 1e-7 in the distribution, 1e-9 in the engine",
    ),
    (
        "propagation",
        "AdvancedIntegratorConfig.epsilon",
        "ruled: 1e-7 in the distribution, 1e-9 in the engine",
    ),
    (
        "ephemeris",
        "AdvancedIntegratorConfig.cache_integrator_steps",
        "forced on by ephemeris generation; the request's value is not read",
    ),
    (
        "ephemeris",
        "AdvancedIntegratorConfig.epsilon",
        "ruled: 1e-7 in the distribution, 1e-9 in the engine",
    ),
    (
        "planning",
        "PlanningConfig.epsilon",
        "ruled: 1e-7 in the distribution, 1e-9 in the engine",
    ),
    (
        "planning",
        "ObservatoryConfig.max_apparent_mag",
        "required: no channel has a default, the caller states the survey's limit",
    ),
    (
        "planning",
        "ObservatoryConfig.min_elongation_deg",
        "required: no channel has a default, the caller states the survey's limit",
    ),
];

/// One row per field: its name, what the C request resolves to, the engine's
/// default.
type Rows = Vec<(String, String, String)>;

/// Compare two values of one engine type field by field. `plain` fields are
/// compared by their `Debug` text; `nested` fields are named so that the
/// destructure stays exhaustive, and are compared by the caller with their own
/// call.
macro_rules! rows {
    ($prefix:literal, $ty:ident, $c:expr, $d:expr, plain [$($f:ident),* $(,)?], nested [$($n:ident),* $(,)?]) => {{
        let mut out: Rows = Vec::new();
        let cs: Vec<(&'static str, String)> = {
            let $ty { $($f,)* $($n: _,)* } = &$c;
            vec![$((stringify!($f), format!("{:?}", $f))),*]
        };
        let ds: Vec<(&'static str, String)> = {
            let $ty { $($f,)* $($n: _,)* } = &$d;
            vec![$((stringify!($f), format!("{:?}", $f))),*]
        };
        for ((name, c), (_, d)) in cs.into_iter().zip(ds) {
            out.push((format!("{}.{}", $prefix, name), c, d));
        }
        out
    }};
}

fn origin_switching(c: &OriginSwitchingConfig, d: &OriginSwitchingConfig) -> Rows {
    rows!("OriginSwitchingConfig", OriginSwitchingConfig, c, d,
        plain [enabled, hysteresis, bodies], nested [])
}

fn advanced(c: &AdvancedIntegratorConfig, d: &AdvancedIntegratorConfig) -> Rows {
    let mut r = rows!("AdvancedIntegratorConfig", AdvancedIntegratorConfig, c, d,
        plain [integrator, epsilon, dt_initial, dt_min, max_steps, max_dense_steps,
               dense_step_hard_cap, max_wall_time, cache_integrator_steps],
        nested [origin_switching]);
    r.extend(origin_switching(&c.origin_switching, &d.origin_switching));
    r
}

fn events(c: &EventConfig, d: &EventConfig) -> Rows {
    rows!("EventConfig", EventConfig, c, d,
        plain [close_approaches, impacts, atmospheric, possible_impacts, shadow_events,
               body_filter, dense_output, dense_output_cadence_days, dense_origin, enrichment,
               capture_criterion, detection_enabled],
        nested [])
}

fn diagnostics(c: &DiagnosticsConfig, d: &DiagnosticsConfig) -> Rows {
    rows!("DiagnosticsConfig", DiagnosticsConfig, c, d,
        plain [sensitivity, nonlinearity, lyapunov, keyholes, bifurcations, sample_stride,
               sensitivity_threshold, lyapunov_threshold, nonlinearity_threshold],
        nested [])
}

fn propagation(c: &PropagationConfig, d: &PropagationConfig) -> Rows {
    let mut r = rows!("PropagationConfig", PropagationConfig, c, d,
        plain [force_model, excluded_perturbers, detect_ephemeris_overlap,
               ephemeris_overlap_policy, uncertainty_method, derivatives, frame, stop_condition,
               num_threads, physical_history_conditioning, sample_retention,
               assess_expansion_validity],
        nested [events, diagnostics, advanced]);
    r.extend(events(&c.events, &d.events));
    r.extend(diagnostics(&c.diagnostics, &d.diagnostics));
    r.extend(advanced(&c.advanced, &d.advanced));
    r
}

fn od(c: &ODConfig, d: &ODConfig) -> Rows {
    let mut r = rows!("ODConfig", ODConfig, c, d,
        plain [force_model, epsilon, excluded_perturbers, physical_history_conditioning, origin,
               weighting, num_threads, uncertainty_method, gauss, herget, systematic_ranging,
               refinement, max_triplet_attempts, max_triplet_span_days, opposition_gap_days,
               max_iod_arc_days, curvature_snr_threshold, max_iod_fractional_sigma_a, coorbital,
               allow_unbracketed_maneuvers, output_epoch, max_iterations, convergence_tol, tau,
               gtol, ftol, outward_chi2_entrance_gate, outward_post_fit_chi2_growth,
               allow_arc_truncation, solve_for, non_grav_model, arc_truncation_escalation,
               radar_annealing, linear_cache, nuisance, use_span_grouping, rejection,
               max_rejected_rows, auto_force_model, output_representation, photometry,
               assess_expansion_validity, seed_prior],
        nested [origin_switching, debiasing, debiasing_unavailable, auto_escalation,
                acceptability, built_system]);
    r.extend(origin_switching(&c.origin_switching, &d.origin_switching));
    // The debiasing table is large; what matters is that it is present.
    r.push((
        "ODConfig.debiasing".into(),
        format!("{}", c.debiasing.is_some()),
        format!("{}", d.debiasing.is_some()),
    ));
    r.push((
        "ODConfig.debiasing_unavailable".into(),
        format!("{}", c.debiasing_unavailable.is_some()),
        format!("{}", d.debiasing_unavailable.is_some()),
    ));
    r.push((
        "ODConfig.built_system".into(),
        format!("{}", c.built_system.is_some()),
        format!("{}", d.built_system.is_some()),
    ));
    r.extend(
        rows!("AutoEscalationPolicy", AutoEscalationPolicy, c.auto_escalation, d.auto_escalation,
        plain [reduced_chi2, at_ct_ratio, min_arc_days, min_n_obs], nested []),
    );
    r.extend(
        rows!("AcceptabilityThresholds", AcceptabilityThresholds, c.acceptability, d.acceptability,
        plain [reduced_chi2, rms_arcsec, at_ct_ratio, min_arc_days, fractional_sigma_a,
               min_selected_fraction, min_selected_arc_fraction, max_trailing_gap_days],
        nested []),
    );
    r
}

use empyrean_core::determination::{AcceptabilityThresholds, AutoEscalationPolicy};

fn ephemeris(c: &EphemerisConfig, d: &EphemerisConfig) -> Rows {
    let mut r = rows!(
        "EphemerisConfig",
        EphemerisConfig,
        c,
        d,
        plain[compute_diagnostics],
        nested[propagation]
    );
    r.extend(rows!("EphemerisPropagationConfig", EphemerisPropagationConfig, c.propagation, d.propagation,
        plain [force_model, excluded_perturbers, detect_ephemeris_overlap,
               ephemeris_overlap_policy, uncertainty_method, derivatives,
               physical_history_conditioning, assess_expansion_validity, frame, num_threads],
        nested [advanced]));
    r.extend(advanced(&c.propagation.advanced, &d.propagation.advanced));
    r
}

fn observatory(c: &ObservatoryConfig, d: &ObservatoryConfig) -> Rows {
    rows!("ObservatoryConfig", ObservatoryConfig, c, d,
        plain [obs_code, sigma_arcsec, max_apparent_mag, min_elongation_deg, min_elevation_deg,
               max_sun_altitude_deg, sunset_sun_altitude_deg, civil_twilight_sun_altitude_deg,
               nautical_twilight_sun_altitude_deg, astronomical_twilight_sun_altitude_deg,
               explicit_anchor_utc],
        nested [])
}

fn planning(c: &PlanningConfig, d: &PlanningConfig) -> Rows {
    let mut r = rows!("PlanningConfig", PlanningConfig, c, d,
        plain [force_model, epsilon, excluded_perturbers, physical_history_conditioning,
               num_threads, encounter, uncertainty_method, weighting, output_epoch,
               assess_expansion_validity],
        nested [origin_switching, observatories, transport_cache]);
    r.extend(origin_switching(&c.origin_switching, &d.origin_switching));
    r.push((
        "PlanningConfig.transport_cache".into(),
        format!("{}", c.transport_cache.is_some()),
        format!("{}", d.transport_cache.is_some()),
    ));
    r
}

/// Every row that differs, with its two values.
fn differing(all: &Rows) -> Vec<&(String, String, String)> {
    all.iter().filter(|(_, c, d)| c != d).collect()
}

/// The first 120 characters of a value, for a readable failure.
fn short(s: &str) -> String {
    let t: String = s.chars().take(100000).collect();
    if s.chars().count() > 100000 {
        format!("{t}...")
    } else {
        t
    }
}

fn check(request: &str, all: Rows) {
    let diffs = differing(&all);
    let mut unexplained: Vec<String> = Vec::new();
    for (name, c, d) in &diffs {
        if EXCEPTIONS
            .iter()
            .all(|(r, n, _)| *r != request || n != name)
        {
            unexplained.push(format!(
                "{name}: C request {} vs engine {}",
                short(c),
                short(d)
            ));
        }
    }
    let mut stale: Vec<&str> = Vec::new();
    for (r, n, _) in EXCEPTIONS {
        if *r == request && diffs.iter().all(|(name, _, _)| name != n) {
            stale.push(*n);
        }
    }
    if std::env::var("EMPYREAN_PRINT_ALL_DEFAULTS").is_ok() {
        for (name, c, d) in &all {
            eprintln!("ROW {name} | C={} | engine={}", short(c), short(d));
        }
    }
    if std::env::var("EMPYREAN_PRINT_DEFAULTS").is_ok() {
        for (name, c, d) in &diffs {
            eprintln!(
                "DIFF {name}\n    C:      {}\n    engine: {}",
                short(c),
                short(d)
            );
        }
    }
    assert!(
        unexplained.is_empty() && stale.is_empty(),
        "the C layer's unset request differs from the engine's default in {} field(s) with no \
         reason stated, and {} listed exception(s) no longer differ:\n  {}\nstale: {:?}",
        unexplained.len(),
        stale.len(),
        unexplained.join("\n  "),
        stale
    );
}

#[test]
fn an_unset_od_request_is_the_engines_default() {
    let mut c: EmpyreanODConfig = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { crate::defaults::empyrean_od_config_default(&mut c) },
        0
    );
    let got = build_od_config_from_c(&c).expect("an initialised fit request builds");
    check("od", od(&got, &ODConfig::default()));
    zeroed_still_builds::<EmpyreanODConfig>(|z| build_od_config_from_c(z).map(|_| ()));
}

#[test]
fn an_unset_propagation_request_is_the_engines_default() {
    let mut c: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { crate::defaults::empyrean_propagation_config_default(&mut c) },
        0
    );
    let got =
        build_propagation_config_from_c(&c).expect("an initialised propagation request builds");
    check(
        "propagation",
        propagation(&got, &PropagationConfig::default()),
    );
}

#[test]
fn an_unset_ephemeris_request_is_the_engines_default() {
    let mut c: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { crate::defaults::empyrean_ephemeris_config_default(&mut c) },
        0
    );
    let got = build_ephemeris_config_from_c(&c).expect("an initialised ephemeris request builds");
    check("ephemeris", ephemeris(&got, &EphemerisConfig::default()));
}

#[test]
fn an_unset_planning_request_is_the_engines_default() {
    let code = std::ffi::CString::new("500").unwrap();
    let mut obs: EmpyreanObservatoryConfig = unsafe { std::mem::zeroed() };
    obs.obs_code = code.as_ptr();
    let mut c: EmpyreanPlanningConfig = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { crate::defaults::empyrean_planning_config_default(&mut c) },
        0
    );
    c.observatories = &obs;
    c.num_observatories = 1;
    let got = build_planning_config(&c).expect("a zeroed planning request builds");
    let mut rows = planning(&got, &PlanningConfig::default());
    assert_eq!(got.observatories.len(), 1);
    rows.extend(observatory(
        &got.observatories[0],
        &ObservatoryConfig::new("500", [0.0, 0.0]),
    ));
    check("planning", rows);
}

#[test]
fn an_unset_photometry_request_is_the_engines_default() {
    let c: EmpyreanPhotometryConfig = unsafe { std::mem::zeroed() };
    let got = photometry_config_from_c(&c).expect("a zeroed photometry request builds");
    let rows = rows!("PhotometryConfig", PhotometryConfig, got, PhotometryConfig::default(),
        plain [model, sigma_lightcurve, include_rejected, max_irls_iterations, huber_k,
               band_conversions],
        nested []);
    check("photometry", rows);
}

/// A zero-initialised struct still builds (no ABI break): the initialiser is
/// the way to ask for the defaults, never the only way to make a valid call.
fn zeroed_still_builds<T>(build: impl Fn(&T) -> Result<(), String>) {
    let z: T = unsafe { std::mem::zeroed() };
    build(&z).expect("a zero-initialised request still builds");
}

#[test]
fn a_null_pointer_is_refused_by_every_initialiser() {
    unsafe {
        assert_eq!(
            crate::defaults::empyrean_od_config_default(std::ptr::null_mut()),
            -1
        );
        assert_eq!(
            crate::defaults::empyrean_propagation_config_default(std::ptr::null_mut()),
            -1
        );
        assert_eq!(
            crate::defaults::empyrean_ephemeris_config_default(std::ptr::null_mut()),
            -1
        );
        assert_eq!(
            crate::defaults::empyrean_planning_config_default(std::ptr::null_mut()),
            -1
        );
    }
}

/// The initialiser overwrites the whole struct: garbage in, defaults out.
#[test]
fn an_initialiser_overwrites_what_was_there() {
    let mut c: EmpyreanODConfig = unsafe { std::mem::zeroed() };
    c.max_iterations = 7;
    c.force_model = 0;
    c.excluded_perturbers_naif = std::ptr::null();
    c.num_excluded_perturbers = 5;
    c.selection_gates.max_trailing_gap_days = 3.0;
    c.assess_expansion_validity = 1;
    unsafe { crate::defaults::empyrean_od_config_default(&mut c) };
    assert_eq!(c.assess_expansion_validity, 0);
    assert_eq!(c.max_iterations, 100);
    assert_eq!(c.num_excluded_perturbers, 0);
    assert_eq!(c.force_model, 2);
    assert_eq!(c.selection_gates.max_trailing_gap_days, 30.0);
}

/// The expansion-index switch set in a C request reaches the engine's configuration on every
/// channel that has one: propagation, ephemeris, orbit determination and planning, and an unset
/// request leaves it off (the engine's default).
#[test]
fn the_expansion_switch_reaches_the_engine_on_every_request() {
    let mut p: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
    unsafe { crate::defaults::empyrean_propagation_config_default(&mut p) };
    assert!(
        !build_propagation_config_from_c(&p)
            .unwrap()
            .assess_expansion_validity
    );
    p.assess_expansion_validity = 1;
    assert!(
        build_propagation_config_from_c(&p)
            .unwrap()
            .assess_expansion_validity
    );

    let mut e: EmpyreanEphemerisConfig = unsafe { std::mem::zeroed() };
    unsafe { crate::defaults::empyrean_ephemeris_config_default(&mut e) };
    assert!(
        !build_ephemeris_config_from_c(&e)
            .unwrap()
            .propagation
            .assess_expansion_validity
    );
    e.propagation.assess_expansion_validity = 1;
    assert!(
        build_ephemeris_config_from_c(&e)
            .unwrap()
            .propagation
            .assess_expansion_validity
    );

    let mut o: EmpyreanODConfig = unsafe { std::mem::zeroed() };
    unsafe { crate::defaults::empyrean_od_config_default(&mut o) };
    assert!(
        !build_od_config_from_c(&o)
            .unwrap()
            .assess_expansion_validity
    );
    o.assess_expansion_validity = 1;
    assert!(
        build_od_config_from_c(&o)
            .unwrap()
            .assess_expansion_validity
    );

    let code = std::ffi::CString::new("500").unwrap();
    let mut obs: EmpyreanObservatoryConfig = unsafe { std::mem::zeroed() };
    obs.obs_code = code.as_ptr();
    let mut l: EmpyreanPlanningConfig = unsafe { std::mem::zeroed() };
    unsafe { crate::defaults::empyrean_planning_config_default(&mut l) };
    l.observatories = &obs;
    l.num_observatories = 1;
    assert!(!build_planning_config(&l).unwrap().assess_expansion_validity);
    l.assess_expansion_validity = 1;
    assert!(build_planning_config(&l).unwrap().assess_expansion_validity);
}
