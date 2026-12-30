//! A moment row publishes the certificate the engine attached to it.
//!
//! The engine attaches an expansion index to each row's covariance
//! (`states.covariance(i).expansion_index()`). Three readers publish a row's
//! covariance: the joint inside `empyrean_propagate`, the point query
//! `empyrean_propagation_covariance_at_cartesian`, and the by-epoch joint
//! `empyrean_propagation_joint_at`. For every uncertainty method, for a state-only and a
//! wide orbit, each test reads the row through all three and against the engine's own row,
//! and asserts they are the same object: the same index, and the same matrix bit for bit.
//! A row the engine holds no covariance for publishes none, with the engine's
//! reason when it names one.

use std::ffi::CStr;

use crate::joint::{
    EMPYREAN_EXPANSION_INDEX_FORMED, EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED,
    EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE, EmpyreanExpansionIndex, EmpyreanPackedJoint,
    expansion_index_to_c,
};
use crate::propagate::{
    EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE, EMPYREAN_ROW_REFUSAL_NONE,
    EMPYREAN_TAGGED_COV_OK, EMPYREAN_UNCERTAINTY_AUTO, EMPYREAN_UNCERTAINTY_FIRST,
    EMPYREAN_UNCERTAINTY_MIXTURE, EMPYREAN_UNCERTAINTY_MONTE_CARLO, EMPYREAN_UNCERTAINTY_SECOND,
    EMPYREAN_UNCERTAINTY_SIGMA_POINT, EmpyreanOrbit, EmpyreanPropagationConfig,
    EmpyreanPropagationResult, EmpyreanTaggedCovariance, PropagationResultHandle,
    build_orbits_for_propagation, build_propagation_config_from_c, empyrean_orbit_covariance_free,
    empyrean_propagate, empyrean_propagation_covariance_at_cartesian,
    empyrean_propagation_joint_at, empyrean_propagation_result_free, marshal_propagation_result,
};
use empyrean_core::propagation::{CovarianceRefusal, PropagationWarning, propagate};
use empyrean_core::time::Epoch;

/// MJD TDB of the first input epoch and the output grid: four dates over thirty days.
const T0: f64 = 59000.0;
const TIMES: [f64; 4] = [59000.0, 59010.0, 59020.0, 59030.0];

fn last_err() -> String {
    let p = crate::empyrean_last_error();
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// A heliocentric Cartesian orbit with a state-only covariance on the flat field.
fn state_only_orbit() -> EmpyreanOrbit {
    // SAFETY: the caller-side `memset(0)` orbit: null pointers, no photometry, no thrust.
    let mut o: EmpyreanOrbit = unsafe { std::mem::zeroed() };
    let mut cov = [[0.0f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = 1.0e-12;
        cov[i + 3][i + 3] = 1.0e-18;
    }
    o.state = crate::CoordinateState {
        epoch_mjd_tdb: T0,
        elements: [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
        covariance: cov,
        has_covariance: 1,
        representation: 0,
        frame: 0,
        origin: 10,
    };
    o.non_grav_dt = f64::NAN;
    o.phot_system = -1;
    o.h_mag = f64::NAN;
    o
}

/// The same orbit with a width-9 joint: the state block and the Marsden A1, A2, A3 axes.
fn wide_orbit() -> EmpyreanOrbit {
    let mut o = state_only_orbit();
    o.state.covariance = [[0.0; 6]; 6];
    o.state.has_covariance = 0;
    o.a1 = 1.0e-10;
    o.a2 = 1.0e-11;
    o.a3 = 0.0;
    let width = 9usize;
    let mut tri = vec![0.0f64; width * (width + 1) / 2];
    for i in 0..width {
        tri[i * (i + 1) / 2 + i] = if i < 3 {
            1.0e-12
        } else if i < 6 {
            1.0e-18
        } else {
            1.0e-20
        };
    }
    // Leaked so the borrowed triangle outlives the fixture for the test process.
    let tri: &'static [f64] = Box::leak(tri.into_boxed_slice());
    o.covariance = EmpyreanPackedJoint {
        layout_present: 0b111,
        layout_considered: 0,
        layout_marginalized: 0,
        width: width as u8,
        tri: tri.as_ptr(),
        tri_len: tri.len(),
        kind: 0,
        quality: 0,
        cov_rank: 0,
        cov_null_axes: 0,
        cov_min_eig_corr: f64::NAN,
        functional: 0,
        provenance: 0,
        asserted_source: crate::joint::wire_tags::EMPYREAN_JOINT_ASSERTED_SOURCE_NONE,
        expansion_index: EmpyreanExpansionIndex::NOT_APPLICABLE,
    };
    o
}

fn config(tag: u8, assess: bool) -> EmpyreanPropagationConfig {
    // SAFETY: scalar fields and null pointers; the zero pattern is the documented base.
    let mut cfg: EmpyreanPropagationConfig = unsafe { std::mem::zeroed() };
    cfg.force_model = 0;
    cfg.assess_expansion_validity = u8::from(assess);
    cfg.uncertainty_method.tag = tag;
    cfg.uncertainty_method.mc_n_samples = 32;
    cfg.uncertainty_method.mc_seed_some = 1;
    cfg.uncertainty_method.mc_seed = 7;
    cfg.uncertainty_method.mixture_threshold = 1.0;
    cfg.uncertainty_method.mixture_max_depth = 2;
    cfg.uncertainty_method.mixture_components_per_split = 3;
    cfg.events.close_approaches = 1;
    cfg.advanced.dt_initial = f64::NAN;
    cfg.advanced.dt_min = f64::NAN;
    cfg
}

fn bits(i: &EmpyreanExpansionIndex) -> (i32, i32, u64, u64) {
    (i.verdict, i.kind, i.first.to_bits(), i.second.to_bits())
}

fn tri_bits(j: &EmpyreanPackedJoint) -> Vec<u64> {
    if j.tri.is_null() || j.tri_len == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(j.tri, j.tri_len) }
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn handle(result: &EmpyreanPropagationResult) -> &PropagationResultHandle {
    assert!(!result.lazy_handle.is_null());
    unsafe { &*(result.lazy_handle as *const PropagationResultHandle) }
}

/// What the three readers and the engine say about every row of the result. Returns
/// the verdicts of the rows that carry a covariance, in row order, for the caller's own
/// assertions about what the index should be.
fn read_every_row(result: &EmpyreanPropagationResult, what: &str) -> Vec<i32> {
    let h = handle(result);
    let states = unsafe { std::slice::from_raw_parts(result.states, result.num_states) };
    let mut verdicts = Vec::new();
    let mut n_with = 0usize;
    for k in 0..h.result.orbit_row_counts.len() {
        let rows = h.result.orbit_row_range(k).expect("the orbit's block");
        for within in 0..rows.len() {
            let i = rows.start + within;
            let s = &states[i];
            let tag = format!("{what}, orbit {k}, epoch {within}");
            match h.result.states.covariance(i) {
                Some(row) => {
                    n_with += 1;
                    let want = expansion_index_to_c(row.expansion_index());
                    verdicts.push(want.verdict);
                    assert!(
                        !s.orbit_cov.tri.is_null() && s.orbit_cov.tri_len > 0,
                        "{tag}: the engine holds a covariance and the row publishes none"
                    );
                    assert_eq!(
                        bits(&s.orbit_cov.expansion_index),
                        bits(&want),
                        "{tag}: the row's own joint publishes {:?}, the engine's row says {:?}",
                        s.orbit_cov.expansion_index,
                        want
                    );
                    assert_eq!(
                        s.covariance_refusal.code, EMPYREAN_ROW_REFUSAL_NONE,
                        "{tag}"
                    );

                    let mut tc: EmpyreanTaggedCovariance = unsafe { std::mem::zeroed() };
                    let rc = unsafe {
                        empyrean_propagation_covariance_at_cartesian(result, k, within, &mut tc)
                    };
                    assert_eq!(
                        rc,
                        EMPYREAN_TAGGED_COV_OK,
                        "{tag}: point query: {}",
                        last_err()
                    );
                    assert_eq!(
                        bits(&tc.joint.expansion_index),
                        bits(&want),
                        "{tag}: the point query publishes {:?}, the engine's row says {:?}",
                        tc.joint.expansion_index,
                        want
                    );

                    let mut at: EmpyreanPackedJoint = crate::joint::empty_packed_joint();
                    let rc = unsafe { empyrean_propagation_joint_at(result, k, within, &mut at) };
                    assert_eq!(
                        rc,
                        EMPYREAN_TAGGED_COV_OK,
                        "{tag}: joint_at: {}",
                        last_err()
                    );
                    assert_eq!(
                        bits(&at.expansion_index),
                        bits(&want),
                        "{tag}: joint_at publishes {:?}, the engine's row says {:?}",
                        at.expansion_index,
                        want
                    );

                    // The same matrix, tags and width on every reader, bit for bit.
                    let own = tri_bits(&s.orbit_cov);
                    assert_eq!(own, tri_bits(&tc.joint), "{tag}: point query matrix");
                    assert_eq!(own, tri_bits(&at), "{tag}: joint_at matrix");
                    assert_eq!(
                        (
                            s.orbit_cov.kind,
                            s.orbit_cov.width,
                            s.orbit_cov.layout_present
                        ),
                        (tc.joint.kind, tc.joint.width, tc.joint.layout_present),
                        "{tag}"
                    );
                    assert_eq!(
                        (
                            s.orbit_cov.kind,
                            s.orbit_cov.width,
                            s.orbit_cov.layout_present
                        ),
                        (at.kind, at.width, at.layout_present),
                        "{tag}"
                    );
                    // And the matrix the chain builds at the row's own kind, where it builds
                    // one: the row's matrix did not change when the index was attached.
                    if let Some(q) = h.result.uncertainty(k, within)
                        && let Ok(built) = q.covariance()
                    {
                        let built = crate::joint::cartesian_uncertainty_to_c(built);
                        assert_eq!(own, tri_bits(&built), "{tag}: the chain's matrix");
                        assert_eq!(
                            (built.kind, built.width),
                            (s.orbit_cov.kind, s.orbit_cov.width),
                            "{tag}"
                        );
                        let mut built = built;
                        unsafe { crate::joint::free_packed_joint(&mut built) };
                    }
                    unsafe {
                        empyrean_orbit_covariance_free(&mut tc.joint);
                        empyrean_orbit_covariance_free(&mut at);
                    }
                }
                None => {
                    assert_eq!(s.has_covariance, 0, "{tag}");
                    assert!(
                        s.orbit_cov.tri.is_null() && s.orbit_cov.tri_len == 0,
                        "{tag}: a row the engine holds no covariance for publishes one"
                    );
                    assert_eq!(
                        s.orbit_cov.expansion_index.verdict,
                        EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE,
                        "{tag}"
                    );
                    let mut tc: EmpyreanTaggedCovariance = unsafe { std::mem::zeroed() };
                    let rc = unsafe {
                        empyrean_propagation_covariance_at_cartesian(result, k, within, &mut tc)
                    };
                    assert_ne!(
                        rc, EMPYREAN_TAGGED_COV_OK,
                        "{tag}: the point query rebuilt a covariance the engine holds none for"
                    );
                    let mut at = crate::joint::empty_packed_joint();
                    let rc = unsafe { empyrean_propagation_joint_at(result, k, within, &mut at) };
                    assert_ne!(rc, EMPYREAN_TAGGED_COV_OK, "{tag}: joint_at rebuilt one");
                }
            }
        }
    }
    assert!(
        n_with > 0,
        "{what}: no row carried a covariance, the test read nothing"
    );
    verdicts
}

fn propagate_through_the_abi(tag: u8, assess: bool) -> EmpyreanPropagationResult {
    let ctx = crate::testing::context_or_skip("row_certificate_tests").unwrap();
    let orbits = [state_only_orbit(), wide_orbit()];
    let cfg = config(tag, assess);
    let times: Vec<f64> = TIMES.to_vec();
    let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
    let code = unsafe {
        empyrean_propagate(
            &ctx,
            orbits.as_ptr(),
            orbits.len(),
            times.as_ptr(),
            times.len(),
            &cfg,
            &mut result,
        )
    };
    assert_eq!(code, 0, "tag {tag}: {}", last_err());
    result
}

/// FirstOrder carries no curvature, so the engine's row says so, and so does every reader.
#[test]
fn a_first_order_row_publishes_the_engines_index_on_every_reader() {
    let mut r = propagate_through_the_abi(EMPYREAN_UNCERTAINTY_FIRST, false);
    let v = read_every_row(&r, "first order");
    assert!(
        v.iter()
            .all(|x| *x == EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED),
        "a default first-order row names no curvature propagated: {v:?}"
    );
    unsafe { empyrean_propagation_result_free(&mut r) };
}

/// SecondOrder carries its own curvature: every row's index is formed, on every reader.
#[test]
fn a_second_order_row_publishes_its_formed_index_on_every_reader() {
    let mut r = propagate_through_the_abi(EMPYREAN_UNCERTAINTY_SECOND, false);
    let v = read_every_row(&r, "second order");
    assert!(
        v.iter().all(|x| *x == EMPYREAN_EXPANSION_INDEX_FORMED),
        "a second-order row carries its own index: {v:?}"
    );
    unsafe { empyrean_propagation_result_free(&mut r) };
}

/// Auto forms the index always. No row that carries a covariance reads no curvature propagated.
#[test]
fn an_auto_row_publishes_a_formed_index_on_every_reader() {
    let mut r = propagate_through_the_abi(EMPYREAN_UNCERTAINTY_AUTO, false);
    let v = read_every_row(&r, "auto");
    assert!(
        v.iter()
            .all(|x| *x != EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED),
        "under Auto no row that carries a covariance reads no curvature propagated: {v:?}"
    );
    assert!(
        v.contains(&EMPYREAN_EXPANSION_INDEX_FORMED),
        "an Auto row on a quiet arc is a linear row with its index formed: {v:?}"
    );
    unsafe { empyrean_propagation_result_free(&mut r) };
}

/// A Gaussian mixture, the sigma-point set and Monte Carlo publish the engine's own row.
#[test]
fn a_mixture_a_sigma_point_and_a_monte_carlo_row_publish_the_engines_index() {
    for (tag, what) in [
        (EMPYREAN_UNCERTAINTY_MIXTURE, "mixture"),
        (EMPYREAN_UNCERTAINTY_SIGMA_POINT, "sigma point"),
        (EMPYREAN_UNCERTAINTY_MONTE_CARLO, "monte carlo"),
    ] {
        let mut r = propagate_through_the_abi(tag, false);
        let _ = read_every_row(&r, what);
        unsafe { empyrean_propagation_result_free(&mut r) };
    }
}

/// A result handed back by core, marshalled as the C call does, with a row Auto withheld
/// exactly as the engine withholds it (`withhold_condemned`: the row's covariance cleared,
/// the resolved kind kept, a `CovarianceWithheld` warning naming the epochs).
fn marshal_with_a_withheld_row(withheld: &[usize], warn: bool) -> EmpyreanPropagationResult {
    let ctx = crate::testing::context_or_skip("row_certificate_tests").unwrap();
    let orbits = [state_only_orbit(), wide_orbit()];
    let cfg = config(EMPYREAN_UNCERTAINTY_AUTO, false);
    let (input, ids, objs) = build_orbits_for_propagation(&orbits).expect("the orbits build");
    let core_cfg = build_propagation_config_from_c(&cfg).expect("the request builds");
    let epochs: Vec<Epoch> = TIMES.iter().map(|&t| Epoch::from_mjd(t)).collect();
    let mut core = propagate(&ctx, &input, &epochs, &core_cfg).expect("core propagates");
    // The engine names the withheld epochs once per orbit, under that orbit's id.
    let mut by_orbit: Vec<(String, Vec<Epoch>)> = Vec::new();
    for &r in withheld {
        let id = core.states.orbit_ids()[r].clone();
        let t = core.states.coordinates()[r].t;
        core.states.set_covariance(r, None);
        match by_orbit.iter_mut().find(|(o, _)| *o == id) {
            Some((_, e)) => e.push(t),
            None => by_orbit.push((id, vec![t])),
        }
    }
    if warn {
        for (orbit_id, epochs) in by_orbit {
            core.diagnostics
                .warnings
                .push(PropagationWarning::CovarianceWithheld {
                    orbit_id,
                    reason: CovarianceRefusal::AutoMonteCarloUnavailable {
                        epochs,
                        why: "this build has no sampling feature".to_string(),
                    },
                });
        }
    }
    let mut result: EmpyreanPropagationResult = unsafe { std::mem::zeroed() };
    assert_eq!(
        marshal_propagation_result(core, &ids, &objs, &|_, _, _| None, &mut result),
        0
    );
    result
}

/// A row Auto withheld keeps its resolved kind but publishes no covariance: not a joint rebuilt
/// from the chain beside `has_covariance == 0`, and its reason is on the row.
#[test]
fn a_row_auto_withheld_publishes_no_covariance_and_says_why() {
    // Orbit 0 holds rows 0..4, orbit 1 rows 4..8; withhold orbit 0's third row and orbit 1's second.
    let mut r = marshal_with_a_withheld_row(&[2, 5], true);
    let _ = read_every_row(&r, "withheld");
    let states = unsafe { std::slice::from_raw_parts(r.states, r.num_states) };
    for (i, s) in states.iter().enumerate() {
        let c = &s.covariance_refusal;
        if i == 2 || i == 5 {
            assert_eq!(
                c.code, EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE,
                "row {i} is withheld and says so"
            );
            assert_eq!(c.epoch_mjd_tdb.to_bits(), TIMES[i % 4].to_bits(), "row {i}");
            assert_eq!(s.has_covariance, 0, "row {i}");
        } else {
            assert_eq!(c.code, EMPYREAN_ROW_REFUSAL_NONE, "row {i} is not withheld");
            assert_eq!(s.has_covariance, 1, "row {i}");
        }
    }
    unsafe { empyrean_propagation_result_free(&mut r) };
}

/// A row without a covariance and without a named reason publishes none and no refusal: the
/// reader invents neither a matrix nor a cause.
#[test]
fn a_row_with_no_covariance_and_no_reason_publishes_neither() {
    let mut r = marshal_with_a_withheld_row(&[1], false);
    let _ = read_every_row(&r, "no reason");
    let states = unsafe { std::slice::from_raw_parts(r.states, r.num_states) };
    assert_eq!(states[1].covariance_refusal.code, EMPYREAN_ROW_REFUSAL_NONE);
    assert_eq!(states[1].has_covariance, 0);
    unsafe { empyrean_propagation_result_free(&mut r) };
}

/// With the switch on, every method that propagates no curvature forms its rows' index, and the
/// three readers publish it as the engine holds it; SecondOrder and Auto are unchanged by it.
#[test]
fn with_the_switch_on_every_method_publishes_a_formed_index_on_every_reader() {
    for (tag, what) in [
        (EMPYREAN_UNCERTAINTY_FIRST, "first order"),
        (EMPYREAN_UNCERTAINTY_SECOND, "second order"),
        (EMPYREAN_UNCERTAINTY_SIGMA_POINT, "sigma point"),
        (EMPYREAN_UNCERTAINTY_MONTE_CARLO, "monte carlo"),
        (EMPYREAN_UNCERTAINTY_MIXTURE, "mixture"),
        (EMPYREAN_UNCERTAINTY_AUTO, "auto"),
    ] {
        let mut r = propagate_through_the_abi(tag, true);
        let v = read_every_row(&r, what);
        assert!(
            v.iter().all(|x| *x == EMPYREAN_EXPANSION_INDEX_FORMED),
            "{what} with the switch on: {v:?}"
        );
        unsafe { empyrean_propagation_result_free(&mut r) };
    }
}

/// Off (the default), a method that propagates no curvature says so on every row, and the
/// readers agree with the engine; Auto forms it regardless.
#[test]
fn with_the_switch_off_a_method_without_curvature_names_that_on_every_reader() {
    for (tag, what) in [
        (EMPYREAN_UNCERTAINTY_FIRST, "first order"),
        (EMPYREAN_UNCERTAINTY_SIGMA_POINT, "sigma point"),
        (EMPYREAN_UNCERTAINTY_MONTE_CARLO, "monte carlo"),
    ] {
        let mut r = propagate_through_the_abi(tag, false);
        let v = read_every_row(&r, what);
        assert!(
            v.iter()
                .all(|x| *x == EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED),
            "{what} with the switch off: {v:?}"
        );
        unsafe { empyrean_propagation_result_free(&mut r) };
    }
}
