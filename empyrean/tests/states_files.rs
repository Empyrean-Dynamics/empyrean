//! A states file is a record: it holds every covariance the engine delivered.
//!
//! A propagated state's joint can be linear, second-order, sigma-point,
//! Monte Carlo or a Gaussian mixture. Each of csv, parquet and json must write
//! the joint the call returned with its kind, width, axes and every tag, and
//! read it back with the same bits. Using such a joint as an input prior is a
//! different act: the engine refuses it by name where it is used, whatever
//! file it came through.
//!
//! The matrix runs every method at two epochs, one before and one after the
//! 2029 Earth encounter, through every format. A row whose covariance the
//! engine withheld carries no joint and must come back without one.

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin, PackedJoint,
    PropagationConfig, PushError, UncertaintyMethod,
};
use std::path::PathBuf;

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered data directory must load")
}

/// Apophis at MJD 61000 TDB with a diagonal covariance. `zero_axis` sets one
/// state variance to exactly zero (a covariance that declares an axis exactly
/// known, which a sampled method withholds).
fn apophis(id: &str, zero_axis: Option<usize>) -> Orbit {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = 1.0e-10;
        cov[i + 3][i + 3] = 1.0e-16;
    }
    if let Some(a) = zero_axis {
        cov[a][a] = 0.0;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        [
            -0.078_526_491_490_690_46,
            -0.819_748_051_902_064_6,
            0.041_893_951_532_339_09,
            0.019_875_102_496_888_46,
            0.001_322_088_445_361_402,
            0.000_399_496_044_422_352_2,
        ],
        Frame::EclipticJ2000,
        Origin::Sun,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id).with_object_id(id)
}

/// The states of one propagation as a batch of orbits carrying the joints the
/// call returned, with those joints.
fn propagated(
    orbit: Orbit,
    method: UncertaintyMethod,
    mjds: &[f64],
) -> (OrbitBatch, Vec<Option<PackedJoint>>) {
    let cfg = PropagationConfig {
        uncertainty_method: method,
        ..PropagationConfig::default()
    };
    let epochs: Vec<Epoch> = mjds.iter().map(|m| Epoch::from_mjd_tdb(*m)).collect();
    let r = context()
        .propagate(&[orbit], &epochs, &cfg)
        .expect("propagate");
    assert_eq!(r.states.len(), mjds.len(), "one state per epoch");
    let mut orbits = Vec::new();
    let mut ids = Vec::new();
    let mut objs = Vec::new();
    let mut joints = Vec::new();
    for (k, st) in r.states.iter().enumerate() {
        let mut cs = CoordinateState::cartesian(
            st.epoch,
            [
                st.position[0],
                st.position[1],
                st.position[2],
                st.velocity[0],
                st.velocity[1],
                st.velocity[2],
            ],
            st.frame,
            st.origin,
        );
        if let Some(c) = st.covariance {
            cs = cs.with_covariance(c);
        }
        let id = format!("row{k}");
        let mut o = Orbit::new(cs).with_orbit_id(&id).with_object_id(&id);
        if let Some(j) = st.joint.clone() {
            o = o.with_covariance(j);
        }
        joints.push(st.joint.clone());
        orbits.push(o);
        ids.push(id.clone());
        objs.push(Some(id));
    }
    (OrbitBatch::new(orbits, ids, objs).expect("batch"), joints)
}

type Roundtrip = fn(&std::path::Path, &OrbitBatch) -> Result<OrbitBatch, empyrean::Error>;

fn formats() -> Vec<(&'static str, &'static str, Roundtrip)> {
    vec![
        ("parquet", "s.parquet", |p, b| {
            empyrean::write_orbits_parquet(p, b)?;
            empyrean::read_orbits_parquet(p)
        }),
        ("csv", "s.csv", |p, b| {
            empyrean::write_orbits_csv(p, b)?;
            empyrean::read_orbits_csv(p)
        }),
        ("json", "s.json", |p, b| {
            empyrean::write_orbits_json(p, b)?;
            empyrean::read_orbits_json(p)
        }),
    ]
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("states_files_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// Everything a file must keep of a joint, with the triangle as bits.
fn same_joint(what: &str, wrote: &PackedJoint, read: &PackedJoint) {
    assert_eq!(read.kind, wrote.kind, "{what}: kind");
    assert_eq!(read.width, wrote.width, "{what}: width");
    assert_eq!(
        read.layout, wrote.layout,
        "{what}: axes and marginalisation"
    );
    assert_eq!(read.quality, wrote.quality, "{what}: quality");
    assert_eq!(read.functional, wrote.functional, "{what}: functional");
    assert_eq!(read.provenance, wrote.provenance, "{what}: provenance");
    assert_eq!(
        read.asserted_source, wrote.asserted_source,
        "{what}: asserted source"
    );
    assert_eq!(read.tri.len(), wrote.tri.len(), "{what}: triangle length");
    for (i, (a, b)) in wrote.tri.iter().zip(&read.tri).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: triangle entry {i}");
    }
}

fn same_state(what: &str, wrote: &CoordinateState, read: &CoordinateState) {
    assert_eq!(
        wrote.epoch.mjd_tdb().unwrap().to_bits(),
        read.epoch.mjd_tdb().unwrap().to_bits(),
        "{what}: epoch"
    );
    for k in 0..6 {
        let (a, b) = (wrote.elements[k], read.elements[k]);
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1e-3),
            "{what}: element {k}: wrote {a:e}, read {b:e}"
        );
    }
}

fn methods() -> Vec<(&'static str, UncertaintyMethod, &'static str)> {
    vec![
        ("first-order", UncertaintyMethod::FirstOrder, "linear"),
        (
            "second-order",
            UncertaintyMethod::SecondOrder,
            "second_order",
        ),
        (
            "sigma-point",
            UncertaintyMethod::sigma_point(),
            "sigma_point",
        ),
        (
            "monte-carlo",
            UncertaintyMethod::monte_carlo(1000),
            "monte_carlo",
        ),
        ("auto", UncertaintyMethod::auto(), "any"),
        ("mixture", UncertaintyMethod::gaussian_mixture(), "mixture"),
    ]
}

fn kind_name(j: &PackedJoint) -> &'static str {
    use empyrean::CovarianceKind as K;
    match j.kind {
        K::Linear => "linear",
        K::SecondOrder => "second_order",
        K::SigmaPoint => "sigma_point",
        K::MonteCarlo => "monte_carlo",
        K::Mixture => "mixture",
    }
}

/// Every method x every format x two epochs: written, read back and compared
/// with what the call returned, bit for bit.
#[test]
fn every_method_every_format_every_epoch_reads_back_what_the_call_returned() {
    let dir = tmp("matrix");
    let mut nonlinear_files = 0;
    for (mname, method, expect_kind) in methods() {
        for mjd in [62000.0, 63340.0] {
            let (batch, joints) = propagated(apophis("a", None), method.clone(), &[mjd]);
            let wrote = joints[0].as_ref().unwrap_or_else(|| {
                panic!("{mname} at {mjd}: the engine delivered a state with no joint")
            });
            if expect_kind != "any" {
                assert_eq!(kind_name(wrote), expect_kind, "{mname} at {mjd}");
            }
            for (fname, file, round) in formats() {
                let what = format!("{mname} {mjd} {fname}");
                let back = round(&dir.join(file), &batch)
                    .unwrap_or_else(|e| panic!("{what}: {e} ({})", e.message));
                assert_eq!(back.orbits.len(), 1, "{what}");
                let read = back.orbits[0]
                    .covariance
                    .as_ref()
                    .unwrap_or_else(|| panic!("{what}: the joint came back absent"));
                same_joint(&what, wrote, read);
                same_state(&what, &batch.orbits[0].state, &back.orbits[0].state);
                if kind_name(wrote) != "linear" {
                    nonlinear_files += 1;
                }
            }
        }
    }
    assert!(
        nonlinear_files >= 3 * 5,
        "the matrix must have written non-linear joints, wrote {nonlinear_files} files"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Auto after the encounter delivers a row that climbed off linear: the file
/// holds the kind Auto delivered, not a linear relabel.
#[test]
fn auto_after_the_encounter_writes_the_kind_it_delivered() {
    let (batch, joints) = propagated(apophis("a", None), UncertaintyMethod::auto(), &[63340.0]);
    let wrote = joints[0].as_ref().expect("a joint");
    assert_ne!(kind_name(wrote), "linear", "the row climbs after the flyby");
    let dir = tmp("auto");
    for (fname, file, round) in formats() {
        let back = round(&dir.join(file), &batch).unwrap_or_else(|e| panic!("{fname}: {e}"));
        let read = back.orbits[0].covariance.as_ref().expect("joint");
        assert_eq!(read.kind, wrote.kind, "{fname}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A row whose covariance the engine withheld carries no joint, and the file
/// says so: the state is delivered, the covariance is absent, nothing is
/// invented.
#[test]
fn a_row_whose_covariance_was_withheld_is_written_without_one() {
    let (batch, joints) = propagated(
        apophis("w", Some(5)),
        UncertaintyMethod::sigma_point(),
        &[62000.0],
    );
    assert!(
        joints[0].is_none(),
        "sigma-point withholds a zero-variance axis"
    );
    let dir = tmp("withheld");
    for (fname, file, round) in formats() {
        let back = round(&dir.join(file), &batch).unwrap_or_else(|e| panic!("{fname}: {e}"));
        assert_eq!(back.orbits.len(), 1, "{fname}");
        assert!(
            back.orbits[0].covariance.is_none(),
            "{fname}: a withheld covariance must not come back"
        );
        same_state(fname, &batch.orbits[0].state, &back.orbits[0].state);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One file holding rows of several kinds and a row with no covariance: each
/// row keeps its own joint, in order.
#[test]
fn one_file_holds_rows_of_every_kind_and_a_row_with_none() {
    let (mc, mc_joints) = propagated(
        apophis("m", None),
        UncertaintyMethod::monte_carlo(1000),
        &[62000.0, 63340.0],
    );
    let (none, none_joints) = propagated(
        apophis("n", Some(5)),
        UncertaintyMethod::sigma_point(),
        &[62000.0],
    );
    let (lin, lin_joints) = propagated(
        apophis("l", None),
        UncertaintyMethod::FirstOrder,
        &[62000.0],
    );
    let mut orbits = mc.orbits.clone();
    orbits.extend(none.orbits.clone());
    orbits.extend(lin.orbits.clone());
    let ids = vec!["m0".into(), "m1".into(), "n0".into(), "l0".into()];
    let batch = OrbitBatch::new(orbits, ids, vec![None, None, None, None]).expect("batch");
    let wrote: Vec<Option<PackedJoint>> = mc_joints
        .into_iter()
        .chain(none_joints)
        .chain(lin_joints)
        .collect();
    let dir = tmp("mixed");
    for (fname, file, round) in formats() {
        let back = round(&dir.join(file), &batch).unwrap_or_else(|e| panic!("{fname}: {e}"));
        assert_eq!(back.orbits.len(), 4, "{fname}");
        assert_eq!(back.orbit_ids, batch.orbit_ids, "{fname}: ids in order");
        for (k, w) in wrote.iter().enumerate() {
            match (w, back.orbits[k].covariance.as_ref()) {
                (Some(w), Some(r)) => same_joint(&format!("{fname} row {k}"), w, r),
                (None, None) => {}
                (w, r) => panic!(
                    "{fname} row {k}: wrote {:?}, read {:?}",
                    w.is_some(),
                    r.is_some()
                ),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A joint that is not linear can be held in a file but not used as a prior:
/// the engine refuses it at the point of use, by name, from every format.
#[test]
fn a_non_linear_joint_read_from_any_file_is_refused_as_a_prior() {
    let (batch, _) = propagated(
        apophis("p", None),
        UncertaintyMethod::monte_carlo(1000),
        &[62000.0],
    );
    let dir = tmp("prior");
    let ctx = context();
    for (fname, file, round) in formats() {
        let back = round(&dir.join(file), &batch).unwrap_or_else(|e| panic!("{fname}: {e}"));
        let err = ctx
            .propagate(
                &back.orbits,
                &[Epoch::from_mjd_tdb(62100.0)],
                &PropagationConfig::default(),
            )
            .expect_err("a Monte Carlo joint is not a prior");
        assert_eq!(
            err.push_error(),
            Some(PushError::UnsupportedInputKind),
            "{fname}: refused by name, got {} ({:?})",
            err.message,
            err.push_error()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A structurally damaged joint is still refused when written, by name, in
/// every format: the file is a record, not a place to hide a bad matrix.
#[test]
fn a_structurally_damaged_non_linear_joint_is_refused_by_name_in_every_format() {
    let (mut batch, _) = propagated(
        apophis("d", None),
        UncertaintyMethod::monte_carlo(1000),
        &[62000.0],
    );
    let j = batch.orbits[0].covariance.as_mut().expect("joint");
    j.tri.pop();
    let dir = tmp("damaged");
    for (fname, file, _) in formats() {
        let r = match fname {
            "parquet" => empyrean::write_orbits_parquet(dir.join(file), &batch),
            "csv" => empyrean::write_orbits_csv(dir.join(file), &batch),
            _ => empyrean::write_orbits_json(dir.join(file), &batch),
        };
        let e = r.expect_err("a short triangle must be refused");
        assert!(
            matches!(
                e.push_error(),
                Some(PushError::TriangleLength | PushError::WidthMismatch)
            ),
            "{fname}: {} ({:?})",
            e.message,
            e.push_error()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
