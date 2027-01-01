//! `empyrean propagate` writes every covariance the engine delivers to its
//! states file, in every format, and the file reads back what the call
//! returned (end-to-end).
//!
//! The matrix is every method x two epochs (before and after the 2029 Earth
//! encounter) x csv, parquet and json. Each cell runs the real binary, reads
//! the states file back and compares the joint bit for bit with the same
//! propagation made in process. A non-linear joint read from a file and used
//! as an input prior is refused by name. One file that cannot be written
//! must not take the others with it.
//!
//! Needs the registered data (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! matching this source tree. A missing one fails the test.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin, PackedJoint,
    PropagationConfig, UncertaintyMethod,
};

fn data_dir() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    assert!(
        dir.join("de440.bsp").exists(),
        "no de440.bsp in {}",
        dir.display()
    );
    dir
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "empyrean_cli_states_files_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn apophis(zero_axis: Option<usize>) -> Orbit {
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
    Orbit::new(state)
        .with_orbit_id("cli-apophis")
        .with_object_id("cli-apophis")
}

fn write_input(dir: &Path, zero_axis: Option<usize>) -> PathBuf {
    let batch = OrbitBatch::new(
        vec![apophis(zero_axis)],
        vec!["cli-apophis".to_string()],
        vec![Some("cli-apophis".to_string())],
    )
    .expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

fn propagate(input: &Path, out: &Path, format: &str, method: &str, epoch: f64) -> Output {
    run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "propagate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        &epoch.to_string(),
        "--scale",
        "tdb",
        "--uncertainty-method",
        method,
        "--out-dir",
        &out.display().to_string(),
        "--format",
        format,
    ])
}

fn read_states(out: &Path, format: &str) -> OrbitBatch {
    let path = out.join(format!("states.{format}"));
    match format {
        "csv" => empyrean::read_orbits_csv(&path),
        "parquet" => empyrean::read_orbits_parquet(&path),
        _ => empyrean::read_orbits_json(&path),
    }
    .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn method_of(name: &str) -> UncertaintyMethod {
    match name {
        "first-order" => UncertaintyMethod::FirstOrder,
        "second-order" => UncertaintyMethod::SecondOrder,
        "sigma-point" => UncertaintyMethod::sigma_point(),
        "monte-carlo" => UncertaintyMethod::monte_carlo(1000),
        "auto" => UncertaintyMethod::auto(),
        other => panic!("unknown method {other}"),
    }
}

/// The joint the in-process call returns for the CLI's configuration.
fn reference(method: &str, epoch: f64, zero_axis: Option<usize>) -> Option<PackedJoint> {
    let ctx = Context::from_data_dir(Some(&data_dir())).expect("context");
    let cfg = PropagationConfig {
        uncertainty_method: method_of(method),
        ..PropagationConfig::default()
    };
    let r = ctx
        .propagate(&[apophis(zero_axis)], &[Epoch::from_mjd_tdb(epoch)], &cfg)
        .expect("in-process propagate");
    r.states[0].joint.clone()
}

fn assert_same_joint(what: &str, wrote: &PackedJoint, read: &PackedJoint) {
    assert_eq!(read.kind, wrote.kind, "{what}: kind");
    assert_eq!(read.width, wrote.width, "{what}: width");
    assert_eq!(
        read.layout, wrote.layout,
        "{what}: axes and marginalisation"
    );
    assert_eq!(read.quality, wrote.quality, "{what}: quality");
    assert_eq!(read.functional, wrote.functional, "{what}: functional");
    assert_eq!(read.provenance, wrote.provenance, "{what}: provenance");
    assert_eq!(read.tri.len(), wrote.tri.len(), "{what}: triangle length");
    for (i, (a, b)) in wrote.tri.iter().zip(&read.tri).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: triangle entry {i}");
    }
}

#[test]
fn every_method_every_format_every_epoch_is_written_and_reads_back_equal() {
    let dir = tmp_dir("matrix");
    let input = write_input(&dir, None);
    let mut nonlinear = 0;
    for method in [
        "first-order",
        "second-order",
        "sigma-point",
        "monte-carlo",
        "auto",
    ] {
        for epoch in [62000.0, 63340.0] {
            let wrote = reference(method, epoch, None)
                .unwrap_or_else(|| panic!("{method} at {epoch}: the engine delivered no joint"));
            for format in ["csv", "parquet", "json"] {
                let what = format!("{method} {epoch} {format}");
                let out = dir.join(format!("out_{method}_{epoch}_{format}"));
                let run = propagate(&input, &out, format, method, epoch);
                let stderr = String::from_utf8_lossy(&run.stderr);
                assert!(
                    run.status.success(),
                    "{what}: exit {:?}\n{stderr}",
                    run.status.code()
                );
                let back = read_states(&out, format);
                assert_eq!(back.orbits.len(), 1, "{what}");
                let read = back.orbits[0]
                    .covariance
                    .as_ref()
                    .unwrap_or_else(|| panic!("{what}: the joint came back absent"));
                assert_same_joint(&what, &wrote, read);
                if format!("{:?}", wrote.kind) != "Linear" {
                    nonlinear += 1;
                }
            }
        }
    }
    assert!(nonlinear >= 3 * 7, "non-linear files written: {nonlinear}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A row whose covariance the engine withheld is written without one, and the
/// run still exits cleanly.
#[test]
fn a_withheld_covariance_row_is_written_without_one_in_every_format() {
    let dir = tmp_dir("withheld");
    let input = write_input(&dir, Some(5));
    for format in ["csv", "parquet", "json"] {
        let out = dir.join(format!("out_{format}"));
        let run = propagate(&input, &out, format, "sigma-point", 62000.0);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{format}: {stderr}");
        let back = read_states(&out, format);
        assert_eq!(back.orbits.len(), 1, "{format}");
        assert!(
            back.orbits[0].covariance.is_none(),
            "{format}: a withheld covariance must not come back"
        );
        let warnings = std::fs::read_to_string(out.join("warnings.json")).expect("warnings.json");
        assert!(
            warnings.contains("covariance_withheld"),
            "{format}: {warnings}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A non-linear joint read from the states file and used as an input prior is
/// refused by name where it is used.
#[test]
fn a_non_linear_states_file_is_refused_as_a_prior_by_name() {
    let dir = tmp_dir("prior");
    let input = write_input(&dir, None);
    for format in ["csv", "parquet", "json"] {
        let out = dir.join(format!("out_{format}"));
        let run = propagate(&input, &out, format, "monte-carlo", 62000.0);
        assert!(
            run.status.success(),
            "{format}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let states = out.join(format!("states.{format}"));
        let again = propagate(
            &states,
            &dir.join(format!("again_{format}")),
            format,
            "first-order",
            62100.0,
        );
        let stderr = String::from_utf8_lossy(&again.stderr);
        assert!(
            !again.status.success(),
            "{format}: a Monte Carlo prior must be refused"
        );
        assert!(
            stderr.contains("is a non-linear method; an input prior's covariance must be linear"),
            "{format}: the refusal must name the cause\n{stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One file that cannot be written does not take the others with it: the
/// command writes every file it can, then exits non-zero naming the failure.
#[test]
fn one_failing_file_does_not_stop_the_others_and_is_named() {
    let dir = tmp_dir("partial");
    let input = write_input(&dir, None);
    let out = dir.join("out");
    // A directory where the states file belongs: that write, and only it, fails.
    std::fs::create_dir_all(out.join("states.csv")).expect("block the states file");
    let run = propagate(&input, &out, "csv", "first-order", 62000.0);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        !run.status.success(),
        "a failed write must exit non-zero\n{stderr}"
    );
    assert!(
        stderr.contains("states.csv"),
        "the failed file is named\n{stderr}"
    );
    for kept in ["events.csv", "warnings.json", "auto.json"] {
        assert!(
            out.join(kept).is_file(),
            "{kept} must still be written\n{stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
