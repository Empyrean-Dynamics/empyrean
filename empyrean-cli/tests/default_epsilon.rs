//! The CLI's default integrator tolerance is the distribution's, 1e-7.
//!
//! `empyrean propagate` has no tolerance flag, so the default is what every
//! CLI user gets. This test runs the real binary on one orbit and compares
//! its delivered state against the wrapper's own propagation of the same
//! orbit at an explicit `epsilon = 1e-7` and at the engine's `1e-9`: the
//! CLI's state must sit on the first and measurably off the second, so a CLI
//! that fell back to the engine default (or any other tolerance) fails.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{
    AdvancedIntegratorConfig, Context, CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin,
    PropagationConfig, TimeScale,
};

const START_MJD: f64 = 59000.0;
const TARGET_MJD: f64 = 62000.0;

fn data_dir() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    assert!(dir.join("de440.bsp").exists(), "no de440.bsp in {dir:?}");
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

fn test_orbit() -> Orbit {
    // An eccentric, inclined heliocentric orbit with a close pass of the
    // inner planets over the arc, so the step-size controller works hard
    // enough for the tolerance to move the answer.
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(START_MJD),
        [0.9, 0.35, 0.12, -0.0105, 0.0180, 0.0042],
        Frame::ICRF,
        Origin::SUN,
    );
    Orbit::new(state)
        .with_orbit_id("eps_0")
        .with_object_id("eps_0")
}

fn wrapper_state(ctx: &Context, epsilon: f64) -> [f64; 6] {
    let config = PropagationConfig {
        advanced: AdvancedIntegratorConfig {
            epsilon: Some(epsilon),
            ..AdvancedIntegratorConfig::default()
        },
        ..PropagationConfig::default()
    };
    let result = ctx
        .propagate(
            &[test_orbit()],
            &[Epoch::new(TARGET_MJD, TimeScale::TDB)],
            &config,
        )
        .expect("the wrapper propagates the orbit");
    let s = result.states.last().expect("one delivered state");
    [
        s.position[0],
        s.position[1],
        s.position[2],
        s.velocity[0],
        s.velocity[1],
        s.velocity[2],
    ]
}

fn dist(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_cli_default_is_the_distribution_default_tolerance() {
    let data = data_dir();
    let tmp = std::env::temp_dir().join(format!("empyrean_cli_default_eps_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("tmp dir");
    let input = tmp.join("orbits.json");
    let batch = OrbitBatch::new(
        vec![test_orbit()],
        vec!["eps_0".to_string()],
        vec![Some("eps_0".to_string())],
    )
    .expect("batch");
    empyrean::write_orbits_json(&input, &batch).expect("write the input");

    let out = tmp.join("out");
    let run = run_cli(&[
        "--data-dir",
        &data.display().to_string(),
        "propagate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        &TARGET_MJD.to_string(),
        "--scale",
        "tdb",
        "--out-dir",
        &out.display().to_string(),
        "--format",
        "json",
    ]);
    assert!(
        run.status.success(),
        "the CLI propagate failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let states = empyrean::read_orbits_json(out.join("states.json")).expect("read the CLI states");
    let cli = states.orbits[0].state.elements;

    let ctx = Context::from_data_dir(Some(&data)).expect("the registered kernel set loads");
    let at_1e7 = wrapper_state(&ctx, 1e-7);
    let at_1e9 = wrapper_state(&ctx, 1e-9);

    let to_default = dist(&cli, &at_1e7);
    let to_engine = dist(&cli, &at_1e9);
    let tolerances_differ = dist(&at_1e7, &at_1e9);
    assert!(
        tolerances_differ > 1e-14,
        "the orbit does not resolve the tolerance (1e-7 and 1e-9 agree to {tolerances_differ:e}); \
         the test would pass for any default"
    );
    assert!(
        to_default <= 1e-12 * tolerances_differ.max(1e-12) + 1e-15,
        "the CLI state is {to_default:e} from the 1e-7 run, but {to_engine:e} from the 1e-9 run \
         (the two differ by {tolerances_differ:e}): the CLI default is not 1e-7"
    );
    assert!(
        to_engine > 100.0 * to_default,
        "the CLI state sits as close to the 1e-9 run ({to_engine:e}) as to the 1e-7 run ({to_default:e})"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
