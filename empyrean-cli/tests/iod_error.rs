//! An initial-orbit failure reaches the CLI typed.
//!
//! A two-row object cannot be fitted. The failures list names the engine's
//! message and, beneath it, the typed cause with its numbers. The test needs
//! the registered kernel set and fails, loudly, without it.

use std::path::Path;
use std::process::{Command, Output};

const TWO_ROWS: &str = "# version=2022\npermID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n\
    |SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n\
    |SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n";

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

#[test]
fn two_rows_name_the_typed_cause_and_its_count() {
    let data_dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    let dir = std::env::temp_dir().join(format!("empyrean_cli_iod_error_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let input = dir.join("obs.psv");
    std::fs::write(&input, TWO_ROWS).expect("write fixture");
    let out_dir = dir.join("out");
    let out = run_cli(&[
        "--data-dir",
        &data_dir,
        "determine",
        input.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--format",
        "csv",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        !out.status.success(),
        "a failed fit must exit non-zero\n{stderr}"
    );
    assert!(
        stderr.contains("initial orbit cause: insufficient_observations (n_obs=2)"),
        "the typed cause must be named\n{stderr}"
    );
}
