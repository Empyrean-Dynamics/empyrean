//! A refused observation file is named by the CLI with its path, its line and
//! its column (end-to-end).
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`); fails loudly
//! without it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HEADER: &str = "permID|mode|stn|obsTime|ra|dec|astCat";
const ROW: &str = "433|CCD|F51|2020-01-01T00:00:00.000Z|10.0|10.0|Gaia2016";

fn data_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered kernel set"),
    )
}

fn determine(file: &Path, out: &Path) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args([
            "--data-dir",
            &data_dir().display().to_string(),
            "determine",
            &file.display().to_string(),
            "--out-dir",
            &out.display().to_string(),
            "--format",
            "csv",
        ])
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

/// The failure names the file, the line and the column the reader refused.
/// Mutations that must fail it: drop the path, the line or the column from
/// the failure text.
#[test]
fn a_refused_observation_file_is_named_with_its_line_and_column() {
    let dir =
        std::env::temp_dir().join(format!("empyrean_cli_ades_refusal_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let file = dir.join("arc.psv");
    let bad = ROW.replace("|10.0|10.0|", "|abc|10.0|");
    std::fs::write(&file, format!("# version=2017\n{HEADER}\n{bad}\n")).expect("write");
    let r = determine(&file, &dir.join("out"));
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        !r.status.success(),
        "a refused file is a failed run\n{stderr}"
    );
    let named = format!("{}, line 3, column ra", file.display());
    assert!(stderr.contains(&named), "{named:?} not in\n{stderr}");
    assert!(
        stderr.contains("'abc'"),
        "the value is in the reader's text\n{stderr}"
    );
    std::fs::remove_dir_all(&dir).ok();
}
