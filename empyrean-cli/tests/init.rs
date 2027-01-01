//! `empyrean init --no-refresh` says what a data directory is ready for: one
//! without the two Earth-orientation error files loads, and every fit in it
//! is refused, so the command does not call it ready.

mod common;

use std::path::Path;
use std::process::{Command, Output};

use common::{data_dir, fixture, ok, stderr, tmp_dir};

const FIT_ONLY_FILES: [&str; 2] = ["eopc04.1962-now", "finals2000A.all"];

fn run_in(dir: &Path, args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(["--data-dir", dir.to_str().unwrap(), "--no-refresh"])
        .args(args)
        .env("EMPYREAN_OFFLINE", "1")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

/// The registered files, linked, without `left_out`.
fn directory_without(tag: &str, left_out: &[&str]) -> std::path::PathBuf {
    let dir = tmp_dir(tag);
    for entry in std::fs::read_dir(data_dir()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if path.is_file() && !left_out.contains(&name) {
            std::os::unix::fs::symlink(path.canonicalize().unwrap(), dir.join(name)).unwrap();
        }
    }
    dir
}

#[test]
fn init_names_the_files_a_fit_needs_and_the_directory_lacks() {
    let whole = run_in(&data_dir(), &["init"]);
    ok(&whole);
    assert!(stderr(&whole).contains("All kernel files ready."));

    let dir = directory_without("init_no_eop", &FIT_ONLY_FILES);
    let init = run_in(&dir, &["init"]);
    ok(&init);
    let said = stderr(&init);
    assert!(!said.contains("All kernel files ready."), "{said}");
    assert!(said.contains("not to fit"), "{said}");
    for name in FIT_ONLY_FILES {
        assert!(said.contains(name), "{name} is not named:\n{said}");
    }

    // What it says is so: the fit is refused, naming the same files.
    let fit = run_in(
        &dir,
        &[
            "determine",
            fixture("99942_apophis_multiapp.psv").to_str().unwrap(),
            "--out-dir",
            dir.join("fit").to_str().unwrap(),
        ],
    );
    assert!(!fit.status.success());
    for name in FIT_ONLY_FILES {
        assert!(stderr(&fit).contains(name), "{}", stderr(&fit));
    }
}

#[test]
fn a_directory_with_one_of_the_two_files_does_not_load() {
    for (kept, absent) in [(0, 1), (1, 0)] {
        let dir = directory_without(&format!("init_one_eop_{kept}"), &[FIT_ONLY_FILES[absent]]);
        let init = run_in(&dir, &["init"]);
        assert!(!init.status.success());
        assert!(
            stderr(&init).contains(FIT_ONLY_FILES[absent]),
            "{}",
            stderr(&init)
        );
    }
}
