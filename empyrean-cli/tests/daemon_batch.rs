//! A batch served by the daemon ends the way the in-process command does.
//!
//! Starts the real `empyrean serve` under a private HOME (its socket and pid
//! file live there), sends it a three-orbit batch whose middle orbit cannot
//! be propagated, and checks what the in-process command guarantees: exit 3,
//! the failed orbit named on stderr, a `status.json` that records it. A total
//! failure exits 4. The daemon is confirmed up (its "Daemon starting" line,
//! printed after the socket is bound) before any client runs, so no client
//! falls back to a network refresh.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

const GOOD_EPOCH: f64 = 59000.0;
const BAD_EPOCH: f64 = 400000.0;

fn resolve_data_dir() -> Option<PathBuf> {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|d| d.join("de440.bsp").exists())
}

/// A short private HOME: a unix socket path is limited to about a hundred
/// bytes, which the platform's long temp directory can exceed.
fn tmp_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(format!("/tmp/ecdb{}{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

fn write_orbits(dir: &Path, epochs: &[f64]) -> PathBuf {
    let mut orbits = Vec::new();
    let mut ids = Vec::new();
    let mut obj_ids = Vec::new();
    for (i, &epoch) in epochs.iter().enumerate() {
        let id = format!("orb_{i}");
        let state = CoordinateState::cartesian(
            Epoch::from_mjd_tdb(epoch),
            [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
            Frame::ICRF,
            Origin::SUN,
        );
        orbits.push(Orbit::new(state).with_orbit_id(&id).with_object_id(&id));
        ids.push(id.clone());
        obj_ids.push(Some(id));
    }
    let batch = OrbitBatch::new(orbits, ids, obj_ids).expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

/// The daemon, killed when the test ends however it ends.
struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_daemon(home: &Path, data_dir: &Path) -> Daemon {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    let mut child = Command::new(bin)
        .args(["--data-dir", &data_dir.display().to_string(), "serve"])
        .env("HOME", home)
        .env("EMPYREAN_OFFLINE", "1")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .expect("spawn daemon");
    let mut stderr = BufReader::new(child.stderr.take().expect("daemon stderr"));
    let mut line = String::new();
    stderr.read_line(&mut line).expect("daemon first line");
    assert!(
        line.starts_with("Daemon starting"),
        "the daemon did not come up: {line}"
    );
    // Keep draining so the daemon never blocks on a full pipe.
    std::thread::spawn(move || {
        let mut sink = String::new();
        while stderr.read_line(&mut sink).map(|n| n > 0).unwrap_or(false) {
            sink.clear();
        }
    });
    Daemon(child)
}

fn served_propagate(home: &Path, data_dir: &Path, input: &Path, out: &Path) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args([
            "--data-dir",
            &data_dir.display().to_string(),
            "propagate",
            "--input",
            &input.display().to_string(),
            "--epoch",
            "59012.0",
            "--scale",
            "tdb",
            "--out-dir",
            &out.display().to_string(),
            "--format",
            "json",
        ])
        .env("HOME", home)
        .env_remove("EMPYREAN_OFFLINE")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn client")
}

#[test]
fn a_served_partial_batch_exits_three_names_the_failure_and_writes_status() {
    let data_dir = resolve_data_dir().expect("no data dir: the test cannot run");
    let home = tmp_dir("home");
    let _daemon = start_daemon(&home, &data_dir);

    let input = write_orbits(&home, &[GOOD_EPOCH, BAD_EPOCH, GOOD_EPOCH]);
    let out = home.join("out");
    let result = served_propagate(&home, &data_dir, &input, &out);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(
        result.status.code(),
        Some(3),
        "a served partial batch exits 3\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("orb_1") && stderr.contains("failed"),
        "the failed orbit is named\n{stderr}"
    );
    let status = std::fs::read_to_string(out.join("status.json")).expect("status.json written");
    assert!(
        status.contains("orb_1") && status.contains("\"failed\""),
        "{status}"
    );

    let none_input = write_orbits(&home, &[BAD_EPOCH, BAD_EPOCH]);
    let none_out = home.join("out_none");
    let none = served_propagate(&home, &data_dir, &none_input, &none_out);
    assert_eq!(
        none.status.code(),
        Some(4),
        "a served batch in which nothing delivered exits 4\nstderr:\n{}",
        String::from_utf8_lossy(&none.stderr)
    );
    let _ = std::fs::remove_dir_all(&home);
}
