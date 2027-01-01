//! `empyrean propagate` reports a temporary capture: the summary names the
//! episode and its periapsis rows, and the events file carries them.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a
//! `libempyrean` next to the binary; fails loudly without them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

/// 2020 CD3 at MJD 61000 TDB, ICRF Cartesian (au, au/day).
const CD3: [f64; 6] = [
    0.9484852994303666,
    -0.3883908170330511,
    -0.1804193510458721,
    0.006820874476606639,
    0.01407332109606487,
    0.006044969561437419,
];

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
fn the_cli_reports_the_capture_episode_and_writes_it() {
    let data = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    let tmp = tempfile::tempdir().expect("scratch dir");
    let input = tmp.path().join("orbits.json");
    let orbit = Orbit::new(CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        CD3,
        Frame::ICRF,
        Origin::SUN,
    ))
    .with_orbit_id("cd3")
    .with_object_id("cd3");
    let batch =
        OrbitBatch::new(vec![orbit], vec!["cd3".into()], vec![Some("cd3".into())]).expect("batch");
    empyrean::write_orbits_json(&input, &batch).expect("write the input");

    let out = tmp.path().join("out");
    // The capture is 2017-2020; the target is its far end, so the arc
    // crosses it.
    let run = run_cli(&[
        "--data-dir",
        &data.display().to_string(),
        "propagate",
        "--force-model",
        "approximate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        "57000",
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
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("capture_episode"),
        "the summary omits the episode:\n{stderr}"
    );
    assert!(
        stderr.contains("capture_periapsis"),
        "the summary omits the periapsis rows:\n{stderr}"
    );
    let rows: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join("events.json")).expect("events file"))
            .expect("json");
    let types: Vec<&str> = rows
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| r["event_type"].as_str().unwrap())
        .collect();
    assert!(types.contains(&"capture_episode"), "{types:?}");
    assert!(types.contains(&"capture_periapsis"), "{types:?}");
}

/// The events the library delivers for the same run, to compare with what the
/// CLI wrote: (event_type, orbit_id, object_id, epoch_mjd_tdb).
fn library_events(data: &Path) -> Vec<(String, String, String, f64)> {
    let ctx = empyrean::Context::from_data_dir(Some(data)).expect("the kernel set loads");
    let orbit = Orbit::new(CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        CD3,
        Frame::ICRF,
        Origin::SUN,
    ))
    .with_orbit_id("cd3")
    .with_object_id("cd3");
    let config = empyrean::PropagationConfig {
        force_model: empyrean::ForceModelTier::Approximate,
        ..empyrean::PropagationConfig::default()
    };
    ctx.propagate(
        &[orbit],
        &[Epoch::new(57000.0, empyrean::TimeScale::TDB)],
        &config,
    )
    .expect("the propagation runs")
    .events
    .iter()
    .map(|e| {
        (
            e.event_type.clone(),
            e.orbit_id.clone(),
            e.object_id.clone(),
            e.epoch.mjd_tdb().unwrap(),
        )
    })
    .collect()
}

/// Run `empyrean propagate` on 2020 CD3 in `format` and return the events
/// file's rows as (event_type, orbit_id, object_id, epoch_mjd_tdb).
fn cli_events(format: &str, ext: &str) -> Vec<(String, String, String, f64)> {
    use arrow::array::{Array, Float64Array, StringArray};
    let data = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    let tmp = tempfile::tempdir().expect("scratch dir");
    let input = tmp.path().join("orbits.json");
    let orbit = Orbit::new(CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        CD3,
        Frame::ICRF,
        Origin::SUN,
    ))
    .with_orbit_id("cd3")
    .with_object_id("cd3");
    let batch =
        OrbitBatch::new(vec![orbit], vec!["cd3".into()], vec![Some("cd3".into())]).expect("batch");
    empyrean::write_orbits_json(&input, &batch).expect("write the input");
    let out = tmp.path().join("out");
    let run = run_cli(&[
        "--data-dir",
        &data.display().to_string(),
        "propagate",
        "--force-model",
        "approximate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        "57000",
        "--scale",
        "tdb",
        "--out-dir",
        &out.display().to_string(),
        "--format",
        format,
    ]);
    assert!(
        run.status.success(),
        "the CLI propagate failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let path = out.join(format!("events.{ext}"));
    match format {
        "parquet" => {
            let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                std::fs::File::open(&path).expect("events file"),
            )
            .expect("parquet")
            .build()
            .expect("reader");
            let mut rows = Vec::new();
            for batch in reader {
                let b = batch.expect("batch");
                let col = |n: &str| {
                    b.column_by_name(n)
                        .unwrap_or_else(|| panic!("no {n} column"))
                };
                let s = |n: &str| {
                    col(n)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap()
                        .clone()
                };
                let (t, o, ob) = (s("event_type"), s("orbit_id"), s("object_id"));
                let e = col("epoch_mjd_tdb")
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .clone();
                for i in 0..b.num_rows() {
                    assert!(!e.is_null(i));
                    rows.push((
                        t.value(i).to_string(),
                        o.value(i).to_string(),
                        ob.value(i).to_string(),
                        e.value(i),
                    ));
                }
            }
            rows
        }
        "json" => {
            let v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).expect("events file")).expect("json");
            v.as_array()
                .expect("rows")
                .iter()
                .map(|r| {
                    (
                        r["event_type"].as_str().unwrap().to_string(),
                        r["orbit_id"].as_str().unwrap().to_string(),
                        r["object_id"].as_str().unwrap().to_string(),
                        r["epoch_mjd_tdb"].as_f64().unwrap(),
                    )
                })
                .collect()
        }
        _ => {
            let text = std::fs::read_to_string(&path).expect("events file");
            let mut lines = text.lines();
            let header: Vec<&str> = lines.next().expect("header").split(',').collect();
            let at = |n: &str| {
                header
                    .iter()
                    .position(|h| *h == n)
                    .unwrap_or_else(|| panic!("no {n} column"))
            };
            let (t, o, ob, e) = (
                at("event_type"),
                at("orbit_id"),
                at("object_id"),
                at("epoch_mjd_tdb"),
            );
            lines
                .map(|l| {
                    let f: Vec<&str> = l.split(',').collect();
                    (
                        f[t].to_string(),
                        f[o].to_string(),
                        f[ob].to_string(),
                        f[e].parse().unwrap(),
                    )
                })
                .collect()
        }
    }
}

#[test]
fn the_cli_events_file_holds_every_event_the_library_delivers() {
    let data = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    let want = library_events(&data);
    assert!(
        want.iter().any(|e| e.0 == "capture_episode"),
        "the run has no capture episode, so it proves nothing"
    );
    for (format, ext) in [("parquet", "parquet"), ("json", "json"), ("csv", "csv")] {
        let got = cli_events(format, ext);
        assert_eq!(
            got.len(),
            want.len(),
            "{format}: the file holds {} events, the library delivered {}",
            got.len(),
            want.len()
        );
        // The library run names its orbit positionally; the file carries the
        // ids of the input batch, checked below.
        let strip = |v: &[(String, String, String, f64)]| -> Vec<(String, f64)> {
            v.iter().map(|e| (e.0.clone(), e.3)).collect()
        };
        assert!(
            strip(&got) == strip(&want),
            "{format}: the file's events (type, epoch) differ from the library's"
        );
        assert!(
            got.iter().all(|e| e.1 == "cd3" && e.2 == "cd3"),
            "{format}: an event lost its object id"
        );
    }
}
