//! Shared by the command-line tests that compare a command with the library
//! call that does the same thing: the data directory, the binary, scratch
//! folders, made-up orbits, and a reader that turns a parquet, JSON or CSV
//! table into named columns of values so the three formats compare alike.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};
use serde_json::Value;

pub const FORMATS: [&str; 3] = ["parquet", "json", "csv"];

pub fn data_dir() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    assert!(dir.join("de440.bsp").exists(), "no de440.bsp in {dir:?}");
    dir
}

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-py/tests/fixtures")
        .join(name)
}

/// Run the binary offline against the registered data.
pub fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args([
            "--data-dir",
            &data_dir().display().to_string(),
            "--no-refresh",
        ])
        .args(args)
        .env("EMPYREAN_OFFLINE", "1")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

pub fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

pub fn ok(o: &Output) {
    assert!(o.status.success(), "the command failed:\n{}", stderr(o));
}

pub fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_cli_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

pub fn s(p: &Path) -> String {
    p.display().to_string()
}

/// A made-up orbit with a diagonal covariance, near the Earth's distance.
pub fn orbit(id: &str, shift: f64) -> Orbit {
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-10 } else { 1e-16 };
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60000.0),
        [1.0 + shift, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::ICRF,
        Origin::SUN,
    )
    .with_covariance(cov);
    Orbit::new(state).with_orbit_id(id).with_object_id(id)
}

pub fn write_orbits(dir: &Path, orbits: Vec<Orbit>) -> PathBuf {
    let ids: Vec<String> = orbits.iter().map(|o| o.orbit_id.clone().unwrap()).collect();
    let objs = ids.iter().cloned().map(Some).collect();
    let batch = OrbitBatch::new(orbits, ids, objs).expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits");
    path
}

/// Where the parity numbers go, when the run asks for them.
pub fn parity_line(command: &str, format: &str, rows: usize, largest: f64) {
    if let Ok(path) = std::env::var("PARITY_LOG") {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("open the parity log");
        writeln!(f, "{command}\t{format}\t{rows}\t{largest:e}").unwrap();
    }
}

/// A table read from a file: columns by name, one value per row. A parquet
/// null, a JSON `null` and an empty CSV field are all `Null`.
#[derive(Debug, Default)]
pub struct Read {
    pub rows: usize,
    pub columns: BTreeMap<String, Vec<Value>>,
}

impl Read {
    pub fn f64s(&self, name: &str) -> Vec<f64> {
        self.col(name)
            .iter()
            .map(|v| match v {
                Value::Null => f64::NAN,
                Value::String(t) => t.parse().unwrap_or(f64::NAN),
                v => v
                    .as_f64()
                    .unwrap_or_else(|| panic!("{name}: {v} is not a number")),
            })
            .collect()
    }
    /// A list-of-numbers column: one `Vec` per row (a CSV cell holds it as JSON text).
    pub fn list_f64s(&self, name: &str) -> Vec<Vec<f64>> {
        self.col(name)
            .iter()
            .map(|v| {
                let v = match v {
                    Value::String(t) => serde_json::from_str(t).unwrap_or(Value::Null),
                    v => v.clone(),
                };
                v.as_array()
                    .unwrap_or_else(|| panic!("{name}: {v} is not a list"))
                    .iter()
                    .map(|x| x.as_f64().unwrap_or(f64::NAN))
                    .collect()
            })
            .collect()
    }
    pub fn strs(&self, name: &str) -> Vec<Option<String>> {
        self.col(name)
            .iter()
            .map(|v| match v {
                Value::Null => None,
                Value::String(t) => Some(t.clone()),
                v => Some(v.to_string()),
            })
            .collect()
    }
    pub fn col(&self, name: &str) -> &Vec<Value> {
        self.columns
            .get(name)
            .unwrap_or_else(|| panic!("no column {name}; have {:?}", self.columns.keys()))
    }
    pub fn names(&self) -> Vec<String> {
        self.columns.keys().cloned().collect()
    }
}

pub fn read_table(path: &Path) -> Read {
    match path.extension().and_then(|e| e.to_str()) {
        Some("json") => {
            let rows: Vec<Value> =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let mut out = Read {
                rows: rows.len(),
                ..Read::default()
            };
            if let Some(Value::Object(first)) = rows.first() {
                for k in first.keys() {
                    out.columns.insert(
                        k.clone(),
                        rows.iter().map(|r| r[k.as_str()].clone()).collect(),
                    );
                }
            }
            out
        }
        Some("csv") => {
            let mut rdr = csv::Reader::from_path(path).unwrap();
            let names: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
            let mut out = Read::default();
            for n in &names {
                out.columns.insert(n.clone(), Vec::new());
            }
            for rec in rdr.records() {
                let rec = rec.unwrap();
                out.rows += 1;
                for (n, f) in names.iter().zip(rec.iter()) {
                    let v = if f.is_empty() {
                        Value::Null
                    } else if let Ok(x) = f.parse::<f64>() {
                        // A whole number stays a number; NaN is a number here.
                        serde_json::Number::from_f64(x)
                            .map_or(Value::String(f.into()), Value::Number)
                    } else if f == "true" || f == "false" {
                        Value::Bool(f == "true")
                    } else if f.starts_with('[') {
                        serde_json::from_str(f).unwrap_or(Value::String(f.into()))
                    } else {
                        Value::String(f.into())
                    };
                    out.columns.get_mut(n).unwrap().push(v);
                }
            }
            out
        }
        Some("parquet") => read_parquet(path),
        other => panic!("cannot read a table with extension {other:?}"),
    }
}

fn read_parquet(path: &Path) -> Read {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{DataType, Float64Type, Int64Type, UInt64Type};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = std::fs::File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut out = Read::default();
    for batch in reader {
        let batch = batch.unwrap();
        out.rows += batch.num_rows();
        for (i, field) in batch.schema().fields().iter().enumerate() {
            let a = batch.column(i);
            let col = out.columns.entry(field.name().clone()).or_default();
            for r in 0..a.len() {
                let v = if a.is_null(r) {
                    Value::Null
                } else {
                    match field.data_type() {
                        DataType::Float64 => {
                            let x = a.as_primitive::<Float64Type>().value(r);
                            serde_json::Number::from_f64(x)
                                .map_or(Value::String("NaN".into()), Value::Number)
                        }
                        DataType::UInt8 => {
                            Value::from(a.as_primitive::<arrow::datatypes::UInt8Type>().value(r))
                        }
                        DataType::UInt32 => {
                            Value::from(a.as_primitive::<arrow::datatypes::UInt32Type>().value(r))
                        }
                        DataType::Int32 => {
                            Value::from(a.as_primitive::<arrow::datatypes::Int32Type>().value(r))
                        }
                        DataType::Int64 => Value::from(a.as_primitive::<Int64Type>().value(r)),
                        DataType::UInt64 => Value::from(a.as_primitive::<UInt64Type>().value(r)),
                        DataType::Boolean => Value::Bool(a.as_boolean().value(r)),
                        DataType::LargeUtf8 => Value::String(a.as_string::<i64>().value(r).into()),
                        DataType::Utf8 => Value::String(a.as_string::<i32>().value(r).into()),
                        DataType::LargeList(_) | DataType::List(_) => {
                            let l = if matches!(field.data_type(), DataType::List(_)) {
                                a.as_list::<i32>().value(r)
                            } else {
                                a.as_list::<i64>().value(r)
                            };
                            if let Some(f) = l.as_primitive_opt::<Float64Type>() {
                                Value::Array(f.values().iter().map(|x| Value::from(*x)).collect())
                            } else {
                                Value::Array(
                                    l.as_string::<i64>()
                                        .iter()
                                        .map(|x| Value::from(x.unwrap_or("")))
                                        .collect(),
                                )
                            }
                        }
                        other => panic!("column {}: unhandled type {other}", field.name()),
                    }
                };
                col.push(v);
            }
        }
    }
    out
}

/// The largest absolute difference between two number lists of equal length;
/// NaN against NaN is a difference of zero, NaN against a number is infinite.
pub fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "row counts differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| match (x.is_nan(), y.is_nan()) {
            (true, true) => 0.0,
            (false, false) => (x - y).abs(),
            _ => f64::INFINITY,
        })
        .fold(0.0, f64::max)
}

// ── A running daemon ────────────────────────────────────────────────

use std::io::{BufRead, BufReader};
use std::process::Stdio;

/// The daemon, killed when the test ends however it ends.
pub struct Daemon(std::process::Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A short private HOME: a unix socket path is limited to about a hundred
/// bytes, which the platform's long temp directory can exceed.
pub fn short_home(tag: &str) -> PathBuf {
    let dir = PathBuf::from(format!("/tmp/ec{}{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir home");
    dir
}

/// Start `empyrean serve` under `home` and wait for its "Daemon starting"
/// line, printed after the socket is bound, so no client falls back to
/// running in this process.
pub fn start_daemon(home: &Path) -> Daemon {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    let mut child = Command::new(bin)
        .args(["--data-dir", &data_dir().display().to_string(), "serve"])
        .env("HOME", home)
        .env("EMPYREAN_OFFLINE", "1")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .expect("spawn daemon");
    let mut err = BufReader::new(child.stderr.take().expect("daemon stderr"));
    let mut line = String::new();
    err.read_line(&mut line).expect("daemon first line");
    assert!(
        line.starts_with("Daemon starting"),
        "the daemon did not come up: {line}"
    );
    std::thread::spawn(move || {
        let mut sink = String::new();
        while err.read_line(&mut sink).map(|n| n > 0).unwrap_or(false) {
            sink.clear();
        }
    });
    // The context is loaded before the first request is read; wait for it
    // by pinging until the daemon answers (a client that cannot reach it
    // would run in this process, which the tests then refuse to count).
    Daemon(child)
}

/// A client run that may be served by the daemon at `home`: no
/// `--no-refresh` and no offline floor, which would route it in this process.
pub fn served(home: &Path, args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(["--data-dir", &data_dir().display().to_string()])
        .args(args)
        .env("HOME", home)
        .env_remove("EMPYREAN_OFFLINE")
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn client")
}

pub fn nan(v: impl Iterator<Item = Option<f64>>) -> Vec<f64> {
    v.map(|x| x.unwrap_or(f64::NAN)).collect()
}

/// Compare a column with the library's values; a null reads as NaN on both
/// sides. Returns the difference, which must be zero.
pub fn same(t: &Read, name: &str, want: Vec<f64>, diff: &mut f64) {
    let d = largest_difference(&t.f64s(name), &want);
    assert!(d == 0.0, "{name} differs by {d:e}");
    *diff = diff.max(d);
}

pub fn flags(t: &Read, name: &str) -> Vec<bool> {
    t.col(name)
        .iter()
        .map(|v| {
            v.as_bool()
                .unwrap_or_else(|| panic!("{name}: {v} is not a flag"))
        })
        .collect()
}

/// Apophis at MJD 61000 with a diagonal covariance and H, G: the one real
/// orbit the survey and plan tests use.
pub fn apophis() -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        [
            -0.07852649149069046,
            -0.8197480519020646,
            0.04189395153233909,
            0.01987510249688846,
            0.001322088445361402,
            0.0003994960444223522,
        ],
        Frame::EclipticJ2000,
        Origin::SUN,
    );
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-10 } else { 1e-16 };
    }
    state = state.with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id("apophis")
        .with_object_id("99942")
        .with_hg(19.7, 0.15)
}

/// State a false covariance quality tag in an orbit file (positive
/// semidefinite, rank 5, one null axis), whatever its format.
pub fn tamper_quality(format: &str, path: &Path) {
    use arrow::array::{ArrayRef, Int64Array};
    use arrow::compute::cast;
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::sync::Arc;
    match format {
        "json" => {
            let mut rows: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap())
                .expect("the orbit file is JSON");
            rows[0]["cov_quality"] = 1.into();
            rows[0]["cov_rank"] = 5.into();
            rows[0]["cov_null_axes"] = 32.into();
            std::fs::write(path, serde_json::to_string(&rows).unwrap()).unwrap();
        }
        "csv" => {
            let mut rdr = csv::Reader::from_path(path).unwrap();
            let header = rdr.headers().unwrap().clone();
            let rows: Vec<csv::StringRecord> = rdr.records().map(|r| r.unwrap()).collect();
            let mut wtr = csv::Writer::from_path(path).unwrap();
            wtr.write_record(&header).unwrap();
            for row in rows {
                let cells: Vec<String> = row
                    .iter()
                    .zip(header.iter())
                    .map(|(v, h)| match h {
                        "cov_quality" => "1".to_string(),
                        "cov_rank" => "5".to_string(),
                        "cov_null_axes" => "32".to_string(),
                        _ => v.to_string(),
                    })
                    .collect();
                wtr.write_record(&cells).unwrap();
            }
            wtr.flush().unwrap();
        }
        _ => {
            let file = std::fs::File::open(path).unwrap();
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
            let schema = builder.schema().clone();
            let batches: Vec<RecordBatch> = builder.build().unwrap().map(|b| b.unwrap()).collect();
            let mut out = std::fs::File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(&mut out, schema.clone(), None).unwrap();
            for batch in batches {
                let columns: Vec<ArrayRef> = schema
                    .fields()
                    .iter()
                    .zip(batch.columns())
                    .map(|(field, col)| {
                        let value = match field.name().as_str() {
                            "cov_quality" => 1,
                            "cov_rank" => 5,
                            "cov_null_axes" => 32,
                            _ => return col.clone(),
                        };
                        let ints: ArrayRef = Arc::new(Int64Array::from(vec![value; col.len()]));
                        cast(&ints, field.data_type()).unwrap()
                    })
                    .collect();
                writer
                    .write(&RecordBatch::try_new(schema.clone(), columns).unwrap())
                    .unwrap();
            }
            writer.close().unwrap();
        }
    }
}
