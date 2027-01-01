//! A raw C client of the C ABI.
//!
//! Compiles `tests/c/raw_abi.c` with the system C compiler against the
//! generated `include/empyrean.h`, links the built `libempyrean`, and runs
//! it. The program calls the exported symbols directly (no Rust wrapper) and
//! pins, from the C compiler's side, the layouts of the structs this release
//! changed. The Rust-side `changed_wire_layouts_are_pinned_by_size_and_offset`
//! pins the same numbers from the other side.
//!
//! The library is found through `EMPYREAN_LIB_DIR` (the directory holding
//! `libempyrean.{dylib,so}`), else in the directories above the test
//! executable. A missing library or compiler fails the test: a build that
//! cannot run the check has not passed it.

use std::path::{Path, PathBuf};
use std::process::Command;

fn lib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libempyrean.dylib"
    } else {
        "libempyrean.so"
    }
}

fn lib_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("EMPYREAN_LIB_DIR") {
        let dir = PathBuf::from(dir);
        assert!(
            dir.join(lib_name()).exists(),
            "EMPYREAN_LIB_DIR={} holds no {}; build it with `cargo build -p empyrean-c`",
            dir.display(),
            lib_name()
        );
        return dir;
    }
    let exe = std::env::current_exe().expect("test executable path");
    // The library sits in the profile directory (`target/<profile>`). How deep
    // below it cargo puts a test binary differs between cargo versions, so look
    // in each directory above the binary's own.
    exe.ancestors()
        .skip(2)
        .find(|dir| dir.join(lib_name()).exists())
        .unwrap_or_else(|| {
            panic!(
                "no {} above the test binary {}; build it with `cargo build -p empyrean-c` \
                 or set EMPYREAN_LIB_DIR",
                lib_name(),
                exe.display()
            )
        })
        .to_path_buf()
}

#[test]
fn a_raw_c_program_sees_the_changed_layouts_and_the_time_conversion() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let include = manifest.join("../include");
    let source = manifest.join("tests/c/raw_abi.c");
    let lib = lib_dir();
    let out_dir = std::env::temp_dir().join(format!("empyrean_raw_c_abi_{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).expect("temp dir");
    let exe = out_dir.join("raw_abi");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compile = Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Werror", "-I"])
        .arg(&include)
        .arg(&source)
        .arg("-L")
        .arg(&lib)
        .arg("-lempyrean")
        .arg(format!("-Wl,-rpath,{}", lib.display()))
        .arg("-lm")
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap_or_else(|e| panic!("cannot run the C compiler `{cc}`: {e}"));
    assert!(
        compile.status.success(),
        "the raw C client does not compile against include/empyrean.h:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let files = out_dir.join("events");
    std::fs::create_dir_all(&files).expect("events dir");
    let run = Command::new(&exe)
        .env("EMPYREAN_RAW_FIXTURES", manifest.join("tests/fixtures"))
        .env("EMPYREAN_RAW_OUT", &files)
        .output()
        .expect("run the raw C client");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "the raw C client reported failures:\n{stdout}\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        stdout.contains("raw_abi: 0 failure(s)"),
        "the raw C client did not report its tally:\n{stdout}"
    );
    events_files::check(&include, &files);
    fit_tables::check(&files);
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// The events files the raw C client wrote: every field of `EmpyreanEvent`,
/// read from the header, is a column of the parquet, JSON and CSV files and
/// holds the value the client set.
mod events_files {
    use std::collections::BTreeMap;
    use std::path::Path;

    use arrow::array::{Array, Float64Array, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::DataType;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    #[derive(Debug, Clone, PartialEq)]
    enum Cell {
        Num(f64),
        Text(String),
    }

    /// The fields of `struct EmpyreanEvent`, in declaration order, as
    /// (C type, name), with the comments removed.
    fn header_fields(include: &Path) -> Vec<(String, String)> {
        let h = std::fs::read_to_string(include.join("empyrean.h")).expect("header");
        let start = h
            .find("struct EmpyreanEvent {")
            .expect("struct EmpyreanEvent");
        let end = start + h[start..].find("};").expect("end of struct");
        let mut body = String::new();
        let mut rest = &h[start..end];
        while let Some(a) = rest.find("/*") {
            body.push_str(&rest[..a]);
            let b = rest[a..].find("*/").expect("end of comment") + a + 2;
            rest = &rest[b..];
        }
        body.push_str(rest);
        body.lines()
            .filter_map(|l| {
                let l = l.trim().strip_suffix(';')?;
                let (ty, name) = l.rsplit_once([' ', '*'])?;
                let ty = if l.contains('*') { "char *" } else { ty.trim() };
                Some((ty.to_string(), name.trim().to_string()))
            })
            .collect()
    }

    fn expected(fields: &[(String, String)], r: usize) -> BTreeMap<String, Cell> {
        let mut m = BTreeMap::new();
        m.insert("event_type".into(), Cell::Text(format!("type_{r}")));
        m.insert("orbit_id".into(), Cell::Text(format!("orbit-{r}")));
        m.insert(
            "object_id".into(),
            Cell::Text(if r == 2 {
                String::new()
            } else {
                format!("object-{r}")
            }),
        );
        m.insert(
            "body".into(),
            Cell::Text(if r == 2 {
                String::new()
            } else {
                "Earth".into()
            }),
        );
        m.insert("detail".into(), Cell::Text(format!("detail {r}")));
        let numeric = fields.iter().filter(|(t, _)| t != "char *");
        for (k, (ty, name)) in numeric.enumerate() {
            let v = if r == 2 {
                match ty.as_str() {
                    "double" => f64::NAN,
                    // The 0xFF "not applicable" tag is -1 in a file.
                    "uint8_t" => -1.0,
                    _ if name == "capture_criterion" => 0.0,
                    _ => -1.0,
                }
            } else {
                (100 * r + k) as f64
            };
            m.insert(name.clone(), Cell::Num(v));
        }
        m
    }

    fn same(a: &Cell, b: &Cell) -> bool {
        match (a, b) {
            (Cell::Num(x), Cell::Num(y)) => (x.is_nan() && y.is_nan()) || x == y,
            _ => a == b,
        }
    }

    fn read_parquet(path: &Path) -> Vec<BTreeMap<String, Cell>> {
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let mut rows = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            for r in 0..batch.num_rows() {
                let mut row = BTreeMap::new();
                for (f, col) in batch.schema().fields().iter().zip(batch.columns()) {
                    let cell = match f.data_type() {
                        DataType::Utf8 => Cell::Text(
                            col.as_any()
                                .downcast_ref::<StringArray>()
                                .unwrap()
                                .value(r)
                                .into(),
                        ),
                        DataType::Float64 => Cell::Num(
                            col.as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap()
                                .value(r),
                        ),
                        DataType::Int32 => Cell::Num(f64::from(
                            col.as_any().downcast_ref::<Int32Array>().unwrap().value(r),
                        )),
                        DataType::Int64 => Cell::Num(
                            col.as_any().downcast_ref::<Int64Array>().unwrap().value(r) as f64,
                        ),
                        other => panic!("{}: unexpected column type {other:?}", f.name()),
                    };
                    row.insert(f.name().to_string(), cell);
                }
                rows.push(row);
            }
        }
        rows
    }

    fn read_json(path: &Path) -> Vec<BTreeMap<String, Cell>> {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).expect("json");
        v.as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_object()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| {
                        let cell = match v {
                            serde_json::Value::String(s) => Cell::Text(s.clone()),
                            serde_json::Value::Number(n) => Cell::Num(n.as_f64().unwrap()),
                            serde_json::Value::Null => Cell::Num(f64::NAN),
                            other => panic!("{k}: unexpected json value {other:?}"),
                        };
                        (k.clone(), cell)
                    })
                    .collect()
            })
            .collect()
    }

    fn read_csv(path: &Path) -> Vec<BTreeMap<String, Cell>> {
        let mut rdr = csv::Reader::from_path(path).unwrap();
        let header: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
        rdr.records()
            .map(|rec| {
                let rec = rec.unwrap();
                header
                    .iter()
                    .zip(rec.iter())
                    .map(|(k, v)| {
                        let cell = match v.parse::<f64>() {
                            Ok(x) if !v.is_empty() => Cell::Num(x),
                            _ => Cell::Text(v.to_string()),
                        };
                        (k.clone(), cell)
                    })
                    .collect()
            })
            .collect()
    }

    pub fn check(include: &Path, dir: &Path) {
        let fields = header_fields(include);
        // The struct's text fields are the five the driver checks by name.
        let text: Vec<&str> = fields
            .iter()
            .filter(|(t, _)| t == "char *")
            .map(|(_, n)| n.as_str())
            .collect();
        assert_eq!(
            text,
            ["event_type", "orbit_id", "object_id", "body", "detail"],
            "the struct's text fields changed: {fields:?}"
        );
        // The client sets exactly the struct's numeric fields.
        let set = std::fs::read_to_string(dir.join("fields.txt")).expect("fields.txt");
        let set: Vec<&str> = set.lines().map(|l| l.split(' ').next().unwrap()).collect();
        // The count is the fields the client sets and the five it writes as
        // text, read against the header: a field added to the struct and not
        // to the client (or the reverse) changes one side and fails here, with
        // no number to keep in step by hand.
        assert_eq!(
            fields.len(),
            set.len() + text.len(),
            "struct EmpyreanEvent has {} fields in the header; the client sets {} numeric ones and \
             writes {} as text: {fields:?}",
            fields.len(),
            set.len(),
            text.len()
        );
        let want: Vec<&str> = fields
            .iter()
            .filter(|(t, _)| t != "char *")
            .map(|(_, n)| n.as_str())
            .collect();
        assert_eq!(
            set, want,
            "the raw C client does not set every field of the struct"
        );
        for (format, rows) in [
            ("parquet", read_parquet(&dir.join("events.parquet"))),
            ("json", read_json(&dir.join("events.json"))),
            ("csv", read_csv(&dir.join("events.csv"))),
        ] {
            assert_eq!(
                rows.len(),
                3,
                "{format}: the file holds {} rows of 3",
                rows.len()
            );
            for (r, row) in rows.iter().enumerate() {
                let want = expected(&fields, r);
                for (col, cell) in &want {
                    let have = row
                        .get(col)
                        .unwrap_or_else(|| panic!("{format}: row {r} has no `{col}` column"));
                    assert!(
                        same(cell, have),
                        "{format}: row {r} column `{col}`: set {cell:?}, file holds {have:?}"
                    );
                }
                assert_eq!(
                    row.len(),
                    want.len(),
                    "{format}: row {r} has unexplained columns"
                );
            }
        }
    }
}

/// The nuisance tables the raw C client wrote from a delivered fit: seven
/// nuisance parameters (two stations with two axes each, three TT minus UT1
/// windows) and three window offsets, in every format, each row whole.
mod fit_tables {
    use std::path::Path;

    use arrow::array::{Array, Float64Array, LargeListArray, ListArray, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn csv_rows(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
        let mut rdr =
            csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let head = rdr.headers().unwrap().iter().map(str::to_string).collect();
        let rows = rdr
            .records()
            .map(|r| r.unwrap().iter().map(str::to_string).collect())
            .collect();
        (head, rows)
    }

    pub fn check(dir: &Path) {
        // Nuisance covariance: the matrix is symmetric, row i of the file is
        // row i of the matrix, and the cross has the solved width.
        let (head, rows) = csv_rows(&dir.join("nuisance_covariance.csv"));
        assert_eq!(
            head,
            [
                "orbit_id",
                "column",
                "kind",
                "window_index",
                "obs_code",
                "unit",
                "cov_row",
                "cov_solved"
            ]
        );
        assert_eq!(rows.len(), 7);
        let cov: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| serde_json::from_str(&r[6]).unwrap())
            .collect();
        for (i, row) in cov.iter().enumerate() {
            assert_eq!(row.len(), 7);
            assert!(row[i] > 0.0, "variance of column {i}");
            for (j, v) in row.iter().enumerate() {
                assert_eq!(*v, cov[j][i], "symmetry at ({i}, {j})");
            }
            let cross: Vec<f64> = serde_json::from_str(&rows[i][7]).unwrap();
            assert_eq!(cross.len(), 6);
        }
        let kinds: Vec<&str> = rows.iter().map(|r| r[2].as_str()).collect();
        assert_eq!(
            kinds,
            [
                "station_ra",
                "station_dec",
                "station_ra",
                "station_dec",
                "tt_minus_ut1_window",
                "tt_minus_ut1_window",
                "tt_minus_ut1_window"
            ]
        );
        assert_eq!(rows[0][4], "675");
        assert_eq!(rows[0][3], "", "a station column has no window");
        assert_eq!(rows[4][4], "", "a window column has no station");
        assert!(rows.iter().all(|r| r[0] == "SYN1960"));

        let (head, offsets) = csv_rows(&dir.join("tt_minus_ut1_offsets.csv"));
        assert!(
            head.contains(&"offset_s".to_string())
                && head.contains(&"orbit_conditioning".to_string())
        );
        assert_eq!(offsets.len(), 3);
        let col = |n: &str| head.iter().position(|h| h == n).unwrap();
        for (k, row) in offsets.iter().enumerate() {
            assert_eq!(row[col("nuisance_column")], (4 + k).to_string());
            assert_eq!(row[col("orbit_conditioning")], "marginalized");
            let sigma: f64 = row[col("sigma_s")].parse().unwrap();
            assert!((sigma - cov[4 + k][4 + k].sqrt()).abs() < 1e-12);
        }

        // Parquet and JSON hold the same rows.
        let batches: Vec<_> = ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(dir.join("nuisance_covariance.parquet")).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 7);
        let b = &batches[0];
        let kind = b
            .column_by_name("kind")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(kind.value(4), "tt_minus_ut1_window");
        let list = b.column_by_name("cov_row").unwrap();
        let first = if let Some(l) = list.as_any().downcast_ref::<ListArray>() {
            l.value(0)
        } else {
            list.as_any()
                .downcast_ref::<LargeListArray>()
                .unwrap()
                .value(0)
        };
        assert_eq!(
            first
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .to_vec(),
            cov[0]
        );
        let json: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(dir.join("tt_minus_ut1_offsets.json")).unwrap())
                .unwrap();
        assert_eq!(json.len(), 3);
        let pq: usize = ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(dir.join("tt_minus_ut1_offsets.parquet")).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap()
        .map(|b| b.unwrap().num_rows())
        .sum();
        assert_eq!(pq, 3);
    }
}
