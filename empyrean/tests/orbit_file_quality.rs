//! An orbit file whose stored covariance quality contradicts its matrix is
//! refused, by name, in every format.
//!
//! The quality tag (positive definite, or positive semidefinite with its rank
//! and null axes) is derived from the stored triangle on every read. A file
//! whose tag disagrees is corrupt or foreign: parquet, JSON and CSV all
//! refuse it, naming the orbit, never re-tag it in silence and never keep the
//! false tag. A file this product wrote reads back, including one whose
//! matrix is singular to rounding.
//!
//! Needs the registered kernel set only through the library's own startup
//! (`EMPYREAN_DATA_DIR`); fails, loudly, without it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array};
use arrow::compute::cast;
use arrow::record_batch::RecordBatch;
use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_quality_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn batch_of(id: &str, cov: [[f64; 6]; 6]) -> OrbitBatch {
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(60000.0),
        [1.0, 0.1, 0.05, -0.005, 0.015, 0.001],
        Frame::ICRF,
        Origin::SUN,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(state).with_orbit_id(id).with_object_id(id);
    OrbitBatch::new(
        vec![orbit],
        vec![id.to_string()],
        vec![Some(id.to_string())],
    )
    .expect("batch")
}

/// A positive-definite diagonal covariance.
fn diagonal() -> [[f64; 6]; 6] {
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-10 } else { 1e-16 };
    }
    cov
}

/// A covariance whose last two axes are correlated at `rho`: singular to
/// rounding when `rho` is within an ulp or two of 1.
fn nearly_singular(rho: f64) -> [[f64; 6]; 6] {
    let mut cov = diagonal();
    cov[4][4] = 1e-16;
    cov[5][5] = 1e-16;
    cov[4][5] = rho * 1e-16;
    cov[5][4] = rho * 1e-16;
    cov
}

const FORMATS: [&str; 3] = ["parquet", "json", "csv"];

fn write(fmt: &str, path: &Path, batch: &OrbitBatch) {
    match fmt {
        "parquet" => empyrean::write_orbits_parquet(path, batch),
        "json" => empyrean::write_orbits_json(path, batch),
        _ => empyrean::write_orbits_csv(path, batch),
    }
    .unwrap_or_else(|e| panic!("write {fmt}: {e}"));
}

// The error is the crate's own; its size is not this file's to change.
#[allow(clippy::result_large_err)]
fn read(fmt: &str, path: &Path) -> empyrean::Result<OrbitBatch> {
    match fmt {
        "parquet" => empyrean::read_orbits_parquet(path),
        "json" => empyrean::read_orbits_json(path),
        _ => empyrean::read_orbits_csv(path),
    }
}

/// State a false tag in the file: positive semidefinite, rank 5, one null axis.
fn tamper(fmt: &str, path: &Path) {
    match fmt {
        "json" => {
            let mut rows: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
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

#[test]
fn a_tag_that_contradicts_its_matrix_is_refused_by_name_in_every_format() {
    let dir = tmp_dir("tamper");
    for fmt in FORMATS {
        let path = dir.join(format!("orbit.{fmt}"));
        write(fmt, &path, &batch_of("QUAL1", diagonal()));
        read(fmt, &path).unwrap_or_else(|e| panic!("{fmt}: the untouched file reads: {e}"));
        tamper(fmt, &path);
        let err = read(fmt, &path)
            .err()
            .unwrap_or_else(|| panic!("{fmt}: a false quality tag was accepted"))
            .to_string();
        assert!(
            err.contains("QualityMismatch") && err.contains("QUAL1"),
            "{fmt}: the refusal names the cause and the orbit: {err}"
        );
    }
}

/// The tag is a function of the stored triangle, which every format keeps to
/// the bit, so a file this product wrote reads back wherever it is read, a
/// matrix singular to rounding included: the sweep covers the correlations
/// a few ulps either side of 1, where the classification is most delicate.
#[test]
fn a_matrix_singular_to_rounding_reads_back_in_every_format() {
    let dir = tmp_dir("rounding");
    let ulp = f64::EPSILON / 2.0;
    for k in -6i32..=6 {
        let rho = 1.0 + f64::from(k) * ulp;
        for fmt in FORMATS {
            let path = dir.join(format!("orbit_{k}.{fmt}"));
            write(fmt, &path, &batch_of("ROUND", nearly_singular(rho)));
            read(fmt, &path)
                .unwrap_or_else(|e| panic!("{fmt}, correlation 1 + {k} ulp: refused: {e}"));
        }
    }
}
