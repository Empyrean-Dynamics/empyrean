//! ADES `rmsTime` and `precTime` through the Rust wrapper.
//!
//! The fit carries a row's stated clock error and its stamp's precision into
//! the row's weight through the object's sky rate. Both are read from PSV,
//! handed to the engine unchanged, reported on every residual row with the
//! sigmas before and after the timing terms, written to the residual files,
//! and refused by name, with the row, when not positive.
//!
//! The arc is the weights arc (`empyrean-c/tests/fixtures/weights_arc.psv`)
//! with the two columns appended by the test: data row 0 states 0.5 s and 10
//! millionths of a day; after it every even row states a 30 s clock error and
//! every third row a stamp of 1000 millionths of a day. The same arc is fitted
//! at the C ABI against core's own fit, and through Python and the CLI.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use arrow::array::{Array, Float64Array};
use empyrean::{Context, DetermineResult, ODConfig, ObservationResidual};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn weights_arc() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/weights_arc.psv");
    std::fs::read_to_string(path).expect("read the weights arc")
}

/// The weights arc with `rmsTime` and `precTime` appended (see the module
/// docs); data row 0 states `first`.
fn timing_arc(first: (&str, &str)) -> String {
    let mut out = Vec::new();
    for (i, line) in weights_arc().lines().enumerate() {
        out.push(match i {
            0 => line.to_string(),
            1 => format!("{line}|rmsTime|precTime"),
            2 => format!("{line}|{}|{}", first.0, first.1),
            _ => {
                let k = i - 2;
                let rms = if k % 2 == 0 { "30" } else { "" };
                let prec = if k % 3 == 0 { "1000" } else { "" };
                format!("{line}|{rms}|{prec}")
            }
        });
    }
    out.join("\n") + "\n"
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_timing_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

/// Write `text` to a file and fit what the reader reads back from it.
fn fit_file(ctx: &Context, dir: &std::path::Path, name: &str, text: &str) -> DetermineResult {
    let path = dir.join(name);
    std::fs::write(&path, text).expect("write the arc");
    let obs = ctx
        .read_ades(path.to_str().expect("UTF-8 path"))
        .expect("read the arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine");
    let entry = results.iter().next().expect("one object");
    entry
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message))
}

#[test]
fn the_reader_reads_both_columns_and_leaves_an_unstated_one_absent() {
    let ctx = context();
    let dir = tmp_dir("read");
    let path = dir.join("timing.psv");
    std::fs::write(&path, timing_arc(("0.5", "10"))).expect("write");
    let obs: Vec<_> = ctx
        .read_ades(path.to_str().unwrap())
        .expect("read")
        .iter()
        .collect();
    assert_eq!(obs[0].rms_time_s, Some(0.5));
    assert_eq!(obs[0].prec_time_microday, Some(10.0));
    assert_eq!((obs[1].rms_time_s, obs[1].prec_time_microday), (None, None));
    assert_eq!(obs[2].rms_time_s, Some(30.0));
    assert_eq!(obs[3].prec_time_microday, Some(1000.0));

    // Through the wrapper's own array and back out of the engine's copy.
    let again: Vec<_> = empyrean::Observations::from_array(&obs)
        .expect("from the wrapper's rows")
        .iter()
        .collect();
    for (i, (a, b)) in obs.iter().zip(again.iter()).enumerate() {
        assert_eq!(a.rms_time_s, b.rms_time_s, "row {i}");
        assert_eq!(a.prec_time_microday, b.prec_time_microday, "row {i}");
    }
}

/// The stated time errors reach the weight (every row reports them) and move
/// the fitted orbit; the residual files carry the five time columns.
#[test]
fn a_stated_time_error_moves_the_fit_and_reaches_every_residual_file() {
    let ctx = context();
    let dir = tmp_dir("fit");
    let timed = fit_file(&ctx, &dir, "timing.psv", &timing_arc(("0.5", "10")));
    let plain = fit_file(&ctx, &dir, "plain.psv", &weights_arc());

    let r = &timed.residuals;
    assert_eq!(r[0].rms_time_s, Some(0.5));
    assert_eq!(r[0].stamp_resolution_s, Some(10.0 * 0.0864));
    assert_eq!(r[1].rms_time_s, None, "a row that states none has none");
    assert!(
        r[1].stamp_resolution_s.is_some(),
        "the stamp's digits set it"
    );
    assert!(r[2].sigma_ra_used_arcsec > r[2].sigma_ra_pre_timing_arcsec);
    assert!(r.iter().all(|o| o.sigma_radar_pre_timing.is_none()));
    // Without the columns the rows report no stated clock error.
    assert!(plain.residuals.iter().all(|o| o.rms_time_s.is_none()));

    let (a, b) = (timed.orbit.state.elements, plain.orbit.state.elements);
    let moved = (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
    assert!(
        moved > 1e-9,
        "the stated time errors move the fit by {moved} au"
    );

    // Each residual file carries the columns, as the rows state them.
    let parquet = dir.join("residuals.parquet");
    empyrean::write_residuals_parquet(&parquet, r).expect("write parquet");
    let file = std::fs::File::open(&parquet).expect("open");
    let batch = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet")
        .build()
        .expect("reader")
        .next()
        .expect("a batch")
        .expect("batch");
    let col = |name: &str| -> Vec<Option<f64>> {
        let a = batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("column {name}"))
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("f64");
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i)))
            .collect()
    };
    let want = |f: &dyn Fn(&ObservationResidual) -> Option<f64>| -> Vec<Option<f64>> {
        r.iter().map(f).collect()
    };
    assert_eq!(col("rms_time_s"), want(&|o| o.rms_time_s));
    assert_eq!(col("stamp_resolution_s"), want(&|o| o.stamp_resolution_s));
    assert_eq!(
        col("sigma_ra_pre_timing_arcsec"),
        want(&|o| Some(o.sigma_ra_pre_timing_arcsec))
    );
    assert_eq!(
        col("sigma_dec_pre_timing_arcsec"),
        want(&|o| Some(o.sigma_dec_pre_timing_arcsec))
    );
    assert_eq!(col("sigma_radar_pre_timing"), vec![None; r.len()]);

    let csv = dir.join("residuals.csv");
    empyrean::write_residuals_csv(&csv, r).expect("write csv");
    let text = std::fs::read_to_string(&csv).expect("read csv");
    let header: Vec<&str> = text.lines().next().unwrap().split(',').collect();
    let at = |name: &str| header.iter().position(|h| *h == name).expect(name);
    let first: Vec<&str> = text.lines().nth(1).unwrap().split(',').collect();
    assert_eq!(first[at("rms_time_s")].parse::<f64>().unwrap(), 0.5);
    assert_eq!(
        first[at("stamp_resolution_s")].parse::<f64>().unwrap(),
        10.0 * 0.0864
    );
    assert!(header.contains(&"sigma_ra_pre_timing_arcsec"));

    let json = dir.join("residuals.json");
    empyrean::write_residuals_json(&json, r).expect("write json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).expect("json");
    let row0 = v
        .as_array()
        .and_then(|a| a.first())
        .or_else(|| v.get("rows").and_then(|a| a.get(0)))
        .expect("a first row");
    assert_eq!(row0["rms_time_s"].as_f64(), Some(0.5));
    assert_eq!(row0["stamp_resolution_s"].as_f64(), Some(10.0 * 0.0864));
}

/// A stated `rmsTime` or `precTime` that is not positive refuses the object
/// as an invalid observation uncertainty, naming row 0 and the value.
#[test]
fn a_time_error_that_is_not_positive_is_refused_with_its_row() {
    let ctx = context();
    let dir = tmp_dir("refuse");
    for (first, needle) in [
        (("0", ""), "reported rmsTime must be > 0"),
        (("-1", ""), "reported rmsTime must be > 0"),
        (("", "0"), "reported precTime must be > 0"),
        (("", "-2"), "reported precTime must be > 0"),
    ] {
        let path = dir.join("bad.psv");
        std::fs::write(&path, timing_arc(first)).expect("write");
        let obs = ctx.read_ades(path.to_str().unwrap()).expect("read");
        let results = ctx.determine(&obs, None, &ODConfig::default());
        let failure = match results {
            Ok(r) => r
                .iter()
                .next()
                .expect("one object")
                .outcome
                .clone()
                .expect_err("the object is refused"),
            Err(e) => panic!("the call refused instead of the object: {e}"),
        };
        assert_eq!(
            failure.od_error,
            Some(empyrean::ODError::InvalidObservationUncertainty),
            "{first:?}: {}",
            failure.message
        );
        assert!(
            failure.message.contains("observation row 0"),
            "{}",
            failure.message
        );
        assert!(failure.message.contains(needle), "{}", failure.message);
    }
}
