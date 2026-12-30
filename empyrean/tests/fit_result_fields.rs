//! A fit says how it decided: the significance test of a wider fit, the
//! geodesic-acceleration declines, the removal schedule, what it did with a
//! prior, the posterior covariance of its nuisance parameters and its TT
//! minus UT1 window offsets, in the result and in the written tables.
//!
//! Two synthetic arcs (no real object's astrometry) produce them:
//!
//! - `synng_marsden.psv`: three apparitions of a comet-like orbit whose truth
//!   carries a radial non-gravitational term. The automatic fit judges the
//!   wider fit and delivers it, so the test is on the result.
//! - `syn1960_timing.psv`: a main-belt orbit seen from two stations in
//!   1960 and 1961, below the Earth-orientation floor. With the per-station
//!   bias fit on, the fit carries a nuisance covariance (two stations, two
//!   axes each) and one TT minus UT1 offset per correlation window the arc
//!   touches.
//!
//! The tests need the registered kernel set: they fail, loudly, without it.

use std::path::{Path, PathBuf};

use arrow::array::{Array, Float64Array, Int64Array, LargeListArray, ListArray, StringArray};
use empyrean::{
    ArcTruncationOutcome, Context, DetermineResult, FitSummaryRow, NonGravModelSource,
    NonGravModelVerdict, NonGravSignificanceTest, NuisanceColumnKind, NuisanceUnit, ODConfig,
    OffsetConditioning, PriorOutcome, RejectionScheduleRun, write_nuisance_covariance_csv,
    write_nuisance_covariance_json, write_nuisance_covariance_parquet,
    write_tt_minus_ut1_offsets_csv, write_tt_minus_ut1_offsets_json,
    write_tt_minus_ut1_offsets_parquet,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures")
        .join(name)
        .to_str()
        .expect("UTF-8 path")
        .to_string()
}

fn determine(ctx: &Context, file: &str, cfg: &ODConfig) -> empyrean::DetermineResults {
    let obs = ctx.read_ades(&fixture(file)).expect("read the fixture");
    ctx.determine(&obs, None, cfg).expect("determine")
}

fn fit_of(results: &empyrean::DetermineResults) -> DetermineResult {
    results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message))
}

fn timing_config() -> ODConfig {
    ODConfig {
        fit_station_biases: true,
        ..ODConfig::default()
    }
}

#[test]
fn the_automatic_fit_reports_the_test_that_widened_it() {
    let ctx = context();
    let fit = fit_of(&determine(&ctx, "synng_marsden.psv", &ODConfig::default()));
    let sig = fit
        .non_grav_significance
        .as_ref()
        .expect("an automatic fit that judged a wider fit says so");
    assert_eq!(sig.test, NonGravSignificanceTest::CappedLikelihoodRatio);
    assert!(sig.delivered, "the data demand the wider fit");
    let statistic = sig.statistic.expect("the judgement was formed");
    let critical = sig
        .critical
        .expect("a critical value for three coefficients");
    assert!(statistic >= critical, "{statistic} against {critical}");
    assert_eq!(sig.coefficients, 3);
    assert_eq!(sig.rows, 75);
    assert!(sig.unscored.is_none() && sig.unscored_message.is_none());
    // The radial coefficient dominates; every coefficient is solved.
    assert!(sig.coefficient_snr.iter().all(Option::is_some));
    assert!(sig.coefficient_snr[0].unwrap().abs() > 10.0);
    // The capped likelihood ratio carries both scores and a cap; the radar
    // scale is absent (no radar rows), never zero.
    assert!(sig.narrow_score.unwrap() > sig.wide_score.unwrap());
    assert_eq!(sig.cap, Some(9.21));
    assert_eq!(sig.radar_scale, None);
    assert!(sig.level > 0.0 && sig.level < 1.0);
}

#[test]
fn a_fits_orbit_joint_carries_the_engines_expansion_index() {
    let ctx = context();
    let fit = fit_of(&determine(&ctx, "433_eros.psv", &ODConfig::default()));
    let joint = fit.orbit.covariance.as_ref().expect("a fit's joint");
    // The engine stamps its index on the joint it delivers: a value with its
    // kind or the named reason none was formed, never left unsaid.
    let index = joint
        .expansion_index
        .expect("the delivered joint carries the engine's expansion index");
    assert!(
        matches!(
            index,
            empyrean::ExpansionIndex::Formed(empyrean::Nonlinearity::StateExpansionWhitened { .. })
        ),
        "a fit's linear joint states a formed whitened state index, got {index:?}"
    );
}

#[test]
fn a_fit_that_judged_no_wider_fit_says_none_not_zero() {
    let ctx = context();
    let fit = fit_of(&determine(&ctx, "433_eros.psv", &ODConfig::default()));
    assert!(fit.non_grav_significance.is_none());
    // The other fields are real readings of a plain fit.
    assert_eq!(fit.geodesic_declines.count, 0);
    assert!(fit.geodesic_declines.last.is_none());
    assert_eq!(fit.rejection_schedule, RejectionScheduleRun::WorstFirst);
    assert_eq!(fit.prior_outcome, PriorOutcome::Unused);
    assert!(fit.nuisance_covariance.is_none());
    assert!(fit.tt_minus_ut1_offsets.is_empty());
}

#[test]
fn a_nuisance_fit_carries_the_covariance_and_the_window_offsets() {
    let ctx = context();
    let fit = fit_of(&determine(&ctx, "syn1960_timing.psv", &timing_config()));
    let cov = fit.nuisance_covariance.as_ref().expect("a nuisance fit");

    // Two stations with two axes each, then one column per window.
    let kinds: Vec<_> = cov.columns.iter().map(|c| c.kind).collect();
    assert_eq!(
        kinds[..4],
        [
            NuisanceColumnKind::StationRA,
            NuisanceColumnKind::StationDec,
            NuisanceColumnKind::StationRA,
            NuisanceColumnKind::StationDec
        ]
    );
    let codes: Vec<_> = cov.columns[..4]
        .iter()
        .map(|c| c.obs_code.as_deref())
        .collect();
    assert_eq!(codes, [Some("675"), Some("675"), Some("511"), Some("511")]);
    assert!(
        cov.columns[..4]
            .iter()
            .all(|c| c.unit == NuisanceUnit::Arcsec)
    );
    let windows: Vec<_> = cov.columns[4..].iter().collect();
    assert!(!windows.is_empty());
    assert!(
        windows
            .iter()
            .all(|c| c.kind == NuisanceColumnKind::TTMinusUT1Window
                && c.unit == NuisanceUnit::Seconds
                && c.window_index.is_some()
                && c.obs_code.is_none())
    );

    // The packed triangle and the cross have the sizes the columns imply,
    // the cross spans the solved width, and every diagonal is a variance.
    let n = cov.columns.len();
    assert_eq!(cov.packed.len(), n * (n + 1) / 2);
    assert_eq!(cov.solved_width, 6);
    assert_eq!(cov.solved_cross.len(), n * cov.solved_width);
    for i in 0..n {
        assert!(cov.get(i, i) > 0.0, "variance of column {i}");
        for j in 0..n {
            assert_eq!(cov.get(i, j), cov.get(j, i));
        }
        assert_eq!(cov.row(i).len(), n);
        assert_eq!(cov.cross_row(i).len(), 6);
    }

    // One offset per window column, each pointing at its column.
    assert_eq!(fit.tt_minus_ut1_offsets.len(), windows.len());
    for (offset, column) in fit.tt_minus_ut1_offsets.iter().zip(&windows) {
        assert_eq!(Some(offset.window_index), column.window_index);
        let at = cov.columns.iter().position(|c| c == *column).unwrap();
        assert_eq!(offset.nuisance_column as usize, at);
        assert_eq!(offset.orbit_conditioning, OffsetConditioning::Marginalized);
        assert!(offset.sigma_s > 0.0 && offset.n_rows_fit <= offset.n_rows);
        assert!(offset.window_end_mjd_ut > offset.window_start_mjd_ut);
        assert!(!offset.correlation_series.is_empty() && !offset.method.is_empty());
        // The sigma is the square root of the covariance diagonal.
        assert!((offset.sigma_s - cov.get(at, at).sqrt()).abs() < 1e-12);
    }
    assert_eq!(
        fit.tt_minus_ut1_offsets
            .iter()
            .map(|o| o.n_rows)
            .sum::<usize>(),
        14,
        "every row reads a window"
    );
}

#[test]
fn a_comet_fit_reports_the_path_it_took() {
    let ctx = context();
    let fit = fit_of(&determine(&ctx, "synng_marsden.psv", &ODConfig::default()));
    // The law came from the two-law comparison, which ran and scored.
    assert_eq!(
        fit.non_grav_model_source,
        Some(NonGravModelSource::FitComparison)
    );
    let cmp = fit.non_grav_model_comparison.as_ref().expect("it ran");
    assert!(cmp.verdict.is_scored(), "{:?}", cmp.verdict);
    assert!(!matches!(
        cmp.verdict,
        NonGravModelVerdict::Refused { .. } | NonGravModelVerdict::Failed { .. }
    ));
    assert_eq!(cmp.families.len(), 1);
    assert_eq!(cmp.families[0].row_count, 75);
    assert!(cmp.summed_scaled_difference.unwrap().is_finite());
    // The arc's structural fraction was far over the threshold, and the
    // wider fit was delivered.
    let t = fit.truncation_escalation.as_ref().expect("it was assessed");
    assert!(t.triggered);
    assert!(t.structural_fraction > t.structural_fraction_threshold);
    assert!(matches!(t.outcome, ArcTruncationOutcome::Delivered { .. }));
    assert_eq!(t.outcome.structural_fraction_after(), Some(0.0));
    // The other law's fit is a whole result of its own, never nested again.
    let alt = fit.alternate_law_fit.as_ref().expect("the other law's fit");
    assert!(alt.alternate_law_fit.is_none());
    assert_eq!(alt.summary.num_obs, fit.summary.num_obs);
    assert_eq!(fit.gn_rescues, 0, "zero is a count, not an absence");
    assert!(fit.ladder_merges.is_empty());

    // A fit with no non-gravitational model has none of them, and still
    // states what it did count.
    let plain = fit_of(&determine(&ctx, "syn1960_timing.psv", &timing_config()));
    assert_eq!(plain.non_grav_model_source, None);
    assert!(plain.non_grav_model_comparison.is_none());
    assert!(plain.alternate_law_fit.is_none());
    let t = plain.truncation_escalation.as_ref().expect("assessed");
    assert!(!t.triggered);
    assert_eq!(t.outcome, ArcTruncationOutcome::NotTriggered);
}

#[test]
fn the_summary_row_carries_the_path_columns() {
    let ctx = context();
    let ng =
        FitSummaryRow::from_results(&determine(&ctx, "synng_marsden.psv", &ODConfig::default()));
    assert_eq!(
        ng[0].non_grav_model_source.as_deref(),
        Some("fit_comparison")
    );
    assert!(ng[0].non_grav_model_comparison.is_some());
    assert!(
        ng[0]
            .non_grav_model_comparison_detail
            .as_deref()
            .unwrap()
            .contains("\"families\"")
    );
    assert_eq!(ng[0].gn_rescues, Some(0));
    assert_eq!(ng[0].n_ladder_merges, Some(0));
    assert_eq!(ng[0].truncation_escalation.as_deref(), Some("delivered"));
    assert!(ng[0].alternate_law_fit.is_some());

    let timing =
        FitSummaryRow::from_results(&determine(&ctx, "syn1960_timing.psv", &timing_config()));
    assert_eq!(timing[0].non_grav_model_source, None);
    assert_eq!(timing[0].non_grav_model_comparison, None);
    assert_eq!(timing[0].alternate_law_fit, None);
    assert_eq!(
        timing[0].truncation_escalation.as_deref(),
        Some("not_triggered")
    );
}

#[test]
fn the_fit_summary_row_carries_each_field() {
    let ctx = context();
    let ng =
        FitSummaryRow::from_results(&determine(&ctx, "synng_marsden.psv", &ODConfig::default()));
    assert_eq!(
        ng[0].non_grav_significance_test.as_deref(),
        Some("capped_likelihood_ratio")
    );
    assert!(ng[0].non_grav_significance_statistic.unwrap() > 300.0);
    assert!(ng[0].non_grav_significance_critical.unwrap() > 20.0);
    assert_eq!(ng[0].prior_outcome.as_deref(), Some("unused"));
    assert_eq!(ng[0].rejection_schedule.as_deref(), Some("worst_first"));
    assert_eq!(ng[0].n_geodesic_declines, Some(0));
    assert_eq!(ng[0].n_nuisance_columns, Some(0));
    assert_eq!(ng[0].n_tt_minus_ut1_offsets, Some(0));

    let timing =
        FitSummaryRow::from_results(&determine(&ctx, "syn1960_timing.psv", &timing_config()));
    assert_eq!(timing[0].non_grav_significance_test, None);
    assert_eq!(timing[0].non_grav_significance_statistic, None);
    assert_eq!(timing[0].n_nuisance_columns, Some(7));
    assert_eq!(timing[0].n_tt_minus_ut1_offsets, Some(3));
}

#[test]
fn a_failed_object_has_no_reading_of_any_field() {
    let ctx = context();
    // Two rows cannot determine an initial orbit.
    let full = std::fs::read_to_string(fixture("syn1960_timing.psv")).unwrap();
    let two: String = full.lines().take(4).map(|l| format!("{l}\n")).collect();
    let dir = scratch("failed");
    let path = dir.join("two_rows.psv");
    std::fs::write(&path, two).unwrap();
    let obs = ctx.read_ades(path.to_str().unwrap()).unwrap();
    let results = ctx
        .determine(&obs, None, &timing_config())
        .expect("determine");
    let rows = FitSummaryRow::from_results(&results);
    assert_eq!(rows[0].status, "failed");
    assert_eq!(rows[0].prior_outcome, None);
    assert_eq!(rows[0].rejection_schedule, None);
    assert_eq!(rows[0].n_geodesic_declines, None);
    assert_eq!(rows[0].n_nuisance_columns, None);
    assert_eq!(rows[0].n_tt_minus_ut1_offsets, None);
    assert!(results.nuisance_covariance_rows().is_empty());
    assert!(results.tt_minus_ut1_offset_rows().is_empty());
}

// ── Written tables ──────────────────────────────────────────────────

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("empyrean_fit_fields_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn parquet_batches(path: &Path) -> Vec<arrow::record_batch::RecordBatch> {
    ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).expect("open parquet"))
        .expect("parquet reader")
        .build()
        .expect("batches")
        .map(|b| b.expect("batch"))
        .collect()
}

fn list_cell(batch: &arrow::record_batch::RecordBatch, col: &str, row: usize) -> Vec<f64> {
    let a = batch
        .column_by_name(col)
        .unwrap_or_else(|| panic!("column {col}"));
    let values = if let Some(l) = a.as_any().downcast_ref::<ListArray>() {
        l.value(row)
    } else if let Some(l) = a.as_any().downcast_ref::<LargeListArray>() {
        l.value(row)
    } else {
        panic!("column {col} is not a list: {:?}", a.data_type())
    };
    values
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("list of f64")
        .values()
        .to_vec()
}

#[test]
fn the_nuisance_tables_are_written_in_every_format_and_read_back_equal() {
    let ctx = context();
    let results = determine(&ctx, "syn1960_timing.psv", &timing_config());
    let cov_rows = results.nuisance_covariance_rows();
    let offset_rows = results.tt_minus_ut1_offset_rows();
    assert_eq!(cov_rows.len(), 7);
    assert_eq!(offset_rows.len(), 3);
    let dir = scratch("tables");

    // Parquet: every row, every list entry.
    let p = dir.join("nuisance_covariance.parquet");
    write_nuisance_covariance_parquet(&p, &cov_rows).expect("write parquet");
    let batches = parquet_batches(&p);
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 7);
    let b = &batches[0];
    let ids = b
        .column_by_name("orbit_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .clone();
    for (r, row) in cov_rows.iter().enumerate() {
        assert_eq!(ids.value(r), row.orbit_id);
        assert_eq!(list_cell(b, "cov_row", r), row.cov_row);
        assert_eq!(list_cell(b, "cov_solved", r), row.cov_solved);
    }
    assert!(cov_rows.iter().all(|r| r.cov_solved.len() == 6));

    let p = dir.join("tt_minus_ut1_offsets.parquet");
    write_tt_minus_ut1_offsets_parquet(&p, &offset_rows).expect("write parquet");
    let b = &parquet_batches(&p)[0];
    assert_eq!(b.num_rows(), 3);
    let f64col = |n: &str| -> Vec<f64> {
        b.column_by_name(n)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values()
            .to_vec()
    };
    assert_eq!(
        f64col("offset_s"),
        offset_rows
            .iter()
            .map(|r| r.offset.offset_s)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        f64col("sigma_s"),
        offset_rows
            .iter()
            .map(|r| r.offset.sigma_s)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        f64col("common_fraction"),
        offset_rows
            .iter()
            .map(|r| r.offset.common_fraction)
            .collect::<Vec<_>>()
    );
    let _ = Int64Array::from(vec![0_i64]);

    // JSON and CSV: the same rows, the list columns whole.
    let p = dir.join("nuisance_covariance.json");
    write_nuisance_covariance_json(&p, &cov_rows).expect("write json");
    let json: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    assert_eq!(json.len(), 7);
    for (j, row) in json.iter().zip(&cov_rows) {
        let got: Vec<f64> = j["cov_row"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(got, row.cov_row);
        assert_eq!(j["kind"], row.kind.as_str());
        assert_eq!(j["unit"], row.unit.as_str());
    }
    let p = dir.join("nuisance_covariance.csv");
    write_nuisance_covariance_csv(&p, &cov_rows).expect("write csv");
    let mut rdr = csv::Reader::from_path(&p).unwrap();
    let headers = rdr.headers().unwrap().clone();
    let at = |n: &str| {
        headers
            .iter()
            .position(|h| h == n)
            .unwrap_or_else(|| panic!("column {n}"))
    };
    let recs: Vec<_> = rdr.records().map(Result::unwrap).collect();
    assert_eq!(recs.len(), 7);
    for (rec, row) in recs.iter().zip(&cov_rows) {
        let got: Vec<f64> = serde_json::from_str(&rec[at("cov_row")]).unwrap();
        assert_eq!(got, row.cov_row);
        let solved: Vec<f64> = serde_json::from_str(&rec[at("cov_solved")]).unwrap();
        assert_eq!(solved, row.cov_solved);
    }

    let p = dir.join("tt_minus_ut1_offsets.json");
    write_tt_minus_ut1_offsets_json(&p, &offset_rows).expect("write json");
    let json: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    assert_eq!(json.len(), 3);
    for (j, row) in json.iter().zip(&offset_rows) {
        assert_eq!(j["offset_s"].as_f64().unwrap(), row.offset.offset_s);
        assert_eq!(
            j["window_index"].as_u64().unwrap(),
            u64::from(row.offset.window_index)
        );
        assert_eq!(j["orbit_conditioning"], "marginalized");
    }
    let p = dir.join("tt_minus_ut1_offsets.csv");
    write_tt_minus_ut1_offsets_csv(&p, &offset_rows).expect("write csv");
    let mut rdr = csv::Reader::from_path(&p).unwrap();
    let headers = rdr.headers().unwrap().clone();
    let at = |n: &str| headers.iter().position(|h| h == n).unwrap();
    let recs: Vec<_> = rdr.records().map(Result::unwrap).collect();
    assert_eq!(recs.len(), 3);
    for (rec, row) in recs.iter().zip(&offset_rows) {
        assert_eq!(
            rec[at("sigma_s")].parse::<f64>().unwrap(),
            row.offset.sigma_s
        );
        assert_eq!(&rec[at("method")], row.offset.method);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
