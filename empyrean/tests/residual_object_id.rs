//! A residual row knows which object it belongs to, all the way to disk.
//!
//! Batch orbit determination fits one object per group and the CLI writes
//! every group's residuals into one flat file. Without an `object_id` on
//! the row that file is unattributable, the exact silent loss the batch
//! surface exists to prevent, so the column is asserted here at the
//! written-file boundary, not just in memory.
//!
//! Needs a `libempyrean` matching this source tree (the writers live
//! behind the C ABI). A mismatched or absent engine => skip.

use empyrean::{Epoch, ObservationResidual, RejectionReason, write_residuals_csv};

/// A residual row with only the fields the CSV schema reads populated;
/// everything else is the NaN / not-evaluated marker the ABI uses.
fn residual(obs_id: &str, object_id: Option<&str>, ra: f64) -> ObservationResidual {
    ObservationResidual {
        obs_id: obs_id.to_string(),
        object_id: object_id.map(str::to_string),
        obs_code: "703".to_string(),
        ast_cat: None,
        epoch: Epoch::from_mjd_tdb(60320.0),
        ra_residual_arcsec: ra,
        dec_residual_arcsec: -0.12,
        chi2: 1.4,
        dof: 2,
        probability: 0.5,
        selected: true,
        residual_cov_ra: f64::NAN,
        residual_cov_dec: f64::NAN,
        residual_cov_corr: f64::NAN,
        rejection_reason: RejectionReason::Accepted,
        rejection_criterion: f64::NAN,
        rejection_threshold: f64::NAN,
        rejection_effective_threshold: f64::NAN,
        rejection_information_loss: f64::NAN,
        cooks_distance: f64::NAN,
        leverage: f64::NAN,
        fractional_information: f64::NAN,
        along_track_arcsec: f64::NAN,
        cross_track_arcsec: f64::NAN,
        along_track_error_arcsec: f64::NAN,
        cross_track_error_arcsec: f64::NAN,
        track_position_angle_deg: f64::NAN,
        influence_information_loss: f64::NAN,
        along_cross_covariance_arcsec2: f64::NAN,
        radar: None,
        noise_model: empyrean::DeliveredNoiseModel::Known(empyrean::NoiseModel::Gaussian),
        robust_weight: 1.0,
        sigma_ra_used_arcsec: f64::NAN,
        sigma_dec_used_arcsec: f64::NAN,
        sigma_eff_ra_arcsec: f64::NAN,
        sigma_eff_dec_arcsec: f64::NAN,
        sigma_source: empyrean::SigmaSource::NotWeighted,
        sigma_scale_applied: 1.0,
        radar_minimal_detectable_bias: None,
        radar_set_statistic: None,
        not_debiased: None,
        type_reading: None,
        rms_time_s: None,
        stamp_resolution_s: None,
        sigma_ra_pre_timing_arcsec: f64::NAN,
        sigma_dec_pre_timing_arcsec: f64::NAN,
        sigma_radar_pre_timing: None,
        obs_time: None,
    }
}

/// Rows from two different objects stay distinguishable in one file.
#[test]
fn residuals_csv_carries_the_object_id_of_each_row() {
    let dir = std::env::temp_dir().join(format!("empyrean-residual-oid-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join("residuals.csv");

    let rows = vec![
        residual("obs-1", Some("2024 YR4"), 0.31),
        residual("obs-2", Some("433"), -0.08),
        // A single-object evaluate / refine row carries no grouping key.
        residual("obs-3", None, 0.02),
    ];

    write_residuals_csv(&path, &rows)
        .unwrap_or_else(|e| panic!("the residual writer failed for {}: {e}", path.display()));

    let csv = std::fs::read_to_string(&path).expect("read residuals.csv");
    let mut lines = csv.lines();
    let header = lines.next().expect("residuals.csv must have a header");
    assert!(
        header.starts_with("object_id"),
        "object_id leads the residual schema so a batch file reads object-first: {header}"
    );

    let data: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(data.len(), 3, "every row is written\n{csv}");
    assert!(data[0].starts_with("2024 YR4,"), "{}", data[0]);
    assert!(data[1].starts_with("433,"), "{}", data[1]);
    // No key means an empty field, never another object's id.
    assert!(
        data[2].starts_with(','),
        "unkeyed row must be blank, not borrowed: {}",
        data[2]
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The radar redundancy numbers and the reason a row was not debiased reach
/// the written file: a reason as its name, a number as itself, and a row that
/// has none leaves the cell empty rather than writing a zero.
#[test]
fn residuals_csv_carries_the_radar_numbers_and_the_not_debiased_reason() {
    let dir = std::env::temp_dir().join(format!("empyrean-residual-nd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join("residuals.csv");

    let mut radar = residual("obs-r", Some("433"), 0.0);
    radar.radar_minimal_detectable_bias = Some(2.5e-6);
    radar.radar_set_statistic = Some(7.25);
    let mut optical = residual("obs-o", Some("433"), 0.1);
    optical.not_debiased = Some(empyrean::NotDebiased::NoCatalogue);

    write_residuals_csv(
        &path,
        &[radar, optical, residual("obs-d", Some("433"), 0.2)],
    )
    .unwrap_or_else(|e| panic!("the residual writer failed for {}: {e}", path.display()));

    let csv = std::fs::read_to_string(&path).expect("read residuals.csv");
    let mut lines = csv.lines();
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    let col = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("column {name} is missing from {header:?}"))
    };
    let rows: Vec<Vec<&str>> = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').collect())
        .collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][col("radar_minimal_detectable_bias")], "0.0000025");
    assert_eq!(rows[0][col("radar_set_statistic")], "7.25");
    assert_eq!(rows[1][col("not_debiased")], "no_catalogue");
    // A row with none of them leaves every cell empty.
    assert_eq!(rows[2][col("radar_minimal_detectable_bias")], "");
    assert_eq!(rows[2][col("radar_set_statistic")], "");
    assert_eq!(rows[2][col("not_debiased")], "");

    std::fs::remove_dir_all(&dir).ok();
}
