//! Residual I/O: write across parquet, JSON, and CSV.
//!
//! Orbit determination produces residuals via
//! [`DetermineResult`](crate::DetermineResult) /
//! [`EvaluateResult`](crate::EvaluateResult); only a write surface is
//! exposed here.
//!
//! The file carries the **whole** [`ObservationResidual`] surface, the
//! join keys (`object_id`, `obs_id`), the epoch and catalog, the
//! rejection attribution with its criterion and thresholds, the
//! influence diagnostics, the along/cross-track decomposition, and the
//! radar block, not a projection of it. All three formats emit the same
//! columns; they differ only in how a non-computable number is spelled
//! (CSV a literal `NaN`, JSON `null`).

use std::path::Path;

use crate::error::{Error, Result};
use crate::observers::ObservationStamp;
use crate::od::ObservationResidual;

use super::path_to_cstring;

/// Build a C-ABI residuals array from the safe-Rust [`ObservationResidual`].
///
/// String fields (obs_id, ast_cat) are heap-allocated and parked in
/// `keep_strings` so the FFI pointers stay valid for the lifetime of
/// the returned Vec. Drop the keepalive after the FFI call returns.
fn residuals_to_ffi_array(
    residuals: &[ObservationResidual],
    keep_strings: &mut Vec<std::ffi::CString>,
) -> Result<Vec<empyrean_sys::EmpyreanObservationResult>> {
    fn opt_str_ptr(s: &str, keep: &mut Vec<std::ffi::CString>) -> *mut std::ffi::c_char {
        if s.is_empty() {
            return std::ptr::null_mut();
        }
        match std::ffi::CString::new(s) {
            Ok(c) => {
                let p = c.as_ptr() as *mut std::ffi::c_char;
                keep.push(c);
                p
            }
            Err(_) => std::ptr::null_mut(),
        }
    }
    let sigma_source_to_int = |s: crate::od::SigmaSource| -> u8 {
        use crate::od::SigmaSource as S;
        (match s {
            S::Reported => empyrean_sys::EMPYREAN_SIGMA_SOURCE_REPORTED,
            S::Preset => empyrean_sys::EMPYREAN_SIGMA_SOURCE_PRESET,
            S::Layer => empyrean_sys::EMPYREAN_SIGMA_SOURCE_LAYER,
            S::Default => empyrean_sys::EMPYREAN_SIGMA_SOURCE_DEFAULT,
            S::NotWeighted => empyrean_sys::EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED,
            S::Unknown => empyrean_sys::EMPYREAN_SIGMA_SOURCE_UNKNOWN,
        }) as u8
    };
    residuals
        .iter()
        .map(|r| {
            let (obs_time_mjd, time_scale) = match r.obs_time {
                Some(ObservationStamp::Utc(mjd)) => {
                    (mjd, empyrean_sys::EmpyreanTimeScale_EMPYREAN_TIME_SCALE_UTC)
                }
                Some(ObservationStamp::Ut(mjd)) => {
                    (mjd, empyrean_sys::EmpyreanTimeScale_EMPYREAN_TIME_SCALE_UT)
                }
                None => (
                    f64::NAN,
                    empyrean_sys::EmpyreanTimeScale_EMPYREAN_TIME_SCALE_UTC,
                ),
            };
            let mut code = [0u8; 4];
            let bytes = r.obs_code.as_bytes();
            // Full 4-byte width, left-aligned and NUL-padded; a code longer
            // than the field is refused by name rather than clipped to a
            // prefix that names a different observatory.
            if bytes.len() > 4 {
                return Err(Error::invalid_input(format!(
                    "observatory code \"{}\" is longer than the 4-byte MPC code \
                     field; truncating it would name a different observatory",
                    r.obs_code
                )));
            }
            code[..bytes.len()].copy_from_slice(bytes);
            Ok(empyrean_sys::EmpyreanObservationResult {
                obs_id: opt_str_ptr(&r.obs_id, keep_strings),
                // The grouping key travels with the row, so a residual
                // table concatenated across a batch stays attributable.
                object_id: opt_str_ptr(r.object_id.as_deref().unwrap_or(""), keep_strings),
                obs_code: code,
                ast_cat: opt_str_ptr(r.ast_cat.as_deref().unwrap_or(""), keep_strings),
                epoch_mjd_tdb: r.epoch.mjd_tdb()?,
                ra_residual_arcsec: r.ra_residual_arcsec,
                dec_residual_arcsec: r.dec_residual_arcsec,
                chi2: r.chi2,
                dof: r.dof,
                probability: r.probability,
                selected: if r.selected { 1 } else { 0 },
                residual_cov_ra: r.residual_cov_ra,
                residual_cov_dec: r.residual_cov_dec,
                residual_cov_corr: r.residual_cov_corr,
                rejection_reason: r.rejection_reason.to_int(),
                rejection_criterion: r.rejection_criterion,
                rejection_threshold: r.rejection_threshold,
                rejection_effective_threshold: r.rejection_effective_threshold,
                rejection_information_loss: r.rejection_information_loss,
                cooks_distance: r.cooks_distance,
                leverage: r.leverage,
                fractional_information: r.fractional_information,
                along_track_arcsec: r.along_track_arcsec,
                cross_track_arcsec: r.cross_track_arcsec,
                along_track_error_arcsec: r.along_track_error_arcsec,
                cross_track_error_arcsec: r.cross_track_error_arcsec,
                track_position_angle_deg: r.track_position_angle_deg,
                influence_information_loss: r.influence_information_loss,
                along_cross_covariance_arcsec2: r.along_cross_covariance_arcsec2,
                radar_residual: r.radar.as_ref().map(|x| x.residual).unwrap_or(f64::NAN),
                radar_chi2: r.radar.as_ref().map(|x| x.chi2).unwrap_or(f64::NAN),
                radar_probability: r.radar.as_ref().map(|x| x.probability).unwrap_or(f64::NAN),
                radar_variance: r
                    .radar
                    .as_ref()
                    .and_then(|x| x.variance)
                    .unwrap_or(f64::NAN),
                radar_dof: r.radar.as_ref().map(|x| x.dof).unwrap_or(0),
                has_radar: u8::from(r.radar.is_some()),
                radar_kind: match r.radar.as_ref().map(|x| x.kind) {
                    Some(crate::od::RadarResidualKind::Doppler) => {
                        empyrean_sys::EMPYREAN_RADAR_KIND_DOPPLER as u8
                    }
                    _ => empyrean_sys::EMPYREAN_RADAR_KIND_DELAY as u8,
                },
                noise_model: r.noise_model.to_ffi().tag,
                // NaN where the law carries no degrees of freedom (Gaussian):
                // the writers leave the cell null, not a zero.
                noise_model_nu: r.noise_model.nu(),
                robust_weight: r.robust_weight,
                sigma_ra_used_arcsec: r.sigma_ra_used_arcsec,
                sigma_dec_used_arcsec: r.sigma_dec_used_arcsec,
                sigma_eff_ra_arcsec: r.sigma_eff_ra_arcsec,
                sigma_eff_dec_arcsec: r.sigma_eff_dec_arcsec,
                sigma_source: sigma_source_to_int(r.sigma_source),
                sigma_scale_applied: r.sigma_scale_applied,
                type_reading: crate::od::TypeReading::to_int(r.type_reading),
                radar_minimal_detectable_bias: r.radar_minimal_detectable_bias.unwrap_or(f64::NAN),
                radar_set_statistic: r.radar_set_statistic.unwrap_or(f64::NAN),
                not_debiased: crate::od::NotDebiased::to_int(r.not_debiased),
                rms_time_s: r.rms_time_s.unwrap_or(f64::NAN),
                stamp_resolution_s: r.stamp_resolution_s.unwrap_or(f64::NAN),
                sigma_ra_pre_timing_arcsec: r.sigma_ra_pre_timing_arcsec,
                sigma_dec_pre_timing_arcsec: r.sigma_dec_pre_timing_arcsec,
                sigma_radar_pre_timing: r.sigma_radar_pre_timing.unwrap_or(f64::NAN),
                obs_time_mjd,
                time_scale,
            })
        })
        .collect()
}

fn write_residuals_via<F>(path: &Path, residuals: &[ObservationResidual], c_call: F) -> Result<()>
where
    F: FnOnce(
        *const std::ffi::c_char,
        *const empyrean_sys::EmpyreanObservationResult,
        usize,
    ) -> i32,
{
    let path_c = path_to_cstring(path)?;
    let mut keep: Vec<std::ffi::CString> = Vec::new();
    let ffi = residuals_to_ffi_array(residuals, &mut keep)?;
    let code = c_call(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    drop(keep); // strings outlived the C call; safe to free now
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write OD residuals to a parquet file.
pub fn write_residuals_parquet(
    path: impl AsRef<Path>,
    residuals: &[ObservationResidual],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_residuals_via(path.as_ref(), residuals, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_residuals_write_parquet(p, ptr, n)
    })
}

/// Write OD residuals to JSON.
pub fn write_residuals_json(
    path: impl AsRef<Path>,
    residuals: &[ObservationResidual],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_residuals_via(path.as_ref(), residuals, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_residuals_write_json(p, ptr, n)
    })
}

/// Write OD residuals to CSV.
pub fn write_residuals_csv(
    path: impl AsRef<Path>,
    residuals: &[ObservationResidual],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_residuals_via(path.as_ref(), residuals, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_residuals_write_csv(p, ptr, n)
    })
}
