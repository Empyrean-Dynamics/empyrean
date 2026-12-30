//! Ephemeris I/O: write across parquet, JSON, and CSV.
//!
//! Read paths are not exposed: the propagator's
//! [`Context::generate_ephemeris`](crate::Context::generate_ephemeris)
//! is the canonical producer.

use std::ffi::CString;
use std::path::Path;

use crate::ephemeris::EphemerisEntry;
use crate::error::{Error, Result};

use super::path_to_cstring;

fn ephemeris_to_ffi_array(
    entries: &[EphemerisEntry],
) -> Result<(Vec<empyrean_sys::EmpyreanEphemerisEntry>, Vec<CString>)> {
    // Two strings per row: the orbit id, then the object id (empty when none).
    let mut keep = Vec::with_capacity(2 * entries.len());
    let ffi: Vec<empyrean_sys::EmpyreanEphemerisEntry> = entries
        .iter()
        .map(|e| {
            let id_c = CString::new(e.orbit_id.as_bytes()).unwrap_or_default();
            let id_ptr = id_c.as_ptr() as *mut std::ffi::c_char;
            keep.push(id_c);
            let object_c = e
                .object_id
                .as_deref()
                .map(|o| CString::new(o.as_bytes()).unwrap_or_default());
            let object_ptr = object_c.as_ref().map_or(std::ptr::null_mut(), |c| {
                c.as_ptr() as *mut std::ffi::c_char
            });
            keep.push(object_c.unwrap_or_default());
            let mut obs_code = [0u8; 4];
            let bytes = e.obs_code.as_bytes();
            // Full 4-byte width, left-aligned and NUL-padded; a code longer
            // than the field is refused by name rather than clipped to a
            // prefix that names a different observatory.
            if bytes.len() > 4 {
                return Err(Error::invalid_input(format!(
                    "observatory code \"{}\" is longer than the 4-byte MPC code \
                     field; truncating it would name a different observatory",
                    e.obs_code
                )));
            }
            obs_code[..bytes.len()].copy_from_slice(bytes);
            Ok(empyrean_sys::EmpyreanEphemerisEntry {
                orbit_id: id_ptr,
                epoch_mjd_tdb: e.epoch.mjd_tdb()?,
                ra_deg: e.ra_deg,
                dec_deg: e.dec_deg,
                rho_au: e.rho_au,
                vrho_au_day: e.vrho_au_day,
                vra_deg_day: e.vra_deg_day,
                vdec_deg_day: e.vdec_deg_day,
                light_time_days: e.light_time_days,
                phase_angle_deg: e.phase_angle_deg,
                elongation_deg: e.elongation_deg,
                heliocentric_distance_au: e.heliocentric_distance_au,
                mag: e.mag,
                mag_sigma: e.mag_sigma,
                zenith_angle_deg: e.zenith_angle_deg,
                azimuth_deg: e.azimuth_deg,
                hour_angle_deg: e.hour_angle_deg,
                lunar_elongation_deg: e.lunar_elongation_deg,
                position_angle_deg: e.position_angle_deg,
                sky_rate_deg_day: e.sky_rate_deg_day,
                obs_code,
                has_covariance: u8::from(e.covariance.is_some()),
                covariance: e.covariance.unwrap_or([[f64::NAN; 6]; 6]),
                aberrated_state: e.aberrated_state,
                has_aberrated_covariance: u8::from(e.aberrated_covariance.is_some()),
                aberrated_covariance: e.aberrated_covariance.unwrap_or([[f64::NAN; 6]; 6]),
                // The row's covariance kind rides through faithfully, and so
                // does its sky joint, borrowed from the entry for the call:
                // the file writers read the joint's expansion index beside
                // the bare 6×6 above.
                cov_kind: e.cov_kind.to_u8(),
                joint: match &e.joint {
                    Some(j) => j.to_ffi_borrowing(&j.tri)?,
                    None => empyrean_sys::EmpyreanPackedJoint::default(),
                },
                // The mixture accounting rides through to the file writers
                // (the six mix_* columns); absent when the row's covariance
                // was not a mixture.
                has_mixture_tally: u8::from(e.mixture_tally.is_some()),
                mixture_tally: e.mixture_tally.map(|t| t.to_ffi()).unwrap_or_else(|| {
                    empyrean_sys::EmpyreanMixtureTally {
                        n_components_total: 0,
                        weight_delivered: 0.0,
                        n_failed: -1,
                        n_unresolved: -1,
                        n_curvature_refused: -1,
                        n_sky_linearization_refused: -1,
                        n_zone_missed: -1,
                        weight_flown: f64::NAN,
                    }
                }),
                object_id: object_ptr,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((ffi, keep))
}

fn write_ephemeris_via<F>(path: &Path, entries: &[EphemerisEntry], c_call: F) -> Result<()>
where
    F: FnOnce(*const std::ffi::c_char, *const empyrean_sys::EmpyreanEphemerisEntry, usize) -> i32,
{
    let path_c = path_to_cstring(path)?;
    let (ffi, _keep) = ephemeris_to_ffi_array(entries)?;
    let code = c_call(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write ephemeris entries to a parquet file.
pub fn write_ephemeris_parquet(path: impl AsRef<Path>, entries: &[EphemerisEntry]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_ephemeris_via(path.as_ref(), entries, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_ephemeris_write_parquet(p, ptr, n)
    })
}

/// Write ephemeris entries to JSON.
pub fn write_ephemeris_json(path: impl AsRef<Path>, entries: &[EphemerisEntry]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_ephemeris_via(path.as_ref(), entries, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_ephemeris_write_json(p, ptr, n)
    })
}

/// Write ephemeris entries to CSV.
pub fn write_ephemeris_csv(path: impl AsRef<Path>, entries: &[EphemerisEntry]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_ephemeris_via(path.as_ref(), entries, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_ephemeris_write_csv(p, ptr, n)
    })
}
