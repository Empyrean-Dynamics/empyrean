//! Event I/O: write across parquet, JSON, and CSV.
//!
//! The propagator (via [`Context::propagate`](crate::Context::propagate))
//! is the canonical producer of events; only a write surface is exposed
//! here.

use std::ffi::CString;
use std::path::Path;

use crate::error::{Error, Result};
use crate::propagate::Event;

use super::path_to_cstring;

fn events_to_ffi_array(
    events: &[Event],
) -> Result<(Vec<empyrean_sys::EmpyreanEvent>, Vec<CString>)> {
    let mut keep: Vec<CString> = Vec::with_capacity(events.len() * 5);
    let ffi: Vec<empyrean_sys::EmpyreanEvent> = events
        .iter()
        .map(|e| {
            let body_str = e.body.as_ref().map(|o| o.to_string()).unwrap_or_default();
            let body_naif_id = e.body.map(|o| o.naif_id()).unwrap_or(-1);
            let etype_c = CString::new(e.event_type.as_bytes()).unwrap_or_default();
            let oid_c = CString::new(e.orbit_id.as_bytes()).unwrap_or_default();
            let obj_c = CString::new(e.object_id.as_bytes()).unwrap_or_default();
            let body_c = CString::new(body_str).unwrap_or_default();
            let detail_c = CString::new(e.detail.as_bytes()).unwrap_or_default();
            let etype_ptr = etype_c.as_ptr() as *mut std::ffi::c_char;
            let oid_ptr = oid_c.as_ptr() as *mut std::ffi::c_char;
            let obj_ptr = obj_c.as_ptr() as *mut std::ffi::c_char;
            let body_ptr = body_c.as_ptr() as *mut std::ffi::c_char;
            let detail_ptr = detail_c.as_ptr() as *mut std::ffi::c_char;
            keep.push(etype_c);
            keep.push(oid_c);
            keep.push(obj_c);
            keep.push(body_c);
            keep.push(detail_c);
            Ok(empyrean_sys::EmpyreanEvent {
                event_type: etype_ptr,
                orbit_id: oid_ptr,
                object_id: obj_ptr,
                body: body_ptr,
                body_naif_id,
                epoch_mjd_tdb: e.epoch.mjd_tdb()?,
                distance_au: e.distance_au,
                distance_km: e.distance_km,
                relative_velocity_au_day: e.relative_velocity_au_day,
                two_body_energy: e.two_body_energy,
                jacobi_constant: e.jacobi_constant,
                jacobi_constant_sigma: e.jacobi_constant_sigma,
                jacobi_constant_l1: e.jacobi_constant_l1,
                jacobi_constant_l2: e.jacobi_constant_l2,
                n_periapses: e.n_periapses.map(|n| n as i32).unwrap_or(-1),
                impact_latitude_deg: e.impact_latitude_deg,
                impact_longitude_deg: e.impact_longitude_deg,
                impact_altitude_km: e.impact_altitude_km,
                shadow_fraction: e.shadow_fraction,
                illumination: e.illumination,
                relative_x: e.relative_x,
                relative_y: e.relative_y,
                relative_z: e.relative_z,
                relative_vx: e.relative_vx,
                relative_vy: e.relative_vy,
                relative_vz: e.relative_vz,
                effective_radius_au: e.effective_radius_au,
                effective_radius_km: e.effective_radius_km,
                sigma_distance_au: e.sigma_distance_au,
                ip_linear: e.ip_linear,
                ip_second_order: e.ip_second_order,
                nonlinearity: e.nonlinearity,
                ip_agm: e.ip_agm,
                ip_mc: e.ip_mc,
                // `0xFF` = "not a regime event"; faithfully round-trip the
                // CovarianceRegimeChange payload the wrapper Event carries.
                previous_kind: e.previous_kind.map(|k| k.to_u8()).unwrap_or(0xFF),
                resolved_kind: e.regime_resolved_kind.map(|k| k.to_u8()).unwrap_or(0xFF),
                kappa: e.kappa,
                threshold_below: e.threshold_below,
                threshold_above: e.threshold_above,
                capture_criterion: match e.capture_criterion {
                    None => 0,
                    Some(crate::CaptureCriterion::Population) => {
                        empyrean_sys::EMPYREAN_CAPTURE_CRITERION_POPULATION
                    }
                    Some(crate::CaptureCriterion::Individual) => {
                        empyrean_sys::EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL
                    }
                    Some(crate::CaptureCriterion::EnergyOnly) => {
                        empyrean_sys::EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY
                    }
                },
                episode_start_mjd_tdb: match e.episode_start {
                    Some(ep) => ep.mjd_tdb()?,
                    None => f64::NAN,
                },
                starts_captured: e.starts_captured.map_or(-1, i32::from),
                end_epoch_mjd_tdb: match e.episode_end {
                    Some(ep) => ep.mjd_tdb()?,
                    None => f64::NAN,
                },
                episode_method: e.episode_method.map_or(0xFF, |k| k.to_u8()),
                episode_status: e.episode_status.map_or(-1, |v| v.code()),
                episode_probability: e.episode_probability,
                episode_interval_lo: e.episode_interval_lo,
                episode_interval_hi: e.episode_interval_hi,
                contact_surface: e.contact_surface.map_or(-1, |v| v.code()),
                sample_method: e.sample_method.map_or(-1, |v| v.code()),
                tally_impactors: e.tally_impactors.map_or(-1, |n| n as i64),
                tally_atmospheric_entries: e.tally_atmospheric_entries.map_or(-1, |n| n as i64),
                tally_periapsis_misses: e.tally_periapsis_misses.map_or(-1, |n| n as i64),
                tally_wide_misses: e.tally_wide_misses.map_or(-1, |n| n as i64),
                tally_absorbed: e.tally_absorbed.map_or(-1, |n| n as i64),
                tally_unresolved: e.tally_unresolved.map_or(-1, |n| n as i64),
                tally_failed: e.tally_failed.map_or(-1, |n| n as i64),
                tally_bound_to_body: e.tally_bound_to_body.map_or(-1, |n| n as i64),
                tally_near_parabolic: e.tally_near_parabolic.map_or(-1, |n| n as i64),
                drawn: e.drawn.map_or(-1, |n| n as i64),
                contact_kind: e.contact_kind.map_or(-1, |v| v.code()),
                member_index: e.member_index.map_or(-1, |n| n as i64),
                unattributed_reason: e.unattributed_reason.map_or(-1, |v| v.code()),
                reason_start_mjd_tdb: match e.reason_start {
                    Some(ep) => ep.mjd_tdb()?,
                    None => f64::NAN,
                },
                reason_end_mjd_tdb: match e.reason_end {
                    Some(ep) => ep.mjd_tdb()?,
                    None => f64::NAN,
                },
                periapsis_probability: e.periapsis_probability,
                validity_kind: e.validity_kind.map_or(-1, |v| v.code()),
                validity_index: e.validity_index,
                validity_bound: e.validity_bound,
                diagnostic_value: e.diagnostic_value,
                diagnostic_threshold: e.diagnostic_threshold,
                keyhole_width_km: e.keyhole_width_km,
                detail: detail_ptr,
                periapsis_below_surface: e.periapsis_below_surface.map_or(-1, i32::from),
                plane_region: e.plane_region.map_or(-1, |v| v.code()),
                plane_disc_refusal: match e.plane_disc_refusal {
                    Some(v) => v.code()?,
                    None => -1,
                },
                plane_center_1_km: e.plane_center_1_km,
                plane_center_2_km: e.plane_center_2_km,
                plane_radius_km: e.plane_radius_km,
                plane_axis_1_x: e.plane_axis_1[0],
                plane_axis_1_y: e.plane_axis_1[1],
                plane_axis_1_z: e.plane_axis_1[2],
                plane_axis_2_x: e.plane_axis_2[0],
                plane_axis_2_y: e.plane_axis_2[1],
                plane_axis_2_z: e.plane_axis_2[2],
                plane_state_point: e.plane_state_point.map_or(-1, |v| v.code()),
                plane_state_crossing_radius_au: e.plane_state_crossing_radius_au,
                plane_state_epoch_mjd_tdb: match e.plane_state_epoch {
                    Some(ep) => ep.mjd_tdb()?,
                    None => f64::NAN,
                },
                plane_state_x: e.plane_state_position_au[0],
                plane_state_y: e.plane_state_position_au[1],
                plane_state_z: e.plane_state_position_au[2],
                plane_state_vx: e.plane_state_velocity_au_day[0],
                plane_state_vy: e.plane_state_velocity_au_day[1],
                plane_state_vz: e.plane_state_velocity_au_day[2],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((ffi, keep))
}

fn write_events_via<F>(path: &Path, events: &[Event], c_call: F) -> Result<()>
where
    F: FnOnce(*const std::ffi::c_char, *const empyrean_sys::EmpyreanEvent, usize) -> i32,
{
    let path_c = path_to_cstring(path)?;
    let (ffi, _keep) = events_to_ffi_array(events)?;
    let code = c_call(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write events to a parquet file.
pub fn write_events_parquet(path: impl AsRef<Path>, events: &[Event]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_events_via(path.as_ref(), events, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_events_write_parquet(p, ptr, n)
    })
}

/// Write events to JSON.
pub fn write_events_json(path: impl AsRef<Path>, events: &[Event]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_events_via(path.as_ref(), events, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_events_write_json(p, ptr, n)
    })
}

/// Write events to CSV.
pub fn write_events_csv(path: impl AsRef<Path>, events: &[Event]) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_events_via(path.as_ref(), events, |p, ptr, n| unsafe {
        empyrean_sys::empyrean_events_write_csv(p, ptr, n)
    })
}
