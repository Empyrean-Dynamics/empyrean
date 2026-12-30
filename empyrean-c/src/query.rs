//! C ABI exports for external small-body queries.
//!
//! - [`empyrean_query_sbdb`]: JPL Small-Body Database orbit lookup,
//!   returning a flat [`EmpyreanOrbitBatch`].
//! - [`empyrean_query_horizons`]: JPL Horizons ephemeris lookup,
//!   returning an [`EmpyreanEphemerisResult`].
//! - [`empyrean_query_horizons_vectors`]: JPL Horizons Cartesian state
//!   vector lookup (SSB-centered, ICRF), written to caller-provided
//!   out-pointers.
//! - [`empyrean_query_observations`]: MPC observation records lookup,
//!   parsed into an [`EmpyreanObservation`] array.
//! - [`empyrean_query_radar`]: JPL `sb_radar` delay/Doppler radar
//!   astrometry lookup, parsed into an [`EmpyreanRadarObservation`] array.
//!
//! Caller-allocated results are released with
//! [`empyrean_orbits_batch_free`](crate::io::empyrean_orbits_batch_free)
//! / [`empyrean_ephemeris_result_free`](crate::ephemeris::empyrean_ephemeris_result_free)
//! / [`empyrean_observations_free`](crate::od::empyrean_observations_free)
//! / [`empyrean_radar_observations_free`](crate::od::empyrean_radar_observations_free).

use std::ffi::{CStr, CString, c_char};
use std::panic::AssertUnwindSafe;

use crate::ephemeris::{EmpyreanEphemerisEntry, EmpyreanEphemerisResult};
use crate::io::{EmpyreanOrbitBatch, orbits_to_batch};
use crate::od::{EmpyreanObservation, EmpyreanRadarObservation, scott_radar_to_c};
use crate::set_last_error;
use empyrean_core::determination::RadarObservation;

/// Query the JPL Small-Body Database for one or more orbits.
///
/// `object_ids` is an array of `num_object_ids` null-terminated UTF-8
/// designations / names / SPK IDs (e.g. `"apophis"`, `"99942"`,
/// `"2024 YR4"`, `"67P"`). `cache_dir` may be null to skip caching, or
/// a directory path where SBDB JSON responses are cached on disk.
///
/// On success the populated [`EmpyreanOrbitBatch`] must be released with
/// [`empyrean_orbits_batch_free`](crate::io::empyrean_orbits_batch_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_query_sbdb(
    object_ids: *const *const c_char,
    num_object_ids: usize,
    cache_dir: *const c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if object_ids.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_object_ids == 0 {
            set_last_error("at least one object_id is required");
            return -1;
        }
        let mut ids: Vec<String> = Vec::with_capacity(num_object_ids);
        for i in 0..num_object_ids {
            let p = unsafe { *object_ids.add(i) };
            if p.is_null() {
                set_last_error(&format!("null object_id at index {i}"));
                return -1;
            }
            match unsafe { CStr::from_ptr(p) }.to_str() {
                Ok(s) => ids.push(s.to_string()),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in object_id[{i}]: {e}"));
                    return -1;
                }
            }
        }
        let cache_path = if cache_dir.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(cache_dir) }.to_str() {
                Ok(s) => Some(std::path::PathBuf::from(s)),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in cache_dir: {e}"));
                    return -1;
                }
            }
        };

        let id_refs: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
        let mut cache_owner = cache_path.map(empyrean_core::data::DiskCache::new);
        let cache_ref = cache_owner.as_mut();

        let orbits = match empyrean_core::query::query_sbdb(&id_refs, cache_ref) {
            Ok(o) => o,
            Err(e) => {
                set_last_error(&format!("SBDB query failed: {e}"));
                return -2;
            }
        };

        match orbits_to_batch(&orbits) {
            Ok(mut batch) => {
                clear_unformed_expansion_indices(&mut batch);
                unsafe { *out = batch };
                0
            }
            Err(e) => {
                set_last_error(&e);
                -3
            }
        }
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_query_sbdb");
            -99
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// query_horizons
// ────────────────────────────────────────────────────────────────────

/// A catalog's published covariance was never transported by the engine, so
/// no expansion index was formed for it. The batch marshaling stamps the
/// engine's untransported "formed, zero" reading on every joint, which for a
/// catalog row would claim an assessment that never ran: it is withdrawn here,
/// leaving the verdict not applicable.
pub(crate) fn clear_unformed_expansion_indices(batch: &mut EmpyreanOrbitBatch) {
    if batch.orbits.is_null() {
        return;
    }
    let orbits = unsafe { std::slice::from_raw_parts_mut(batch.orbits, batch.num_orbits) };
    for o in orbits {
        o.covariance.expansion_index = crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE;
    }
}

/// Query JPL Horizons for predicted ephemeris records.
///
/// `object_ids` is an array of `num_object_ids` null-terminated UTF-8
/// designations / names / SPK IDs. `obs_code` is the MPC observatory
/// code as a null-terminated string. `times_mjd_tdb` carries
/// `num_times` epochs in MJD TDB.
///
/// On success populates an [`EmpyreanEphemerisResult`] with one entry
/// per `(object_id × epoch)`. Free with
/// [`empyrean_ephemeris_result_free`](crate::ephemeris::empyrean_ephemeris_result_free).
///
/// All angular values are converted to **degrees** at the FFI boundary
/// (Horizons natively returns radians).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_query_horizons(
    object_ids: *const *const c_char,
    num_object_ids: usize,
    obs_code: *const c_char,
    times_mjd_tdb: *const f64,
    num_times: usize,
    cache_dir: *const c_char,
    out: *mut EmpyreanEphemerisResult,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if object_ids.is_null() || obs_code.is_null() || times_mjd_tdb.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_object_ids == 0 {
            set_last_error("at least one object_id is required");
            return -1;
        }
        let mut ids: Vec<String> = Vec::with_capacity(num_object_ids);
        for i in 0..num_object_ids {
            let p = unsafe { *object_ids.add(i) };
            if p.is_null() {
                set_last_error(&format!("null object_id at index {i}"));
                return -1;
            }
            match unsafe { CStr::from_ptr(p) }.to_str() {
                Ok(s) => ids.push(s.to_string()),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in object_id[{i}]: {e}"));
                    return -1;
                }
            }
        }
        let obs_code_str = match unsafe { CStr::from_ptr(obs_code) }.to_str() {
            Ok(s) => s.to_string(),
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in obs_code: {e}"));
                return -1;
            }
        };
        // The record's `obs_code` is marshalled into a fixed 4-byte field.
        // A longer code is refused by name rather than clipped: a truncated
        // code names a DIFFERENT observatory (wrong topocentric geometry,
        // no diagnostic).
        if obs_code_str.len() > 4 {
            set_last_error(&format!(
                "obs_code \"{obs_code_str}\" is longer than the 4-byte MPC code \
                 field; truncating it would query a different observatory"
            ));
            return -1;
        }
        let cache_path = if cache_dir.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(cache_dir) }.to_str() {
                Ok(s) => Some(std::path::PathBuf::from(s)),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in cache_dir: {e}"));
                    return -1;
                }
            }
        };
        let times: Vec<empyrean_core::time::Epoch> =
            unsafe { std::slice::from_raw_parts(times_mjd_tdb, num_times) }
                .iter()
                .map(|&t| empyrean_core::time::Epoch::from_mjd(t))
                .collect();

        let id_refs: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
        let mut cache_owner = cache_path.map(empyrean_core::data::DiskCache::new);
        let cache_ref = cache_owner.as_mut();

        let records = match empyrean_core::query::query_horizons(
            &id_refs,
            &obs_code_str,
            &times,
            cache_ref,
        ) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(&format!("Horizons query failed: {e}"));
                return -2;
            }
        };

        let n = records.len();
        if n == 0 {
            unsafe {
                (*out).entries = std::ptr::null_mut();
                (*out).num_entries = 0;
                (*out).warnings = std::ptr::null_mut();
                (*out).num_warnings = 0;
            }
            return 0;
        }
        let layout = std::alloc::Layout::array::<EmpyreanEphemerisEntry>(n).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanEphemerisEntry;
        if ptr.is_null() {
            set_last_error("allocation failed for ephemeris array");
            return -5;
        }

        let r2d = 180.0 / std::f64::consts::PI;
        for (i, rec) in records.iter().enumerate() {
            let orbit_id = CString::new(rec.orbit_id.as_str())
                .unwrap_or_default()
                .into_raw();
            let mut obs_code_bytes = [0u8; 4];
            let bytes = rec.obs_code.as_bytes();
            // Full 4-byte width (obs_code_str, which every record echoes, was
            // refused above if longer); a 4-character code fills all four
            // bytes, shorter codes are NUL-padded.
            let m = bytes.len().min(4);
            obs_code_bytes[..m].copy_from_slice(&bytes[..m]);
            let entry = EmpyreanEphemerisEntry {
                orbit_id,
                epoch_mjd_tdb: rec.epoch.mjd_tdb(),
                ra_deg: rec.ra * r2d,
                dec_deg: rec.dec * r2d,
                rho_au: rec.rho,
                vrho_au_day: rec.vrho,
                vra_deg_day: rec.vra * r2d,
                vdec_deg_day: rec.vdec * r2d,
                light_time_days: rec.light_time.unwrap_or(f64::NAN),
                phase_angle_deg: rec.phase_angle.map(|v| v * r2d).unwrap_or(f64::NAN),
                elongation_deg: rec.elongation.map(|v| v * r2d).unwrap_or(f64::NAN),
                heliocentric_distance_au: rec.heliocentric_distance.unwrap_or(f64::NAN),
                mag: rec.apparent_magnitude.unwrap_or(f64::NAN),
                mag_sigma: f64::NAN,
                // Local-horizon / sky-motion angles are not part of the
                // Horizons observer-table record this path ingests, so
                // they are honestly unavailable (NaN) here. The native
                // generate_ephemeris path (ephemeris.rs) populates them.
                zenith_angle_deg: f64::NAN,
                azimuth_deg: f64::NAN,
                hour_angle_deg: f64::NAN,
                lunar_elongation_deg: f64::NAN,
                position_angle_deg: f64::NAN,
                sky_rate_deg_day: f64::NAN,
                obs_code: obs_code_bytes,
                // The Horizons observer-table record carries no sky
                // covariance or aberrated state, honestly absent here.
                has_covariance: 0,
                covariance: [[f64::NAN; 6]; 6],
                aberrated_state: [f64::NAN; 6],
                has_aberrated_covariance: 0,
                aberrated_covariance: [[f64::NAN; 6]; 6],
                // No sky covariance on a Horizons observer-table record, so
                // the kind is LINEAR and the joint is the absent width-0
                // joint, the same shape a native row carries when it has no
                // covariance.
                cov_kind: crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR,
                joint: crate::joint::empty_packed_joint(),
                // A Horizons observer-table record carries no sky covariance,
                // so there is no derivation and no mixture accounting.
                has_mixture_tally: 0,
                mixture_tally: crate::joint::absent_mixture_tally(),
                // The Horizons record names an object by its orbit id alone.
                object_id: std::ptr::null_mut(),
            };
            unsafe { ptr.add(i).write(entry) };
        }
        unsafe {
            (*out).entries = ptr;
            (*out).num_entries = n;
            // Horizons observer-table records carry no generation
            // warnings, honestly absent, empty list.
            (*out).warnings = std::ptr::null_mut();
            (*out).num_warnings = 0;
        }
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_query_horizons");
            -99
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// query_horizons_vectors
// ────────────────────────────────────────────────────────────────────

/// Query JPL Horizons for a Cartesian state vector at a single epoch.
///
/// `command` is the Horizons COMMAND string as a null-terminated UTF-8
/// string (e.g. `"99942;"`, `"DES=C/2019 Q4;"`). `epoch_mjd_tdb` is
/// the epoch in MJD TDB. `cache_dir` may be null to skip caching, or
/// a directory path where Horizons JSON responses are cached on disk.
///
/// On success writes the position (au) to `out_pos` (length 3) and the
/// velocity (au/day) to `out_vel` (length 3), both solar-system
/// barycenter (SSB) centered, ICRF.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_query_horizons_vectors(
    command: *const c_char,
    epoch_mjd_tdb: f64,
    cache_dir: *const c_char,
    out_pos: *mut f64,
    out_vel: *mut f64,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if command.is_null() || out_pos.is_null() || out_vel.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let command_str = match unsafe { CStr::from_ptr(command) }.to_str() {
            Ok(s) => s.to_string(),
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in command: {e}"));
                return -1;
            }
        };
        let cache_path = if cache_dir.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(cache_dir) }.to_str() {
                Ok(s) => Some(std::path::PathBuf::from(s)),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in cache_dir: {e}"));
                    return -1;
                }
            }
        };

        let mut cache_owner = cache_path.map(empyrean_core::data::DiskCache::new);
        let cache_ref = cache_owner.as_mut();

        let (pos, vel) = match empyrean_core::query::query_horizons_vectors(
            &command_str,
            empyrean_core::time::Epoch::from_mjd(epoch_mjd_tdb),
            cache_ref,
        ) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(&format!("Horizons vectors query failed: {e}"));
                return -2;
            }
        };
        unsafe {
            std::ptr::copy_nonoverlapping(pos.as_ptr(), out_pos, 3);
            std::ptr::copy_nonoverlapping(vel.as_ptr(), out_vel, 3);
        }
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_query_horizons_vectors");
            -99
        }
    }
}

// ────────────────────────────────────────────────────────────────────
// query_observations
// ────────────────────────────────────────────────────────────────────

/// Query the MPC observations API for ADES records of one or more
/// designations.
///
/// `designations` is an array of `num_designations` null-terminated
/// UTF-8 designations (e.g. `"99942"`, `"2024 YR4"`, `"67P"`). The
/// MPC API returns ADES_DF JSON; this function parses each row into
/// the C-ABI [`EmpyreanObservation`] struct, filling the full ADES
/// schema (perm_id / prov_id / trk_sub / mode / sys / ctr / pos1-3 /
/// rms_corr / rms_time_s / prec_time_microday / mag / rms_mag / band /
/// ast_cat / phot_cat / phot_ap /
/// log_snr / seeing / exp / rms_fit / n_stars / notes / remarks) when
/// present in the JSON.
///
/// On success `*out_ptr` carries a heap-allocated array of length
/// `*out_num`. Free with
/// [`empyrean_observations_free`](crate::od::empyrean_observations_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_query_observations(
    designations: *const *const c_char,
    num_designations: usize,
    cache_dir: *const c_char,
    out_ptr: *mut *mut EmpyreanObservation,
    out_num: *mut usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if designations.is_null() || out_ptr.is_null() || out_num.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_designations == 0 {
            set_last_error("at least one designation is required");
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_num = 0;
        }
        let mut ids: Vec<String> = Vec::with_capacity(num_designations);
        for i in 0..num_designations {
            let p = unsafe { *designations.add(i) };
            if p.is_null() {
                set_last_error(&format!("null designation at index {i}"));
                return -1;
            }
            match unsafe { CStr::from_ptr(p) }.to_str() {
                Ok(s) => ids.push(s.to_string()),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in designation[{i}]: {e}"));
                    return -1;
                }
            }
        }
        let cache_path = if cache_dir.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(cache_dir) }.to_str() {
                Ok(s) => Some(std::path::PathBuf::from(s)),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in cache_dir: {e}"));
                    return -1;
                }
            }
        };

        let id_refs: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
        let mut cache_owner = cache_path.map(empyrean_core::data::DiskCache::new);
        let cache_ref = cache_owner.as_mut();

        let records = match empyrean_core::query::query_observations(&id_refs, cache_ref) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(&format!("MPC query failed: {e}"));
                return -2;
            }
        };

        let n = records.len();
        if n == 0 {
            return 0;
        }
        // Refuse any over-length station code before building the array, so
        // a 4-byte-field overflow fails by name rather than being clipped to
        // a prefix that names a different station, and no partially-built
        // array needs unwinding.
        for rec in &records {
            if let Some(stn) = rec.get("stn").and_then(|x| x.as_str())
                && stn.len() > 4
            {
                set_last_error(&format!(
                    "MPC observation station code \"{stn}\" is longer than the \
                     4-byte MPC code field; truncating it would name a different \
                     station"
                ));
                return -1;
            }
        }
        let layout = std::alloc::Layout::array::<EmpyreanObservation>(n).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanObservation;
        if ptr.is_null() {
            set_last_error("allocation failed for observations array");
            return -5;
        }

        for (i, rec) in records.iter().enumerate() {
            let entry = mpc_record_to_empyrean_observation(rec);
            unsafe { ptr.add(i).write(entry) };
        }
        unsafe {
            *out_ptr = ptr;
            *out_num = n;
        }
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_query_observations");
            -99
        }
    }
}

/// Parse an MPC ADES_DF JSON record into a [`EmpyreanObservation`].
fn mpc_record_to_empyrean_observation(rec: &serde_json::Value) -> EmpyreanObservation {
    fn opt_str(v: &serde_json::Value, key: &str) -> *mut c_char {
        match v.get(key).and_then(|x| x.as_str()) {
            Some(s) if !s.is_empty() => CString::new(s).unwrap_or_default().into_raw(),
            _ => std::ptr::null_mut(),
        }
    }
    fn opt_f64(v: &serde_json::Value, key: &str) -> f64 {
        v.get(key).and_then(|x| x.as_f64()).unwrap_or(f64::NAN)
    }
    fn opt_i32(v: &serde_json::Value, key: &str) -> i32 {
        v.get(key)
            .and_then(|x| x.as_i64())
            .map(|n| n as i32)
            .unwrap_or(-1)
    }

    let mut obs_code = [0u8; 4];
    if let Some(stn) = rec.get("stn").and_then(|x| x.as_str()) {
        let bytes = stn.as_bytes();
        // Full 4-byte width: a 4-character station code fills all four
        // bytes, shorter codes are NUL-padded. Over-length codes are
        // refused up front by the caller (see `empyrean_query_observations`)
        // so this copy never truncates a code it was handed.
        let m = bytes.len().min(4);
        obs_code[..m].copy_from_slice(&bytes[..m]);
    }

    let obs_time_str = rec
        .get("obstime")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let obs_time = CString::new(obs_time_str).unwrap_or_default().into_raw();

    EmpyreanObservation {
        // Identification
        perm_id: opt_str(rec, "permid"),
        prov_id: opt_str(rec, "provid"),
        trk_sub: opt_str(rec, "trksub"),
        obs_id: opt_str(rec, "obsid"),
        obs_sub_id: opt_str(rec, "obssubid"),
        trk_id: opt_str(rec, "trkid"),

        // Observer
        obs_code,
        mode: opt_str(rec, "mode"),
        prog: opt_str(rec, "prog"),

        // Observer location (roving / spacecraft)
        sys: opt_str(rec, "sys"),
        ctr: opt_f64(rec, "ctr"),
        pos1: opt_f64(rec, "pos1"),
        pos2: opt_f64(rec, "pos2"),
        pos3: opt_f64(rec, "pos3"),

        // Astrometry
        obs_time,
        ra_deg: opt_f64(rec, "ra"),
        dec_deg: opt_f64(rec, "dec"),

        // Uncertainties
        rms_ra_arcsec: opt_f64(rec, "rmsra"),
        rms_dec_arcsec: opt_f64(rec, "rmsdec"),
        rms_corr: opt_f64(rec, "rmscorr"),
        rms_time_s: opt_f64(rec, "rmstime"),
        prec_time_microday: opt_f64(rec, "prectime"),

        // Astrometric catalog
        ast_cat: opt_str(rec, "astcat"),

        // Photometry
        mag: opt_f64(rec, "mag"),
        rms_mag: opt_f64(rec, "rmsmag"),
        band: opt_str(rec, "band"),
        phot_cat: opt_str(rec, "photcat"),
        phot_ap: opt_f64(rec, "photap"),

        // Supplementary diagnostics
        log_snr: opt_f64(rec, "logsnr"),
        seeing: opt_f64(rec, "seeing"),
        exp: opt_f64(rec, "exp"),
        rms_fit: opt_f64(rec, "rmsfit"),
        n_stars: opt_i32(rec, "nstars"),
        notes: opt_str(rec, "notes"),
        remarks: opt_str(rec, "remarks"),

        // Archive and submission (the MPC's lower-case ADES keys)
        trk_mpc: opt_str(rec, "trkmpc"),
        prec_ra: opt_f64(rec, "precra"),
        prec_dec: opt_f64(rec, "precdec"),
        unc_time: opt_f64(rec, "unctime"),
        reference: opt_str(rec, "ref"),
        disc: opt_str(rec, "disc"),
        sub_frm: opt_str(rec, "subfrm"),
        sub_fmt: opt_str(rec, "subfmt"),
        deprecated: opt_str(rec, "deprecated"),
    }
}

// ────────────────────────────────────────────────────────────────────
// query_radar
// ────────────────────────────────────────────────────────────────────

/// Query the JPL `sb_radar` API for delay/Doppler radar astrometry of one
/// or more designations.
///
/// `designations` is an array of `num_designations` null-terminated UTF-8
/// designations (e.g. `"99942"`, `"2024 YR4"`). Asteroid radar astrometry
/// is a JPL SSD product; it is **not** served by the MPC observations API
/// (`empyrean_query_observations` returns only optical / occultation
/// records), so radar ships as its own live-query entry point. JPL
/// `sb_radar` JSON records are converted to ADES-native scott
/// `RadarObservation`s and packed into the C-ABI
/// [`EmpyreanRadarObservation`] struct (the same layout
/// [`empyrean_read_ades`](crate::od::empyrean_read_ades) emits): the delay
/// value is in seconds, its σ in microseconds, Doppler in Hz, frequency in
/// MHz, and the `com` flag is a tri-state i8. `cache_dir` may be null to
/// skip caching, or a directory path where `sb_radar` JSON responses are
/// cached on disk.
///
/// An object with no radar astrometry contributes no records (it is not an
/// error). A JPL record that fails to parse (missing required field, or an
/// unrecognised DSN station code) is rejected loudly rather than silently
/// dropped: the whole call fails so no radar quietly goes missing.
///
/// On success `*out_ptr` carries a heap-allocated array of length
/// `*out_num`. Free with
/// [`empyrean_radar_observations_free`](crate::od::empyrean_radar_observations_free).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_query_radar(
    designations: *const *const c_char,
    num_designations: usize,
    cache_dir: *const c_char,
    out_ptr: *mut *mut EmpyreanRadarObservation,
    out_num: *mut usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if designations.is_null() || out_ptr.is_null() || out_num.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        if num_designations == 0 {
            set_last_error("at least one designation is required");
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_num = 0;
        }
        let mut ids: Vec<String> = Vec::with_capacity(num_designations);
        for i in 0..num_designations {
            let p = unsafe { *designations.add(i) };
            if p.is_null() {
                set_last_error(&format!("null designation at index {i}"));
                return -1;
            }
            match unsafe { CStr::from_ptr(p) }.to_str() {
                Ok(s) => ids.push(s.to_string()),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in designation[{i}]: {e}"));
                    return -1;
                }
            }
        }
        let cache_path = if cache_dir.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(cache_dir) }.to_str() {
                Ok(s) => Some(std::path::PathBuf::from(s)),
                Err(e) => {
                    set_last_error(&format!("invalid UTF-8 in cache_dir: {e}"));
                    return -1;
                }
            }
        };

        let id_refs: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
        let mut cache_owner = cache_path.map(empyrean_core::data::DiskCache::new);
        let cache_ref = cache_owner.as_mut();

        let records = match empyrean_core::query::query_radar(&id_refs, cache_ref) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(&format!("JPL sb_radar query failed: {e}"));
                return -2;
            }
        };

        // Convert each JPL `sb_radar` JSON record to a scott
        // `RadarObservation`. A record that fails to parse is a loud
        // error: no observation is silently dropped.
        let mut radar: Vec<RadarObservation> = Vec::with_capacity(records.len());
        for (i, rec) in records.iter().enumerate() {
            match RadarObservation::from_jpl_radar(rec) {
                Some(r) => radar.push(r),
                None => {
                    set_last_error(&format!(
                        "failed to parse JPL sb_radar record {i} (missing required field or unrecognised station code)"
                    ));
                    return -2;
                }
            }
        }

        let n = radar.len();
        if n == 0 {
            return 0;
        }
        let layout = std::alloc::Layout::array::<EmpyreanRadarObservation>(n).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) } as *mut EmpyreanRadarObservation;
        if ptr.is_null() {
            set_last_error("allocation failed for radar observations array");
            return -5;
        }

        for (i, r) in radar.iter().enumerate() {
            unsafe { ptr.add(i).write(scott_radar_to_c(r)) };
        }
        unsafe {
            *out_ptr = ptr;
            *out_num = n;
        }
        0
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_query_radar");
            -99
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Marshaling-level error paths only; no network. The C entry
    // point must reject bad pointers / encodings before any HTTP
    // request is attempted.

    /// A 4-character MPC station code survives the ADES_DF JSON → C
    /// observation marshal in all four bytes; a shorter code is NUL-padded.
    /// (Restoring the old `min(3)` pack reddens the 4-character case; the
    /// engine then names the full code itself downstream.)
    #[test]
    fn mpc_record_four_char_station_code_round_trips() {
        let four = mpc_record_to_empyrean_observation(&serde_json::json!({ "stn": "W68a" }));
        assert_eq!(
            &four.obs_code, b"W68a",
            "4-character stn must fill all four bytes, not be clipped"
        );
        let three = mpc_record_to_empyrean_observation(&serde_json::json!({ "stn": "703" }));
        assert_eq!(&three.obs_code, b"703\0", "shorter stn is NUL-padded");
        // The marshal always allocates an obs_time C string; reclaim it.
        unsafe {
            drop(CString::from_raw(four.obs_time));
            drop(CString::from_raw(three.obs_time));
        }
    }

    #[test]
    fn horizons_vectors_null_command_is_rejected() {
        let mut pos = [0.0_f64; 3];
        let mut vel = [0.0_f64; 3];
        let code = unsafe {
            empyrean_query_horizons_vectors(
                std::ptr::null(),
                60000.0,
                std::ptr::null(),
                pos.as_mut_ptr(),
                vel.as_mut_ptr(),
            )
        };
        assert_eq!(code, -1);
    }

    #[test]
    fn horizons_vectors_null_out_pointers_are_rejected() {
        let command = CString::new("99942;").unwrap();
        let mut vel = [0.0_f64; 3];
        let code = unsafe {
            empyrean_query_horizons_vectors(
                command.as_ptr(),
                60000.0,
                std::ptr::null(),
                std::ptr::null_mut(),
                vel.as_mut_ptr(),
            )
        };
        assert_eq!(code, -1);

        let mut pos = [0.0_f64; 3];
        let code = unsafe {
            empyrean_query_horizons_vectors(
                command.as_ptr(),
                60000.0,
                std::ptr::null(),
                pos.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(code, -1);
    }

    #[test]
    fn horizons_vectors_invalid_utf8_command_is_rejected() {
        // 0xFF is never valid UTF-8.
        let bad = [0xFFu8, 0x00];
        let mut pos = [0.0_f64; 3];
        let mut vel = [0.0_f64; 3];
        let code = unsafe {
            empyrean_query_horizons_vectors(
                bad.as_ptr() as *const c_char,
                60000.0,
                std::ptr::null(),
                pos.as_mut_ptr(),
                vel.as_mut_ptr(),
            )
        };
        assert_eq!(code, -1);
    }

    #[test]
    fn horizons_vectors_invalid_utf8_cache_dir_is_rejected() {
        let command = CString::new("99942;").unwrap();
        let bad = [0xFFu8, 0x00];
        let mut pos = [0.0_f64; 3];
        let mut vel = [0.0_f64; 3];
        let code = unsafe {
            empyrean_query_horizons_vectors(
                command.as_ptr(),
                60000.0,
                bad.as_ptr() as *const c_char,
                pos.as_mut_ptr(),
                vel.as_mut_ptr(),
            )
        };
        assert_eq!(code, -1);
    }
}
