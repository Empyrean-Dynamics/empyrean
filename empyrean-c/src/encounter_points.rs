//! The dense points of an encounter: one row per point the engine sampled
//! while an orbit flew through a close approach.
//!
//! `EventConfig::dense_output` (with `dense_output_cadence_days` and
//! `dense_origin`) makes the engine retain, for every encounter window, the
//! states it integrated through it. They arrive on
//! [`EmpyreanPropagationResult::encounters`](crate::propagate::EmpyreanPropagationResult)
//! as one [`EmpyreanEncounterPoint`] per point, in the engine's own order:
//! encounter by encounter, and in time inside an encounter. The array is
//! null and `num_encounters` zero unless `dense_output` was set, and for a
//! run in which no orbit had an encounter.
//!
//! The engine gives an encounter no identifier of its own, so `encounter` is
//! the position of the encounter in the engine's list for the whole call
//! (0, 1, 2, ...), the same for every point of one encounter. The
//! encounter's own events (its close approaches, entries and exits) are in
//! the event table; the engine states no link from an event to its
//! encounter, so none is invented here.

use std::ffi::CString;

use empyrean_core::constants::KM_PER_AU;
use empyrean_core::convert::frame_to_int;
use empyrean_core::propagation::PropagationResult;
use empyrean_core::{Epoch, Frame, Origin};

/// One dense point of one encounter.
///
/// `x, y, z, vx, vy, vz` are in au and au/day, in `frame` and about `origin`
/// (the encounter body for the default `dense_origin`, the Solar System
/// barycentre for the other). `covariance` is the state 6x6 in the same frame
/// and origin, valid when `has_covariance` is 1; an orbit that declared none
/// has 0 and a zero matrix. `distance_km` is the distance from the centre of
/// `body` to the point, NaN where it could not be formed (a barycentric
/// point in the ecliptic frame, flown through a prebuilt system). Owning:
/// the strings are freed with the array by
/// `empyrean_propagation_result_free`.
#[repr(C)]
pub struct EmpyreanEncounterPoint {
    /// The orbit that flew the encounter. Owned.
    pub orbit_id: *mut std::ffi::c_char,
    /// The orbit's object id, or null where it has none. Owned.
    pub object_id: *mut std::ffi::c_char,
    /// Index of the encounter in the engine's list for this call, the same
    /// for every point of one encounter.
    pub encounter: u64,
    /// Epoch of the point, MJD TDB.
    pub epoch_mjd_tdb: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    /// Distance from the centre of `body`, km; NaN where not formed.
    pub distance_km: f64,
    /// State covariance, valid when `has_covariance` is 1.
    pub covariance: [[f64; 6]; 6],
    /// NAIF id of the body encountered.
    pub body: i32,
    /// NAIF id of the origin the state is about.
    pub origin: i32,
    /// Frame, as `EmpyreanPropagatedState::frame`.
    pub frame: i32,
    /// 1 when `covariance` is the orbit's, 0 when the orbit declared none.
    pub has_covariance: u8,
}

fn c_string(s: &str) -> *mut std::ffi::c_char {
    CString::new(s)
        .unwrap_or_else(|_| CString::new("?").unwrap())
        .into_raw()
}

/// The barycentric ICRF position of a body, au, or why it cannot be had.
pub(crate) type BodyPosition<'a> = &'a dyn Fn(Origin, Epoch, Frame) -> Option<[f64; 3]>;

/// Marshal every dense point of every encounter of `result`.
///
/// `body_position` places the encounter body about the barycentre at an
/// epoch and in a frame; it is asked only for points whose origin is not the
/// body itself, and `None` leaves that point's `distance_km` NaN.
pub(crate) fn encounter_points_to_c(
    result: &PropagationResult,
    input_orbit_ids: &[String],
    input_object_ids: &[String],
    body_position: BodyPosition<'_>,
) -> (*mut EmpyreanEncounterPoint, usize) {
    let mut points: Vec<EmpyreanEncounterPoint> = Vec::new();
    for (encounter, enc) in result.encounters.iter().enumerate() {
        // The engine names an orbit by its position in the batch it was
        // given ("orbit_3"); the caller's own ids are put back, as the
        // states and events carry them.
        let position: Option<usize> = enc
            .orbit_id
            .strip_prefix("orbit_")
            .and_then(|k| k.parse().ok())
            .or_else(|| input_orbit_ids.iter().position(|id| *id == enc.orbit_id));
        let orbit_id = position
            .and_then(|k| input_orbit_ids.get(k))
            .map_or(enc.orbit_id.as_str(), String::as_str);
        let object_id = position
            .and_then(|k| input_object_ids.get(k))
            .map(String::as_str)
            .or(enc.object_id.as_deref())
            .filter(|s| !s.is_empty());
        for (_, coord, cov) in enc.states.iter() {
            let epoch = coord.t;
            let distance_km = if coord.origin == enc.body {
                (coord.x * coord.x + coord.y * coord.y + coord.z * coord.z).sqrt() * KM_PER_AU
            } else {
                match body_position(enc.body, epoch, coord.frame) {
                    Some(b) => {
                        let (dx, dy, dz) = (coord.x - b[0], coord.y - b[1], coord.z - b[2]);
                        (dx * dx + dy * dy + dz * dz).sqrt() * KM_PER_AU
                    }
                    None => f64::NAN,
                }
            };
            points.push(EmpyreanEncounterPoint {
                orbit_id: c_string(orbit_id),
                object_id: object_id.map_or(std::ptr::null_mut(), c_string),
                encounter: encounter as u64,
                epoch_mjd_tdb: epoch.mjd_tdb(),
                x: coord.x,
                y: coord.y,
                z: coord.z,
                vx: coord.vx,
                vy: coord.vy,
                vz: coord.vz,
                distance_km,
                covariance: cov.unwrap_or([[0.0; 6]; 6]),
                body: enc.body.naif_id(),
                origin: coord.origin.naif_id(),
                frame: frame_to_int(coord.frame),
                has_covariance: u8::from(cov.is_some()),
            });
        }
    }
    crate::auto::boxed(points)
}

/// Free an array made by [`encounter_points_to_c`], its strings first.
///
/// # Safety
/// `ptr` and `n` must be exactly a pair returned by it, freed once.
pub(crate) unsafe fn free_encounter_points(ptr: *mut EmpyreanEncounterPoint, n: usize) {
    if ptr.is_null() {
        return;
    }
    for p in unsafe { std::slice::from_raw_parts(ptr, n) } {
        if !p.orbit_id.is_null() {
            drop(unsafe { CString::from_raw(p.orbit_id) });
        }
        if !p.object_id.is_null() {
            drop(unsafe { CString::from_raw(p.object_id) });
        }
    }
    unsafe { crate::auto::free_boxed(ptr, n) };
}
