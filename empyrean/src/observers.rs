//! MPC observatory code → observer state queries.

use crate::context::Context;
use crate::coordinate::{Frame, Origin, int_to_frame};
use crate::error::{Error, Result};
use std::ffi::CString;

/// Observer state at one epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Observer {
    /// MPC observatory code (up to 4 characters). Carried across the FFI
    /// boundary in a fixed 4-byte field; a code longer than four bytes is
    /// refused by name when marshalled, never truncated.
    pub obs_code: String,
    /// Epoch.
    pub epoch: crate::Epoch,
    /// Position in the [`frame`](Self::frame) / [`origin`](Self::origin)
    /// basis (au).
    pub position: [f64; 3],
    /// Velocity in the [`frame`](Self::frame) / [`origin`](Self::origin)
    /// basis (au/day).
    pub velocity: [f64; 3],
    /// Observing night as YYYYMMDD integer, or -1 if unavailable
    /// (space-based observers, or a site without a longitude).
    ///
    /// The night is the local calendar date on which the observing night
    /// began: the UTC epoch is shifted by the site's east longitude to
    /// local mean solar time, and epochs before local noon stamp the
    /// previous date. MPC east-of-Greenwich longitudes in \\( [0, 360) \\)
    /// are wrapped to signed \\( [-180, 180] \\) before the fold, so a
    /// site west of Greenwich (e.g. \\( 289^\circ \\)E in Chile) shifts by
    /// \\( -71^\circ \\), not \\( +19 \\) hours.
    pub observing_night: i32,
    /// Reference frame [`position`](Self::position) and
    /// [`velocity`](Self::velocity) are expressed in.
    ///
    /// Read off the returned state rather than echoed from the request,
    /// so a row always reports the basis that actually produced it.
    pub frame: Frame,
    /// Body the state is relative to.
    pub origin: Origin,
    /// The observation time as stated, when the observer was built from a
    /// stamp ([`ObserverEpoch::Utc`] or [`ObserverEpoch::Ut`], through
    /// [`Context::get_observers_at`]); `None` when it was built from a TDB
    /// epoch. [`epoch`](Self::epoch) is the TDB instant the stamp's
    /// conversion defines.
    pub stamp: Option<ObservationStamp>,
}

/// An observation time as stated, in the scale it was stated in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObservationStamp {
    /// A UTC stamp, an MJD at or after 1960-01-01.
    Utc(f64),
    /// A UT stamp, an MJD before 1960-01-01 (read as UT1).
    Ut(f64),
}

/// The epoch an observer is requested at: a TDB instant, or an observation
/// stamp as stated.
///
/// A stamp is converted to TDB once, by the engine, and the observer keeps
/// it ([`Observer::stamp`]); the Earth's rotation reads a UT stamp as UT1.
/// A UTC stamp before 1960-01-01 and a UT stamp at or after it are refused
/// by name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObserverEpoch {
    /// An MJD in TDB; no stamp is kept.
    Tdb(f64),
    /// An MJD in UTC (at or after 1960-01-01).
    Utc(f64),
    /// An MJD in UT (before 1960-01-01).
    Ut(f64),
}

impl ObserverEpoch {
    fn to_ffi(self) -> (f64, i32) {
        match self {
            Self::Tdb(m) => (m, empyrean_sys::EMPYREAN_OBSERVER_STAMP_NONE as i32),
            Self::Utc(m) => (m, empyrean_sys::EMPYREAN_OBSERVER_STAMP_UTC as i32),
            Self::Ut(m) => (m, empyrean_sys::EMPYREAN_OBSERVER_STAMP_UT as i32),
        }
    }
}

impl Observer {
    pub(crate) fn from_ffi(o: &empyrean_sys::EmpyreanObserver) -> Result<Self> {
        Ok(Self {
            obs_code: obs_code_from_bytes(&o.obs_code),
            epoch: crate::Epoch::from_mjd_tdb(o.epoch_mjd_tdb),
            position: [o.x, o.y, o.z],
            velocity: [o.vx, o.vy, o.vz],
            observing_night: o.observing_night,
            frame: int_to_frame(o.frame)?,
            origin: Origin::from_naif_id(o.origin).ok_or_else(|| {
                Error::invalid_input(format!(
                    "libempyrean returned an unknown origin NAIF id: {}",
                    o.origin
                ))
            })?,
            stamp: match o.stamp_scale {
                x if x == empyrean_sys::EMPYREAN_OBSERVER_STAMP_NONE as i32 => None,
                x if x == empyrean_sys::EMPYREAN_OBSERVER_STAMP_UTC as i32 => {
                    Some(ObservationStamp::Utc(o.stamp_mjd))
                }
                x if x == empyrean_sys::EMPYREAN_OBSERVER_STAMP_UT as i32 => {
                    Some(ObservationStamp::Ut(o.stamp_mjd))
                }
                other => {
                    return Err(Error::invalid_input(format!(
                        "libempyrean returned an unknown observer stamp scale: {other}"
                    )));
                }
            },
        })
    }
}

pub(crate) fn obs_code_from_bytes(bytes: &[u8; 4]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

impl Context {
    /// Compute observer states (cross product: codes × epochs) in a
    /// caller-chosen `(frame, origin)` basis.
    ///
    /// Returns `obs_codes.len() * epochs.len()` observer entries in
    /// code-major order: all epochs for `obs_codes[0]`, then all epochs
    /// for `obs_codes[1]`, so `result[i * epochs.len() + j]` is
    /// `(obs_codes[i], epochs[j])`.
    ///
    /// # Choosing a basis
    ///
    /// [`Frame::ICRF`] with [`Origin::SSB`] is the **construction
    /// basis**, the one every consumer of an observer state requires,
    /// and the one to pass when the observers are headed for ephemeris
    /// generation or orbit determination. Requesting it takes no
    /// transform at all: the observers come back exactly as constructed,
    /// bit for bit. Any other basis rotates and/or translates them, which
    /// is what a consumer plotting observer geometry wants (e.g.
    /// heliocentric ecliptic site positions via
    /// `(Frame::EclipticJ2000, Origin::SUN)`).
    ///
    /// # Errors
    ///
    /// Every rejection aborts the whole call; there is no partial output
    /// and no silently untransformed entry. The failures keep the
    /// engine's two axes rather than being flattened onto one:
    /// [`Error::code`] is `-1` when the remedy is different arguments (an
    /// unknown observatory code, a frame an observer cannot be rotated
    /// into, an origin that is an MPC site rather than an SPK body) and
    /// `-2` when the remedy is to load or fetch data (an unfetched
    /// spacecraft kernel, an SPK coverage gap, a BPC window that ends
    /// before the requested epoch).
    pub fn get_observers(
        &self,
        obs_codes: &[&str],
        epochs: &[crate::Epoch],
        frame: Frame,
        origin: Origin,
    ) -> Result<Vec<Observer>> {
        let cstrings: Vec<CString> = obs_codes
            .iter()
            .map(|&c| {
                CString::new(c).map_err(|_| Error::invalid_input("observatory code has NUL byte"))
            })
            .collect::<Result<Vec<_>>>()?;
        let ptrs: Vec<*const std::ffi::c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let epochs_mjd_tdb: Vec<f64> = epochs
            .iter()
            .map(|e| e.mjd_tdb())
            .collect::<Result<Vec<_>>>()?;
        self.observers_ffi(&ptrs, &epochs_mjd_tdb, None, frame, origin)
    }

    /// Compute observer states at epochs stated in a named scale: TDB, or
    /// a UTC or UT stamp that the observer keeps ([`Observer::stamp`]).
    ///
    /// As [`get_observers`](Self::get_observers), whose rows a
    /// [`ObserverEpoch::Tdb`] epoch gives bit for bit. A stamp is converted
    /// to TDB once by the engine; a UTC stamp before 1960-01-01, a UT stamp
    /// at or after it and a non-finite stamp are refused by name
    /// ([`Error::code`] `-1`).
    pub fn get_observers_at(
        &self,
        obs_codes: &[&str],
        epochs: &[ObserverEpoch],
        frame: Frame,
        origin: Origin,
    ) -> Result<Vec<Observer>> {
        let cstrings: Vec<CString> = obs_codes
            .iter()
            .map(|&c| {
                CString::new(c).map_err(|_| Error::invalid_input("observatory code has NUL byte"))
            })
            .collect::<Result<Vec<_>>>()?;
        let ptrs: Vec<*const std::ffi::c_char> = cstrings.iter().map(|s| s.as_ptr()).collect();
        let (mjds, scales): (Vec<f64>, Vec<i32>) = epochs.iter().map(|e| e.to_ffi()).unzip();
        self.observers_ffi(&ptrs, &mjds, Some(&scales), frame, origin)
    }

    fn observers_ffi(
        &self,
        ptrs: &[*const std::ffi::c_char],
        epochs_mjd: &[f64],
        scales: Option<&[i32]>,
        frame: Frame,
        origin: Origin,
    ) -> Result<Vec<Observer>> {
        let mut result = empyrean_sys::EmpyreanObserverResult {
            observers: std::ptr::null_mut(),
            num_observers: 0,
        };
        let code = unsafe {
            empyrean_sys::empyrean_get_observers_at(
                self.as_raw(),
                ptrs.as_ptr(),
                ptrs.len(),
                epochs_mjd.as_ptr(),
                scales.map_or(std::ptr::null(), |s| s.as_ptr()),
                epochs_mjd.len(),
                frame as i32,
                origin.naif_id(),
                &mut result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        // An empty request comes back as a null array; a null pointer is not
        // a valid slice even at length zero.
        let observers: Result<Vec<Observer>> = if result.observers.is_null() {
            Ok(Vec::new())
        } else {
            unsafe {
                std::slice::from_raw_parts(result.observers, result.num_observers)
                    .iter()
                    .map(Observer::from_ffi)
                    .collect()
            }
        };
        // Free before propagating: the native array is owned regardless
        // of whether marshaling every row succeeded.
        unsafe { empyrean_sys::empyrean_observer_result_free(&mut result) };
        observers
    }
}
