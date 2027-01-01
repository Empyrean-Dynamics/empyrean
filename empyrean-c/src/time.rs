//! C ABI exports for time conversion.
//!
//! Native (no astropy detour) conversion between ISO 8601 UTC strings
//! and MJD values, and between MJD values of any two public time
//! scales (UTC, TDB, UT). Backed by villeneuve's leap-second table, the
//! TT minus UT1 model for stamps before 1960, and the full periodic
//! Fairhead & Bretagnon (1990) TDB-TT series: the annual term is
//! carried, not truncated away. Numeric conversion is numeric end to
//! end ([`empyrean_mjd_to_mjd`]); no text sits between two MJD values.

use std::ffi::{CStr, c_char};
use std::panic::AssertUnwindSafe;

use empyrean_core::time::{Epoch, TDB, TaggedEpoch, TimeError, TimeScale, UT, UTC};

use crate::set_last_error;

/// Time scale tag for the time functions: the scales an MJD value or an
/// ISO string can be read or written in.
///
/// The integer contract is pinned: `0` is UTC, `1` is TDB, `2` is UT
/// (Universal Time, for observation stamps before 1960-01-01 where UTC
/// did not exist). A scale integer is mapped by explicit match, never
/// cast, so an unknown value is a named error rather than a silent
/// reinterpretation. The scale set is the engine's own: TAI and TT are
/// not scales an epoch is stamped in here.
///
/// **Not the observer-stamp coding.** `EMPYREAN_OBSERVER_STAMP_*` (used by
/// `empyrean_get_observers_at` and the observer rows) is a second integer
/// coding of the same scales with different values: NONE (which means TDB)
/// = 0, UTC = 1, UT = 2, against this enum's UTC = 0, TDB = 1, UT = 2.
/// The two are not interchangeable, and passing one family's code where the
/// other is read converts the epoch with the wrong scale and raises no
/// error (UTC and TDB differ by about 69 s).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmpyreanTimeScale {
    /// Coordinated Universal Time (civil time, with leap seconds).
    UTC = 0,
    /// Barycentric Dynamical Time, the scale every epoch the engine
    /// computes is expressed in, with no leap seconds.
    TDB = 1,
    /// Universal Time, read as UT1 for stamps before 1960-01-01.
    UT = 2,
}

impl EmpyreanTimeScale {
    fn from_int(val: i32) -> Result<Self, String> {
        match val {
            0 => Ok(Self::UTC),
            1 => Ok(Self::TDB),
            2 => Ok(Self::UT),
            other => Err(format!(
                "unknown time scale: {other} (expected 0=UTC, 1=TDB, 2=UT)"
            )),
        }
    }

    fn engine(self) -> TimeScale {
        match self {
            Self::UTC => TimeScale::UTC,
            Self::TDB => TimeScale::TDB,
            Self::UT => TimeScale::UT,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::UTC => "UTC",
            Self::TDB => "TDB",
            Self::UT => "UT",
        }
    }
}

fn int_to_scale(val: i32) -> Result<EmpyreanTimeScale, String> {
    EmpyreanTimeScale::from_int(val)
}

/// MJD in `from` re-expressed in `to`, numerically. Same-scale pairs
/// validate the stamp and return it unchanged; every other pair goes
/// through TDB.
fn convert_mjd(mjd: f64, from: EmpyreanTimeScale, to: EmpyreanTimeScale) -> Result<f64, TimeError> {
    if from == to {
        match from {
            EmpyreanTimeScale::UTC => {
                Epoch::<UTC>::try_from_mjd(mjd)?;
            }
            EmpyreanTimeScale::UT => {
                Epoch::<UT>::try_from_mjd(mjd)?;
            }
            EmpyreanTimeScale::TDB => {
                if !mjd.is_finite() {
                    return Err(TimeError::NonFiniteInput(format!("MJD {mjd} (TDB)")));
                }
            }
        }
        return Ok(mjd);
    }
    let tdb: Epoch<TDB> = TaggedEpoch::new(mjd, from.engine()).into_tdb()?;
    match to {
        EmpyreanTimeScale::TDB => Ok(tdb.mjd_tdb()),
        EmpyreanTimeScale::UTC => Ok(tdb.to_utc()?.mjd_utc()),
        EmpyreanTimeScale::UT => Ok(tdb.try_to_ut()?.mjd_ut()),
    }
}

/// Parse an ISO 8601 UTC string (e.g. ``"2024-08-01T00:00:00.000Z"``)
/// to MJD in the requested target scale.
///
/// `scale` is an [`EmpyreanTimeScale`] value: `0` UTC, `1` TDB, `2` UT.
///
/// On success writes the MJD value to `*out_mjd` and returns 0.
/// On failure returns a negative code; consult
/// [`empyrean_last_error`](crate::empyrean_last_error).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_iso_to_mjd(
    iso: *const c_char,
    scale: i32,
    out_mjd: *mut f64,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if iso.is_null() || out_mjd.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let iso_str = match unsafe { CStr::from_ptr(iso) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in iso: {e}"));
                return -1;
            }
        };
        let target = match int_to_scale(scale) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let utc_epoch = match Epoch::<UTC>::from_iso(iso_str) {
            Ok(e) => e,
            Err(e) => {
                set_last_error(&format!("ISO parse failed: {e}"));
                return -2;
            }
        };
        let mjd = match convert_mjd(utc_epoch.mjd_utc(), EmpyreanTimeScale::UTC, target) {
            Ok(m) => m,
            Err(e) => {
                set_last_error(&format!("UTC to {} conversion failed: {e}", target.name()));
                return -3;
            }
        };
        unsafe { *out_mjd = mjd };
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_iso_to_mjd");
            -99
        }
    }
}

/// Format an MJD value (in the given scale) as an ISO 8601 UTC string.
///
/// `scale` is an [`EmpyreanTimeScale`] value: `0` UTC, `1` TDB, `2` UT. Writes a null-terminated
/// string of length ≤ `buf_len-1` into `out_buf`. A 32-byte buffer is
/// always sufficient (typical output is 24 bytes:
/// ``"2024-08-01T00:00:00.000Z"``).
///
/// Returns 0 on success; negative on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_mjd_to_iso(
    mjd: f64,
    scale: i32,
    out_buf: *mut c_char,
    buf_len: usize,
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if out_buf.is_null() || buf_len == 0 {
            set_last_error("null or zero-length output buffer");
            return -1;
        }
        let source = match int_to_scale(scale) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let iso = match source {
            EmpyreanTimeScale::UT => Epoch::<UT>::try_from_mjd(mjd).and_then(|e| e.to_iso()),
            EmpyreanTimeScale::UTC => Epoch::<UTC>::try_from_mjd(mjd).and_then(|e| e.to_iso()),
            EmpyreanTimeScale::TDB => Epoch::<TDB>::from_mjd(mjd)
                .to_utc()
                .and_then(|e| e.to_iso()),
        };
        let iso = match iso {
            Ok(s) => s,
            Err(err) => {
                set_last_error(&err.to_string());
                return -1;
            }
        };
        let bytes = iso.as_bytes();
        if bytes.len() + 1 > buf_len {
            set_last_error(&format!(
                "buffer too small: need {} bytes (incl. NUL), got {buf_len}",
                bytes.len() + 1,
            ));
            return -2;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
            *out_buf.add(bytes.len()) = 0;
        }
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_mjd_to_iso");
            -99
        }
    }
}

/// Convert an MJD value from one time scale to another, numerically.
///
/// `from` and `to` are [`EmpyreanTimeScale`] values (`0` UTC, `1` TDB,
/// `2` UT). No text is formed on the way: the two stamps are numbers
/// end to end. Same-scale pairs validate the stamp (finite, and in
/// range for UT) and return it unchanged.
///
/// On success writes the converted MJD to `*out` and returns 0.
/// Returns `-1` for a null pointer or an unknown scale and `-3` when
/// the conversion is refused (a non-finite stamp, a stamp outside the
/// range of the scale); consult
/// [`empyrean_last_error`](crate::empyrean_last_error).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_mjd_to_mjd(mjd: f64, from: i32, to: i32, out: *mut f64) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let (from_scale, to_scale) = match (int_to_scale(from), int_to_scale(to)) {
            (Ok(f), Ok(t)) => (f, t),
            (Err(e), _) | (_, Err(e)) => {
                set_last_error(&e);
                return -1;
            }
        };
        match convert_mjd(mjd, from_scale, to_scale) {
            Ok(m) => {
                unsafe { *out = m };
                0
            }
            Err(e) => {
                set_last_error(&format!(
                    "{} to {} conversion failed: {e}",
                    from_scale.name(),
                    to_scale.name()
                ));
                -3
            }
        }
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_mjd_to_mjd");
            -99
        }
    }
}

/// Parse a time scale name (`"UTC"`, `"TDB"` or `"UT"`, exactly as
/// [`empyrean_time_scale_name`] writes them) to its [`EmpyreanTimeScale`]
/// value.
///
/// Returns 0 and writes the value to `*out` on success; `-1` for a null
/// pointer, invalid UTF-8 or a name that is not one of the three.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_time_scale_parse(name: *const c_char, out: *mut i32) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if name.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let text = match unsafe { CStr::from_ptr(name) }.to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in time scale name: {e}"));
                return -1;
            }
        };
        let scale = match text {
            "UTC" => EmpyreanTimeScale::UTC,
            "TDB" => EmpyreanTimeScale::TDB,
            "UT" => EmpyreanTimeScale::UT,
            other => {
                set_last_error(&format!(
                    "unknown time scale name: {other:?} (expected \"UTC\", \"TDB\" or \"UT\")"
                ));
                return -1;
            }
        };
        unsafe { *out = scale as i32 };
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_time_scale_parse");
            -99
        }
    }
}

/// Write the name of a time scale (`"UTC"`, `"TDB"` or `"UT"`) as a
/// null-terminated string into `buf` (at most `len` bytes including the
/// terminator; 4 always suffices).
///
/// Returns 0 on success; `-1` for a null buffer, a zero length or an
/// unknown scale; `-2` when the buffer is too small.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_time_scale_name(scale: i32, buf: *mut c_char, len: usize) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() || len == 0 {
            set_last_error("null or zero-length output buffer");
            return -1;
        }
        let name = match int_to_scale(scale) {
            Ok(s) => s.name(),
            Err(e) => {
                set_last_error(&e);
                return -1;
            }
        };
        let bytes = name.as_bytes();
        if bytes.len() + 1 > len {
            set_last_error(&format!(
                "buffer too small: need {} bytes (incl. NUL), got {len}",
                bytes.len() + 1
            ));
            return -2;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, bytes.len());
            *buf.add(bytes.len()) = 0;
        }
        0
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in empyrean_time_scale_name");
            -99
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    const UTC_: i32 = EmpyreanTimeScale::UTC as i32;
    const TDB_: i32 = EmpyreanTimeScale::TDB as i32;
    const UT_: i32 = EmpyreanTimeScale::UT as i32;

    fn convert(mjd: f64, from: i32, to: i32) -> (i32, f64) {
        let mut out = f64::NAN;
        let code = unsafe { empyrean_mjd_to_mjd(mjd, from, to, &mut out) };
        (code, out)
    }

    /// The numeric conversion is the engine's own typed conversion, bit
    /// for bit, and carries no text step. Mutation: returning the stamp
    /// unchanged for a UTC to TDB pair goes red on the first assert.
    #[test]
    fn utc_to_tdb_is_the_engines_typed_conversion() {
        for mjd in [51544.5, 57023.25, 60000.123456789, 60523.0, 61000.75] {
            let (code, got) = convert(mjd, UTC_, TDB_);
            assert_eq!(code, 0);
            let want = Epoch::<UTC>::try_from_mjd(mjd)
                .unwrap()
                .to_tdb()
                .unwrap()
                .mjd_tdb();
            assert_eq!(got, want, "bit-exact against the typed conversion at {mjd}");
            assert!(got > mjd, "TDB leads UTC by 64 s or more after 1972");
        }
    }

    /// Every ordered pair the engine defines round-trips, and a same-scale
    /// pair is exact. UTC exists only from 1960, UT only before it, so the
    /// UT pairs are exercised at a 1941 stamp and the UTC pair at a modern
    /// stamp.
    #[test]
    fn every_pair_round_trips_and_same_scale_is_exact() {
        let cases: [(f64, &[i32]); 2] =
            [(60000.123456789, &[UTC_, TDB_]), (30000.25, &[UT_, TDB_])];
        for (mjd, scales) in cases {
            for &a in scales {
                let (c, same) = convert(mjd, a, a);
                assert_eq!((c, same), (0, mjd));
                for &b in scales {
                    let (c1, mid) = convert(mjd, a, b);
                    assert_eq!(c1, 0, "{a} to {b}");
                    let (c2, back) = convert(mid, b, a);
                    assert_eq!(c2, 0);
                    assert!((back - mjd).abs() < 1e-9, "{a}->{b}->{a}: {back} vs {mjd}");
                }
            }
        }
    }

    /// A UT stamp after 1960 is refused by the engine's own error, not
    /// converted to a wrong number.
    #[test]
    fn a_scale_outside_its_era_is_refused_by_name() {
        let (c, _) = convert(60000.0, UT_, TDB_);
        assert_eq!(c, -3);
        let (c, _) = convert(60000.0, UTC_, UT_);
        assert_eq!(c, -3);
    }

    /// Refusals are named by code: a null output or an unknown scale is -1,
    /// a non-finite stamp is -3 and writes nothing.
    #[test]
    fn refusals_carry_their_codes_and_write_nothing() {
        let mut out = 1234.0;
        assert_eq!(
            unsafe { empyrean_mjd_to_mjd(60000.0, UTC_, TDB_, std::ptr::null_mut()) },
            -1
        );
        assert_eq!(
            unsafe { empyrean_mjd_to_mjd(60000.0, 7, TDB_, &mut out) },
            -1
        );
        assert_eq!(
            unsafe { empyrean_mjd_to_mjd(60000.0, UTC_, -1, &mut out) },
            -1
        );
        assert_eq!(out, 1234.0);
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                unsafe { empyrean_mjd_to_mjd(bad, UTC_, TDB_, &mut out) },
                -3
            );
        }
        assert_eq!(out, 1234.0, "a refused conversion leaves the output alone");
    }

    /// Names parse and print as each other for the whole scale set, and an
    /// unknown name, a lowercase name and a short buffer are refused.
    #[test]
    fn scale_names_round_trip_and_refuse_the_unknown() {
        for (code, name) in [(UTC_, "UTC"), (TDB_, "TDB"), (UT_, "UT")] {
            let mut buf = [0 as c_char; 4];
            assert_eq!(
                unsafe { empyrean_time_scale_name(code, buf.as_mut_ptr(), buf.len()) },
                0
            );
            let printed = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
            assert_eq!(printed, name);
            let c = CString::new(name).unwrap();
            let mut back = -1;
            assert_eq!(
                unsafe { empyrean_time_scale_parse(c.as_ptr(), &mut back) },
                0
            );
            assert_eq!(back, code);
        }
        let mut v = -1;
        for bad in ["utc", "TAI", "", "TT"] {
            let c = CString::new(bad).unwrap();
            assert_eq!(
                unsafe { empyrean_time_scale_parse(c.as_ptr(), &mut v) },
                -1,
                "{bad}"
            );
        }
        let mut short = [0 as c_char; 2];
        assert_eq!(
            unsafe { empyrean_time_scale_name(UTC_, short.as_mut_ptr(), short.len()) },
            -2
        );
        assert_eq!(
            unsafe { empyrean_time_scale_name(9, short.as_mut_ptr(), 4) },
            -1
        );
    }

    /// The scale tag is a 4-byte integer with the pinned values; its
    /// layout is the C ABI's.
    #[test]
    fn the_scale_tag_layout_is_pinned() {
        assert_eq!(std::mem::size_of::<EmpyreanTimeScale>(), 4);
        assert_eq!(std::mem::align_of::<EmpyreanTimeScale>(), 4);
        assert_eq!((UTC_, TDB_, UT_), (0, 1, 2));
    }
}
