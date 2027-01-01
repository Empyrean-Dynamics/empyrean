//! Error type for empyrean FFI calls.

use std::ffi::CStr;
use std::fmt;

/// Error returned from an empyrean FFI call.
///
/// Carries the integer error code from libempyrean and the thread-local
/// error message captured at the time of the failure.
#[derive(Debug, Clone)]
pub struct Error {
    /// Numeric error code returned from libempyrean. Zero means success;
    /// negative values indicate the error category, the engine's own
    /// `ErrorCategory::error_code`: -1 invalid argument, -2 missing data,
    /// -3 a coordinate transform that failed, -4 a flight or fit that did not
    /// converge (or came out physically inconsistent), -5 I/O error.
    ///
    /// -2 is the missing-data **category**, not one failure: it covers a
    /// named set of files the data directory does not have (no fetch was
    /// attempted), a fetch that was attempted and failed, a 404 from an
    /// upstream that rotated or withdrew a pinned kernel, a refused
    /// connection, a mid-transfer failure, and the category's other
    /// residents (a kernel that read but would not parse, an
    /// Earth-orientation coverage gap, a force-model tier whose inputs
    /// are not loaded). Two implications DO hold and are the ones to
    /// key on: a non-empty
    /// [`missing_data_files`](Self::missing_data_files) list means the
    /// named-files shape, and a message starting `"Data download
    /// failed: "` means a failed acquisition. Anything else under -2:
    /// read the message.
    ///
    /// -5 is local I/O: a read or write against the filesystem. A
    /// failed acquisition is **not** -5: its remedy is connectivity or
    /// a stale kernel pin, never local file repair.
    ///
    /// -6 is the one code libempyrean never returns, because it is the
    /// code for libempyrean not being there: the engine library could
    /// not be found or opened, so no call was made and no engine error
    /// exists to report. Its
    /// [`message`](Self::message) names every location the lookup tried,
    /// in order, with the reason each did not serve. See
    /// [`Context::from_data_dir`](crate::Context::from_data_dir).
    pub code: i32,
    /// Error message captured from `empyrean_last_error()` at the time
    /// of the failure.
    pub message: String,
    /// Data files a construction found absent.
    ///
    /// Non-empty whenever the engine reported a missing-data shortfall by
    /// name: [`Context::from_data_dir_with`](crate::Context::from_data_dir_with)
    /// under `refresh: false`,
    /// [`Context::from_data_dir`](crate::Context::from_data_dir) (which
    /// resolves that way under the `EMPYREAN_OFFLINE` floor, and reports
    /// the same payload when the engine names files on any other path),
    /// and [`download_data`](crate::download_data). It names **every**
    /// file the requested tier needs and the directory does not have, so
    /// a caller can fetch or report exactly that set in one pass instead
    /// of splitting [`message`](Self::message) back apart on a separator
    /// a filename may itself contain. Empty for every failure that is not
    /// a named data shortfall. Prefer
    /// [`missing_data_files`](Self::missing_data_files) to reading the
    /// field.
    pub missing_data_files: Vec<String>,
    /// Zero-based index of the offending orbit in the batch the failing
    /// call was given, when the failure belongs to one orbit.
    ///
    /// A batch propagation takes \\(N\\) orbits × \\(M\\) epochs and
    /// fails as a whole, so without this the only route from "the call
    /// failed" to "orbit 2317 failed" is to re-run the batch one orbit
    /// at a time. Read it through
    /// [`orbit_index`](Self::orbit_index).
    pub orbit_index: Option<usize>,
    /// The `orbit_id` of the offending orbit, the caller's own string,
    /// or the positional `"orbit_{i}"` the boundary substitutes when the
    /// caller left the field unset. Read it through
    /// [`orbit_id`](Self::orbit_id).
    pub orbit_id: Option<String>,
    /// The epoch that identifies the failure, MJD TDB: the requested
    /// output epoch when the failure is tied to one, otherwise the
    /// offending orbit's own epoch. Read it through
    /// [`epoch_mjd_tdb`](Self::epoch_mjd_tdb).
    pub epoch_mjd_tdb: Option<f64>,
    /// Which refusal of [`split_gaussian`](crate::split_gaussian) this is,
    /// when the failure is one; `None` for every other failure. Read it
    /// through [`split_refusal`](Self::split_refusal).
    ///
    /// Boxed so a failure that is not a split refusal stays the size it was.
    pub split: Option<Box<GaussianSplitRefusal>>,
    /// Which refusal of an observation file this is, with its line, column
    /// and value, when the failure is one; `None` for every other failure.
    /// Read it through [`ades_error`](Self::ades_error).
    ///
    /// Boxed so a failure that is not a refusal stays the size it was.
    pub ades: Option<Box<AdesError>>,
}

/// Which refusal of an observation file a reader raised.
///
/// The first ten are the ADES PSV reader's; the `Mpc80` ones are the
/// 80-column reader's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdesErrorKind {
    /// The file could not be read.
    Io,
    /// A data row lacks a required field (line, column).
    MissingRequiredField,
    /// A field is not a number (line, column, value).
    ParseFloat,
    /// A field is not an integer (line, column, value).
    ParseInt,
    /// The file holds no data table header.
    NoHeader,
    /// A radar record carries both a delay and a Doppler value (line).
    ConflictingRadarMeasurement,
    /// A radar record carries neither a delay nor a Doppler value (line).
    MissingRadarMeasurement,
    /// A header record names a column that is not an ADES element (line,
    /// column).
    UnknownColumn,
    /// A data record precedes every header record (line).
    DataRowWithoutHeader,
    /// An optical record's `deprecated` field holds a value other than `X`
    /// (line, value).
    InvalidDeprecatedMark,
    /// The file could not be read (80-column reader).
    Mpc80Io,
    /// An 80-column line could not be parsed (line).
    Mpc80ParseError,
    /// A satellite observation line has no position line after it (line).
    Mpc80SatellitePositionMissing,
    /// A satellite position line follows no satellite observation line
    /// (line).
    Mpc80SatellitePositionWithoutObservation,
    /// A radar record's first line has no second line after it (line).
    Mpc80RadarSecondLineMissing,
    /// A radar record's second line follows no first line (line).
    Mpc80RadarLineWithoutFirstLine,
    /// A satellite position line repeats a field of its observation line
    /// with a different value (line, column).
    Mpc80SatellitePositionMismatch,
    /// A refusal a newer library names that this build does not: the raw
    /// code, with the library's message.
    Unrecognised(i32),
}

impl AdesErrorKind {
    fn from_code(code: i32) -> Option<Self> {
        use empyrean_sys as s;
        Some(match code as u32 {
            c if c as i32 == s::EMPYREAN_ADES_ERROR_NONE as i32 => return None,
            s::EMPYREAN_ADES_ERROR_IO => Self::Io,
            s::EMPYREAN_ADES_ERROR_MISSING_REQUIRED_FIELD => Self::MissingRequiredField,
            s::EMPYREAN_ADES_ERROR_PARSE_FLOAT => Self::ParseFloat,
            s::EMPYREAN_ADES_ERROR_PARSE_INT => Self::ParseInt,
            s::EMPYREAN_ADES_ERROR_NO_HEADER => Self::NoHeader,
            s::EMPYREAN_ADES_ERROR_CONFLICTING_RADAR_MEASUREMENT => {
                Self::ConflictingRadarMeasurement
            }
            s::EMPYREAN_ADES_ERROR_MISSING_RADAR_MEASUREMENT => Self::MissingRadarMeasurement,
            s::EMPYREAN_ADES_ERROR_UNKNOWN_COLUMN => Self::UnknownColumn,
            s::EMPYREAN_ADES_ERROR_DATA_ROW_WITHOUT_HEADER => Self::DataRowWithoutHeader,
            s::EMPYREAN_ADES_ERROR_INVALID_DEPRECATED_MARK => Self::InvalidDeprecatedMark,
            s::EMPYREAN_ADES_ERROR_MPC80_IO => Self::Mpc80Io,
            s::EMPYREAN_ADES_ERROR_MPC80_PARSE_ERROR => Self::Mpc80ParseError,
            s::EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISSING => {
                Self::Mpc80SatellitePositionMissing
            }
            s::EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_WITHOUT_OBSERVATION => {
                Self::Mpc80SatellitePositionWithoutObservation
            }
            s::EMPYREAN_ADES_ERROR_MPC80_RADAR_SECOND_LINE_MISSING => {
                Self::Mpc80RadarSecondLineMissing
            }
            s::EMPYREAN_ADES_ERROR_MPC80_RADAR_LINE_WITHOUT_FIRST_LINE => {
                Self::Mpc80RadarLineWithoutFirstLine
            }
            s::EMPYREAN_ADES_ERROR_MPC80_SATELLITE_POSITION_MISMATCH => {
                Self::Mpc80SatellitePositionMismatch
            }
            _ => Self::Unrecognised(code),
        })
    }

    /// The stable snake_case name of the refusal, the same at every
    /// channel.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Io => "io",
            Self::MissingRequiredField => "missing_required_field",
            Self::ParseFloat => "parse_float",
            Self::ParseInt => "parse_int",
            Self::NoHeader => "no_header",
            Self::ConflictingRadarMeasurement => "conflicting_radar_measurement",
            Self::MissingRadarMeasurement => "missing_radar_measurement",
            Self::UnknownColumn => "unknown_column",
            Self::DataRowWithoutHeader => "data_row_without_header",
            Self::InvalidDeprecatedMark => "invalid_deprecated_mark",
            Self::Mpc80Io => "mpc80_io",
            Self::Mpc80ParseError => "mpc80_parse_error",
            Self::Mpc80SatellitePositionMissing => "mpc80_satellite_position_missing",
            Self::Mpc80SatellitePositionWithoutObservation => {
                "mpc80_satellite_position_without_observation"
            }
            Self::Mpc80RadarSecondLineMissing => "mpc80_radar_second_line_missing",
            Self::Mpc80RadarLineWithoutFirstLine => "mpc80_radar_line_without_first_line",
            Self::Mpc80SatellitePositionMismatch => "mpc80_satellite_position_mismatch",
            Self::Unrecognised(_) => "unrecognised",
        }
    }
}

/// The typed cause of a refused observation file: which refusal, at which
/// line, naming which column, over which value.
///
/// Each of the three positions is `None` where the refusal names none,
/// never a zero or an empty string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdesError {
    kind: AdesErrorKind,
    line: Option<usize>,
    column: Option<String>,
    value: Option<String>,
    message: String,
}

impl AdesError {
    /// Which refusal.
    pub fn kind(&self) -> AdesErrorKind {
        self.kind
    }

    /// The one-based line of the refused record, when the refusal names one.
    pub fn line(&self) -> Option<usize> {
        self.line
    }

    /// The ADES column the refusal names (the field of a bad value, the name
    /// an unknown header states), when it names one.
    pub fn column(&self) -> Option<&str> {
        self.column.as_deref()
    }

    /// The text that could not be read, when the refusal carries one.
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// The reader's whole message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The refusal the engine reported on this thread's last observation
    /// read, or `None` when the last failure was not one.
    pub(crate) fn last() -> Option<Self> {
        let mut raw: empyrean_sys::EmpyreanAdesError = unsafe { std::mem::zeroed() };
        if unsafe { empyrean_sys::empyrean_last_ades_error(&mut raw) } != 0 {
            return None;
        }
        let text = |p: *mut std::os::raw::c_char| {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };
        let out = AdesErrorKind::from_code(raw.code).map(|kind| AdesError {
            kind,
            line: (raw.has_line != 0).then_some(raw.line as usize),
            column: text(raw.column),
            value: text(raw.value),
            message: text(raw.message).unwrap_or_default(),
        });
        unsafe { empyrean_sys::empyrean_ades_error_free(&mut raw) };
        out
    }
}

/// The refusal of [`split_gaussian`](crate::split_gaussian), named: what the
/// engine's splitter refused in the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianSplitRefusal {
    /// `k` was zero: a split must produce at least one component.
    InvalidK,
    /// `k` exceeds the splitting library's widest entry, `max`.
    KAboveLibrary {
        /// The `k` requested.
        k: u64,
        /// The widest split the library has.
        max: u64,
    },
    /// The split direction is the zero vector or holds a NaN or infinity.
    InvalidDirection,
    /// The mean or the covariance holds a NaN or infinity.
    NonFiniteInput,
    /// The covariance has negative variance along the split direction.
    NegativeVarianceAlongDirection,
    /// The variance along the split direction is too small to deflate by
    /// without overflow.
    DegenerateVarianceAlongDirection,
}

impl GaussianSplitRefusal {
    /// The refusal the engine reported on this thread's last
    /// `split_gaussian` call, or `None` when it did not refuse. An unknown
    /// code from a newer library is an error, never a silent `None`.
    pub(crate) fn last() -> Result<Option<Self>> {
        crate::context::ensure_engine_loaded()?;
        let mut raw = empyrean_sys::EmpyreanSplitError {
            kind: 0,
            k: 0,
            max: 0,
        };
        let rc = unsafe { empyrean_sys::empyrean_split_gaussian_error(&mut raw) };
        if rc != 0 {
            return Err(Error::capture(rc));
        }
        Ok(Some(match raw.kind {
            x if x == empyrean_sys::EMPYREAN_SPLIT_ERROR_NONE as i32 => return Ok(None),
            x if x == empyrean_sys::EMPYREAN_SPLIT_ERROR_INVALID_K as i32 => Self::InvalidK,
            x if x == empyrean_sys::EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY as i32 => {
                Self::KAboveLibrary {
                    k: raw.k,
                    max: raw.max,
                }
            }
            x if x == empyrean_sys::EMPYREAN_SPLIT_ERROR_INVALID_DIRECTION as i32 => {
                Self::InvalidDirection
            }
            x if x == empyrean_sys::EMPYREAN_SPLIT_ERROR_NON_FINITE_INPUT as i32 => {
                Self::NonFiniteInput
            }
            x if x
                == empyrean_sys::EMPYREAN_SPLIT_ERROR_NEGATIVE_VARIANCE_ALONG_DIRECTION as i32 =>
            {
                Self::NegativeVarianceAlongDirection
            }
            x if x
                == empyrean_sys::EMPYREAN_SPLIT_ERROR_DEGENERATE_VARIANCE_ALONG_DIRECTION
                    as i32 =>
            {
                Self::DegenerateVarianceAlongDirection
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "libempyrean returned an unknown split refusal code: {other}"
                )));
            }
        }))
    }
}

impl Error {
    /// The typed cause when this is the refusal of an observation file
    /// ([`Context::read_ades`](crate::Context::read_ades)): which refusal,
    /// its line, the column it names and the value it could not read. `None`
    /// for every other failure.
    pub fn ades_error(&self) -> Option<&AdesError> {
        self.ades.as_deref()
    }

    /// The one-based line of the refused observation record, when this is an
    /// observation-file refusal that names one.
    pub fn line(&self) -> Option<usize> {
        self.ades.as_deref().and_then(AdesError::line)
    }

    /// The ADES column an observation-file refusal names, when it names one.
    pub fn column(&self) -> Option<&str> {
        self.ades.as_deref().and_then(AdesError::column)
    }

    /// The named refusal when this is a failure of
    /// [`split_gaussian`](crate::split_gaussian), else `None`.
    pub fn split_refusal(&self) -> Option<GaussianSplitRefusal> {
        self.split.as_deref().copied()
    }

    /// Capture the current thread-local error from libempyrean.
    ///
    /// Drains the engine's positional payload in the same breath as the
    /// message. The two are thread-local and the next failing call
    /// overwrites both, so they are read together or not at all:
    /// capturing the message now and the position later would risk
    /// pairing one failure's prose with another's index.
    pub(crate) fn capture(code: i32) -> Self {
        let message = unsafe {
            let ptr = empyrean_sys::empyrean_last_error();
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        let (orbit_index, orbit_id, epoch_mjd_tdb) = capture_location();
        Error {
            code,
            message,
            missing_data_files: Vec::new(),
            orbit_index,
            orbit_id,
            epoch_mjd_tdb,
            split: None,
            ades: None,
        }
    }

    /// Build an error for a null pointer / failed constructor.
    pub(crate) fn from_null_ptr() -> Self {
        Self::capture(-1)
    }

    /// Build an error for an invalid input (path contains nul byte, etc.).
    ///
    /// Raised by the wrapper itself, before or after the boundary, so it
    /// carries no engine position.
    pub(crate) fn invalid_input(msg: impl Into<String>) -> Self {
        Error {
            code: -1,
            message: msg.into(),
            missing_data_files: Vec::new(),
            orbit_index: None,
            orbit_id: None,
            epoch_mjd_tdb: None,
            split: None,
            ades: None,
        }
    }

    /// Build an error for an engine library that could not be found or
    /// opened.
    ///
    /// Carries [`ENGINE_NOT_LOADED`] rather than one of the engine's own
    /// codes: those come back from a call into libempyrean, and here
    /// there is no libempyrean to call. `message` is the loader's
    /// full account: every location tried, in order, with the reason
    /// each did not serve, because a single path is not enough to act
    /// on when the lookup has five rules in it.
    ///
    /// Takes the diagnosis as anything printable rather than the loader's
    /// own type, so the mapping, which code, and that the whole account
    /// survives into the message, is exercisable without a broken
    /// install to hand.
    pub(crate) fn engine_not_loaded(diagnosis: impl fmt::Display) -> Self {
        Error {
            code: ENGINE_NOT_LOADED,
            message: diagnosis.to_string(),
            missing_data_files: Vec::new(),
            orbit_index: None,
            orbit_id: None,
            epoch_mjd_tdb: None,
            split: None,
            ades: None,
        }
    }

    /// Zero-based index of the offending orbit in the batch the failing
    /// call was given, or `None` when the failure names no single orbit.
    ///
    /// This is the field that lets a failed batch be repaired instead of
    /// bisected: drop or fix the row it names and re-issue the call. It
    /// is populated only from a position the boundary or the engine
    /// supplied directly, never inferred from
    /// [`message`](Self::message), so `None` means "not known", never
    /// "not applicable".
    ///
    /// Populated today by every failure the C boundary raises while
    /// marshaling the caller's orbit array (a non-finite element, an
    /// unconvertible coordinate, a malformed thrust or SRP block, a
    /// joint that fails its definiteness gate), by the retained-result
    /// accessors, which are addressed by index, and by every engine
    /// propagation failure that names an orbit, which on the
    /// [`BuiltSystem`](crate::BuiltSystem) path is most of them.
    pub fn orbit_index(&self) -> Option<usize> {
        self.orbit_index
    }

    /// The `orbit_id` of the offending orbit, or `None` when the failure
    /// names no single orbit.
    ///
    /// The caller's own string when it supplied one, and otherwise the
    /// positional `"orbit_{i}"` the boundary substitutes, the same id
    /// the results and events of a successful call carry, so it joins
    /// against them directly.
    ///
    /// An id may be present with no [`orbit_index`](Self::orbit_index)
    /// beside it: the engine names the orbit, and resolving that name to
    /// an index needs an exact, unique match against the batch. A batch
    /// carrying duplicate ids resolves to the id alone rather than to a
    /// guessed row.
    pub fn orbit_id(&self) -> Option<&str> {
        self.orbit_id.as_deref()
    }

    /// The epoch that identifies the failure, MJD TDB, or `None` when
    /// the failure is tied to no epoch.
    ///
    /// The requested output epoch when the failure belongs to one,
    /// otherwise the offending orbit's own input epoch.
    pub fn epoch_mjd_tdb(&self) -> Option<f64> {
        self.epoch_mjd_tdb
    }

    /// The data files a construction found absent, or an empty slice for
    /// any failure that is not a named data shortfall.
    ///
    /// The actionable form of a missing-data failure: fetch exactly these
    /// and the same call succeeds. Population is unconditional: whenever
    /// the engine names files, the list is here, whatever path reached the
    /// failure and whether or not the `EMPYREAN_OFFLINE` floor is in
    /// effect. Both context constructors report it
    /// ([`Context::from_data_dir_with`](crate::Context::from_data_dir_with)
    /// and [`Context::from_data_dir`](crate::Context::from_data_dir)), as
    /// does [`download_data`](crate::download_data). An error contract
    /// that changes shape with an environment variable is not a contract.
    ///
    /// A non-empty list from either constructor carries
    /// `self.code == -2`, the missing-data category. The converse does
    /// not hold; -2 is a category with several residents, and only two
    /// of them have a shape this method can key on:
    ///
    /// * **Files absent, no fetch attempted**: the list names every one
    ///   of them and [`message`](Self::message) reads
    ///   `"Missing data files: <names>"`. Fetch or stage exactly those.
    /// * **A fetch was attempted and failed**: the list is **empty**,
    ///   and the message starts `"Data download failed: "`, naming the
    ///   failing kernel by its URL. The remedy is
    ///   connectivity, or, when the URL 404s because an upstream
    ///   rotated or withdrew a pinned kernel, staging that file by hand
    ///   or moving to an engine whose pin is still served.
    ///
    /// An empty list beside a -2 with any other message is one of the
    /// category's other residents, a kernel that read but would not
    /// parse, a coverage gap, an unloaded force-model input, whose
    /// remedy the message itself states. So: a non-empty list always
    /// means named files; the download prefix always means a failed
    /// acquisition; for anything else under -2, read the message.
    pub fn missing_data_files(&self) -> &[String] {
        &self.missing_data_files
    }
}

/// Drain the engine's positional payload for the failure just reported
/// on this thread.
///
/// Returns all-`None` when the engine recorded no position, which is not
/// itself an error; most failures are not tied to one orbit.
fn capture_location() -> (Option<usize>, Option<String>, Option<f64>) {
    let mut out = empyrean_sys::EmpyreanErrorLocation {
        orbit_id: std::ptr::null_mut(),
        orbit_index: 0,
        epoch_mjd_tdb: 0.0,
        has_orbit_index: 0,
        has_epoch: 0,
    };
    // A non-zero return means the position could not be read (a null
    // out, an allocation failure, a caught panic). Nothing was handed
    // over in that case, so there is nothing to free and nothing to
    // report; the message still stands on its own.
    if unsafe { empyrean_sys::empyrean_error_location(&mut out) } != 0 {
        return (None, None, None);
    }
    let orbit_id = (!out.orbit_id.is_null()).then(|| {
        unsafe { CStr::from_ptr(out.orbit_id) }
            .to_string_lossy()
            .into_owned()
    });
    let index = (out.has_orbit_index != 0).then_some(out.orbit_index);
    let epoch = (out.has_epoch != 0).then_some(out.epoch_mjd_tdb);
    unsafe { empyrean_sys::empyrean_error_location_free(&mut out) };
    (index, orbit_id, epoch)
}

/// A packed-joint wire refusal, as one typed variant per failure axis.
///
/// When a caller supplies a packed joint the engine cannot accept (a layout
/// that violates the axis-table invariants, a triangle length that disagrees
/// with the width, a retired or unknown discriminant), the C ABI refuses it by
/// name with a dedicated negative code (−40…−49) rather than collapsing every
/// cause to one message. [`Error::push_error`] recovers the axis from a failed
/// call so a caller can react per cause without matching raw integers; the
/// cause's full message is carried on [`Error::message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushError {
    /// The layout bitsets violate the axis-table invariants (−40).
    LayoutInvalid,
    /// The packed triangle length disagrees with the width-implied
    /// `width·(width+1)/2` (−41).
    TriangleLength,
    /// `width` disagrees with the layout-implied width (−42).
    WidthMismatch,
    /// The `functional` discriminant is unknown or retired (−43).
    UnknownFunctional,
    /// The `provenance` discriminant is unknown or retired (−44).
    UnknownProvenance,
    /// The `kind` discriminant is retired; the third-order (2) tag is the one
    /// such value (−45).
    RetiredDiscriminant,
    /// The covariance's row epoch disagrees with the state's basis epoch (−46).
    EpochMismatch,
    /// The engine refused the prior for a cause outside the structural axes
    /// above (−47).
    EngineRefused,
    /// The input covariance kind is not one the ingestion path accepts (−48).
    UnsupportedInputKind,
    /// An asserted-provenance moment carries no recognized source (−49).
    UnknownAssertedSource,
    /// A flat state covariance was supplied to a coordinate transform, which
    /// transforms bare states only: use
    /// [`transform_orbits`](crate::Context::transform_orbits), whose Jacobian
    /// transports the whole joint (−50). Not a push refusal; the state-level
    /// transform declines to drop a covariance silently.
    TransformCovarianceUnsupported,
    /// A mixture component the engine formed no validity index for cannot be
    /// exported with a covariance (−51). The propagation boundary flags such a
    /// component by name instead of raising this, so it reaches a caller only
    /// from a boundary that cannot carry the flag.
    ComponentWithoutValidityIndex,
    /// The row lies past a Gaussian-mixture split one of whose captured
    /// components struck the body, so the mixture cannot represent the
    /// probability it carried and no covariance describes the row (−52). The
    /// split epoch, body, component and periapsis altitude are in the
    /// message.
    RowPastStruckComponent,
}

impl PushError {
    /// Recover the typed refusal from a C return code, or `None` for any code
    /// outside the −40…−50 band.
    pub(crate) fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            c if c == empyrean_sys::EMPYREAN_PUSH_LAYOUT_INVALID => Self::LayoutInvalid,
            c if c == empyrean_sys::EMPYREAN_PUSH_TRIANGLE_LENGTH => Self::TriangleLength,
            c if c == empyrean_sys::EMPYREAN_PUSH_WIDTH_MISMATCH => Self::WidthMismatch,
            c if c == empyrean_sys::EMPYREAN_PUSH_UNKNOWN_FUNCTIONAL => Self::UnknownFunctional,
            c if c == empyrean_sys::EMPYREAN_PUSH_UNKNOWN_PROVENANCE => Self::UnknownProvenance,
            c if c == empyrean_sys::EMPYREAN_PUSH_RETIRED_DISCRIMINANT => Self::RetiredDiscriminant,
            c if c == empyrean_sys::EMPYREAN_PUSH_EPOCH_MISMATCH => Self::EpochMismatch,
            c if c == empyrean_sys::EMPYREAN_PUSH_ENGINE_REFUSED => Self::EngineRefused,
            c if c == empyrean_sys::EMPYREAN_PUSH_UNSUPPORTED_INPUT_KIND => {
                Self::UnsupportedInputKind
            }
            c if c == empyrean_sys::EMPYREAN_PUSH_UNKNOWN_ASSERTED_SOURCE => {
                Self::UnknownAssertedSource
            }
            c if c == empyrean_sys::EMPYREAN_TRANSFORM_COVARIANCE_UNSUPPORTED => {
                Self::TransformCovarianceUnsupported
            }
            c if c == empyrean_sys::EMPYREAN_PUSH_COMPONENT_WITHOUT_VALIDITY_INDEX => {
                Self::ComponentWithoutValidityIndex
            }
            c if c == empyrean_sys::EMPYREAN_PUSH_ROW_PAST_STRUCK_COMPONENT => {
                Self::RowPastStruckComponent
            }
            _ => return None,
        })
    }

    /// The C ABI return code for this refusal.
    pub fn code(self) -> i32 {
        match self {
            Self::LayoutInvalid => empyrean_sys::EMPYREAN_PUSH_LAYOUT_INVALID,
            Self::TriangleLength => empyrean_sys::EMPYREAN_PUSH_TRIANGLE_LENGTH,
            Self::WidthMismatch => empyrean_sys::EMPYREAN_PUSH_WIDTH_MISMATCH,
            Self::UnknownFunctional => empyrean_sys::EMPYREAN_PUSH_UNKNOWN_FUNCTIONAL,
            Self::UnknownProvenance => empyrean_sys::EMPYREAN_PUSH_UNKNOWN_PROVENANCE,
            Self::RetiredDiscriminant => empyrean_sys::EMPYREAN_PUSH_RETIRED_DISCRIMINANT,
            Self::EpochMismatch => empyrean_sys::EMPYREAN_PUSH_EPOCH_MISMATCH,
            Self::EngineRefused => empyrean_sys::EMPYREAN_PUSH_ENGINE_REFUSED,
            Self::UnsupportedInputKind => empyrean_sys::EMPYREAN_PUSH_UNSUPPORTED_INPUT_KIND,
            Self::UnknownAssertedSource => empyrean_sys::EMPYREAN_PUSH_UNKNOWN_ASSERTED_SOURCE,
            Self::TransformCovarianceUnsupported => {
                empyrean_sys::EMPYREAN_TRANSFORM_COVARIANCE_UNSUPPORTED
            }
            Self::ComponentWithoutValidityIndex => {
                empyrean_sys::EMPYREAN_PUSH_COMPONENT_WITHOUT_VALIDITY_INDEX
            }
            Self::RowPastStruckComponent => empyrean_sys::EMPYREAN_PUSH_ROW_PAST_STRUCK_COMPONENT,
        }
    }
}

impl Error {
    /// If this error is a packed-joint wire refusal (codes −40…−49) or the
    /// state-transform covariance refusal (−50), the typed variant; otherwise
    /// `None`.
    ///
    /// The same refusal reaches every push boundary, a direct call and a file
    /// writer alike, as the same code, so this classifies a failure the same
    /// way wherever it was raised. The full cause is on
    /// [`message`](Self::message).
    pub fn push_error(&self) -> Option<PushError> {
        PushError::from_code(self.code)
    }
}

impl fmt::Display for Error {
    /// Renders the position after the message when the failure carries
    /// one, so a caller that only logs the error still sees which orbit
    /// it was; the structured fields are for a caller that acts on it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            write!(f, "empyrean error (code {})", self.code)?;
        } else {
            write!(f, "{} (code {})", self.message, self.code)?;
        }
        match (self.orbit_index, self.orbit_id.as_deref()) {
            (Some(i), Some(id)) => write!(f, " [orbit {i}: {id}]")?,
            (Some(i), None) => write!(f, " [orbit {i}]")?,
            (None, Some(id)) => write!(f, " [orbit {id}]")?,
            (None, None) => {}
        }
        if let Some(epoch) = self.epoch_mjd_tdb {
            write!(f, " [epoch {epoch} MJD TDB]")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

/// The code for an engine library that could not be found or opened.
///
/// Outside the engine's own -1..-5 range on purpose: those are categories
/// libempyrean reports, and this is the failure of libempyrean to be there
/// at all. Nothing that reaches the engine can ever carry it.
pub const ENGINE_NOT_LOADED: i32 = -6;

/// The engine's category prefix on a failed acquisition: a fetch that was
/// attempted and errored, as opposed to files that are simply absent. The
/// rest of the message is the request context, naming the kernel by URL.
pub(crate) const DOWNLOAD_FAILED_PREFIX: &str = "Data download failed: ";

/// The engine's category prefix on a local I/O failure.
pub(crate) const IO_ERROR_PREFIX: &str = "I/O error: ";

/// Collapse a repeated category prefix down to a single copy.
///
/// The native engine wraps an already-formatted `io::Error` string inside
/// another `io::Error`, so a missing-file failure arrives as
/// `"I/O error: I/O error: No such file or directory (os error 2)"`. Keep one
/// prefix so the message reads cleanly.
///
/// Failed downloads no longer lead with `"I/O error: "`; they carry
/// [`DOWNLOAD_FAILED_PREFIX`] and the missing-data code, so a test anchored
/// at position 0 against the I/O prefix alone would stop collapsing anything
/// the moment a doubling sat behind the download prefix. Walk the leading
/// prefixes instead, dropping only exact consecutive repeats: a distinct
/// prefix is always kept, and a URL or filename further into the message is
/// never touched.
pub(crate) fn dedupe_io_prefix(msg: &str) -> String {
    let mut kept = String::new();
    let mut rest = msg;
    while let Some((prefix, tail)) = [DOWNLOAD_FAILED_PREFIX, IO_ERROR_PREFIX]
        .into_iter()
        .find_map(|p| rest.strip_prefix(p).map(|tail| (p, tail)))
    {
        if !kept.ends_with(prefix) {
            kept.push_str(prefix);
        }
        rest = tail;
    }
    kept.push_str(rest);
    kept
}

/// Result type for empyrean FFI calls.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::{ENGINE_NOT_LOADED, Error, PushError, dedupe_io_prefix};

    /// The category list `Error::code` documents is the engine's own
    /// (`ErrorCategory::error_code`): -3 is a coordinate transform, -4 a
    /// flight or fit that did not converge. The list once said -3 convergence
    /// and -4 propagation, which no engine release returns.
    #[test]
    fn the_documented_code_list_is_the_engines() {
        let source = include_str!("error.rs");
        let field = source
            .split("pub code: i32,")
            .next()
            .and_then(|head| head.rsplit("/// Numeric error code").next())
            .expect("the doc of Error::code");
        let flat = field.replace("\n    ///", "");
        for want in [
            "-1 invalid argument",
            "-2 missing data",
            "-3 a coordinate transform that failed",
            "-4 a flight or fit that did not converge",
            "-5 I/O error",
        ] {
            assert!(flat.contains(want), "the code list lacks {want:?}:\n{flat}");
        }
        assert!(
            !flat.contains("-3 convergence") && !flat.contains("-4 propagation"),
            "the false list is back:\n{flat}"
        );
    }

    #[test]
    fn every_push_code_round_trips_to_its_own_variant() {
        for v in [
            PushError::LayoutInvalid,
            PushError::TriangleLength,
            PushError::WidthMismatch,
            PushError::UnknownFunctional,
            PushError::UnknownProvenance,
            PushError::RetiredDiscriminant,
            PushError::EpochMismatch,
            PushError::EngineRefused,
            PushError::UnsupportedInputKind,
            PushError::UnknownAssertedSource,
            PushError::TransformCovarianceUnsupported,
            PushError::ComponentWithoutValidityIndex,
            PushError::RowPastStruckComponent,
        ] {
            assert_eq!(PushError::from_code(v.code()), Some(v));
            // An Error carrying that code classifies to the same variant,
            // whatever boundary raised it.
            let e = Error {
                code: v.code(),
                message: String::new(),
                missing_data_files: Vec::new(),
                orbit_index: None,
                orbit_id: None,
                epoch_mjd_tdb: None,
                split: None,
                ades: None,
            };
            assert_eq!(e.push_error(), Some(v));
        }
        // Codes outside the band are not push refusals.
        assert_eq!(PushError::from_code(-1), None);
        assert_eq!(PushError::from_code(-5), None);
    }

    #[test]
    fn collapses_doubled_io_prefix() {
        assert_eq!(
            dedupe_io_prefix("I/O error: I/O error: No such file or directory (os error 2)"),
            "I/O error: No such file or directory (os error 2)"
        );
        // single prefix and unrelated messages are untouched
        assert_eq!(dedupe_io_prefix("I/O error: nope"), "I/O error: nope");
        assert_eq!(dedupe_io_prefix("convergence failed"), "convergence failed");
        // triple collapses to one
        assert_eq!(
            dedupe_io_prefix("I/O error: I/O error: I/O error: boom"),
            "I/O error: boom"
        );
    }

    #[test]
    fn collapses_behind_the_download_prefix() {
        // A failed acquisition leads with its own category prefix; a
        // doubling behind it still collapses.
        assert_eq!(
            dedupe_io_prefix("Data download failed: I/O error: I/O error: boom"),
            "Data download failed: I/O error: boom"
        );
        // A doubled download prefix collapses the same way.
        assert_eq!(
            dedupe_io_prefix("Data download failed: Data download failed: GET https://x/y: 404"),
            "Data download failed: GET https://x/y: 404"
        );
        // The ordinary shape (one prefix, a request line naming the
        // kernel by URL) is passed through untouched.
        assert_eq!(
            dedupe_io_prefix(
                "Data download failed: GET https://naif.jpl.nasa.gov/x.bpc: http status: 404"
            ),
            "Data download failed: GET https://naif.jpl.nasa.gov/x.bpc: http status: 404"
        );
        // Distinct prefixes are both kept; only repeats are dropped.
        assert_eq!(
            dedupe_io_prefix("I/O error: Data download failed: nope"),
            "I/O error: Data download failed: nope"
        );
    }

    #[test]
    fn a_missing_engine_keeps_its_own_code_and_the_whole_diagnosis() {
        // The loader's account is multi-line and names every location it
        // tried. Truncating it, or filing it under one of the engine's own
        // categories, is what left the container report with nothing to act
        // on.
        let diagnosis = "could not load libempyrean.so, the empyrean engine library. \
                         2 locations were tried, in order:\n  \
                         1. EMPYREAN_LIB, not set\n  \
                         2. beside the running executable, /app/libempyrean.so, no file there";
        let err = Error::engine_not_loaded(diagnosis);

        assert_eq!(err.code, ENGINE_NOT_LOADED);
        assert_ne!(
            err.code, -2,
            "a missing engine is not a missing-data failure; the remedies are unrelated"
        );
        assert!(err.missing_data_files().is_empty());
        assert!(
            err.message.contains("/app/libempyrean.so"),
            "{}",
            err.message
        );
        assert!(err.message.contains("EMPYREAN_LIB"), "{}", err.message);
        // Display appends the code, and keeps the account intact.
        let shown = err.to_string();
        assert!(shown.contains("2 locations were tried"), "{shown}");
        assert!(shown.ends_with("(code -6)"), "{shown}");
    }

    #[test]
    fn the_engine_load_code_sits_outside_the_engine_s_own_range() {
        // Positive control for the test above: -6 has to be a code the
        // engine can never return, or a caller cannot tell "libempyrean
        // said no" from "there was no libempyrean to ask".
        assert!(
            !(-5..=0).contains(&ENGINE_NOT_LOADED),
            "the engine reports -1..-5; this one means the engine is absent"
        );
    }
}
