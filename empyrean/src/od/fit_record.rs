//! How a fit decided: the engine's own record of the choices it made.
//!
//! These are the six result fields the engine delivers beside the orbit: the
//! significance test of a wider fit ([`NonGravSignificance`]), the
//! geodesic-acceleration declines ([`GeodesicDeclines`]), the removal
//! schedule ([`RejectionScheduleRun`]), what the fit did with its prior
//! ([`PriorOutcome`]), the posterior covariance of its nuisance parameters
//! ([`NuisanceCovariance`]) and the fitted TT minus UT1 window offsets
//! ([`TTMinusUT1Offset`]). Each mirrors the engine's type; a value the
//! engine did not give is `None`, never zero.

use std::ffi::{CStr, c_char};

use empyrean_sys as sys;

use crate::error::{Error, Result};

fn opt_string(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

fn req_string(p: *const c_char, what: &str) -> Result<String> {
    opt_string(p).ok_or_else(|| Error::invalid_input(format!("C ABI returned no {what}")))
}

fn not_nan(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

fn count(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v)
        .map_err(|_| Error::invalid_input(format!("C ABI returned an out-of-range {what}")))
}

fn opt_count(v: u64, what: &str) -> Result<Option<usize>> {
    if v == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
        Ok(None)
    } else {
        count(v, what).map(Some)
    }
}

/// Which test decided whether an automatic fit was delivered with its
/// non-gravitational coefficients solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonGravSignificanceTest {
    /// The capped likelihood ratio of the gravity-only fit and the wider fit
    /// on one row set.
    CappedLikelihoodRatio,
    /// The Wald test of the solved coefficients against zero, when the
    /// gravity-only fit stalled.
    Wald,
    /// A test a newer engine reports that this release has no name for.
    Unrecognized,
}

impl NonGravSignificanceTest {
    /// The engine's stable wire tag; `"unrecognized"` for a test this
    /// release does not name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CappedLikelihoodRatio => "capped_likelihood_ratio",
            Self::Wald => "wald",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// Why a significance test of a wider fit could not be formed. Each is a
/// defect, never a verdict: the wider fit was not delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonGravUnscoredCause {
    /// The two fits returned different numbers of optical rows.
    RowCount,
    /// The two fits' optical rows at one position carry different ids.
    RowId,
    /// An optical row admitted by one fit and not by the other.
    Admission,
    /// An optical row whose chi-square is not finite while rejection did not run.
    NonFiniteRow,
    /// The two fits returned different numbers of radar rows.
    RadarRowCount,
    /// The two fits' radar rows at one position disagree.
    RadarRowId,
    /// A radar row's chi-square is not finite under one of the fits.
    RadarChi2,
    /// The radar rows could not be built.
    RadarRows,
    /// No optical row was admitted.
    NoAdmittedRows,
    /// The wider fit solved a number of Marsden coefficients the test is not
    /// defined for.
    Coefficients,
    /// The wider fit carries no solved covariance.
    NoCovariance,
    /// The solved coefficients' covariance is not positive definite.
    Covariance,
    /// A cause a newer engine reports that this release has no name for.
    Unrecognized,
}

impl NonGravUnscoredCause {
    /// The cause's stable snake_case tag; `"unrecognized"` for a cause this
    /// release does not name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RowCount => "row_count",
            Self::RowId => "row_id",
            Self::Admission => "admission",
            Self::NonFiniteRow => "non_finite_row",
            Self::RadarRowCount => "radar_row_count",
            Self::RadarRowId => "radar_row_id",
            Self::RadarChi2 => "radar_chi2",
            Self::RadarRows => "radar_rows",
            Self::NoAdmittedRows => "no_admitted_rows",
            Self::Coefficients => "coefficients",
            Self::NoCovariance => "no_covariance",
            Self::Covariance => "covariance",
            Self::Unrecognized => "unrecognized",
        }
    }
}

/// The test that decided whether an automatic fit was delivered with its
/// non-gravitational coefficients solved.
#[derive(Debug, Clone, PartialEq)]
pub struct NonGravSignificance {
    /// Which test decided.
    pub test: NonGravSignificanceTest,
    /// The capped likelihood ratio or the Wald statistic; `None` when the
    /// judgement could not be formed.
    pub statistic: Option<f64>,
    /// The critical value the statistic must reach for the wider fit to be
    /// delivered; `None` outside one to three solved coefficients.
    pub critical: Option<f64>,
    /// The significance level.
    pub level: f64,
    /// The Marsden coefficients the wider fit solved.
    pub coefficients: usize,
    /// The robust scale of the wider fit's optical residuals.
    pub scale: Option<f64>,
    /// The robust scale of the wider fit's radar residuals.
    pub radar_scale: Option<f64>,
    /// The cap of the capped likelihood ratio; `None` for the Wald test and
    /// when rejection did not run.
    pub cap: Option<f64>,
    /// The gravity-only fit's score (capped likelihood ratio only).
    pub narrow_score: Option<f64>,
    /// The wider fit's score (capped likelihood ratio only).
    pub wide_score: Option<f64>,
    /// The optical rows the scale was taken over; 0 when the judgement could
    /// not be formed.
    pub rows: usize,
    /// Each Marsden coefficient over its own standard deviation; `None` for
    /// a coefficient the wider fit did not solve.
    pub coefficient_snr: [Option<f64>; 3],
    /// Why the judgement could not be formed; `None` when it was.
    pub unscored: Option<NonGravUnscoredCause>,
    /// The engine's text for that cause.
    pub unscored_message: Option<String>,
    /// Whether the wider fit was delivered.
    pub delivered: bool,
}

impl NonGravSignificance {
    pub(crate) fn from_ffi(s: &sys::EmpyreanNonGravSignificance) -> Result<Self> {
        let test = match s.test as u32 {
            sys::EMPYREAN_NON_GRAV_TEST_CAPPED_LIKELIHOOD_RATIO => {
                NonGravSignificanceTest::CappedLikelihoodRatio
            }
            sys::EMPYREAN_NON_GRAV_TEST_WALD => NonGravSignificanceTest::Wald,
            sys::EMPYREAN_NON_GRAV_TEST_UNRECOGNIZED => NonGravSignificanceTest::Unrecognized,
            _ => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown significance test code: {}",
                    s.test
                )));
            }
        };
        use NonGravUnscoredCause as U;
        let unscored = if s.unscored_kind == sys::EMPYREAN_NON_GRAV_UNSCORED_NOT_APPLICABLE {
            None
        } else {
            Some(match s.unscored_kind as u32 {
                sys::EMPYREAN_NON_GRAV_UNSCORED_ROW_COUNT => U::RowCount,
                sys::EMPYREAN_NON_GRAV_UNSCORED_ROW_ID => U::RowId,
                sys::EMPYREAN_NON_GRAV_UNSCORED_ADMISSION => U::Admission,
                sys::EMPYREAN_NON_GRAV_UNSCORED_NON_FINITE_ROW => U::NonFiniteRow,
                sys::EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_COUNT => U::RadarRowCount,
                sys::EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROW_ID => U::RadarRowId,
                sys::EMPYREAN_NON_GRAV_UNSCORED_RADAR_CHI2 => U::RadarChi2,
                sys::EMPYREAN_NON_GRAV_UNSCORED_RADAR_ROWS => U::RadarRows,
                sys::EMPYREAN_NON_GRAV_UNSCORED_NO_ADMITTED_ROWS => U::NoAdmittedRows,
                sys::EMPYREAN_NON_GRAV_UNSCORED_COEFFICIENTS => U::Coefficients,
                sys::EMPYREAN_NON_GRAV_UNSCORED_NO_COVARIANCE => U::NoCovariance,
                sys::EMPYREAN_NON_GRAV_UNSCORED_COVARIANCE => U::Covariance,
                sys::EMPYREAN_NON_GRAV_UNSCORED_UNRECOGNIZED => U::Unrecognized,
                _ => {
                    return Err(Error::invalid_input(format!(
                        "C ABI returned unknown unscored cause code: {}",
                        s.unscored_kind
                    )));
                }
            })
        };
        let unscored_message = opt_string(s.unscored_message);
        if unscored.is_some() != unscored_message.is_some() {
            return Err(Error::invalid_input(
                "C ABI returned an unscored cause without its message, or the reverse",
            ));
        }
        Ok(Self {
            test,
            statistic: not_nan(s.statistic),
            critical: not_nan(s.critical),
            level: s.level,
            coefficients: count(s.coefficients, "coefficient count")?,
            scale: not_nan(s.scale),
            radar_scale: not_nan(s.radar_scale),
            cap: not_nan(s.cap),
            narrow_score: not_nan(s.narrow_score),
            wide_score: not_nan(s.wide_score),
            rows: count(s.rows, "row count")?,
            coefficient_snr: s.coefficient_snr.map(not_nan),
            unscored,
            unscored_message,
            delivered: s.delivered != 0,
        })
    }
}

/// The reason the geodesic-acceleration correction was declined on a trial.
/// Epochs are MJD TDB; a body is its NAIF id.
#[derive(Debug, Clone, PartialEq)]
pub enum GeodesicDecline {
    /// The trust region had not yet stalled.
    NotStalled {
        /// Consecutive propagated rejections at the call.
        stall_trials: usize,
        /// The threshold the correction waits for.
        threshold: usize,
    },
    /// The fit solves parameters beyond the six state components.
    ForceModelParametersSolved {
        /// The solved width.
        width: usize,
    },
    /// The trial's step does not change the state it would evaluate.
    StepBelowStateResolution,
    /// The solve carries no frozen force-model handle to fly the curvature on.
    SystemUnavailable,
    /// No committed evaluation has supplied the geometry the flight needs.
    NoCommittedGeometry,
    /// The curvature flight struck a body before an observation.
    ObservationPastImpact {
        /// The observation epoch.
        epoch_mjd_tdb: f64,
        /// The flight's impact epoch.
        impact_epoch_mjd_tdb: f64,
        /// The body struck.
        body_naif_id: i32,
    },
    /// As [`ObservationPastImpact`](Self::ObservationPastImpact), with no
    /// orientation kernel carrying the struck body's surface state.
    ObservationPinnedStateWithoutBpc {
        /// The observation epoch.
        epoch_mjd_tdb: f64,
        /// The flight's impact epoch.
        impact_epoch_mjd_tdb: f64,
        /// The body struck.
        body_naif_id: i32,
        /// Whether an orientation kernel for the body is loaded at all.
        bpc_loaded: bool,
    },
    /// An observation lies before the flight's own backward-leg surface egress.
    ObservationBeforeEgress {
        /// The observation epoch.
        epoch_mjd_tdb: f64,
        /// The flight's egress epoch.
        egress_epoch_mjd_tdb: f64,
        /// The body left.
        body_naif_id: i32,
    },
    /// As [`ObservationBeforeEgress`](Self::ObservationBeforeEgress), with no
    /// orientation kernel carrying the body's surface state.
    ObservationPinnedStateBeforeEgressWithoutBpc {
        /// The observation epoch.
        epoch_mjd_tdb: f64,
        /// The flight's egress epoch.
        egress_epoch_mjd_tdb: f64,
        /// The body left.
        body_naif_id: i32,
        /// Whether an orientation kernel for the body is loaded at all.
        bpc_loaded: bool,
    },
}

impl GeodesicDecline {
    pub(crate) fn from_ffi(d: &sys::EmpyreanGeodesicDecline) -> Result<Self> {
        let need_body = || {
            if d.body_naif_id == sys::EMPYREAN_NAIF_ID_NOT_APPLICABLE {
                Err(Error::invalid_input(
                    "C ABI returned no body on a geodesic decline",
                ))
            } else {
                Ok(d.body_naif_id)
            }
        };
        let need_bpc = || match d.bpc_loaded {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(Error::invalid_input(format!(
                "C ABI returned an out-of-range bpc_loaded: {other}"
            ))),
        };
        let need_count = |v: u64, what: &str| {
            opt_count(v, what)?.ok_or_else(|| {
                Error::invalid_input(format!("C ABI returned no {what} on a geodesic decline"))
            })
        };
        Ok(match d.kind as u32 {
            sys::EMPYREAN_GEODESIC_DECLINE_NOT_STALLED => Self::NotStalled {
                stall_trials: need_count(d.count, "stall count")?,
                threshold: need_count(d.other_count, "stall threshold")?,
            },
            sys::EMPYREAN_GEODESIC_DECLINE_FORCE_MODEL_PARAMETERS_SOLVED => {
                Self::ForceModelParametersSolved {
                    width: need_count(d.count, "solved width")?,
                }
            }
            sys::EMPYREAN_GEODESIC_DECLINE_STEP_BELOW_STATE_RESOLUTION => {
                Self::StepBelowStateResolution
            }
            sys::EMPYREAN_GEODESIC_DECLINE_SYSTEM_UNAVAILABLE => Self::SystemUnavailable,
            sys::EMPYREAN_GEODESIC_DECLINE_NO_COMMITTED_GEOMETRY => Self::NoCommittedGeometry,
            sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PAST_IMPACT => Self::ObservationPastImpact {
                epoch_mjd_tdb: d.epoch_mjd_tdb,
                impact_epoch_mjd_tdb: d.event_epoch_mjd_tdb,
                body_naif_id: need_body()?,
            },
            sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_WITHOUT_BPC => {
                Self::ObservationPinnedStateWithoutBpc {
                    epoch_mjd_tdb: d.epoch_mjd_tdb,
                    impact_epoch_mjd_tdb: d.event_epoch_mjd_tdb,
                    body_naif_id: need_body()?,
                    bpc_loaded: need_bpc()?,
                }
            }
            sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_BEFORE_EGRESS => {
                Self::ObservationBeforeEgress {
                    epoch_mjd_tdb: d.epoch_mjd_tdb,
                    egress_epoch_mjd_tdb: d.event_epoch_mjd_tdb,
                    body_naif_id: need_body()?,
                }
            }
            sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC => {
                Self::ObservationPinnedStateBeforeEgressWithoutBpc {
                    epoch_mjd_tdb: d.epoch_mjd_tdb,
                    egress_epoch_mjd_tdb: d.event_epoch_mjd_tdb,
                    body_naif_id: need_body()?,
                    bpc_loaded: need_bpc()?,
                }
            }
            _ => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown geodesic decline code: {}",
                    d.kind
                )));
            }
        })
    }

    /// The decline's stable snake_case name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::NotStalled { .. } => "not_stalled",
            Self::ForceModelParametersSolved { .. } => "force_model_parameters_solved",
            Self::StepBelowStateResolution => "step_below_state_resolution",
            Self::SystemUnavailable => "system_unavailable",
            Self::NoCommittedGeometry => "no_committed_geometry",
            Self::ObservationPastImpact { .. } => "observation_past_impact",
            Self::ObservationPinnedStateWithoutBpc { .. } => "observation_pinned_state_without_bpc",
            Self::ObservationBeforeEgress { .. } => "observation_before_egress",
            Self::ObservationPinnedStateBeforeEgressWithoutBpc { .. } => {
                "observation_pinned_state_before_egress_without_bpc"
            }
        }
    }
}

/// The geodesic-acceleration declines of a fit: how many trials declined the
/// correction and the most recent reason.
#[derive(Debug, Clone, PartialEq)]
pub struct GeodesicDeclines {
    /// Trials on which the correction was declined, every reason counted.
    pub count: usize,
    /// The reason of the most recent decline; `None` when there was none.
    pub last: Option<GeodesicDecline>,
}

impl GeodesicDeclines {
    pub(crate) fn from_ffi(result: &sys::EmpyreanODResult) -> Result<Self> {
        let n = count(result.geodesic_decline_count, "geodesic decline count")?;
        let last = (!result.geodesic_decline_last.is_null())
            .then(|| GeodesicDecline::from_ffi(unsafe { &*result.geodesic_decline_last }))
            .transpose()?;
        if (n == 0) != last.is_none() {
            return Err(Error::invalid_input(
                "C ABI returned a decline count and a last decline that disagree",
            ));
        }
        Ok(Self { count: n, last })
    }
}

/// Which removal schedule a fit's rejection ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionScheduleRun {
    /// Rejection did not run.
    NotRun,
    /// Every pass removed at most its worst row.
    WorstFirst,
    /// Passes removed every row over the gate.
    Simultaneous {
        /// The pass the simultaneous removal started from.
        from_pass: usize,
        /// When the engine chose the schedule and switched: the rows over
        /// the gate before the removal that set it; `None` when the caller
        /// set the schedule.
        violators_before: Option<usize>,
        /// As `violators_before`, after the removal.
        violators_after: Option<usize>,
    },
}

impl RejectionScheduleRun {
    /// The engine's stable wire tag.
    pub fn tag(&self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::WorstFirst => "worst_first",
            Self::Simultaneous { .. } => "simultaneous",
        }
    }

    pub(crate) fn from_ffi(r: &sys::EmpyreanODResult) -> Result<Self> {
        let na = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        let others_absent = r.rejection_schedule_from_pass == na
            && r.rejection_schedule_violators_before == na
            && r.rejection_schedule_violators_after == na;
        match r.rejection_schedule as u32 {
            sys::EMPYREAN_REJECTION_SCHEDULE_NOT_RUN if others_absent => Ok(Self::NotRun),
            sys::EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST if others_absent => Ok(Self::WorstFirst),
            sys::EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS => Ok(Self::Simultaneous {
                from_pass: opt_count(r.rejection_schedule_from_pass, "pass")?.ok_or_else(|| {
                    Error::invalid_input("C ABI returned a simultaneous schedule without its pass")
                })?,
                violators_before: opt_count(r.rejection_schedule_violators_before, "count")?,
                violators_after: opt_count(r.rejection_schedule_violators_after, "count")?,
            }),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown rejection schedule code {} with its fields",
                r.rejection_schedule
            ))),
        }
    }
}

/// What a delivered fit did with the prior the caller supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorOutcome {
    /// No prior entered the delivered fit.
    Unused,
    /// The delivered fit was solved with the supplied prior.
    Applied,
    /// The prior failed the consistency check and the delivered fit was
    /// solved without it.
    DroppedAsInconsistent,
}

impl PriorOutcome {
    /// The engine's wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unused => "unused",
            Self::Applied => "applied",
            Self::DroppedAsInconsistent => "dropped_as_inconsistent",
        }
    }

    pub(crate) fn from_ffi(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_PRIOR_OUTCOME_UNUSED => Ok(Self::Unused),
            sys::EMPYREAN_PRIOR_OUTCOME_APPLIED => Ok(Self::Applied),
            sys::EMPYREAN_PRIOR_OUTCOME_DROPPED_AS_INCONSISTENT => Ok(Self::DroppedAsInconsistent),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown prior outcome code: {code}"
            ))),
        }
    }
}

/// What a nuisance parameter is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NuisanceColumnKind {
    /// A TT minus UT1 correlation-window offset.
    TTMinusUT1Window,
    /// A station's right-ascension bias.
    StationRA,
    /// A station's declination bias.
    StationDec,
    /// A station's timing bias.
    StationTiming,
}

impl NuisanceColumnKind {
    /// The engine's wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TTMinusUT1Window => "tt_minus_ut1_window",
            Self::StationRA => "station_ra",
            Self::StationDec => "station_dec",
            Self::StationTiming => "station_timing",
        }
    }

    pub(crate) fn code(self) -> i32 {
        (match self {
            Self::TTMinusUT1Window => sys::EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW,
            Self::StationRA => sys::EMPYREAN_NUISANCE_COLUMN_STATION_RA,
            Self::StationDec => sys::EMPYREAN_NUISANCE_COLUMN_STATION_DEC,
            Self::StationTiming => sys::EMPYREAN_NUISANCE_COLUMN_STATION_TIMING,
        }) as i32
    }

    fn from_code(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW => Ok(Self::TTMinusUT1Window),
            sys::EMPYREAN_NUISANCE_COLUMN_STATION_RA => Ok(Self::StationRA),
            sys::EMPYREAN_NUISANCE_COLUMN_STATION_DEC => Ok(Self::StationDec),
            sys::EMPYREAN_NUISANCE_COLUMN_STATION_TIMING => Ok(Self::StationTiming),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown nuisance column kind code: {code}"
            ))),
        }
    }
}

/// The unit a nuisance column is published in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NuisanceUnit {
    /// Seconds.
    Seconds,
    /// Arcseconds.
    Arcsec,
}

impl NuisanceUnit {
    /// The engine's wire name (`"s"` or `"arcsec"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Seconds => "s",
            Self::Arcsec => "arcsec",
        }
    }

    pub(crate) fn code(self) -> i32 {
        (match self {
            Self::Seconds => sys::EMPYREAN_NUISANCE_UNIT_SECONDS,
            Self::Arcsec => sys::EMPYREAN_NUISANCE_UNIT_ARCSEC,
        }) as i32
    }

    fn from_code(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_NUISANCE_UNIT_SECONDS => Ok(Self::Seconds),
            sys::EMPYREAN_NUISANCE_UNIT_ARCSEC => Ok(Self::Arcsec),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown nuisance unit code: {code}"
            ))),
        }
    }
}

/// One nuisance parameter of a fit.
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceColumn {
    /// What the parameter is.
    pub kind: NuisanceColumnKind,
    /// The correlation window, for a TT minus UT1 window column.
    pub window_index: Option<u32>,
    /// The MPC observatory code, for a station column.
    pub obs_code: Option<String>,
    /// The unit the column is published in.
    pub unit: NuisanceUnit,
}

/// The posterior covariance of every nuisance parameter of a fit and its
/// cross with the solved parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceCovariance {
    /// One per nuisance parameter, in column order.
    pub columns: Vec<NuisanceColumn>,
    /// The packed lower triangle of the covariance over every column,
    /// row-major (`[0][0], [1][0], [1][1], [2][0], ...`).
    pub packed: Vec<f64>,
    /// The cross with the solved parameters: one row of
    /// [`solved_width`](Self::solved_width) entries per column; empty when
    /// the orbit was held fixed.
    pub solved_cross: Vec<f64>,
    /// The solved width the cross rows span; 0 when the cross is empty.
    pub solved_width: usize,
}

impl NuisanceCovariance {
    pub(crate) fn from_ffi(c: &sys::EmpyreanNuisanceCovariance) -> Result<Self> {
        let slice = |p: *const f64, n: usize| -> Vec<f64> {
            if p.is_null() || n == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
            }
        };
        let columns = if c.columns.is_null() || c.num_columns == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(c.columns, c.num_columns) }
                .iter()
                .map(|col| {
                    Ok(NuisanceColumn {
                        kind: NuisanceColumnKind::from_code(col.kind)?,
                        window_index: match col.window_index {
                            -1 => None,
                            w => Some(u32::try_from(w).map_err(|_| {
                                Error::invalid_input("C ABI returned an out-of-range window index")
                            })?),
                        },
                        obs_code: opt_string(col.obs_code),
                        unit: NuisanceUnit::from_code(col.unit)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        let n = columns.len();
        let packed = slice(c.packed, c.num_packed);
        let solved_cross = slice(c.solved_cross, c.num_solved_cross);
        if packed.len() != n * (n + 1) / 2 || solved_cross.len() != n * c.solved_width {
            return Err(Error::invalid_input(
                "C ABI returned a nuisance covariance whose packed or cross length disagrees with its columns",
            ));
        }
        Ok(Self {
            columns,
            packed,
            solved_cross,
            solved_width: c.solved_width,
        })
    }

    /// Entry `(i, j)` of the covariance (either triangle).
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        self.packed[r * (r + 1) / 2 + c]
    }

    /// Row `i` of the full covariance, in column order.
    pub fn row(&self, i: usize) -> Vec<f64> {
        (0..self.columns.len()).map(|j| self.get(i, j)).collect()
    }

    /// Row `i` of the solved cross (empty when the orbit was held fixed).
    pub fn cross_row(&self, i: usize) -> &[f64] {
        if self.solved_width == 0 {
            &[]
        } else {
            &self.solved_cross[i * self.solved_width..(i + 1) * self.solved_width]
        }
    }

    /// The table rows of this covariance, one per column, keyed by the
    /// orbit it belongs to.
    pub fn rows(&self, orbit_id: &str) -> Vec<NuisanceCovarianceRow> {
        self.columns
            .iter()
            .enumerate()
            .map(|(i, c)| NuisanceCovarianceRow {
                orbit_id: orbit_id.to_string(),
                column: i as u32,
                kind: c.kind,
                window_index: c.window_index,
                obs_code: c.obs_code.clone(),
                unit: c.unit,
                cov_row: self.row(i),
                cov_solved: self.cross_row(i).to_vec(),
            })
            .collect()
    }
}

/// One row of the nuisance covariance table.
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceCovarianceRow {
    /// The orbit the fit belongs to.
    pub orbit_id: String,
    /// The parameter's position in the fit's column order.
    pub column: u32,
    /// What the parameter is.
    pub kind: NuisanceColumnKind,
    /// The correlation window, for a TT minus UT1 window column.
    pub window_index: Option<u32>,
    /// The MPC observatory code, for a station column.
    pub obs_code: Option<String>,
    /// The unit the column is published in.
    pub unit: NuisanceUnit,
    /// This parameter's row of the covariance over every parameter.
    pub cov_row: Vec<f64>,
    /// This parameter's row of the cross with the solved parameters.
    pub cov_solved: Vec<f64>,
}

/// Whether the orbit was marginalized over or held fixed when a window
/// offset was reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffsetConditioning {
    /// The orbit was marginalized over.
    Marginalized,
    /// The orbit was held fixed.
    Fixed,
}

impl OffsetConditioning {
    /// The engine's wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Marginalized => "marginalized",
            Self::Fixed => "fixed",
        }
    }

    pub(crate) fn code(self) -> i32 {
        (match self {
            Self::Marginalized => sys::EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED,
            Self::Fixed => sys::EMPYREAN_OFFSET_CONDITIONING_FIXED,
        }) as i32
    }

    fn from_code(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED => Ok(Self::Marginalized),
            sys::EMPYREAN_OFFSET_CONDITIONING_FIXED => Ok(Self::Fixed),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown offset conditioning code: {code}"
            ))),
        }
    }
}

/// The fitted TT minus UT1 offset of one correlation window: the object's
/// timing-equivalent along-track offset in the window, confounded with the
/// window's other along-track systematics and not a correction to the
/// Earth-rotation record.
#[derive(Debug, Clone, PartialEq)]
pub struct TTMinusUT1Offset {
    /// The window's index.
    pub window_index: u32,
    /// Window start (MJD UT).
    pub window_start_mjd_ut: f64,
    /// Window end (MJD UT).
    pub window_end_mjd_ut: f64,
    /// The fitted offset (s).
    pub offset_s: f64,
    /// Its posterior standard deviation (s).
    pub sigma_s: f64,
    /// The prior standard deviation of the window's offset (s).
    pub prior_sigma_s: f64,
    /// The model's standard deviation of TT minus UT1 in the window (s).
    pub model_sigma_s: f64,
    /// The share of the model variance the window's offset carries.
    pub common_fraction: f64,
    /// The correlation series the window belongs to.
    pub correlation_series: String,
    /// The series' resolution (days).
    pub correlation_resolution_days: f64,
    /// Rows of the arc that read the window.
    pub n_rows: usize,
    /// Of those, the rows the fit kept.
    pub n_rows_fit: usize,
    /// The offset over its standard deviation; `None` when it has none.
    pub significance: Option<f64>,
    /// The model's method name.
    pub method: String,
    /// Whether the orbit was marginalized over or held fixed.
    pub orbit_conditioning: OffsetConditioning,
    /// The nuisance column the offset is.
    pub nuisance_column: u32,
}

impl TTMinusUT1Offset {
    pub(crate) fn from_ffi(o: &sys::EmpyreanTTMinusUT1Offset) -> Result<Self> {
        Ok(Self {
            window_index: o.window_index,
            window_start_mjd_ut: o.window_start_mjd_ut,
            window_end_mjd_ut: o.window_end_mjd_ut,
            offset_s: o.offset_s,
            sigma_s: o.sigma_s,
            prior_sigma_s: o.prior_sigma_s,
            model_sigma_s: o.model_sigma_s,
            common_fraction: o.common_fraction,
            correlation_series: req_string(o.correlation_series, "correlation series")?,
            correlation_resolution_days: o.correlation_resolution_days,
            n_rows: count(o.n_rows, "row count")?,
            n_rows_fit: count(o.n_rows_fit, "fitted row count")?,
            significance: not_nan(o.significance),
            method: req_string(o.method, "method")?,
            orbit_conditioning: OffsetConditioning::from_code(o.orbit_conditioning)?,
            nuisance_column: o.nuisance_column,
        })
    }
}

/// The six fields, read from one C result.
pub(crate) struct FitRecord {
    pub non_grav_significance: Option<NonGravSignificance>,
    pub geodesic_declines: GeodesicDeclines,
    pub rejection_schedule: RejectionScheduleRun,
    pub prior_outcome: PriorOutcome,
    pub nuisance_covariance: Option<NuisanceCovariance>,
    pub tt_minus_ut1_offsets: Vec<TTMinusUT1Offset>,
    pub non_grav_selection: Option<super::captured::NonGravSelection>,
    pub cr_area_to_mass: Option<super::captured::CrAreaToMass>,
}

impl FitRecord {
    pub(crate) fn from_ffi(r: &sys::EmpyreanODResult) -> Result<Self> {
        let tt_minus_ut1_offsets =
            if r.tt_minus_ut1_offsets.is_null() || r.num_tt_minus_ut1_offsets == 0 {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(r.tt_minus_ut1_offsets, r.num_tt_minus_ut1_offsets)
                }
                .iter()
                .map(TTMinusUT1Offset::from_ffi)
                .collect::<Result<Vec<_>>>()?
            };
        Ok(Self {
            non_grav_significance: (!r.non_grav_significance.is_null())
                .then(|| NonGravSignificance::from_ffi(unsafe { &*r.non_grav_significance }))
                .transpose()?,
            geodesic_declines: GeodesicDeclines::from_ffi(r)?,
            rejection_schedule: RejectionScheduleRun::from_ffi(r)?,
            prior_outcome: PriorOutcome::from_ffi(r.prior_outcome)?,
            nuisance_covariance: (!r.nuisance_covariance.is_null())
                .then(|| NuisanceCovariance::from_ffi(unsafe { &*r.nuisance_covariance }))
                .transpose()?,
            tt_minus_ut1_offsets,
            non_grav_selection: (!r.non_grav_selection.is_null())
                .then(|| {
                    super::captured::NonGravSelection::from_ffi(unsafe { &*r.non_grav_selection })
                })
                .transpose()?,
            cr_area_to_mass: super::captured::CrAreaToMass::from_ffi(r),
        })
    }
}

/// One row of the TT minus UT1 offsets table: a window of one orbit's fit.
#[derive(Debug, Clone, PartialEq)]
pub struct TTMinusUT1OffsetRow {
    /// The orbit the fit belongs to.
    pub orbit_id: String,
    /// The window record.
    pub offset: TTMinusUT1Offset,
}

// ── Writers ─────────────────────────────────────────────────────────

use std::path::Path;

use crate::io::path_to_cstring;

/// Write the nuisance covariance rows through the C ABI. The strings and
/// the float arrays are parked in `keep` so every pointer outlives the call.
fn nuisance_rows_to_ffi(
    rows: &[NuisanceCovarianceRow],
    keep: &mut Vec<std::ffi::CString>,
) -> Result<Vec<sys::EmpyreanNuisanceCovarianceRow>> {
    rows.iter()
        .map(|r| {
            let mut cstr = |s: &str| -> Result<*const c_char> {
                let c = std::ffi::CString::new(s)
                    .map_err(|_| Error::invalid_input("a string contains a NUL byte"))?;
                let p = c.as_ptr();
                keep.push(c);
                Ok(p)
            };
            Ok(sys::EmpyreanNuisanceCovarianceRow {
                orbit_id: cstr(&r.orbit_id)?,
                column: r.column,
                kind: r.kind.code(),
                unit: r.unit.code(),
                window_index: r.window_index.map_or(-1, i64::from),
                obs_code: match &r.obs_code {
                    Some(c) => cstr(c)?,
                    None => std::ptr::null(),
                },
                cov_row: r.cov_row.as_ptr(),
                num_cov_row: r.cov_row.len(),
                cov_solved: r.cov_solved.as_ptr(),
                num_cov_solved: r.cov_solved.len(),
            })
        })
        .collect()
}

fn offset_rows_to_ffi(
    rows: &[TTMinusUT1OffsetRow],
    keep: &mut Vec<std::ffi::CString>,
) -> Result<Vec<sys::EmpyreanTTMinusUT1OffsetRow>> {
    rows.iter()
        .map(|r| {
            let mut cstr = |s: &str| -> Result<*mut c_char> {
                let c = std::ffi::CString::new(s)
                    .map_err(|_| Error::invalid_input("a string contains a NUL byte"))?;
                let p = c.as_ptr() as *mut c_char;
                keep.push(c);
                Ok(p)
            };
            let o = &r.offset;
            Ok(sys::EmpyreanTTMinusUT1OffsetRow {
                orbit_id: cstr(&r.orbit_id)? as *const c_char,
                offset: sys::EmpyreanTTMinusUT1Offset {
                    window_index: o.window_index,
                    orbit_conditioning: o.orbit_conditioning.code(),
                    nuisance_column: o.nuisance_column,
                    window_start_mjd_ut: o.window_start_mjd_ut,
                    window_end_mjd_ut: o.window_end_mjd_ut,
                    offset_s: o.offset_s,
                    sigma_s: o.sigma_s,
                    prior_sigma_s: o.prior_sigma_s,
                    model_sigma_s: o.model_sigma_s,
                    common_fraction: o.common_fraction,
                    correlation_resolution_days: o.correlation_resolution_days,
                    significance: o.significance.unwrap_or(f64::NAN),
                    n_rows: o.n_rows as u64,
                    n_rows_fit: o.n_rows_fit as u64,
                    correlation_series: cstr(&o.correlation_series)?,
                    method: cstr(&o.method)?,
                },
            })
        })
        .collect()
}

/// Write nuisance rows through one of the C writers (`write` is the call).
fn write_nuisance(
    path: &Path,
    rows: &[NuisanceCovarianceRow],
    write: impl FnOnce(
        *const std::os::raw::c_char,
        *const sys::EmpyreanNuisanceCovarianceRow,
        usize,
    ) -> i32,
) -> Result<()> {
    let path_c = path_to_cstring(path)?;
    let mut keep = Vec::new();
    let ffi = nuisance_rows_to_ffi(rows, &mut keep)?;
    let code = write(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    drop(keep);
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write window-offset rows through one of the C writers (`write` is the call).
fn write_offsets(
    path: &Path,
    rows: &[TTMinusUT1OffsetRow],
    write: impl FnOnce(
        *const std::os::raw::c_char,
        *const sys::EmpyreanTTMinusUT1OffsetRow,
        usize,
    ) -> i32,
) -> Result<()> {
    let path_c = path_to_cstring(path)?;
    let mut keep = Vec::new();
    let ffi = offset_rows_to_ffi(rows, &mut keep)?;
    let code = write(path_c.as_ptr(), ffi.as_ptr(), ffi.len());
    drop(keep);
    if code != 0 {
        return Err(Error::capture(code));
    }
    Ok(())
}

/// Write the nuisance covariance rows to a parquet file.
pub fn write_nuisance_covariance_parquet(
    path: impl AsRef<Path>,
    rows: &[NuisanceCovarianceRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_nuisance(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_nuisance_covariance_write_parquet(p, r, n)
    })
}

/// Write the nuisance covariance rows to a JSON file.
pub fn write_nuisance_covariance_json(
    path: impl AsRef<Path>,
    rows: &[NuisanceCovarianceRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_nuisance(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_nuisance_covariance_write_json(p, r, n)
    })
}

/// Write the nuisance covariance rows to a CSV file (the two list columns
/// as JSON arrays).
pub fn write_nuisance_covariance_csv(
    path: impl AsRef<Path>,
    rows: &[NuisanceCovarianceRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_nuisance(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_nuisance_covariance_write_csv(p, r, n)
    })
}

/// Write the TT minus UT1 window offset rows to a parquet file.
pub fn write_tt_minus_ut1_offsets_parquet(
    path: impl AsRef<Path>,
    rows: &[TTMinusUT1OffsetRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_offsets(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_tt_minus_ut1_offsets_write_parquet(p, r, n)
    })
}

/// Write the TT minus UT1 window offset rows to a JSON file.
pub fn write_tt_minus_ut1_offsets_json(
    path: impl AsRef<Path>,
    rows: &[TTMinusUT1OffsetRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_offsets(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_tt_minus_ut1_offsets_write_json(p, r, n)
    })
}

/// Write the TT minus UT1 window offset rows to a CSV file.
pub fn write_tt_minus_ut1_offsets_csv(
    path: impl AsRef<Path>,
    rows: &[TTMinusUT1OffsetRow],
) -> Result<()> {
    crate::context::ensure_engine_loaded()?;
    write_offsets(path.as_ref(), rows, |p, r, n| unsafe {
        empyrean_sys::empyrean_tt_minus_ut1_offsets_write_csv(p, r, n)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result_with(schedule: u32, prior: u32) -> sys::EmpyreanODResult {
        sys::EmpyreanODResult {
            rejection_schedule: schedule as i32,
            prior_outcome: prior as i32,
            rejection_schedule_from_pass: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            rejection_schedule_violators_before: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            rejection_schedule_violators_after: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            ..Default::default()
        }
    }

    /// Every schedule and prior outcome reads back as itself; a code outside
    /// the table, or a schedule whose fields disagree with its code, is
    /// refused rather than defaulted.
    #[test]
    fn the_schedule_and_the_prior_outcome_read_back() {
        let r = result_with(sys::EMPYREAN_REJECTION_SCHEDULE_NOT_RUN, 1);
        assert_eq!(
            RejectionScheduleRun::from_ffi(&r).unwrap(),
            RejectionScheduleRun::NotRun
        );
        let r = result_with(sys::EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST, 1);
        assert_eq!(
            RejectionScheduleRun::from_ffi(&r).unwrap(),
            RejectionScheduleRun::WorstFirst
        );
        let mut r = result_with(sys::EMPYREAN_REJECTION_SCHEDULE_SIMULTANEOUS, 1);
        r.rejection_schedule_from_pass = 3;
        assert_eq!(
            RejectionScheduleRun::from_ffi(&r).unwrap(),
            RejectionScheduleRun::Simultaneous {
                from_pass: 3,
                violators_before: None,
                violators_after: None
            }
        );
        r.rejection_schedule_violators_before = 12;
        r.rejection_schedule_violators_after = 4;
        assert_eq!(
            RejectionScheduleRun::from_ffi(&r).unwrap(),
            RejectionScheduleRun::Simultaneous {
                from_pass: 3,
                violators_before: Some(12),
                violators_after: Some(4)
            }
        );
        // A simultaneous schedule with no pass, a worst-first one that
        // carries a pass, a failed slot's -1 and an unknown code: refused.
        r.rejection_schedule_from_pass = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        assert!(RejectionScheduleRun::from_ffi(&r).is_err());
        let mut r = result_with(sys::EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST, 1);
        r.rejection_schedule_from_pass = 1;
        assert!(RejectionScheduleRun::from_ffi(&r).is_err());
        let mut r = result_with(sys::EMPYREAN_REJECTION_SCHEDULE_NOT_RUN, 1);
        r.rejection_schedule = -1;
        assert!(RejectionScheduleRun::from_ffi(&r).is_err());
        r.rejection_schedule = 42;
        assert!(RejectionScheduleRun::from_ffi(&r).is_err());

        for (code, want) in [
            (sys::EMPYREAN_PRIOR_OUTCOME_UNUSED, PriorOutcome::Unused),
            (sys::EMPYREAN_PRIOR_OUTCOME_APPLIED, PriorOutcome::Applied),
            (
                sys::EMPYREAN_PRIOR_OUTCOME_DROPPED_AS_INCONSISTENT,
                PriorOutcome::DroppedAsInconsistent,
            ),
        ] {
            assert_eq!(PriorOutcome::from_ffi(code as i32).unwrap(), want);
        }
        assert!(PriorOutcome::from_ffi(0).is_err());
        assert!(PriorOutcome::from_ffi(-1).is_err());
    }

    fn decline(kind: u32) -> sys::EmpyreanGeodesicDecline {
        sys::EmpyreanGeodesicDecline {
            kind: kind as i32,
            body_naif_id: sys::EMPYREAN_NAIF_ID_NOT_APPLICABLE,
            count: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            other_count: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            epoch_mjd_tdb: f64::NAN,
            event_epoch_mjd_tdb: f64::NAN,
            bpc_loaded: -1,
        }
    }

    /// Every decline reads back with the fields its kind carries; a kind
    /// whose required field is absent is refused.
    #[test]
    fn every_decline_reads_back() {
        let mut d = decline(sys::EMPYREAN_GEODESIC_DECLINE_NOT_STALLED);
        d.count = 2;
        d.other_count = 5;
        assert_eq!(
            GeodesicDecline::from_ffi(&d).unwrap(),
            GeodesicDecline::NotStalled {
                stall_trials: 2,
                threshold: 5
            }
        );
        d.other_count = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        assert!(GeodesicDecline::from_ffi(&d).is_err());
        let mut d = decline(sys::EMPYREAN_GEODESIC_DECLINE_FORCE_MODEL_PARAMETERS_SOLVED);
        d.count = 9;
        assert_eq!(
            GeodesicDecline::from_ffi(&d).unwrap(),
            GeodesicDecline::ForceModelParametersSolved { width: 9 }
        );
        for (kind, want) in [
            (
                sys::EMPYREAN_GEODESIC_DECLINE_STEP_BELOW_STATE_RESOLUTION,
                GeodesicDecline::StepBelowStateResolution,
            ),
            (
                sys::EMPYREAN_GEODESIC_DECLINE_SYSTEM_UNAVAILABLE,
                GeodesicDecline::SystemUnavailable,
            ),
            (
                sys::EMPYREAN_GEODESIC_DECLINE_NO_COMMITTED_GEOMETRY,
                GeodesicDecline::NoCommittedGeometry,
            ),
        ] {
            assert_eq!(GeodesicDecline::from_ffi(&decline(kind)).unwrap(), want);
        }
        let mut d = decline(sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PAST_IMPACT);
        d.epoch_mjd_tdb = 60001.5;
        d.event_epoch_mjd_tdb = 60001.0;
        assert!(GeodesicDecline::from_ffi(&d).is_err(), "a body is required");
        d.body_naif_id = 399;
        assert_eq!(
            GeodesicDecline::from_ffi(&d).unwrap(),
            GeodesicDecline::ObservationPastImpact {
                epoch_mjd_tdb: 60001.5,
                impact_epoch_mjd_tdb: 60001.0,
                body_naif_id: 399
            }
        );
        let mut d = decline(
            sys::EMPYREAN_GEODESIC_DECLINE_OBSERVATION_PINNED_STATE_BEFORE_EGRESS_WITHOUT_BPC,
        );
        d.epoch_mjd_tdb = 60000.5;
        d.event_epoch_mjd_tdb = 60001.0;
        d.body_naif_id = 399;
        assert!(
            GeodesicDecline::from_ffi(&d).is_err(),
            "bpc_loaded is required"
        );
        d.bpc_loaded = 1;
        assert_eq!(
            GeodesicDecline::from_ffi(&d).unwrap(),
            GeodesicDecline::ObservationPinnedStateBeforeEgressWithoutBpc {
                epoch_mjd_tdb: 60000.5,
                egress_epoch_mjd_tdb: 60001.0,
                body_naif_id: 399,
                bpc_loaded: true
            }
        );
        assert!(GeodesicDecline::from_ffi(&decline(77)).is_err());
    }

    /// A nuisance covariance whose lengths disagree with its columns is
    /// refused; one that agrees reads back whole.
    #[test]
    fn a_nuisance_covariance_is_checked_against_its_columns() {
        let obs = std::ffi::CString::new("675").unwrap();
        let columns = [
            sys::EmpyreanNuisanceColumn {
                kind: sys::EMPYREAN_NUISANCE_COLUMN_STATION_RA as i32,
                unit: sys::EMPYREAN_NUISANCE_UNIT_ARCSEC as i32,
                window_index: -1,
                obs_code: obs.as_ptr() as *mut _,
            },
            sys::EmpyreanNuisanceColumn {
                kind: sys::EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW as i32,
                unit: sys::EMPYREAN_NUISANCE_UNIT_SECONDS as i32,
                window_index: 71,
                obs_code: std::ptr::null_mut(),
            },
        ];
        let mut packed = [1.0, 0.25, 4.0];
        let mut cross = [0.1, 0.2, 0.3, 0.4];
        let mut c = sys::EmpyreanNuisanceCovariance {
            columns: columns.as_ptr() as *mut _,
            num_columns: 2,
            packed: packed.as_mut_ptr(),
            num_packed: 3,
            solved_cross: cross.as_mut_ptr(),
            num_solved_cross: 4,
            solved_width: 2,
        };
        let got = NuisanceCovariance::from_ffi(&c).unwrap();
        assert_eq!(got.columns[0].obs_code.as_deref(), Some("675"));
        assert_eq!(got.columns[1].window_index, Some(71));
        assert_eq!(got.get(0, 1), 0.25);
        assert_eq!(got.get(1, 0), 0.25);
        assert_eq!(got.row(1), vec![0.25, 4.0]);
        assert_eq!(got.cross_row(1), &[0.3, 0.4]);
        let rows = got.rows("obj");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].cov_solved, vec![0.3, 0.4]);
        c.num_packed = 2;
        assert!(NuisanceCovariance::from_ffi(&c).is_err());
        c.num_packed = 3;
        c.solved_width = 3;
        assert!(NuisanceCovariance::from_ffi(&c).is_err());
    }
}
