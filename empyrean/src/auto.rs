//! What `UncertaintyMethod::Auto` chose, per orbit and per row.
//!
//! `Auto` takes no configuration. These types report what the engine decided:
//! [`AutoDecision`] per orbit (on
//! [`PropagationResult::auto_decisions`](crate::PropagationResult::auto_decisions))
//! and [`AutoRowBasis`] per delivered row (on
//! [`PropagatedState::auto_basis`](crate::PropagatedState::auto_basis)). A
//! value the engine did not form is `None`, never a default.

use crate::error::{Error, Result};
use crate::{CovarianceKind, Epoch, ExpansionIndex, Origin};

/// Why a second pass re-flew the whole arc rather than its windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoWholeArcReason {
    /// The input joint is wider than the state.
    WideFit,
    /// The orbit carries thrust segments.
    Thrust,
    /// A stop condition is set.
    StopCondition,
    /// A diagnostic that consumes the whole trajectory is requested.
    TrajectoryDiagnostics,
    /// Bifurcation diagnostics are requested.
    Bifurcations,
    /// Dense encounter output is requested.
    DenseOutput,
}

/// Which second pass an `Auto` orbit ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPass2 {
    /// The gate stayed closed: the rows are the first pass's.
    NotRun,
    /// Each window of interest was re-flown under the ladder and stitched
    /// into the first pass.
    Windowed,
    /// The whole arc was re-flown under the ladder, for the named reason.
    WholeArc(AutoWholeArcReason),
}

/// The gate of one orbit's second pass.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoGate {
    /// The gate's threshold on the linear impact probability.
    pub threshold: f64,
    /// The largest linear impact probability the first pass evaluated; `None`
    /// when it evaluated none.
    pub max_ip_linear: Option<f64>,
    /// Close approaches whose linear probability was withheld (each opens the
    /// gate: unknown is not below threshold).
    pub n_withheld_ip: u64,
    /// Whether the gate opened the second pass.
    pub opened: bool,
    /// Which second pass ran.
    pub pass2: AutoPass2,
}

/// Where a window's periapsis-distance index came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoKappaSource {
    /// The record whose split ran (the parent close approach).
    ParentSplit,
    /// An impact-probability-weighted average over the window's records.
    IPWeighted,
    /// The window holds no record of its body: nothing to escalate on.
    NoRecord,
    /// The second pass did not compute it.
    NotComputed,
}

/// One close-approach window of an `Auto` orbit.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoWindow {
    /// The body approached.
    pub body: Origin,
    /// The window's start (request scale).
    pub start: Epoch,
    /// The window's end (request scale).
    pub end: Epoch,
    /// The largest linear impact probability inside the window; `None` when
    /// none was evaluated there.
    pub max_ip_linear: Option<f64>,
    /// The window's periapsis-distance index; `None` when it was not
    /// computed.
    pub kappa_d: Option<f64>,
    /// Where the index came from.
    pub kappa_source: AutoKappaSource,
    /// The rung the index resolved to.
    pub resolved: CovarianceKind,
    /// The rung the window's rows delivered before certification.
    pub delivered: CovarianceKind,
}

/// The legs of an `Auto` orbit that held a condemned row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoLegs {
    /// Only rows at or after the input epoch.
    Forward,
    /// Only rows before the input epoch.
    Backward,
    /// Both.
    Both,
}

/// The Monte Carlo run an `Auto` orbit's condemned rows climbed to.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoMonteCarlo {
    /// The seed.
    pub seed: u64,
    /// The member count of the run whose rows were delivered.
    pub n: usize,
    /// The runs flown (each run's members are the first members of the next).
    pub n_runs: u64,
    /// The member flights of every run, summed.
    pub member_flights: u64,
    /// The sampling error the last comparison measured, in natural-log
    /// variance (`+inf` when a compared block was not positive definite).
    pub achieved: f64,
    /// The tolerance the comparison is held to.
    pub tolerance: f64,
    /// Whether `achieved` met `tolerance`.
    pub converged: bool,
    /// The legs that held a condemned row.
    pub legs: AutoLegs,
}

/// What `Auto` decided for one orbit.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoDecision {
    /// The gate; `None` on a generation seam without the close-approach
    /// ladder.
    pub gate: Option<AutoGate>,
    /// Every close-approach window of the orbit, in epoch order.
    pub windows: Vec<AutoWindow>,
    /// The delivered rows the certification condemned.
    pub n_rows_condemned: u64,
    /// The Monte Carlo run the condemned rows climbed to; `None` when none
    /// was condemned or none could be flown.
    pub monte_carlo: Option<AutoMonteCarlo>,
}

/// The base rung a row carried before certification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoBase {
    /// The gate stayed closed: first order.
    GateClosed,
    /// The second pass ran and the row lies outside every window: first order.
    OutsideEveryWindow,
    /// The row lies inside a window and carries the window's rung.
    InsideWindow,
    /// A retained split precedes the row: the Gaussian mixture.
    AfterSplit,
    /// A generation seam with no close-approach ladder: first order.
    SeamWithoutLadder,
}

/// What climbed an `Auto` row to Monte Carlo.
#[derive(Debug, Clone, PartialEq)]
pub enum AutoClimbTrigger {
    /// The row's own expansion verdict condemned it.
    RowVerdict,
    /// A component of the row's Gaussian mixture was not certified.
    ComponentVerdict {
        /// The component's position in the row's mixture.
        component: usize,
        /// The component's own whitened index, or why it has none.
        index: Option<ExpansionIndex>,
    },
    /// The row lies past an encounter at which the rung's own uncertainty
    /// gave too large a probability that the object was destroyed (its
    /// Gaussian had too large a tail below the loss surface, the body's
    /// surface plus its modelled atmosphere): the destruction probability
    /// over every encounter past the row or, past a split one of whose
    /// mixture components struck the body, the probability that component
    /// carried.
    RowsPastPossibleDestruction {
        /// The latest such encounter past the row (request scale).
        encounter_epoch: crate::Epoch,
        /// The body encountered.
        body: crate::Origin,
        /// The best estimate of the destruction probability past it, in
        /// \\([0, 1]\\), each capture counted once by its largest perigee.
        destruction_probability: f64,
        /// The bound over every perigee of a capture, in \\([0, 1]\\): the number the
        /// climb was decided on. Equal to `destruction_probability` unless the object
        /// is captured, or an encounter's target-plane covariance is stretched so far
        /// that its determinant is rounding error and the bound also covers the minor
        /// axis the rounding hides.
        destruction_probability_upper: f64,
    },
    /// The row lies past a perigee of a captured object at which the moment
    /// rung has no disc (none at its rung, or a target-plane covariance that
    /// is not positive definite), so the destruction probability there is
    /// not measured. Not measured is never read as zero: the row climbs.
    DestructionProbabilityNotMeasured {
        /// The perigee's epoch (request scale).
        encounter_epoch: crate::Epoch,
        /// The capturing body.
        body: crate::Origin,
    },
}

impl AutoClimbTrigger {
    /// The stable snake_case name every table and file uses.
    pub fn name(&self) -> &'static str {
        match self {
            Self::RowVerdict => "row_verdict",
            Self::ComponentVerdict { .. } => "component_verdict",
            Self::RowsPastPossibleDestruction { .. } => "rows_past_possible_destruction",
            Self::DestructionProbabilityNotMeasured { .. } => {
                "destruction_probability_not_measured"
            }
        }
    }

    /// Read a climb from the fields a record of the C ABI carries it in: the
    /// `EMPYREAN_AUTO_CLIMB_*` code, the uncertified component and its index,
    /// the encounter's epoch (MJD TDB) and body, and the two destruction-probability
    /// numbers. `None` for a row nothing climbed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_ffi_fields(
        climb: i32,
        component: u64,
        index: &empyrean_sys::EmpyreanExpansionIndex,
        epoch_mjd_tdb: f64,
        body: i32,
        destruction_probability: f64,
        destruction_probability_upper: f64,
        request: crate::TimeScale,
    ) -> Result<Option<Self>> {
        Ok(match climb as u32 {
            empyrean_sys::EMPYREAN_AUTO_CLIMB_NONE => None,
            empyrean_sys::EMPYREAN_AUTO_CLIMB_ROW_VERDICT => Some(Self::RowVerdict),
            empyrean_sys::EMPYREAN_AUTO_CLIMB_COMPONENT_VERDICT => Some(Self::ComponentVerdict {
                component: count(component, "climb_component")? as usize,
                index: ExpansionIndex::from_ffi(index)?,
            }),
            empyrean_sys::EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION => {
                Some(Self::RowsPastPossibleDestruction {
                    encounter_epoch: crate::Epoch::from_mjd_tdb(epoch_mjd_tdb).to_scale(request)?,
                    body: crate::warnings::ffi_origin(body, "climb body")?,
                    destruction_probability,
                    destruction_probability_upper,
                })
            }
            empyrean_sys::EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED => {
                Some(Self::DestructionProbabilityNotMeasured {
                    encounter_epoch: crate::Epoch::from_mjd_tdb(epoch_mjd_tdb).to_scale(request)?,
                    body: crate::warnings::ffi_origin(body, "climb body")?,
                })
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown Auto climb trigger: {other}"
                )));
            }
        })
    }
}

/// Why one `Auto` row carries the rung it does, beside its resolved kind.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoRowBasis {
    /// The rung the ladder gave the row before certification.
    pub base: AutoBase,
    /// The index into the orbit's [`AutoDecision::windows`] of the window the
    /// row lies in; `None` when it lies in none.
    pub window: Option<usize>,
    /// What climbed the row to Monte Carlo; `None` when it was certified.
    pub climb: Option<AutoClimbTrigger>,
}

fn opt_real(r: f64) -> Option<f64> {
    (!r.is_nan()).then_some(r)
}

fn count(c: u64, what: &str) -> Result<u64> {
    if c == empyrean_sys::EMPYREAN_COUNT_NOT_APPLICABLE {
        return Err(Error::invalid_input(format!(
            "C ABI returned a not-applicable count for the Auto field {what}"
        )));
    }
    Ok(c)
}

fn whole_arc_reason(code: i32) -> Result<AutoWholeArcReason> {
    use empyrean_sys as sys;
    Ok(match code as u32 {
        sys::EMPYREAN_AUTO_WHOLE_ARC_WIDE_FIT => AutoWholeArcReason::WideFit,
        sys::EMPYREAN_AUTO_WHOLE_ARC_THRUST => AutoWholeArcReason::Thrust,
        sys::EMPYREAN_AUTO_WHOLE_ARC_STOP_CONDITION => AutoWholeArcReason::StopCondition,
        sys::EMPYREAN_AUTO_WHOLE_ARC_TRAJECTORY_DIAGNOSTICS => {
            AutoWholeArcReason::TrajectoryDiagnostics
        }
        sys::EMPYREAN_AUTO_WHOLE_ARC_BIFURCATIONS => AutoWholeArcReason::Bifurcations,
        sys::EMPYREAN_AUTO_WHOLE_ARC_DENSE_OUTPUT => AutoWholeArcReason::DenseOutput,
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned unknown Auto whole-arc reason: {other}"
            )));
        }
    })
}

fn kappa_source(code: i32) -> Result<AutoKappaSource> {
    use empyrean_sys as sys;
    Ok(match code as u32 {
        sys::EMPYREAN_AUTO_KAPPA_PARENT_SPLIT => AutoKappaSource::ParentSplit,
        sys::EMPYREAN_AUTO_KAPPA_IP_WEIGHTED => AutoKappaSource::IPWeighted,
        sys::EMPYREAN_AUTO_KAPPA_NO_RECORD => AutoKappaSource::NoRecord,
        sys::EMPYREAN_AUTO_KAPPA_NOT_COMPUTED => AutoKappaSource::NotComputed,
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned unknown Auto kappa source: {other}"
            )));
        }
    })
}

fn legs(code: i32) -> Result<AutoLegs> {
    use empyrean_sys as sys;
    Ok(match code as u32 {
        sys::EMPYREAN_AUTO_LEGS_FORWARD => AutoLegs::Forward,
        sys::EMPYREAN_AUTO_LEGS_BACKWARD => AutoLegs::Backward,
        sys::EMPYREAN_AUTO_LEGS_BOTH => AutoLegs::Both,
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned unknown Auto Monte Carlo legs: {other}"
            )));
        }
    })
}

fn base(code: i32) -> Result<AutoBase> {
    use empyrean_sys as sys;
    Ok(match code as u32 {
        sys::EMPYREAN_AUTO_BASE_GATE_CLOSED => AutoBase::GateClosed,
        sys::EMPYREAN_AUTO_BASE_OUTSIDE_EVERY_WINDOW => AutoBase::OutsideEveryWindow,
        sys::EMPYREAN_AUTO_BASE_INSIDE_WINDOW => AutoBase::InsideWindow,
        sys::EMPYREAN_AUTO_BASE_AFTER_SPLIT => AutoBase::AfterSplit,
        sys::EMPYREAN_AUTO_BASE_SEAM_WITHOUT_LADDER => AutoBase::SeamWithoutLadder,
        other => {
            return Err(Error::invalid_input(format!(
                "C ABI returned unknown Auto base rung: {other}"
            )));
        }
    })
}

impl AutoDecision {
    /// Read one orbit's decision from the C ABI; `None` for an orbit that did
    /// not run `Auto`.
    pub(crate) fn from_ffi(
        d: &empyrean_sys::EmpyreanAutoDecision,
        request: crate::TimeScale,
    ) -> Result<Option<Self>> {
        if d.present == 0 {
            return Ok(None);
        }
        let gate = if d.has_gate == 0 {
            None
        } else {
            let pass2 = match d.pass2 as u32 {
                empyrean_sys::EMPYREAN_AUTO_PASS2_NOT_RUN => AutoPass2::NotRun,
                empyrean_sys::EMPYREAN_AUTO_PASS2_WINDOWED => AutoPass2::Windowed,
                empyrean_sys::EMPYREAN_AUTO_PASS2_WHOLE_ARC => {
                    AutoPass2::WholeArc(whole_arc_reason(d.whole_arc_reason)?)
                }
                other => {
                    return Err(Error::invalid_input(format!(
                        "C ABI returned unknown Auto second pass: {other}"
                    )));
                }
            };
            Some(AutoGate {
                threshold: d.gate_threshold,
                max_ip_linear: opt_real(d.gate_max_ip_linear),
                n_withheld_ip: count(d.gate_n_withheld_ip, "gate_n_withheld_ip")?,
                opened: d.gate_opened != 0,
                pass2,
            })
        };
        let monte_carlo = if d.has_monte_carlo == 0 {
            None
        } else {
            Some(AutoMonteCarlo {
                seed: d.mc_seed,
                n: count(d.mc_n, "mc_n")? as usize,
                n_runs: count(d.mc_n_runs, "mc_n_runs")?,
                member_flights: count(d.mc_member_flights, "mc_member_flights")?,
                achieved: d.mc_achieved,
                tolerance: d.mc_tolerance,
                converged: d.mc_converged != 0,
                legs: legs(d.mc_legs)?,
            })
        };
        let raw: &[empyrean_sys::EmpyreanAutoWindow] = if d.windows.is_null() || d.num_windows == 0
        {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(d.windows, d.num_windows) }
        };
        let windows = raw
            .iter()
            .map(|w| {
                Ok(AutoWindow {
                    body: crate::warnings::ffi_origin(w.body, "window body")?,
                    start: Epoch::from_mjd_tdb(w.start_mjd_tdb).to_scale(request)?,
                    end: Epoch::from_mjd_tdb(w.end_mjd_tdb).to_scale(request)?,
                    max_ip_linear: opt_real(w.max_ip_linear),
                    kappa_d: opt_real(w.kappa_d),
                    kappa_source: kappa_source(w.kappa_source)?,
                    resolved: CovarianceKind::from_u8(w.resolved)?,
                    delivered: CovarianceKind::from_u8(w.delivered)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            gate,
            windows,
            n_rows_condemned: count(d.n_rows_condemned, "n_rows_condemned")?,
            monte_carlo,
        }))
    }
}

impl AutoRowBasis {
    /// Read one row's basis from the C ABI; `None` for a row that did not
    /// come from an `Auto` orbit.
    pub(crate) fn from_ffi(
        b: &empyrean_sys::EmpyreanAutoRowBasis,
        request: crate::TimeScale,
    ) -> Result<Option<Self>> {
        if b.present == 0 {
            return Ok(None);
        }
        let climb = AutoClimbTrigger::from_ffi_fields(
            b.climb,
            b.climb_component,
            &b.climb_index,
            b.climb_encounter_epoch_mjd_tdb,
            b.climb_body,
            b.climb_destruction_probability,
            b.climb_destruction_probability_upper,
            request,
        )?;
        Ok(Some(Self {
            base: base(b.base)?,
            window: (b.window != empyrean_sys::EMPYREAN_COUNT_NOT_APPLICABLE)
                .then_some(b.window as usize),
            climb,
        }))
    }
}

macro_rules! named {
    ($t:ident { $($v:ident => $n:literal),+ $(,)? }) => {
        impl $t {
            /// The stable snake_case name every table and file uses.
            pub fn name(&self) -> &'static str {
                match self { $(Self::$v => $n),+ }
            }
        }
    };
}

named!(AutoWholeArcReason {
    WideFit => "wide_fit",
    Thrust => "thrust",
    StopCondition => "stop_condition",
    TrajectoryDiagnostics => "trajectory_diagnostics",
    Bifurcations => "bifurcations",
    DenseOutput => "dense_output",
});
named!(AutoKappaSource {
    ParentSplit => "parent_split",
    IPWeighted => "ip_weighted",
    NoRecord => "no_record",
    NotComputed => "not_computed",
});
named!(AutoLegs { Forward => "forward", Backward => "backward", Both => "both" });
named!(AutoBase {
    GateClosed => "gate_closed",
    OutsideEveryWindow => "outside_every_window",
    InsideWindow => "inside_window",
    AfterSplit => "after_split",
    SeamWithoutLadder => "seam_without_ladder",
});

impl AutoPass2 {
    /// The stable snake_case name every table and file uses.
    pub fn name(&self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::Windowed => "windowed",
            Self::WholeArc(_) => "whole_arc",
        }
    }
}

use crate::warnings::WarningValue;

fn real(v: &mut Vec<(&'static str, WarningValue)>, k: &'static str, x: Option<f64>) {
    if let Some(x) = x {
        v.push((k, WarningValue::Real(x)));
    }
}

impl AutoDecision {
    /// The orbit's decision as flat `(key, value)` pairs, the keys the tables
    /// and files use; a value the engine did not form is absent, never zero.
    /// Windows are not included: read them from [`windows`](Self::windows) or
    /// [`AutoWindow::fields`].
    pub fn fields(&self) -> Vec<(&'static str, WarningValue)> {
        let mut v: Vec<(&'static str, WarningValue)> = vec![(
            "n_rows_condemned",
            WarningValue::Count(self.n_rows_condemned),
        )];
        if let Some(g) = &self.gate {
            v.push(("gate_threshold", WarningValue::Real(g.threshold)));
            real(&mut v, "gate_max_ip_linear", g.max_ip_linear);
            v.push(("gate_n_withheld_ip", WarningValue::Count(g.n_withheld_ip)));
            v.push(("gate_opened", WarningValue::Flag(g.opened)));
            v.push(("pass2", WarningValue::Text(g.pass2.name().to_string())));
            if let AutoPass2::WholeArc(r) = g.pass2 {
                v.push(("whole_arc_reason", WarningValue::Text(r.name().to_string())));
            }
        }
        if let Some(m) = &self.monte_carlo {
            v.push(("mc_seed", WarningValue::Count(m.seed)));
            v.push(("mc_n", WarningValue::Count(m.n as u64)));
            v.push(("mc_n_runs", WarningValue::Count(m.n_runs)));
            v.push(("mc_member_flights", WarningValue::Count(m.member_flights)));
            v.push(("mc_achieved", WarningValue::Real(m.achieved)));
            v.push(("mc_tolerance", WarningValue::Real(m.tolerance)));
            v.push(("mc_converged", WarningValue::Flag(m.converged)));
            v.push(("mc_legs", WarningValue::Text(m.legs.name().to_string())));
        }
        v
    }
}

impl AutoWindow {
    /// The window as flat `(key, value)` pairs, in the order the tables use;
    /// epochs are MJD TDB reals, a value not formed is absent.
    ///
    /// # Errors
    ///
    /// An epoch whose scale conversion is undefined.
    pub fn fields(&self) -> Result<Vec<(&'static str, WarningValue)>> {
        let mut v: Vec<(&'static str, WarningValue)> = vec![
            ("body", WarningValue::Text(self.body.to_string())),
            ("start_mjd_tdb", WarningValue::Real(self.start.mjd_tdb()?)),
            ("end_mjd_tdb", WarningValue::Real(self.end.mjd_tdb()?)),
        ];
        real(&mut v, "max_ip_linear", self.max_ip_linear);
        real(&mut v, "kappa_d", self.kappa_d);
        v.push((
            "kappa_source",
            WarningValue::Text(self.kappa_source.name().to_string()),
        ));
        v.push((
            "resolved",
            WarningValue::Text(self.resolved.name().to_string()),
        ));
        v.push((
            "delivered",
            WarningValue::Text(self.delivered.name().to_string()),
        ));
        Ok(v)
    }
}

impl AutoRowBasis {
    /// The row's basis as flat `(key, value)` pairs, in the order the tables
    /// use; a value not formed is absent. The uncertified component's index
    /// reads as `climb_index_verdict`, `climb_index_kind`,
    /// `climb_index_first` and `climb_index_second`.
    pub fn fields(&self) -> Vec<(&'static str, WarningValue)> {
        let mut v: Vec<(&'static str, WarningValue)> =
            vec![("base", WarningValue::Text(self.base.name().to_string()))];
        if let Some(w) = self.window {
            v.push(("window_index", WarningValue::Count(w as u64)));
        }
        match &self.climb {
            None => {}
            Some(AutoClimbTrigger::RowVerdict) => {
                v.push(("climb", WarningValue::Text("row_verdict".to_string())));
            }
            Some(AutoClimbTrigger::RowsPastPossibleDestruction {
                encounter_epoch,
                body,
                destruction_probability,
                destruction_probability_upper,
            }) => {
                v.push((
                    "climb",
                    WarningValue::Text("rows_past_possible_destruction".to_string()),
                ));
                if let Ok(t) = encounter_epoch.mjd_tdb() {
                    v.push(("climb_encounter_epoch_mjd_tdb", WarningValue::Real(t)));
                }
                v.push(("climb_body", WarningValue::Text(body.to_string())));
                v.push((
                    "climb_destruction_probability",
                    WarningValue::Real(*destruction_probability),
                ));
                v.push((
                    "climb_destruction_probability_upper",
                    WarningValue::Real(*destruction_probability_upper),
                ));
            }
            Some(AutoClimbTrigger::DestructionProbabilityNotMeasured {
                encounter_epoch,
                body,
            }) => {
                v.push((
                    "climb",
                    WarningValue::Text("destruction_probability_not_measured".to_string()),
                ));
                if let Ok(t) = encounter_epoch.mjd_tdb() {
                    v.push(("climb_encounter_epoch_mjd_tdb", WarningValue::Real(t)));
                }
                v.push(("climb_body", WarningValue::Text(body.to_string())));
            }
            Some(AutoClimbTrigger::ComponentVerdict { component, index }) => {
                v.push(("climb", WarningValue::Text("component_verdict".to_string())));
                v.push(("climb_component", WarningValue::Count(*component as u64)));
                if let Some(i) = index {
                    v.push((
                        "climb_index_verdict",
                        WarningValue::Text(i.verdict_name().to_string()),
                    ));
                    if let ExpansionIndex::Formed(n) = i {
                        let (first, second) = n.values();
                        v.push((
                            "climb_index_kind",
                            WarningValue::Text(n.kind_name().to_string()),
                        ));
                        v.push(("climb_index_first", WarningValue::Real(first)));
                        real(&mut v, "climb_index_second", second);
                    }
                }
            }
        }
        v
    }
}

#[cfg(test)]
mod climb_decode_tests {
    use super::*;

    #[test]
    fn a_rows_past_possible_destruction_climb_decodes_the_estimate_and_the_bound() {
        let index = empyrean_sys::EmpyreanExpansionIndex::default();
        let t = AutoClimbTrigger::from_ffi_fields(
            empyrean_sys::EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION as i32,
            empyrean_sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            &index,
            60010.5,
            399,
            0.125,
            0.5,
            crate::TimeScale::TDB,
        )
        .unwrap();
        match t {
            Some(AutoClimbTrigger::RowsPastPossibleDestruction {
                destruction_probability,
                destruction_probability_upper,
                ..
            }) => assert_eq!(
                (destruction_probability, destruction_probability_upper),
                (0.125, 0.5)
            ),
            other => panic!("expected rows-past-destruction-probability, got {other:?}"),
        }
    }
}
