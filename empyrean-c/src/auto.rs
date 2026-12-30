//! What `UncertaintyMethod::Auto` chose, per orbit and per row.
//!
//! `Auto` takes no configuration. The engine decides, for each orbit, whether
//! the close-approach gate opened and how the second pass ran, which windows
//! it escalated and to which rung, and which delivered rows it condemned and
//! climbed to a Monte Carlo run; and for each row, which base rung it carried
//! and what climbed it. These records say so, beside the covariance each row
//! delivers: [`EmpyreanAutoDecision`] per orbit (with its
//! [`EmpyreanAutoWindow`] array) and [`EmpyreanAutoRowBasis`] per delivered
//! row, on [`EmpyreanPropagationResult`](crate::propagate::EmpyreanPropagationResult).
//!
//! A value the engine did not form is NaN, `EMPYREAN_COUNT_NOT_APPLICABLE`, a
//! `-1` code or a zero `present`, never a default. An orbit that did not run
//! `Auto` has `present == 0` and every other field not applicable.

use empyrean_core::Origin;
use empyrean_core::propagation::{
    AutoBase, AutoClimbTrigger, AutoDecision, AutoKappaSource, AutoLegs, AutoPass2, AutoRowBasis,
    AutoWholeArcReason,
};

use crate::joint::{EmpyreanExpansionIndex, expansion_index_to_c};
use crate::od::{EMPYREAN_COUNT_NOT_APPLICABLE, EMPYREAN_NAIF_ID_NOT_APPLICABLE};
use crate::propagate::covariance_kind_to_u8;

/// A code the field does not carry for this record.
pub const EMPYREAN_AUTO_NOT_APPLICABLE: i32 = -1;

/// `EmpyreanAutoDecision::pass2`: the gate stayed closed; the rows are the
/// first pass's.
pub const EMPYREAN_AUTO_PASS2_NOT_RUN: i32 = 0;
/// `EmpyreanAutoDecision::pass2`: each window of interest was re-flown under
/// the ladder and stitched into the first pass.
pub const EMPYREAN_AUTO_PASS2_WINDOWED: i32 = 1;
/// `EmpyreanAutoDecision::pass2`: the whole arc was re-flown under the
/// ladder; `whole_arc_reason` says why.
pub const EMPYREAN_AUTO_PASS2_WHOLE_ARC: i32 = 2;

/// `whole_arc_reason`: the input joint is wider than the state.
pub const EMPYREAN_AUTO_WHOLE_ARC_WIDE_FIT: i32 = 0;
/// `whole_arc_reason`: the orbit carries thrust segments.
pub const EMPYREAN_AUTO_WHOLE_ARC_THRUST: i32 = 1;
/// `whole_arc_reason`: a stop condition is set.
pub const EMPYREAN_AUTO_WHOLE_ARC_STOP_CONDITION: i32 = 2;
/// `whole_arc_reason`: a diagnostic that consumes the whole trajectory is
/// requested.
pub const EMPYREAN_AUTO_WHOLE_ARC_TRAJECTORY_DIAGNOSTICS: i32 = 3;
/// `whole_arc_reason`: bifurcation diagnostics are requested.
pub const EMPYREAN_AUTO_WHOLE_ARC_BIFURCATIONS: i32 = 4;
/// `whole_arc_reason`: dense encounter output is requested.
pub const EMPYREAN_AUTO_WHOLE_ARC_DENSE_OUTPUT: i32 = 5;

/// `EmpyreanAutoWindow::kappa_source`: the record whose split ran.
pub const EMPYREAN_AUTO_KAPPA_PARENT_SPLIT: i32 = 0;
/// `EmpyreanAutoWindow::kappa_source`: an impact-probability-weighted average
/// over the window's records.
pub const EMPYREAN_AUTO_KAPPA_IP_WEIGHTED: i32 = 1;
/// `EmpyreanAutoWindow::kappa_source`: the window holds no record of its
/// body; nothing to escalate on.
pub const EMPYREAN_AUTO_KAPPA_NO_RECORD: i32 = 2;
/// `EmpyreanAutoWindow::kappa_source`: the second pass did not compute it.
pub const EMPYREAN_AUTO_KAPPA_NOT_COMPUTED: i32 = 3;

/// `EmpyreanAutoDecision::mc_legs`: only rows at or after the input epoch.
pub const EMPYREAN_AUTO_LEGS_FORWARD: i32 = 0;
/// `EmpyreanAutoDecision::mc_legs`: only rows before the input epoch.
pub const EMPYREAN_AUTO_LEGS_BACKWARD: i32 = 1;
/// `EmpyreanAutoDecision::mc_legs`: both.
pub const EMPYREAN_AUTO_LEGS_BOTH: i32 = 2;

/// `EmpyreanAutoRowBasis::base`: the gate stayed closed: first order.
pub const EMPYREAN_AUTO_BASE_GATE_CLOSED: i32 = 0;
/// `EmpyreanAutoRowBasis::base`: the second pass ran and the row lies outside
/// every window: first order.
pub const EMPYREAN_AUTO_BASE_OUTSIDE_EVERY_WINDOW: i32 = 1;
/// `EmpyreanAutoRowBasis::base`: the row lies inside a window and carries the
/// window's rung.
pub const EMPYREAN_AUTO_BASE_INSIDE_WINDOW: i32 = 2;
/// `EmpyreanAutoRowBasis::base`: a retained split precedes the row: the
/// Gaussian mixture.
pub const EMPYREAN_AUTO_BASE_AFTER_SPLIT: i32 = 3;
/// `EmpyreanAutoRowBasis::base`: a generation seam with no close-approach
/// ladder: first order.
pub const EMPYREAN_AUTO_BASE_SEAM_WITHOUT_LADDER: i32 = 4;

/// `EmpyreanAutoRowBasis::climb`: nothing climbed the row; it was certified.
pub const EMPYREAN_AUTO_CLIMB_NONE: i32 = 0;
/// `EmpyreanAutoRowBasis::climb`: the row's own expansion verdict condemned
/// it.
pub const EMPYREAN_AUTO_CLIMB_ROW_VERDICT: i32 = 1;
/// `EmpyreanAutoRowBasis::climb`: a component of the row's mixture was not
/// certified; `climb_component` and `climb_index` say which and why.
pub const EMPYREAN_AUTO_CLIMB_COMPONENT_VERDICT: i32 = 2;
/// `EmpyreanAutoRowBasis::climb`: the row lies past an encounter at which the rung's own
/// uncertainty gave too large a probability that the object was destroyed (reached the
/// loss surface, the body's surface plus its modelled atmosphere);
/// `climb_encounter_epoch_mjd_tdb`, `climb_body` and `climb_destruction_probability` say
/// where and how much.
pub const EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION: i32 = 3;
/// `EmpyreanAutoRowBasis::climb`: the row lies past a perigee of a captured
/// object at which the moment rung has no disc, so the destruction
/// probability there was not measured; `climb_encounter_epoch_mjd_tdb` and
/// `climb_body` say where. `climb_destruction_probability` is NaN: not
/// measured is never zero.
pub const EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED: i32 = 4;

/// One close-approach window of an `Auto` orbit.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanAutoWindow {
    /// The body approached, as a NAIF id; `EMPYREAN_NAIF_ID_NOT_APPLICABLE`
    /// for an origin with none.
    pub body: i32,
    /// `EMPYREAN_AUTO_KAPPA_*`: where `kappa_d` came from.
    pub kappa_source: i32,
    /// The window's start, MJD TDB.
    pub start_mjd_tdb: f64,
    /// The window's end, MJD TDB.
    pub end_mjd_tdb: f64,
    /// The largest linear impact probability inside the window; NaN when none
    /// was evaluated there.
    pub max_ip_linear: f64,
    /// The window's periapsis-distance index; NaN when it was not computed.
    pub kappa_d: f64,
    /// The `EMPYREAN_COVARIANCE_KIND_*` the index resolved to.
    pub resolved: u8,
    /// The `EMPYREAN_COVARIANCE_KIND_*` the window's rows delivered before
    /// certification.
    pub delivered: u8,
}

/// What `Auto` decided for one orbit.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanAutoDecision {
    /// 1 when the orbit ran `Auto` and this record is its decision; 0 for an
    /// orbit that did not (every other field is then not applicable).
    pub present: u8,
    /// 1 when the close-approach ladder ran and the `gate_*` fields are
    /// formed; 0 on a generation seam without the ladder.
    pub has_gate: u8,
    /// The gate's flag: 1 when it opened the second pass.
    pub gate_opened: u8,
    /// 1 when a Monte Carlo run was flown for the condemned rows and the
    /// `mc_*` fields are formed.
    pub has_monte_carlo: u8,
    /// 1 when that run's last comparison met its tolerance.
    pub mc_converged: u8,
    /// `EMPYREAN_AUTO_PASS2_*`, or `EMPYREAN_AUTO_NOT_APPLICABLE`.
    pub pass2: i32,
    /// `EMPYREAN_AUTO_WHOLE_ARC_*` when `pass2` is whole arc, else
    /// `EMPYREAN_AUTO_NOT_APPLICABLE`.
    pub whole_arc_reason: i32,
    /// `EMPYREAN_AUTO_LEGS_*`, or `EMPYREAN_AUTO_NOT_APPLICABLE`.
    pub mc_legs: i32,
    /// The gate's threshold on the linear impact probability; NaN when there
    /// is no gate.
    pub gate_threshold: f64,
    /// The largest linear impact probability the first pass evaluated; NaN
    /// when it evaluated none.
    pub gate_max_ip_linear: f64,
    /// Close approaches whose linear probability was withheld (each opens the
    /// gate); `EMPYREAN_COUNT_NOT_APPLICABLE` when there is no gate.
    pub gate_n_withheld_ip: u64,
    /// Rows the certification condemned; `EMPYREAN_COUNT_NOT_APPLICABLE` when
    /// not present.
    pub n_rows_condemned: u64,
    /// The Monte Carlo run's seed.
    pub mc_seed: u64,
    /// The member count of the run whose rows were delivered;
    /// `EMPYREAN_COUNT_NOT_APPLICABLE` when no run was flown.
    pub mc_n: u64,
    /// Runs flown.
    pub mc_n_runs: u64,
    /// Member flights of every run, summed.
    pub mc_member_flights: u64,
    /// The sampling error the last comparison measured; NaN when no run was
    /// flown (`+inf` when a compared block was not positive definite).
    pub mc_achieved: f64,
    /// The tolerance the comparison is held to; NaN when no run was flown.
    pub mc_tolerance: f64,
    /// The close-approach windows, in epoch order.
    pub windows: *mut EmpyreanAutoWindow,
    /// Length of `windows`.
    pub num_windows: usize,
}

/// Why one `Auto` row carries the rung it does.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanAutoRowBasis {
    /// 1 when the row came from an `Auto` orbit and this record is its basis;
    /// 0 otherwise (every other field is then not applicable).
    pub present: u8,
    /// `EMPYREAN_AUTO_BASE_*`, or `EMPYREAN_AUTO_NOT_APPLICABLE`.
    pub base: i32,
    /// `EMPYREAN_AUTO_CLIMB_*`, or `EMPYREAN_AUTO_NOT_APPLICABLE`.
    pub climb: i32,
    /// The index into the orbit's `windows` of the window the row lies in;
    /// `EMPYREAN_COUNT_NOT_APPLICABLE` when it lies in none.
    pub window: u64,
    /// The position of the uncertified component in the row's mixture;
    /// `EMPYREAN_COUNT_NOT_APPLICABLE` unless `climb` is a component verdict.
    pub climb_component: u64,
    /// The uncertified component's own index, or why it has none; not
    /// applicable unless `climb` is a component verdict.
    pub climb_index: EmpyreanExpansionIndex,
    /// The latest encounter past the row whose destruction probability climbed it, MJD TDB;
    /// NaN unless `climb` is `EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION`.
    pub climb_encounter_epoch_mjd_tdb: f64,
    /// The body of that encounter as a NAIF id; `EMPYREAN_NAIF_ID_NOT_APPLICABLE`
    /// unless `climb` is `EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION`.
    pub climb_body: i32,
    /// The destruction probability past the encounter: the best estimate. NaN unless
    /// `climb` is `EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION`; a climb on a
    /// perigee that was not measured leaves it NaN, which is not zero.
    pub climb_destruction_probability: f64,
    /// The bound over every perigee of a capture, which the climb was decided on;
    /// equal to `climb_destruction_probability` unless the object is captured, or
    /// an encounter's target-plane covariance is stretched so far that its
    /// determinant is rounding error and the bound also covers the minor axis the
    /// rounding hides. NaN wherever `climb_destruction_probability` is.
    pub climb_destruction_probability_upper: f64,
}

impl EmpyreanAutoRowBasis {
    /// A row with no `Auto` basis.
    pub(crate) fn absent() -> Self {
        Self {
            present: 0,
            base: EMPYREAN_AUTO_NOT_APPLICABLE,
            climb: EMPYREAN_AUTO_NOT_APPLICABLE,
            window: EMPYREAN_COUNT_NOT_APPLICABLE,
            climb_component: EMPYREAN_COUNT_NOT_APPLICABLE,
            climb_index: EmpyreanExpansionIndex::NOT_APPLICABLE,
            climb_encounter_epoch_mjd_tdb: f64::NAN,
            climb_body: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
            climb_destruction_probability: f64::NAN,
            climb_destruction_probability_upper: f64::NAN,
        }
    }
}

impl EmpyreanAutoDecision {
    /// An orbit that did not run `Auto`.
    pub(crate) fn absent() -> Self {
        Self {
            present: 0,
            has_gate: 0,
            gate_opened: 0,
            has_monte_carlo: 0,
            mc_converged: 0,
            pass2: EMPYREAN_AUTO_NOT_APPLICABLE,
            whole_arc_reason: EMPYREAN_AUTO_NOT_APPLICABLE,
            mc_legs: EMPYREAN_AUTO_NOT_APPLICABLE,
            gate_threshold: f64::NAN,
            gate_max_ip_linear: f64::NAN,
            gate_n_withheld_ip: EMPYREAN_COUNT_NOT_APPLICABLE,
            n_rows_condemned: EMPYREAN_COUNT_NOT_APPLICABLE,
            mc_seed: 0,
            mc_n: EMPYREAN_COUNT_NOT_APPLICABLE,
            mc_n_runs: EMPYREAN_COUNT_NOT_APPLICABLE,
            mc_member_flights: EMPYREAN_COUNT_NOT_APPLICABLE,
            mc_achieved: f64::NAN,
            mc_tolerance: f64::NAN,
            windows: std::ptr::null_mut(),
            num_windows: 0,
        }
    }
}

fn whole_arc_reason_to_c(r: AutoWholeArcReason) -> i32 {
    match r {
        AutoWholeArcReason::WideFit => EMPYREAN_AUTO_WHOLE_ARC_WIDE_FIT,
        AutoWholeArcReason::Thrust => EMPYREAN_AUTO_WHOLE_ARC_THRUST,
        AutoWholeArcReason::StopCondition => EMPYREAN_AUTO_WHOLE_ARC_STOP_CONDITION,
        AutoWholeArcReason::TrajectoryDiagnostics => EMPYREAN_AUTO_WHOLE_ARC_TRAJECTORY_DIAGNOSTICS,
        AutoWholeArcReason::Bifurcations => EMPYREAN_AUTO_WHOLE_ARC_BIFURCATIONS,
        AutoWholeArcReason::DenseOutput => EMPYREAN_AUTO_WHOLE_ARC_DENSE_OUTPUT,
    }
}

fn kappa_source_to_c(s: AutoKappaSource) -> i32 {
    match s {
        AutoKappaSource::ParentSplit => EMPYREAN_AUTO_KAPPA_PARENT_SPLIT,
        AutoKappaSource::IPWeighted => EMPYREAN_AUTO_KAPPA_IP_WEIGHTED,
        AutoKappaSource::NoRecord => EMPYREAN_AUTO_KAPPA_NO_RECORD,
        AutoKappaSource::NotComputed => EMPYREAN_AUTO_KAPPA_NOT_COMPUTED,
    }
}

fn legs_to_c(l: AutoLegs) -> i32 {
    match l {
        AutoLegs::Forward => EMPYREAN_AUTO_LEGS_FORWARD,
        AutoLegs::Backward => EMPYREAN_AUTO_LEGS_BACKWARD,
        AutoLegs::Both => EMPYREAN_AUTO_LEGS_BOTH,
    }
}

fn base_to_c(b: AutoBase) -> i32 {
    match b {
        AutoBase::GateClosed => EMPYREAN_AUTO_BASE_GATE_CLOSED,
        AutoBase::OutsideEveryWindow => EMPYREAN_AUTO_BASE_OUTSIDE_EVERY_WINDOW,
        AutoBase::InsideWindow => EMPYREAN_AUTO_BASE_INSIDE_WINDOW,
        AutoBase::AfterSplit => EMPYREAN_AUTO_BASE_AFTER_SPLIT,
        AutoBase::SeamWithoutLadder => EMPYREAN_AUTO_BASE_SEAM_WITHOUT_LADDER,
    }
}

pub(crate) fn body_to_c(o: &Origin) -> i32 {
    o.try_naif_id().unwrap_or(EMPYREAN_NAIF_ID_NOT_APPLICABLE)
}

/// One orbit's decision as a record; the window array is allocated here and
/// owned by the record (freed by [`free_auto_decisions`]).
pub(crate) fn auto_decision_to_c(d: Option<&AutoDecision>) -> EmpyreanAutoDecision {
    let Some(d) = d else {
        return EmpyreanAutoDecision::absent();
    };
    let mut r = EmpyreanAutoDecision::absent();
    r.present = 1;
    r.n_rows_condemned = u64::from(d.n_rows_condemned);
    if let Some(g) = &d.gate {
        r.has_gate = 1;
        r.gate_opened = u8::from(g.opened);
        r.gate_threshold = g.threshold;
        r.gate_max_ip_linear = g.max_ip_linear.unwrap_or(f64::NAN);
        r.gate_n_withheld_ip = u64::from(g.n_withheld_ip);
        match g.pass2 {
            AutoPass2::NotRun => r.pass2 = EMPYREAN_AUTO_PASS2_NOT_RUN,
            AutoPass2::Windowed => r.pass2 = EMPYREAN_AUTO_PASS2_WINDOWED,
            AutoPass2::WholeArc(reason) => {
                r.pass2 = EMPYREAN_AUTO_PASS2_WHOLE_ARC;
                r.whole_arc_reason = whole_arc_reason_to_c(reason);
            }
        }
    }
    if let Some(m) = &d.monte_carlo {
        r.has_monte_carlo = 1;
        r.mc_converged = u8::from(m.converged);
        r.mc_seed = m.seed;
        r.mc_n = m.n as u64;
        r.mc_n_runs = u64::from(m.n_runs);
        r.mc_member_flights = m.member_flights;
        r.mc_achieved = m.achieved;
        r.mc_tolerance = m.tolerance;
        r.mc_legs = legs_to_c(m.legs);
    }
    let windows: Vec<EmpyreanAutoWindow> = d
        .windows
        .iter()
        .map(|w| EmpyreanAutoWindow {
            body: body_to_c(&w.body),
            kappa_source: kappa_source_to_c(w.kappa_source),
            start_mjd_tdb: w.start.mjd_tdb(),
            end_mjd_tdb: w.end.mjd_tdb(),
            max_ip_linear: w.max_ip_linear.unwrap_or(f64::NAN),
            kappa_d: w.kappa_d.unwrap_or(f64::NAN),
            resolved: covariance_kind_to_u8(w.resolved),
            delivered: covariance_kind_to_u8(w.delivered),
        })
        .collect();
    r.num_windows = windows.len();
    r.windows = if windows.is_empty() {
        std::ptr::null_mut()
    } else {
        Box::into_raw(windows.into_boxed_slice()) as *mut EmpyreanAutoWindow
    };
    r
}

/// One row's basis as a record.
///
/// Where the engine's coming names go. The engine's climb triggers and bases
/// are matched exhaustively in this module and in `AutoClimbTrigger::name` in
/// the Rust wrapper, so a name villeneuve adds is a compile break at the first
/// of these (the Python layer reads the names as strings off the wire). The
/// codes of
/// `EMPYREAN_AUTO_CLIMB_*` and `EMPYREAN_AUTO_BASE_*` grow by appending, never
/// by renumbering. Nothing here guesses a name that does not yet exist.
pub(crate) fn auto_row_basis_to_c(b: &AutoRowBasis) -> EmpyreanAutoRowBasis {
    let mut r = EmpyreanAutoRowBasis::absent();
    r.present = 1;
    r.base = base_to_c(b.base);
    r.window = b.window.map_or(EMPYREAN_COUNT_NOT_APPLICABLE, u64::from);
    match &b.climb {
        None => r.climb = EMPYREAN_AUTO_CLIMB_NONE,
        Some(c) => apply_climb(&mut r, c),
    }
    r
}

/// Write one climb trigger's fields on a row basis. The one place the
/// trigger's names are matched, so the plan's trigger list and a row's basis
/// cannot disagree on a code.
pub(crate) fn apply_climb(r: &mut EmpyreanAutoRowBasis, c: &AutoClimbTrigger) {
    match c {
        AutoClimbTrigger::RowVerdict => r.climb = EMPYREAN_AUTO_CLIMB_ROW_VERDICT,
        AutoClimbTrigger::ComponentVerdict { component, index } => {
            r.climb = EMPYREAN_AUTO_CLIMB_COMPONENT_VERDICT;
            r.climb_component = u64::from(*component);
            r.climb_index = expansion_index_to_c(index);
        }
        AutoClimbTrigger::RowsPastPossibleDestruction {
            encounter_epoch,
            body_origin,
            destruction_probability,
            destruction_probability_upper,
        } => {
            r.climb = EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION;
            r.climb_encounter_epoch_mjd_tdb = encounter_epoch.mjd_tdb();
            r.climb_body = body_to_c(body_origin);
            r.climb_destruction_probability = *destruction_probability;
            r.climb_destruction_probability_upper = *destruction_probability_upper;
        }
        AutoClimbTrigger::DestructionProbabilityNotMeasured {
            encounter_epoch,
            body_origin,
        } => {
            r.climb = EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED;
            r.climb_encounter_epoch_mjd_tdb = encounter_epoch.mjd_tdb();
            r.climb_body = body_to_c(body_origin);
        }
    }
}

/// Hand an array of decisions to the C side: `(pointer, length)`; the pointer
/// is null for an empty slice.
pub(crate) fn auto_decisions_to_c(
    decisions: &[Option<AutoDecision>],
) -> (*mut EmpyreanAutoDecision, usize) {
    let v: Vec<EmpyreanAutoDecision> = decisions
        .iter()
        .map(|d| auto_decision_to_c(d.as_ref()))
        .collect();
    boxed(v)
}

/// Hand an array of row bases to the C side.
pub(crate) fn boxed<T>(v: Vec<T>) -> (*mut T, usize) {
    let n = v.len();
    if n == 0 {
        return (std::ptr::null_mut(), 0);
    }
    (Box::into_raw(v.into_boxed_slice()) as *mut T, n)
}

/// Free an array handed out by [`boxed`].
///
/// # Safety
/// `ptr` and `n` must be exactly a pair returned by [`boxed`], freed once.
pub(crate) unsafe fn free_boxed<T>(ptr: *mut T, n: usize) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) });
    }
}

/// Free an array of decisions and the window arrays they own.
///
/// # Safety
/// `ptr` and `n` must be exactly a pair returned by this module, freed once.
pub(crate) unsafe fn free_auto_decisions(ptr: *mut EmpyreanAutoDecision, n: usize) {
    if ptr.is_null() {
        return;
    }
    let decisions = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    for d in decisions.iter() {
        if !d.windows.is_null() {
            drop(unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(d.windows, d.num_windows))
            });
        }
    }
}

/// Free an array of row bases.
///
/// # Safety
/// `ptr` and `n` must be exactly a pair returned by this module, freed once.
pub(crate) unsafe fn free_auto_row_bases(ptr: *mut EmpyreanAutoRowBasis, n: usize) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empyrean_core::Epoch;
    use empyrean_core::propagation::{
        AutoGate, AutoMonteCarlo, AutoWindow, CovarianceKind, ExpansionIndex,
    };

    fn window(body: Origin, kappa: Option<f64>, source: AutoKappaSource) -> AutoWindow {
        AutoWindow {
            body,
            start: Epoch::from_mjd(62231.5),
            end: Epoch::from_mjd(62248.25),
            max_ip_linear: Some(0.06),
            kappa_d: kappa,
            kappa_source: source,
            resolved: CovarianceKind::SecondOrder,
            delivered: CovarianceKind::Linear,
        }
    }

    fn decision(pass2: AutoPass2) -> AutoDecision {
        AutoDecision {
            gate: Some(AutoGate {
                threshold: 1.0e-14,
                max_ip_linear: Some(0.06),
                n_withheld_ip: 3,
                opened: true,
                pass2,
            }),
            windows: vec![
                window(Origin::Earth, Some(0.118), AutoKappaSource::IPWeighted),
                window(Origin::Moon, None, AutoKappaSource::NotComputed),
            ],
            n_rows_condemned: 2,
            monte_carlo: Some(AutoMonteCarlo {
                seed: 42,
                n: 16000,
                n_runs: 3,
                member_flights: 19000,
                achieved: 0.068,
                tolerance: 0.1,
                converged: true,
                legs: AutoLegs::Both,
            }),
        }
    }

    #[test]
    fn a_decision_carries_every_field_and_its_windows() {
        let r = auto_decision_to_c(Some(&decision(AutoPass2::Windowed)));
        assert_eq!((r.present, r.has_gate, r.gate_opened), (1, 1, 1));
        assert_eq!(r.pass2, EMPYREAN_AUTO_PASS2_WINDOWED);
        assert_eq!(r.whole_arc_reason, EMPYREAN_AUTO_NOT_APPLICABLE);
        assert_eq!((r.gate_threshold, r.gate_max_ip_linear), (1.0e-14, 0.06));
        assert_eq!((r.gate_n_withheld_ip, r.n_rows_condemned), (3, 2));
        assert_eq!(r.has_monte_carlo, 1);
        assert_eq!(
            (r.mc_seed, r.mc_n, r.mc_n_runs, r.mc_member_flights),
            (42, 16000, 3, 19000)
        );
        assert_eq!(
            (r.mc_achieved, r.mc_tolerance, r.mc_converged),
            (0.068, 0.1, 1)
        );
        assert_eq!(r.mc_legs, EMPYREAN_AUTO_LEGS_BOTH);
        assert_eq!(r.num_windows, 2);
        let w = unsafe { std::slice::from_raw_parts(r.windows, r.num_windows) };
        assert_eq!(w[0].body, 399);
        assert_eq!(w[0].kappa_source, EMPYREAN_AUTO_KAPPA_IP_WEIGHTED);
        assert_eq!((w[0].start_mjd_tdb, w[0].end_mjd_tdb), (62231.5, 62248.25));
        assert_eq!(w[0].kappa_d, 0.118);
        assert_eq!(
            (w[0].resolved, w[0].delivered),
            (
                crate::propagate::EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
                crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR
            )
        );
        // A kappa the engine did not compute is NaN with its named source, never 0.
        assert_eq!(w[1].body, 301);
        assert!(w[1].kappa_d.is_nan());
        assert_eq!(w[1].kappa_source, EMPYREAN_AUTO_KAPPA_NOT_COMPUTED);
        unsafe { free_auto_decisions(Box::into_raw(Box::new(r)), 1) };
    }

    #[test]
    fn every_whole_arc_reason_has_its_own_code() {
        let reasons = [
            (
                AutoWholeArcReason::WideFit,
                EMPYREAN_AUTO_WHOLE_ARC_WIDE_FIT,
            ),
            (AutoWholeArcReason::Thrust, EMPYREAN_AUTO_WHOLE_ARC_THRUST),
            (
                AutoWholeArcReason::StopCondition,
                EMPYREAN_AUTO_WHOLE_ARC_STOP_CONDITION,
            ),
            (
                AutoWholeArcReason::TrajectoryDiagnostics,
                EMPYREAN_AUTO_WHOLE_ARC_TRAJECTORY_DIAGNOSTICS,
            ),
            (
                AutoWholeArcReason::Bifurcations,
                EMPYREAN_AUTO_WHOLE_ARC_BIFURCATIONS,
            ),
            (
                AutoWholeArcReason::DenseOutput,
                EMPYREAN_AUTO_WHOLE_ARC_DENSE_OUTPUT,
            ),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (reason, code) in reasons {
            let mut d = decision(AutoPass2::WholeArc(reason));
            d.windows.clear();
            let r = auto_decision_to_c(Some(&d));
            assert_eq!(r.pass2, EMPYREAN_AUTO_PASS2_WHOLE_ARC);
            assert_eq!(r.whole_arc_reason, code);
            assert!(r.windows.is_null() && r.num_windows == 0);
            assert!(seen.insert(code), "reason codes are distinct");
        }
        let nr = auto_decision_to_c(Some(&decision(AutoPass2::NotRun)));
        assert_eq!(nr.pass2, EMPYREAN_AUTO_PASS2_NOT_RUN);
        unsafe { free_auto_decisions(Box::into_raw(Box::new(nr)), 1) };
    }

    #[test]
    fn an_orbit_that_did_not_run_auto_is_absent_never_zero() {
        let r = auto_decision_to_c(None);
        assert_eq!(r.present, 0);
        assert_eq!(r.n_rows_condemned, EMPYREAN_COUNT_NOT_APPLICABLE);
        assert!(r.gate_threshold.is_nan() && r.mc_achieved.is_nan());
        assert_eq!(r.pass2, EMPYREAN_AUTO_NOT_APPLICABLE);
        // A decision with no gate and no run is distinct from one with a gate that stayed closed.
        let mut d = decision(AutoPass2::NotRun);
        d.gate = None;
        d.monte_carlo = None;
        d.windows.clear();
        let r = auto_decision_to_c(Some(&d));
        assert_eq!((r.present, r.has_gate, r.has_monte_carlo), (1, 0, 0));
        assert!(r.gate_max_ip_linear.is_nan());
        assert_eq!(r.mc_n, EMPYREAN_COUNT_NOT_APPLICABLE);
        let (p, n) = auto_decisions_to_c(&[None, Some(decision(AutoPass2::Windowed))]);
        assert_eq!(n, 2);
        unsafe { free_auto_decisions(p, n) };
    }

    #[test]
    fn a_row_basis_carries_base_window_and_climb() {
        use crate::joint::EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED;
        let plain = auto_row_basis_to_c(&AutoRowBasis {
            base: AutoBase::InsideWindow,
            window: Some(1),
            climb: None,
        });
        assert_eq!(
            (plain.present, plain.base, plain.window),
            (1, EMPYREAN_AUTO_BASE_INSIDE_WINDOW, 1)
        );
        assert_eq!(plain.climb, EMPYREAN_AUTO_CLIMB_NONE);
        assert_eq!(plain.climb_component, EMPYREAN_COUNT_NOT_APPLICABLE);
        let row = auto_row_basis_to_c(&AutoRowBasis {
            base: AutoBase::OutsideEveryWindow,
            window: None,
            climb: Some(AutoClimbTrigger::RowVerdict),
        });
        assert_eq!(row.climb, EMPYREAN_AUTO_CLIMB_ROW_VERDICT);
        assert_eq!(row.window, EMPYREAN_COUNT_NOT_APPLICABLE);
        let comp = auto_row_basis_to_c(&AutoRowBasis {
            base: AutoBase::AfterSplit,
            window: None,
            climb: Some(AutoClimbTrigger::ComponentVerdict {
                component: 4,
                index: ExpansionIndex::AssessmentFailed,
            }),
        });
        assert_eq!(comp.climb, EMPYREAN_AUTO_CLIMB_COMPONENT_VERDICT);
        assert_eq!(comp.climb_component, 4);
        assert_eq!(
            comp.climb_index.verdict,
            EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED
        );
        for (b, code) in [
            (AutoBase::GateClosed, EMPYREAN_AUTO_BASE_GATE_CLOSED),
            (
                AutoBase::OutsideEveryWindow,
                EMPYREAN_AUTO_BASE_OUTSIDE_EVERY_WINDOW,
            ),
            (AutoBase::InsideWindow, EMPYREAN_AUTO_BASE_INSIDE_WINDOW),
            (AutoBase::AfterSplit, EMPYREAN_AUTO_BASE_AFTER_SPLIT),
            (
                AutoBase::SeamWithoutLadder,
                EMPYREAN_AUTO_BASE_SEAM_WITHOUT_LADDER,
            ),
        ] {
            assert_eq!(base_to_c(b), code);
        }
        // A row climbed because the destruction probability past an encounter was too large.
        let destroyed = auto_row_basis_to_c(&AutoRowBasis {
            base: AutoBase::InsideWindow,
            window: Some(0),
            climb: Some(AutoClimbTrigger::RowsPastPossibleDestruction {
                encounter_epoch: Epoch::from_mjd(60002.5),
                body_origin: Origin::Earth,
                destruction_probability: 0.125,
                destruction_probability_upper: 0.375,
            }),
        });
        assert_eq!(
            destroyed.climb,
            EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION
        );
        assert_eq!(destroyed.climb_encounter_epoch_mjd_tdb, 60002.5);
        assert_eq!(destroyed.climb_body, 399);
        assert_eq!(destroyed.climb_destruction_probability, 0.125);
        assert_eq!(destroyed.climb_destruction_probability_upper, 0.375);
        // A perigee that was not measured carries no probability, and no zero.
        let nm = auto_row_basis_to_c(&AutoRowBasis {
            base: AutoBase::InsideWindow,
            window: Some(0),
            climb: Some(AutoClimbTrigger::DestructionProbabilityNotMeasured {
                encounter_epoch: Epoch::from_mjd(60003.5),
                body_origin: Origin::Earth,
            }),
        });
        assert_eq!(
            nm.climb,
            EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED
        );
        assert_eq!(
            (nm.climb_encounter_epoch_mjd_tdb, nm.climb_body),
            (60003.5, 399)
        );
        assert!(
            nm.climb_destruction_probability.is_nan()
                && nm.climb_destruction_probability_upper.is_nan()
        );
        // Every other trigger leaves the destruction-probability fields absent.
        assert!(
            row.climb_encounter_epoch_mjd_tdb.is_nan()
                && row.climb_destruction_probability.is_nan()
        );
        assert_eq!(row.climb_body, EMPYREAN_NAIF_ID_NOT_APPLICABLE);
        let a = EmpyreanAutoRowBasis::absent();
        assert_eq!(
            (a.present, a.base, a.window),
            (
                0,
                EMPYREAN_AUTO_NOT_APPLICABLE,
                EMPYREAN_COUNT_NOT_APPLICABLE
            )
        );
    }
}
