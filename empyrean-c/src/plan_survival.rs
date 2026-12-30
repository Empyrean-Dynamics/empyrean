//! What a plan says about the destruction probability, the probability
//! that an encounter has already destroyed the object it plans for (the
//! object hit a body, or entered that body's modelled atmosphere), and
//! the typed list of what the plan qualifies.
//!
//! A plan past an encounter that may have destroyed the object reports
//! the destruction probability before each date it reads:
//! [`EmpyreanPlanSurvival`]-style fields on
//! [`EmpyreanPlanResult`](crate::planning::EmpyreanPlanResult), the
//! certifiers that climbed an `Auto` plan to a higher rung
//! ([`EmpyreanEscalationTrigger`]), the branches the expected gain is the
//! expectation over ([`EmpyreanPlanBranchGain`]) and the plan's own
//! qualifiers ([`EmpyreanPlanningWarning`]).
//!
//! Two numbers ride every destruction-probability statement. `destruction_probability` is the best
//! estimate; `destruction_probability_upper` is the bound that decisions read, equal to it unless
//! the object is captured, or an encounter's target-plane covariance is stretched so far that its
//! determinant is rounding error and the bound also covers the minor axis the rounding hides. Rows
//! are affected from `onset_epoch`, which inside a capture can come before or after the encounter
//! named. "Not measured" is never zero: a float is NaN, a count is `EMPYREAN_COUNT_NOT_APPLICABLE`,
//! a code is `-1`, and a statement that may be absent has a `has_*` flag beside it.

use std::ffi::{CString, c_char};

use empyrean_core::planning::{
    DestructionProbability, DetectionInformation, EscalationTrigger, PlanBranchGain, PlanLeg,
    PlanPossibleDestruction, PlanProduct, PlanStage, PlanSurvival, PlanningWarning, SurvivalCensus,
    SurvivalWindow,
};
use empyrean_core::propagation::CovarianceKind;

use crate::auto::{
    EMPYREAN_AUTO_NOT_APPLICABLE, EmpyreanAutoRowBasis, apply_climb, body_to_c, boxed, free_boxed,
};
use crate::joint::EmpyreanExpansionIndex;
use crate::od::{EMPYREAN_COUNT_NOT_APPLICABLE, EMPYREAN_NAIF_ID_NOT_APPLICABLE};
use crate::propagate::{EMPYREAN_COVARIANCE_KIND_UNKNOWN, covariance_kind_to_u8};
use crate::warnings::EMPYREAN_WARNING_NOT_APPLICABLE;

// ── Encounters and the survival statement ───────────────────────────

/// [`EmpyreanPlanPossibleDestruction::leg`]: the encounter lies after the prior's
/// epoch.
pub const EMPYREAN_PLAN_LEG_FORWARD: u8 = 0;
/// [`EmpyreanPlanPossibleDestruction::leg`]: the encounter lies before the prior's
/// epoch.
pub const EMPYREAN_PLAN_LEG_BACKWARD: u8 = 1;

/// The destruction probability at one encounter, as a plan counts it:
/// the engine's `PlanPossibleDestruction`.
///
/// `destruction_probability` is the best estimate and `destruction_probability_upper` the bound the
/// decisions read; they are equal unless the object is captured, or the encounter's target-plane
/// covariance is stretched so far that its determinant is rounding error (the bound then also
/// covers the minor axis the rounding hides). The products the encounter qualifies begin at
/// `onset_epoch_mjd_tdb`, which inside a capture can come before or after
/// `encounter_epoch_mjd_tdb`. A member destroyed on both legs counts at each leg's encounter, so
/// the encounters' probabilities do not add up to the plan's across legs.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanPlanPossibleDestruction {
    /// NAIF id of the body encountered; `EMPYREAN_NAIF_ID_NOT_APPLICABLE` for
    /// an origin with none.
    pub body: i32,
    /// `EMPYREAN_PLAN_LEG_*`: the side of the prior's epoch.
    pub leg: u8,
    /// The `EMPYREAN_COVARIANCE_KIND_*` the probability was read on.
    pub rung: u8,
    /// The encounter's epoch, MJD TDB: its periapsis, inside a capture the
    /// perigee with the largest destruction probability.
    pub encounter_epoch_mjd_tdb: f64,
    /// Where the products the encounter qualifies begin, MJD TDB.
    pub onset_epoch_mjd_tdb: f64,
    /// The best estimate through this encounter on its leg, in \\([0, 1]\\).
    pub destruction_probability: f64,
    /// The bound through this encounter on its leg, in \\([0, 1]\\); equal to
    /// `destruction_probability` unless the object is captured, or an
    /// encounter's target-plane covariance is stretched so far that its
    /// determinant is rounding error and the bound also covers the minor axis
    /// the rounding hides.
    pub destruction_probability_upper: f64,
}

/// The count of a Monte Carlo census: members drawn, destroyed and surviving.
/// `present` is 0 when the plan held no census, and the three counts are then
/// `EMPYREAN_COUNT_NOT_APPLICABLE`, never zero.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanSurvivalCensus {
    /// 1 when a census was taken; 0 otherwise.
    pub present: u8,
    /// Members drawn.
    pub drawn: u64,
    /// Members destroyed at a body's loss surface (the body's surface
    /// plus its modelled atmosphere).
    pub destroyed: u64,
    /// Members that survived.
    pub survived: u64,
}

impl EmpyreanSurvivalCensus {
    /// No census.
    pub(crate) const ABSENT: Self = Self {
        present: 0,
        drawn: EMPYREAN_COUNT_NOT_APPLICABLE,
        destroyed: EMPYREAN_COUNT_NOT_APPLICABLE,
        survived: EMPYREAN_COUNT_NOT_APPLICABLE,
    };
}

pub(crate) fn census_to_c(c: Option<&SurvivalCensus>) -> EmpyreanSurvivalCensus {
    match c {
        None => EmpyreanSurvivalCensus::ABSENT,
        Some(c) => EmpyreanSurvivalCensus {
            present: 1,
            drawn: c.drawn as u64,
            destroyed: c.destroyed as u64,
            survived: c.survived as u64,
        },
    }
}

fn leg_to_c(l: PlanLeg) -> u8 {
    match l {
        PlanLeg::Forward => EMPYREAN_PLAN_LEG_FORWARD,
        PlanLeg::Backward => EMPYREAN_PLAN_LEG_BACKWARD,
    }
}

pub(crate) fn possible_destruction_to_c(
    e: &PlanPossibleDestruction,
) -> EmpyreanPlanPossibleDestruction {
    EmpyreanPlanPossibleDestruction {
        body: body_to_c(&e.body_origin),
        leg: leg_to_c(e.leg),
        rung: covariance_kind_to_u8(e.rung),
        encounter_epoch_mjd_tdb: e.epoch.mjd_tdb(),
        onset_epoch_mjd_tdb: e.onset_epoch.mjd_tdb(),
        destruction_probability: e.destruction_probability,
        destruction_probability_upper: e.destruction_probability_upper,
    }
}

/// The survival statement's scalars and its encounter list. Absent (no
/// encounter in the plan's scope may have destroyed the object with a
/// probability too large for a Gaussian): the flag is 0, the probabilities
/// are NaN and the list is empty. NaN is not zero.
pub(crate) struct SurvivalC {
    pub has_survival: u8,
    pub destruction_probability: f64,
    pub destruction_probability_upper: f64,
    pub conditioned: u8,
    pub encounters: *mut EmpyreanPlanPossibleDestruction,
    pub num_encounters: usize,
    pub census: EmpyreanSurvivalCensus,
}

pub(crate) fn survival_to_c(s: Option<&PlanSurvival>) -> SurvivalC {
    let Some(s) = s else {
        return SurvivalC {
            has_survival: 0,
            destruction_probability: f64::NAN,
            destruction_probability_upper: f64::NAN,
            conditioned: 0,
            encounters: std::ptr::null_mut(),
            num_encounters: 0,
            census: EmpyreanSurvivalCensus::ABSENT,
        };
    };
    let (encounters, num_encounters) =
        boxed(s.encounters.iter().map(possible_destruction_to_c).collect());
    SurvivalC {
        has_survival: 1,
        destruction_probability: s.destruction_probability,
        destruction_probability_upper: s.destruction_probability_upper,
        conditioned: u8::from(s.conditioned),
        encounters,
        num_encounters,
        census: census_to_c(s.census.as_ref()),
    }
}

/// The epochs a survival-conditioned set was conditioned through, one per
/// leg: `(has_window, has_forward, forward, has_backward, backward)`; an
/// absent epoch is NaN beside a 0 flag.
pub(crate) fn survival_window_to_c(w: Option<&SurvivalWindow>) -> (u8, u8, f64, u8, f64) {
    match w {
        None => (0, 0, f64::NAN, 0, f64::NAN),
        Some(w) => (
            1,
            u8::from(w.forward.is_some()),
            w.forward.map_or(f64::NAN, |e| e.mjd_tdb()),
            u8::from(w.backward.is_some()),
            w.backward.map_or(f64::NAN, |e| e.mjd_tdb()),
        ),
    }
}

/// A candidate's or a visibility point's destruction-probability statement:
/// `(has, destruction_probability, destruction_probability_upper, rung, conditioned)`. Absent: 0, NaN,
/// NaN, `EMPYREAN_COVARIANCE_KIND_UNKNOWN`, 0.
pub(crate) fn destruction_probability_to_c(
    m: Option<&DestructionProbability>,
) -> (u8, f64, f64, u8, u8) {
    match m {
        None => (0, f64::NAN, f64::NAN, EMPYREAN_COVARIANCE_KIND_UNKNOWN, 0),
        Some(m) => (
            1,
            m.destruction_probability,
            m.destruction_probability_upper,
            covariance_kind_to_u8(m.rung),
            u8::from(m.conditioned),
        ),
    }
}

// ── Escalation triggers ─────────────────────────────────────────────

/// [`EmpyreanEscalationTrigger::kind`]: the measurement-map curvature probe
/// crossed its threshold (`kappa_probe`).
pub const EMPYREAN_ESCALATION_TRIGGER_MEASUREMENT_CURVATURE: i32 = 0;
/// [`EmpyreanEscalationTrigger::kind`]: the transport-map curvature condemned
/// the transport (`kappa_2`, `kappa_3`; NaN where not measured).
pub const EMPYREAN_ESCALATION_TRIGGER_TRANSPORT_CURVATURE: i32 = 1;
/// [`EmpyreanEscalationTrigger::kind`]: an encounter may have destroyed the object with a
/// probability too large for a Gaussian (`epoch`, `body`, `destruction_probability`,
/// `destruction_probability_upper`).
pub const EMPYREAN_ESCALATION_TRIGGER_DESTRUCTION_PROBABILITY: i32 = 2;
/// [`EmpyreanEscalationTrigger::kind`]: a node of the flown sigma-point set
/// left free flight on a loss surface (the body's surface plus its modelled
/// atmosphere) (`node`, `epoch`, `body`).
pub const EMPYREAN_ESCALATION_TRIGGER_SIGMA_NODE_STRUCK: i32 = 3;
/// [`EmpyreanEscalationTrigger::kind`]: the engine's own `Auto` certification
/// climbed a row; `climb` and its fields say why, as on a fit's row basis.
pub const EMPYREAN_ESCALATION_TRIGGER_ENGINE_CERTIFICATION: i32 = 4;

/// One certifier that condemned a cheaper rung for an `Auto` plan: the
/// engine's `EscalationTrigger`. Every field the kind lacks is not
/// applicable: NaN for a float, `EMPYREAN_COUNT_NOT_APPLICABLE` for a count,
/// `EMPYREAN_NAIF_ID_NOT_APPLICABLE` for a body, `-1` for a code.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanEscalationTrigger {
    /// `EMPYREAN_ESCALATION_TRIGGER_*`.
    pub kind: i32,
    /// For an engine certification, `EMPYREAN_AUTO_CLIMB_*` (the reason it
    /// climbed, as on a fit's row basis); `-1` otherwise.
    pub climb: i32,
    /// NAIF id of the body of a destruction-probability, a struck-node or an engine
    /// destruction-probability trigger.
    pub body: i32,
    /// The struck node's index in the flown set (1-based); not applicable
    /// unless the kind is a struck node.
    pub node: u64,
    /// For a component verdict, the component's position in the row's
    /// mixture; not applicable otherwise.
    pub climb_component: u64,
    /// For a component verdict, the component's own index; not applicable
    /// otherwise.
    pub climb_index: EmpyreanExpansionIndex,
    /// The encounter's, node's or perigee's epoch, MJD TDB; NaN where the kind
    /// has none.
    pub epoch_mjd_tdb: f64,
    /// The best estimate of the destruction probability; NaN unless a destruction-probability trigger or
    /// an engine climb on a measured destruction probability. Not measured is never zero.
    pub destruction_probability: f64,
    /// The bound the climb was decided on; NaN where `destruction_probability` is.
    pub destruction_probability_upper: f64,
    /// The measurement-map curvature probe; NaN unless that kind.
    pub kappa_probe: f64,
    /// \\(\kappa_2\\); NaN unless a transport curvature that measured it.
    pub kappa_2: f64,
    /// \\(\kappa_3\\); NaN unless a transport curvature that measured it.
    pub kappa_3: f64,
}

impl EmpyreanEscalationTrigger {
    fn blank(kind: i32) -> Self {
        Self {
            kind,
            climb: EMPYREAN_AUTO_NOT_APPLICABLE,
            body: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
            node: EMPYREAN_COUNT_NOT_APPLICABLE,
            climb_component: EMPYREAN_COUNT_NOT_APPLICABLE,
            climb_index: EmpyreanExpansionIndex::NOT_APPLICABLE,
            epoch_mjd_tdb: f64::NAN,
            destruction_probability: f64::NAN,
            destruction_probability_upper: f64::NAN,
            kappa_probe: f64::NAN,
            kappa_2: f64::NAN,
            kappa_3: f64::NAN,
        }
    }
}

pub(crate) fn trigger_to_c(t: &EscalationTrigger) -> EmpyreanEscalationTrigger {
    match t {
        EscalationTrigger::MeasurementCurvature { kappa_probe } => {
            let mut r =
                EmpyreanEscalationTrigger::blank(EMPYREAN_ESCALATION_TRIGGER_MEASUREMENT_CURVATURE);
            r.kappa_probe = *kappa_probe;
            r
        }
        EscalationTrigger::TransportCurvature { kappa_2, kappa_3 } => {
            let mut r =
                EmpyreanEscalationTrigger::blank(EMPYREAN_ESCALATION_TRIGGER_TRANSPORT_CURVATURE);
            r.kappa_2 = kappa_2.unwrap_or(f64::NAN);
            r.kappa_3 = kappa_3.unwrap_or(f64::NAN);
            r
        }
        EscalationTrigger::DestructionProbability {
            epoch,
            body_origin,
            destruction_probability,
            destruction_probability_upper,
        } => {
            let mut r = EmpyreanEscalationTrigger::blank(
                EMPYREAN_ESCALATION_TRIGGER_DESTRUCTION_PROBABILITY,
            );
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.body = body_to_c(body_origin);
            r.destruction_probability = *destruction_probability;
            r.destruction_probability_upper = *destruction_probability_upper;
            r
        }
        EscalationTrigger::SigmaNodeStruck {
            node,
            epoch,
            body_origin,
        } => {
            let mut r =
                EmpyreanEscalationTrigger::blank(EMPYREAN_ESCALATION_TRIGGER_SIGMA_NODE_STRUCK);
            r.node = *node as u64;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.body = body_to_c(body_origin);
            r
        }
        EscalationTrigger::EngineCertification(c) => {
            let mut r =
                EmpyreanEscalationTrigger::blank(EMPYREAN_ESCALATION_TRIGGER_ENGINE_CERTIFICATION);
            let mut basis = EmpyreanAutoRowBasis::absent();
            apply_climb(&mut basis, c);
            r.climb = basis.climb;
            r.climb_component = basis.climb_component;
            r.climb_index = basis.climb_index;
            r.epoch_mjd_tdb = basis.climb_encounter_epoch_mjd_tdb;
            r.body = basis.climb_body;
            r.destruction_probability = basis.climb_destruction_probability;
            r.destruction_probability_upper = basis.climb_destruction_probability_upper;
            r
        }
    }
}

// ── Branch gains and the detection bound ────────────────────────────

/// One branch of a plan's expected gain: the engine's `PlanBranchGain`. The
/// plan's `log_det_gain` is the expectation over these outcomes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanPlanBranchGain {
    /// The chronological index of the last candidate this branch observes;
    /// `EMPYREAN_COUNT_NOT_APPLICABLE` when its members are destroyed
    /// before the first.
    pub through: u64,
    /// The branch's probability; the weights sum to 1.
    pub weight: f64,
    /// The branch's gain in nats; negative is information.
    pub gain_nats: f64,
}

pub(crate) fn branch_gain_to_c(g: &PlanBranchGain) -> EmpyreanPlanBranchGain {
    EmpyreanPlanBranchGain {
        through: g
            .through
            .map_or(EMPYREAN_COUNT_NOT_APPLICABLE, |t| t as u64),
        weight: g.weight,
        gain_nats: g.gain_nats,
    }
}

/// The bound, in nats, on the information in whether the object is seen at
/// all (not counted in `log_det_gain`: the planner has no detection model).
pub(crate) fn detection_bound_to_c(d: &DetectionInformation) -> f64 {
    match d {
        DetectionInformation::NotModelled { bound_nats } => *bound_nats,
    }
}

// ── Planning warnings ───────────────────────────────────────────────

/// [`EmpyreanPlanningWarning::code`]: a Monte Carlo candidate was folded over
/// the survivors only (`stage`, `candidate_index`, `epoch`, the three sample
/// counts).
pub const EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL: i32 = 1;
/// [`EmpyreanPlanningWarning::code`]: members that egressed a surface on the
/// backward leg were removed (`members_conditioned`, `members_total`, `epoch`
/// the egress, `body`).
pub const EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY: i32 = 2;
/// [`EmpyreanPlanningWarning::code`]: products of a moment rung are past an encounter that
/// may have destroyed the object with a probability too large for a Gaussian (`epoch`,
/// `onset_epoch`, `body`, `destruction_probability`, `destruction_probability_upper`,
/// `rung`, `products`).
pub const EMPYREAN_PLANNING_WARNING_PRODUCTS_PAST_POSSIBLE_DESTRUCTION: i32 = 3;
/// [`EmpyreanPlanningWarning::code`]: products of a moment rung are past a
/// perigee at which the rung has no disc, so the destruction probability there
/// is not measured (`epoch`, `body`, `rung`, `products`).
/// `destruction_probability` and `destruction_probability_upper` are NaN: not
/// measured is never zero.
pub const EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED: i32 = 4;

/// [`EmpyreanPlanningWarning::stage`]: the fold.
pub const EMPYREAN_PLAN_STAGE_FOLD: i32 = 0;
/// [`EmpyreanPlanningWarning::stage`]: the prior's report pair.
pub const EMPYREAN_PLAN_STAGE_PRIOR_PAIR: i32 = 1;
/// [`EmpyreanPlanningWarning::stage`]: the posterior's report pair.
pub const EMPYREAN_PLAN_STAGE_POSTERIOR_PAIR: i32 = 2;
/// [`EmpyreanPlanningWarning::stage`]: a candidate's prefix.
pub const EMPYREAN_PLAN_STAGE_CANDIDATE_PREFIX: i32 = 3;

/// [`EmpyreanPlanProduct::kind`]: a candidate's products (`candidate_index`).
pub const EMPYREAN_PLAN_PRODUCT_CANDIDATE: u8 = 0;
/// [`EmpyreanPlanProduct::kind`]: the prior and posterior at the report epoch.
pub const EMPYREAN_PLAN_PRODUCT_REPORT_PAIR: u8 = 1;
/// [`EmpyreanPlanProduct::kind`]: the encounter block.
pub const EMPYREAN_PLAN_PRODUCT_ENCOUNTER_BLOCK: u8 = 2;

/// One product of a plan a warning names: the engine's `PlanProduct`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanPlanProduct {
    /// `EMPYREAN_PLAN_PRODUCT_*`.
    pub kind: u8,
    /// The candidate's index for a candidate product; not applicable
    /// otherwise.
    pub candidate_index: u64,
}

/// One qualifier the plan raised on a posterior it published itself: the
/// engine's `PlanningWarning`. Every field the code lacks is not applicable
/// (NaN, `EMPYREAN_COUNT_NOT_APPLICABLE`, `-1`, a null array).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmpyreanPlanningWarning {
    /// `EMPYREAN_PLANNING_WARNING_*`.
    pub code: i32,
    /// `EMPYREAN_PLAN_STAGE_*`; `-1` unless a Monte Carlo survival warning.
    pub stage: i32,
    /// NAIF id of the body; `EMPYREAN_NAIF_ID_NOT_APPLICABLE` where none.
    pub body: i32,
    /// The `EMPYREAN_COVARIANCE_KIND_*` of the rung; `-1` where none.
    pub rung: i32,
    /// The warning in words (owned).
    pub message: *mut c_char,
    /// The encounter's, candidate's or egress epoch, MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// Where the qualified products begin, MJD TDB; NaN unless products past a
    /// measured destruction probability.
    pub onset_epoch_mjd_tdb: f64,
    /// The best estimate of the destruction probability; NaN where not measured.
    pub destruction_probability: f64,
    /// The bound the decision reads; NaN where not measured.
    pub destruction_probability_upper: f64,
    /// The candidate the warning names (Monte Carlo survival).
    pub candidate_index: u64,
    /// Members that survived to the candidate's epoch.
    pub samples_survived: u64,
    /// Members that struck their body before it.
    pub samples_impacted: u64,
    /// Members the plan expected.
    pub samples_expected: u64,
    /// Members removed for an egress on the backward leg.
    pub members_conditioned: u64,
    /// Members drawn.
    pub members_total: u64,
    /// The products the warning qualifies (owned), null with count 0 for none.
    pub products: *mut EmpyreanPlanProduct,
    /// Number of entries in `products`.
    pub num_products: usize,
}

fn stage_to_c(s: PlanStage) -> i32 {
    match s {
        PlanStage::Fold => EMPYREAN_PLAN_STAGE_FOLD,
        PlanStage::PriorPair => EMPYREAN_PLAN_STAGE_PRIOR_PAIR,
        PlanStage::PosteriorPair => EMPYREAN_PLAN_STAGE_POSTERIOR_PAIR,
        PlanStage::CandidatePrefix => EMPYREAN_PLAN_STAGE_CANDIDATE_PREFIX,
    }
}

fn product_to_c(p: &PlanProduct) -> EmpyreanPlanProduct {
    match p {
        PlanProduct::Candidate(i) => EmpyreanPlanProduct {
            kind: EMPYREAN_PLAN_PRODUCT_CANDIDATE,
            candidate_index: *i as u64,
        },
        PlanProduct::ReportPair => EmpyreanPlanProduct {
            kind: EMPYREAN_PLAN_PRODUCT_REPORT_PAIR,
            candidate_index: EMPYREAN_COUNT_NOT_APPLICABLE,
        },
        PlanProduct::EncounterBlock => EmpyreanPlanProduct {
            kind: EMPYREAN_PLAN_PRODUCT_ENCOUNTER_BLOCK,
            candidate_index: EMPYREAN_COUNT_NOT_APPLICABLE,
        },
    }
}

fn rung_to_i32(k: CovarianceKind) -> i32 {
    i32::from(covariance_kind_to_u8(k))
}

fn cstring(s: &str) -> *mut c_char {
    CString::new(s.replace('\0', "\u{FFFD}"))
        .expect("no NUL remains after the replacement")
        .into_raw()
}

fn products_text(products: &[PlanProduct]) -> String {
    products
        .iter()
        .map(|p| match p {
            PlanProduct::Candidate(i) => format!("candidate {i}"),
            PlanProduct::ReportPair => "the report pair".to_string(),
            PlanProduct::EncounterBlock => "the encounter block".to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The warning in words. States the best estimate and the bound together,
/// and says "not measured" where the destruction probability was not.
pub(crate) fn planning_warning_text(w: &PlanningWarning) -> String {
    match w {
        PlanningWarning::MonteCarloConditionedOnSurvival {
            candidate_index,
            samples_survived,
            samples_impacted,
            samples_expected,
            ..
        } => format!(
            "candidate {candidate_index} was folded over the {samples_survived} members that \
             survived to its epoch; {samples_impacted} struck their body first, of \
             {samples_expected} expected"
        ),
        PlanningWarning::MonteCarloConditionedOnPhysicalHistory {
            members_conditioned,
            members_total,
            ..
        } => format!(
            "{members_conditioned} of {members_total} members egressed a surface on the \
             backward leg and were removed as no history of the object"
        ),
        PlanningWarning::ProductsPastPossibleDestruction {
            destruction_probability,
            destruction_probability_upper,
            products,
            ..
        } => format!(
            "{} lie past an encounter that may have destroyed the object (destruction probability \
             {destruction_probability:.6}, at most {destruction_probability_upper:.6}), too large for \
             a Gaussian; they are delivered unchanged",
            products_text(products)
        ),
        PlanningWarning::ProductsDestructionProbabilityNotMeasured { products, .. } => format!(
            "{} lie past a perigee at which the rung has no disc: the destruction probability there \
             is not measured, which is not zero; they are delivered unchanged",
            products_text(products)
        ),
    }
}

fn blank_planning_warning(code: i32, message: *mut c_char) -> EmpyreanPlanningWarning {
    EmpyreanPlanningWarning {
        code,
        stage: EMPYREAN_WARNING_NOT_APPLICABLE,
        body: EMPYREAN_NAIF_ID_NOT_APPLICABLE,
        rung: EMPYREAN_WARNING_NOT_APPLICABLE,
        message,
        epoch_mjd_tdb: f64::NAN,
        onset_epoch_mjd_tdb: f64::NAN,
        destruction_probability: f64::NAN,
        destruction_probability_upper: f64::NAN,
        candidate_index: EMPYREAN_COUNT_NOT_APPLICABLE,
        samples_survived: EMPYREAN_COUNT_NOT_APPLICABLE,
        samples_impacted: EMPYREAN_COUNT_NOT_APPLICABLE,
        samples_expected: EMPYREAN_COUNT_NOT_APPLICABLE,
        members_conditioned: EMPYREAN_COUNT_NOT_APPLICABLE,
        members_total: EMPYREAN_COUNT_NOT_APPLICABLE,
        products: std::ptr::null_mut(),
        num_products: 0,
    }
}

pub(crate) fn planning_warning_to_c(w: &PlanningWarning) -> EmpyreanPlanningWarning {
    let message = cstring(&planning_warning_text(w));
    match w {
        PlanningWarning::MonteCarloConditionedOnSurvival {
            stage,
            candidate_index,
            epoch,
            samples_survived,
            samples_impacted,
            samples_expected,
        } => {
            let mut r = blank_planning_warning(
                EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL,
                message,
            );
            r.stage = stage_to_c(*stage);
            r.candidate_index = *candidate_index as u64;
            r.epoch_mjd_tdb = epoch.mjd_tdb();
            r.samples_survived = *samples_survived as u64;
            r.samples_impacted = *samples_impacted as u64;
            r.samples_expected = *samples_expected as u64;
            r
        }
        PlanningWarning::MonteCarloConditionedOnPhysicalHistory {
            members_conditioned,
            members_total,
            egress_epoch,
            body_origin,
        } => {
            let mut r = blank_planning_warning(
                EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY,
                message,
            );
            r.members_conditioned = *members_conditioned as u64;
            r.members_total = *members_total as u64;
            r.epoch_mjd_tdb = egress_epoch.mjd_tdb();
            r.body = body_to_c(body_origin);
            r
        }
        PlanningWarning::ProductsPastPossibleDestruction {
            encounter_epoch,
            onset_epoch,
            body_origin,
            destruction_probability,
            destruction_probability_upper,
            rung,
            products,
        } => {
            let mut r = blank_planning_warning(
                EMPYREAN_PLANNING_WARNING_PRODUCTS_PAST_POSSIBLE_DESTRUCTION,
                message,
            );
            r.epoch_mjd_tdb = encounter_epoch.mjd_tdb();
            r.onset_epoch_mjd_tdb = onset_epoch.mjd_tdb();
            r.body = body_to_c(body_origin);
            r.destruction_probability = *destruction_probability;
            r.destruction_probability_upper = *destruction_probability_upper;
            r.rung = rung_to_i32(*rung);
            let (p, n) = boxed(products.iter().map(product_to_c).collect());
            r.products = p;
            r.num_products = n;
            r
        }
        PlanningWarning::ProductsDestructionProbabilityNotMeasured {
            encounter_epoch,
            body_origin,
            rung,
            products,
        } => {
            let mut r = blank_planning_warning(
                EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED,
                message,
            );
            r.epoch_mjd_tdb = encounter_epoch.mjd_tdb();
            r.body = body_to_c(body_origin);
            r.rung = rung_to_i32(*rung);
            let (p, n) = boxed(products.iter().map(product_to_c).collect());
            r.products = p;
            r.num_products = n;
            r
        }
    }
}

/// Free an array of planning warnings, their messages and product lists.
///
/// # Safety
/// `ptr` and `n` must be exactly a pair returned by [`planning_warnings_to_c`],
/// freed once.
pub(crate) unsafe fn free_planning_warnings(ptr: *mut EmpyreanPlanningWarning, n: usize) {
    if ptr.is_null() {
        return;
    }
    let v = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    for w in v.iter() {
        if !w.message.is_null() {
            drop(unsafe { CString::from_raw(w.message) });
        }
        unsafe { free_boxed(w.products, w.num_products) };
    }
}

pub(crate) fn planning_warnings_to_c(
    ws: &[PlanningWarning],
) -> (*mut EmpyreanPlanningWarning, usize) {
    boxed(ws.iter().map(planning_warning_to_c).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empyrean_core::Origin;
    use empyrean_core::time::Epoch;

    fn e(mjd: f64) -> Epoch {
        Epoch::from_mjd(mjd)
    }

    #[test]
    fn an_absent_survival_is_not_zero() {
        let s = survival_to_c(None);
        assert_eq!(s.has_survival, 0);
        assert!(s.destruction_probability.is_nan() && s.destruction_probability_upper.is_nan());
        assert_eq!(s.num_encounters, 0);
        assert!(s.encounters.is_null());
        assert_eq!(s.census.present, 0);
        assert_eq!(s.census.drawn, EMPYREAN_COUNT_NOT_APPLICABLE);
    }

    #[test]
    fn a_survival_carries_both_numbers_and_the_onset() {
        let s = PlanSurvival {
            encounters: vec![PlanPossibleDestruction {
                body_origin: Origin::Earth,
                epoch: e(60010.5),
                onset_epoch: e(60009.25),
                leg: PlanLeg::Backward,
                destruction_probability: 0.125,
                destruction_probability_upper: 0.5,
                rung: CovarianceKind::SigmaPoint,
            }],
            destruction_probability: 0.125,
            destruction_probability_upper: 0.5,
            conditioned: true,
            census: Some(SurvivalCensus {
                drawn: 100,
                destroyed: 12,
                survived: 88,
            }),
        };
        let c = survival_to_c(Some(&s));
        assert_eq!(c.has_survival, 1);
        assert_eq!(
            (c.destruction_probability, c.destruction_probability_upper),
            (0.125, 0.5)
        );
        assert_eq!(c.conditioned, 1);
        assert_eq!((c.census.present, c.census.drawn), (1, 100));
        assert_eq!((c.census.destroyed, c.census.survived), (12, 88));
        let enc = unsafe { *c.encounters };
        assert_eq!(c.num_encounters, 1);
        assert_eq!(enc.body, 399);
        assert_eq!(enc.leg, EMPYREAN_PLAN_LEG_BACKWARD);
        assert_eq!(enc.rung, covariance_kind_to_u8(CovarianceKind::SigmaPoint));
        assert_eq!(enc.encounter_epoch_mjd_tdb, 60010.5);
        assert_eq!(enc.onset_epoch_mjd_tdb, 60009.25);
        assert_eq!(
            (
                enc.destruction_probability,
                enc.destruction_probability_upper
            ),
            (0.125, 0.5)
        );
        unsafe { free_boxed(c.encounters, c.num_encounters) };
    }

    #[test]
    fn the_window_says_which_legs_it_has() {
        assert_eq!(survival_window_to_c(None).0, 0);
        let w = SurvivalWindow {
            forward: Some(e(60020.0)),
            backward: None,
        };
        let (has, hf, f, hb, b) = survival_window_to_c(Some(&w));
        assert_eq!((has, hf, f, hb), (1, 1, 60020.0, 0));
        assert!(b.is_nan());
    }

    #[test]
    fn a_destruction_probability_statement_is_flagged_not_zeroed() {
        assert_eq!(destruction_probability_to_c(None).0, 0);
        assert!(destruction_probability_to_c(None).1.is_nan());
        let m = DestructionProbability {
            destruction_probability: 0.25,
            destruction_probability_upper: 0.75,
            rung: CovarianceKind::Linear,
            conditioned: false,
        };
        assert_eq!(
            destruction_probability_to_c(Some(&m)),
            (1, 0.25, 0.75, 0, 0)
        );
    }

    #[test]
    fn every_trigger_kind_has_its_own_code_and_leaves_the_rest_not_applicable() {
        let t = trigger_to_c(&EscalationTrigger::MeasurementCurvature { kappa_probe: 1.5 });
        assert_eq!(t.kind, EMPYREAN_ESCALATION_TRIGGER_MEASUREMENT_CURVATURE);
        assert_eq!(t.kappa_probe, 1.5);
        assert!(t.kappa_2.is_nan() && t.destruction_probability.is_nan());
        assert_eq!(t.node, EMPYREAN_COUNT_NOT_APPLICABLE);
        let t = trigger_to_c(&EscalationTrigger::TransportCurvature {
            kappa_2: Some(2.5),
            kappa_3: None,
        });
        assert_eq!(t.kind, EMPYREAN_ESCALATION_TRIGGER_TRANSPORT_CURVATURE);
        assert_eq!(t.kappa_2, 2.5);
        assert!(t.kappa_3.is_nan());
        let t = trigger_to_c(&EscalationTrigger::DestructionProbability {
            epoch: e(60011.0),
            body_origin: Origin::Earth,
            destruction_probability: 0.25,
            destruction_probability_upper: 0.5,
        });
        assert_eq!(t.kind, EMPYREAN_ESCALATION_TRIGGER_DESTRUCTION_PROBABILITY);
        assert_eq!((t.body, t.epoch_mjd_tdb), (399, 60011.0));
        assert_eq!(
            (t.destruction_probability, t.destruction_probability_upper),
            (0.25, 0.5)
        );
        let t = trigger_to_c(&EscalationTrigger::SigmaNodeStruck {
            node: 3,
            epoch: e(60012.0),
            body_origin: Origin::Earth,
        });
        assert_eq!(t.kind, EMPYREAN_ESCALATION_TRIGGER_SIGMA_NODE_STRUCK);
        assert_eq!((t.node, t.body), (3, 399));
    }

    #[test]
    fn an_engine_certification_names_its_climb_and_its_bound() {
        use empyrean_core::propagation::AutoClimbTrigger;
        let t = trigger_to_c(&EscalationTrigger::EngineCertification(
            AutoClimbTrigger::RowsPastPossibleDestruction {
                encounter_epoch: e(60013.0),
                body_origin: Origin::Earth,
                destruction_probability: 0.1,
                destruction_probability_upper: 0.4,
            },
        ));
        assert_eq!(t.kind, EMPYREAN_ESCALATION_TRIGGER_ENGINE_CERTIFICATION);
        assert_eq!(
            t.climb,
            crate::auto::EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION
        );
        assert_eq!(
            (t.destruction_probability, t.destruction_probability_upper),
            (0.1, 0.4)
        );
        let t = trigger_to_c(&EscalationTrigger::EngineCertification(
            AutoClimbTrigger::DestructionProbabilityNotMeasured {
                encounter_epoch: e(60014.0),
                body_origin: Origin::Earth,
            },
        ));
        assert_eq!(
            t.climb,
            crate::auto::EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED
        );
        assert_eq!((t.body, t.epoch_mjd_tdb), (399, 60014.0));
        // Not measured is never zero.
        assert!(t.destruction_probability.is_nan() && t.destruction_probability_upper.is_nan());
    }

    #[test]
    fn a_branch_destroyed_before_the_first_candidate_has_no_index() {
        let g = branch_gain_to_c(&PlanBranchGain {
            through: None,
            weight: 0.2,
            gain_nats: 0.0,
        });
        assert_eq!(g.through, EMPYREAN_COUNT_NOT_APPLICABLE);
        let g = branch_gain_to_c(&PlanBranchGain {
            through: Some(2),
            weight: 0.8,
            gain_nats: -1.5,
        });
        assert_eq!((g.through, g.weight, g.gain_nats), (2, 0.8, -1.5));
    }

    #[test]
    fn the_detection_bound_is_the_engines() {
        assert_eq!(
            detection_bound_to_c(&DetectionInformation::NotModelled { bound_nats: 0.5 }),
            0.5
        );
    }

    #[test]
    fn every_planning_warning_has_its_own_code_and_its_names() {
        let w = PlanningWarning::ProductsPastPossibleDestruction {
            encounter_epoch: e(60010.0),
            onset_epoch: e(60009.0),
            body_origin: Origin::Earth,
            destruction_probability: 0.25,
            destruction_probability_upper: 0.5,
            rung: CovarianceKind::SecondOrder,
            products: vec![PlanProduct::Candidate(2), PlanProduct::ReportPair],
        };
        let r = planning_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PLANNING_WARNING_PRODUCTS_PAST_POSSIBLE_DESTRUCTION
        );
        assert_eq!((r.epoch_mjd_tdb, r.onset_epoch_mjd_tdb), (60010.0, 60009.0));
        assert_eq!(
            (
                r.destruction_probability,
                r.destruction_probability_upper,
                r.body
            ),
            (0.25, 0.5, 399)
        );
        assert_eq!(r.num_products, 2);
        let ps = unsafe { std::slice::from_raw_parts(r.products, r.num_products) };
        assert_eq!(
            (ps[0].kind, ps[0].candidate_index),
            (EMPYREAN_PLAN_PRODUCT_CANDIDATE, 2)
        );
        assert_eq!(ps[1].kind, EMPYREAN_PLAN_PRODUCT_REPORT_PAIR);
        unsafe { free_planning_warnings(Box::into_raw(Box::new(r)), 1) };

        let w = PlanningWarning::ProductsDestructionProbabilityNotMeasured {
            encounter_epoch: e(60010.0),
            body_origin: Origin::Earth,
            rung: CovarianceKind::SigmaPoint,
            products: vec![PlanProduct::EncounterBlock],
        };
        let r = planning_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED
        );
        assert!(r.destruction_probability.is_nan() && r.destruction_probability_upper.is_nan());
        assert!(r.onset_epoch_mjd_tdb.is_nan());
        unsafe { free_planning_warnings(Box::into_raw(Box::new(r)), 1) };

        let w = PlanningWarning::MonteCarloConditionedOnSurvival {
            stage: PlanStage::CandidatePrefix,
            candidate_index: 4,
            epoch: e(60011.0),
            samples_survived: 90,
            samples_impacted: 10,
            samples_expected: 100,
        };
        let r = planning_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL
        );
        assert_eq!(r.stage, EMPYREAN_PLAN_STAGE_CANDIDATE_PREFIX);
        assert_eq!(
            (r.candidate_index, r.samples_survived, r.samples_impacted),
            (4, 90, 10)
        );
        assert!(r.destruction_probability.is_nan());
        unsafe { free_planning_warnings(Box::into_raw(Box::new(r)), 1) };

        let w = PlanningWarning::MonteCarloConditionedOnPhysicalHistory {
            members_conditioned: 7,
            members_total: 100,
            egress_epoch: e(60005.0),
            body_origin: Origin::Earth,
        };
        let r = planning_warning_to_c(&w);
        assert_eq!(
            r.code,
            EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY
        );
        assert_eq!(
            (r.members_conditioned, r.members_total, r.body),
            (7, 100, 399)
        );
        unsafe { free_planning_warnings(Box::into_raw(Box::new(r)), 1) };
    }
}
