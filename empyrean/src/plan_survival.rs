//! What a plan says about the destruction probability, the probability
//! that an encounter has already destroyed the object it plans for (the
//! object hit a body, or entered that body's modelled atmosphere), and
//! what the plan qualifies.
//!
//! A plan past an encounter that may have destroyed the object reports the destruction
//! probability before each date it reads ([`PlanSurvival`], [`DestructionProbability`]),
//! the certifiers that climbed an `Auto` plan to a higher rung ([`EscalationTrigger`]),
//! the outcomes its expected gain is the expectation over ([`PlanBranchGain`]) and its own
//! qualifiers ([`PlanningWarning`]).
//!
//! Two numbers ride every destruction-probability statement. `destruction_probability` is the best
//! estimate; `destruction_probability_upper` is the bound that decisions read, equal to it unless the
//! object is captured, or an encounter's target-plane covariance is stretched so far that its
//! determinant is rounding error and the bound also covers the minor axis the rounding hides. Rows
//! are affected from `onset_epoch`, which inside a capture can come before or after the encounter
//! named. "Not measured" never reads as zero: a statement that was not made is `None`, and a
//! [`PlanningWarning::ProductsDestructionProbabilityNotMeasured`] names a perigee the rung could not
//! measure.

use empyrean_sys as sys;

use crate::error::{Error, Result};
use crate::{AutoClimbTrigger, CovarianceKind, Epoch, Origin, TimeScale};

/// The side of the prior's epoch an encounter lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanLeg {
    /// After the prior's epoch.
    Forward,
    /// Before the prior's epoch.
    Backward,
}

impl PlanLeg {
    fn from_ffi(code: u8) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_PLAN_LEG_FORWARD => Ok(Self::Forward),
            sys::EMPYREAN_PLAN_LEG_BACKWARD => Ok(Self::Backward),
            other => Err(Error::invalid_input(format!(
                "C ABI returned unknown plan leg code: {other}"
            ))),
        }
    }

    /// The stable snake_case name: `"forward"` or `"backward"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Backward => "backward",
        }
    }
}

/// The destruction probability before a product's epoch, on one rung: the engine's
/// `DestructionProbability`. Carried by a candidate or a visibility point past an encounter
/// that may have destroyed the object with a probability too large for a Gaussian; `None`
/// on one past none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DestructionProbability {
    /// The best estimate \\( P = 1 - \prod_k (1 - p_k) \\) over the encounters
    /// past the product on its leg, each capture counted once by its largest
    /// perigee \\( p_k \\), in \\( [0, 1] \\). On a Monte Carlo rung the census:
    /// members destroyed over members drawn.
    pub destruction_probability: f64,
    /// The bound over every perigee of a capture, in \\( [0, 1] \\), which every
    /// decision reads; equal to `destruction_probability` unless the object is
    /// captured, or an encounter's target-plane covariance is stretched so far
    /// that its determinant is rounding error and the bound also covers the
    /// minor axis the rounding hides.
    pub destruction_probability_upper: f64,
    /// The rung the probability was read on.
    pub rung: CovarianceKind,
    /// `true` when the product's covariance is conditioned on survival (the
    /// destroyed members removed); `false` when it is the pure rung beside
    /// the statement, still counting the destruction probability.
    pub conditioned: bool,
}

impl DestructionProbability {
    /// Read a statement from its flag and fields on the C ABI; `None` when
    /// the flag is 0.
    pub(crate) fn from_ffi(
        has: u8,
        destruction_probability: f64,
        destruction_probability_upper: f64,
        rung: u8,
        conditioned: u8,
    ) -> Result<Option<Self>> {
        if has == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            destruction_probability,
            destruction_probability_upper,
            rung: CovarianceKind::from_u8(rung)?,
            conditioned: conditioned != 0,
        }))
    }
}

/// The destruction probability at one encounter, as a plan counts it:
/// the engine's `PlanPossibleDestruction`. The products the encounter
/// qualifies begin at [`onset_epoch`](Self::onset_epoch), which
/// inside a capture can come before or after [`epoch`](Self::epoch).
/// A member destroyed on both legs counts at each leg's encounter, so
/// the encounters' probabilities do not add up to the plan's across
/// legs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanPossibleDestruction {
    /// The body encountered.
    pub body: Origin,
    /// The encounter's epoch (TDB): its periapsis, inside a capture the
    /// perigee with the largest destruction probability.
    pub epoch: Epoch,
    /// Where the products the encounter qualifies begin (TDB).
    pub onset_epoch: Epoch,
    /// The side of the prior's epoch it lies on.
    pub leg: PlanLeg,
    /// The best estimate through this encounter on its leg, in \\( [0, 1] \\).
    pub destruction_probability: f64,
    /// The bound through this encounter on its leg; equal to `destruction_probability`
    /// unless the object is captured, or an encounter's target-plane covariance is
    /// stretched so far that its determinant is rounding error and the bound also covers
    /// the minor axis the rounding hides.
    pub destruction_probability_upper: f64,
    /// The rung the probability was read on.
    pub rung: CovarianceKind,
}

/// The count of a Monte Carlo census.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurvivalCensus {
    /// Members drawn.
    pub drawn: usize,
    /// Members destroyed at a body's loss surface (the body's surface
    /// plus its modelled atmosphere).
    pub destroyed: usize,
    /// Members that survived.
    pub survived: usize,
}

impl SurvivalCensus {
    pub(crate) fn from_ffi(c: &sys::EmpyreanSurvivalCensus) -> Result<Option<Self>> {
        if c.present == 0 {
            return Ok(None);
        }
        let n = |v: u64, what: &str| -> Result<usize> {
            if v == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
                return Err(Error::invalid_input(format!(
                    "C ABI returned a census with no {what}"
                )));
            }
            Ok(v as usize)
        };
        Ok(Some(Self {
            drawn: n(c.drawn, "drawn")?,
            destroyed: n(c.destroyed, "destroyed")?,
            survived: n(c.survived, "survived")?,
        }))
    }
}

/// What a plan's encounters may have destroyed of the object, in its scope:
/// the engine's `PlanSurvival`. `None` on [`PlanResult`](crate::PlanResult)
/// for a plan with no encounter that may have destroyed the object with a
/// probability too large for a Gaussian.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanSurvival {
    /// Each encounter that may have destroyed the object, in order.
    pub encounters: Vec<PlanPossibleDestruction>,
    /// The best estimate of the destruction probability before any date the
    /// plan reads, a member destroyed on both legs counted once.
    pub destruction_probability: f64,
    /// The bound the decisions read; equal to `destruction_probability` unless the
    /// object is captured, or an encounter's target-plane covariance is stretched so far
    /// that its determinant is rounding error and the bound also covers the minor axis
    /// the rounding hides.
    pub destruction_probability_upper: f64,
    /// `true` when the plan's covariances are conditioned on survival.
    pub conditioned: bool,
    /// The census of a Monte Carlo plan's members; `None` on a moment rung.
    pub census: Option<SurvivalCensus>,
}

/// The epochs a survival-conditioned set was conditioned through, one per leg
/// of the prior's epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurvivalWindow {
    /// The farthest epoch read after the prior's; `None` when the plan reads
    /// nothing after it.
    pub forward: Option<Epoch>,
    /// The farthest epoch read before the prior's; `None` when the plan reads
    /// nothing before it.
    pub backward: Option<Epoch>,
}

/// One certifier that condemned a cheaper rung for an `Auto` plan: the
/// engine's `EscalationTrigger`. `Auto` lands on the highest rung any trigger
/// demands, and every trigger that fired is listed.
#[derive(Debug, Clone, PartialEq)]
pub enum EscalationTrigger {
    /// The measurement-map curvature probe crossed its threshold.
    MeasurementCurvature {
        /// The probe's value (dimensionless).
        kappa_probe: f64,
    },
    /// The transport-map curvature over the reported axes condemned the
    /// transport. A curvature that was not measured is `None` and certified
    /// nothing.
    TransportCurvature {
        /// \\( \kappa_2 \\), if measured.
        kappa_2: Option<f64>,
        /// \\( \kappa_3 \\), if measured.
        kappa_3: Option<f64>,
    },
    /// An encounter in the plan's scope may have destroyed the object with a
    /// probability too large for a Gaussian, read on the bound.
    DestructionProbability {
        /// The encounter's epoch (TDB).
        epoch: Epoch,
        /// The body that may have destroyed the object.
        body: Origin,
        /// The best estimate through the encounter on its leg.
        destruction_probability: f64,
        /// The bound the climb was decided on; equal to `destruction_probability` unless
        /// the object is captured, or an encounter's target-plane covariance is stretched
        /// so far that its determinant is rounding error and the bound also covers the
        /// minor axis the rounding hides.
        destruction_probability_upper: f64,
    },
    /// A node of the flown sigma-point set left free flight on a loss surface
    /// (the body's surface plus its modelled atmosphere) before an epoch the
    /// plan reads, so the sigma-point rung cannot be delivered.
    SigmaNodeStruck {
        /// The node's index in the flown set (1-based).
        node: usize,
        /// The node's loss-surface crossing epoch (TDB).
        epoch: Epoch,
        /// The body whose loss surface the node crossed.
        body: Origin,
    },
    /// The engine's own `Auto` certification of the prior on the plan's legs
    /// climbed a row to Monte Carlo, for the reason it names.
    EngineCertification(AutoClimbTrigger),
}

impl EscalationTrigger {
    /// The stable snake_case name every table and file uses.
    pub fn name(&self) -> &'static str {
        match self {
            Self::MeasurementCurvature { .. } => "measurement_curvature",
            Self::TransportCurvature { .. } => "transport_curvature",
            Self::DestructionProbability { .. } => "destruction_probability",
            Self::SigmaNodeStruck { .. } => "sigma_node_struck",
            Self::EngineCertification(_) => "engine_certification",
        }
    }

    pub(crate) fn from_ffi(t: &sys::EmpyreanEscalationTrigger) -> Result<Self> {
        let opt = |v: f64| (!v.is_nan()).then_some(v);
        Ok(match t.kind as u32 {
            sys::EMPYREAN_ESCALATION_TRIGGER_MEASUREMENT_CURVATURE => Self::MeasurementCurvature {
                kappa_probe: t.kappa_probe,
            },
            sys::EMPYREAN_ESCALATION_TRIGGER_TRANSPORT_CURVATURE => Self::TransportCurvature {
                kappa_2: opt(t.kappa_2),
                kappa_3: opt(t.kappa_3),
            },
            sys::EMPYREAN_ESCALATION_TRIGGER_DESTRUCTION_PROBABILITY => {
                Self::DestructionProbability {
                    epoch: Epoch::from_mjd_tdb(t.epoch_mjd_tdb),
                    body: crate::warnings::ffi_origin(t.body, "trigger body")?,
                    destruction_probability: t.destruction_probability,
                    destruction_probability_upper: t.destruction_probability_upper,
                }
            }
            sys::EMPYREAN_ESCALATION_TRIGGER_SIGMA_NODE_STRUCK => {
                if t.node == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
                    return Err(Error::invalid_input(
                        "C ABI returned a struck-node trigger with no node".to_string(),
                    ));
                }
                Self::SigmaNodeStruck {
                    node: t.node as usize,
                    epoch: Epoch::from_mjd_tdb(t.epoch_mjd_tdb),
                    body: crate::warnings::ffi_origin(t.body, "trigger body")?,
                }
            }
            sys::EMPYREAN_ESCALATION_TRIGGER_ENGINE_CERTIFICATION => {
                let climb = AutoClimbTrigger::from_ffi_fields(
                    t.climb,
                    t.climb_component,
                    &t.climb_index,
                    t.epoch_mjd_tdb,
                    t.body,
                    t.destruction_probability,
                    t.destruction_probability_upper,
                    TimeScale::TDB,
                )?
                .ok_or_else(|| {
                    Error::invalid_input(
                        "C ABI returned an engine certification with no climb".to_string(),
                    )
                })?;
                Self::EngineCertification(climb)
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown escalation trigger kind: {other}"
                )));
            }
        })
    }
}

/// One outcome of a plan's expected gain: the engine's `PlanBranchGain`. The
/// plan's [`log_det_gain`](crate::PlanResult::log_det_gain) is the expectation
/// over these outcomes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanBranchGain {
    /// `None` when its members are destroyed before the first.
    pub through: Option<usize>,
    /// The branch's probability; the weights sum to 1.
    pub weight: f64,
    /// The branch's gain in nats; negative is information.
    pub gain_nats: f64,
}

impl PlanBranchGain {
    pub(crate) fn from_ffi(g: &sys::EmpyreanPlanBranchGain) -> Self {
        Self {
            through: (g.through != sys::EMPYREAN_COUNT_NOT_APPLICABLE)
                .then_some(g.through as usize),
            weight: g.weight,
            gain_nats: g.gain_nats,
        }
    }
}

/// The information in whether the object is seen at all, beyond the branch
/// gains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DetectionInformation {
    /// Not counted in [`log_det_gain`](crate::PlanResult::log_det_gain): it
    /// needs the probability of detecting a survivor, which the planner does
    /// not model.
    NotModelled {
        /// Its upper bound in nats: the entropy of the branch weights
        /// \\( -\sum_b w_b \ln w_b \\) (zero with one branch).
        bound_nats: f64,
    },
}

/// A stage of the plan a Monte Carlo survival warning names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStage {
    /// The fold.
    Fold,
    /// The prior's report pair.
    PriorPair,
    /// The posterior's report pair.
    PosteriorPair,
    /// A candidate's prefix.
    CandidatePrefix,
}

impl PlanStage {
    fn from_ffi(code: i32) -> Result<Self> {
        match code as u32 {
            sys::EMPYREAN_PLAN_STAGE_FOLD => Ok(Self::Fold),
            sys::EMPYREAN_PLAN_STAGE_PRIOR_PAIR => Ok(Self::PriorPair),
            sys::EMPYREAN_PLAN_STAGE_POSTERIOR_PAIR => Ok(Self::PosteriorPair),
            sys::EMPYREAN_PLAN_STAGE_CANDIDATE_PREFIX => Ok(Self::CandidatePrefix),
            _ => Err(Error::invalid_input(format!(
                "C ABI returned unknown plan stage code: {code}"
            ))),
        }
    }

    /// The stable snake_case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fold => "fold",
            Self::PriorPair => "prior_pair",
            Self::PosteriorPair => "posterior_pair",
            Self::CandidatePrefix => "candidate_prefix",
        }
    }
}

/// A product of a plan a warning qualifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanProduct {
    /// A candidate's products, by its chronological index.
    Candidate(usize),
    /// The prior and posterior at the report epoch.
    ReportPair,
    /// The encounter block.
    EncounterBlock,
}

impl PlanProduct {
    fn from_ffi(p: &sys::EmpyreanPlanProduct) -> Result<Self> {
        match p.kind as u32 {
            sys::EMPYREAN_PLAN_PRODUCT_CANDIDATE => {
                if p.candidate_index == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
                    return Err(Error::invalid_input(
                        "C ABI returned a candidate product with no index".to_string(),
                    ));
                }
                Ok(Self::Candidate(p.candidate_index as usize))
            }
            sys::EMPYREAN_PLAN_PRODUCT_REPORT_PAIR => Ok(Self::ReportPair),
            sys::EMPYREAN_PLAN_PRODUCT_ENCOUNTER_BLOCK => Ok(Self::EncounterBlock),
            other => Err(Error::invalid_input(format!(
                "C ABI returned unknown plan product kind: {other}"
            ))),
        }
    }
}

/// A qualifier the plan raised on a posterior it published itself: the
/// engine's `PlanningWarning`. Each carries the plan's words in `message`
/// beside its fields.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PlanningWarning {
    /// A Monte Carlo candidate was folded over the members that survived to
    /// its epoch, the members that struck their body first left out.
    MonteCarloConditionedOnSurvival {
        /// The stage that was conditioned.
        stage: PlanStage,
        /// The candidate named.
        candidate_index: usize,
        /// The candidate's epoch (TDB).
        epoch: Epoch,
        /// Members that survived to it.
        samples_survived: usize,
        /// Members that struck their body before it.
        samples_impacted: usize,
        /// Members the plan expected.
        samples_expected: usize,
        /// The plan's words.
        message: String,
    },
    /// Members that egressed a surface on the backward leg were removed: a
    /// member launched from a surface is no history of the object.
    MonteCarloConditionedOnPhysicalHistory {
        /// Members removed.
        members_conditioned: usize,
        /// Members drawn.
        members_total: usize,
        /// The earliest egress (TDB).
        egress_epoch: Epoch,
        /// The body the members egressed.
        body: Origin,
        /// The plan's words.
        message: String,
    },
    /// Products of a moment rung are past an encounter that may have destroyed
    /// the object with a probability too large for a Gaussian; they are
    /// delivered unchanged and this names them.
    ProductsPastPossibleDestruction {
        /// The encounter's epoch (TDB).
        encounter_epoch: Epoch,
        /// Where the qualified products begin (TDB); can come before
        /// `encounter_epoch`.
        onset_epoch: Epoch,
        /// The body encountered.
        body: Origin,
        /// The best estimate of the destruction probability.
        destruction_probability: f64,
        /// The bound the decision reads; equal to `destruction_probability` unless the
        /// object is captured, or an encounter's target-plane covariance is stretched so far
        /// that its determinant is rounding error and the bound also covers the minor axis
        /// the rounding hides.
        destruction_probability_upper: f64,
        /// The rung the products were read on.
        rung: CovarianceKind,
        /// The products the warning qualifies.
        products: Vec<PlanProduct>,
        /// The plan's words.
        message: String,
    },
    /// Products of a moment rung are past a perigee at which the rung has no
    /// disc, so the destruction probability there is not measured. Not
    /// measured is never zero: no probability rides this warning, and `Auto`
    /// climbs such products to Monte Carlo.
    ProductsDestructionProbabilityNotMeasured {
        /// The perigee's epoch (TDB).
        encounter_epoch: Epoch,
        /// The capturing body.
        body: Origin,
        /// The rung that had no disc.
        rung: CovarianceKind,
        /// The products the warning qualifies.
        products: Vec<PlanProduct>,
        /// The plan's words.
        message: String,
    },
}

impl PlanningWarning {
    /// The stable snake_case name every table and file uses.
    pub fn name(&self) -> &'static str {
        match self {
            Self::MonteCarloConditionedOnSurvival { .. } => "monte_carlo_conditioned_on_survival",
            Self::MonteCarloConditionedOnPhysicalHistory { .. } => {
                "monte_carlo_conditioned_on_physical_history"
            }
            Self::ProductsPastPossibleDestruction { .. } => "products_past_possible_destruction",
            Self::ProductsDestructionProbabilityNotMeasured { .. } => {
                "products_destruction_probability_not_measured"
            }
        }
    }

    /// The plan's words for this warning.
    pub fn message(&self) -> &str {
        match self {
            Self::MonteCarloConditionedOnSurvival { message, .. }
            | Self::MonteCarloConditionedOnPhysicalHistory { message, .. }
            | Self::ProductsPastPossibleDestruction { message, .. }
            | Self::ProductsDestructionProbabilityNotMeasured { message, .. } => message,
        }
    }

    pub(crate) fn from_ffi(w: &sys::EmpyreanPlanningWarning) -> Result<Self> {
        let message = if w.message.is_null() {
            String::new()
        } else {
            unsafe { std::ffi::CStr::from_ptr(w.message) }
                .to_string_lossy()
                .into_owned()
        };
        let count = |v: u64, what: &str| -> Result<usize> {
            if v == sys::EMPYREAN_COUNT_NOT_APPLICABLE {
                return Err(Error::invalid_input(format!(
                    "C ABI returned a planning warning with no {what}"
                )));
            }
            Ok(v as usize)
        };
        let products = || -> Result<Vec<PlanProduct>> {
            if w.products.is_null() || w.num_products == 0 {
                return Ok(Vec::new());
            }
            unsafe { std::slice::from_raw_parts(w.products, w.num_products) }
                .iter()
                .map(PlanProduct::from_ffi)
                .collect()
        };
        let rung = || -> Result<CovarianceKind> {
            let tag = u8::try_from(w.rung).map_err(|_| {
                Error::invalid_input(format!("C ABI returned planning-warning rung {}", w.rung))
            })?;
            CovarianceKind::from_u8(tag)
        };
        Ok(match w.code as u32 {
            sys::EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL => {
                Self::MonteCarloConditionedOnSurvival {
                    stage: PlanStage::from_ffi(w.stage)?,
                    candidate_index: count(w.candidate_index, "candidate_index")?,
                    epoch: Epoch::from_mjd_tdb(w.epoch_mjd_tdb),
                    samples_survived: count(w.samples_survived, "samples_survived")?,
                    samples_impacted: count(w.samples_impacted, "samples_impacted")?,
                    samples_expected: count(w.samples_expected, "samples_expected")?,
                    message,
                }
            }
            sys::EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_PHYSICAL_HISTORY => {
                Self::MonteCarloConditionedOnPhysicalHistory {
                    members_conditioned: count(w.members_conditioned, "members_conditioned")?,
                    members_total: count(w.members_total, "members_total")?,
                    egress_epoch: Epoch::from_mjd_tdb(w.epoch_mjd_tdb),
                    body: crate::warnings::ffi_origin(w.body, "warning body")?,
                    message,
                }
            }
            sys::EMPYREAN_PLANNING_WARNING_PRODUCTS_PAST_POSSIBLE_DESTRUCTION => {
                Self::ProductsPastPossibleDestruction {
                    encounter_epoch: Epoch::from_mjd_tdb(w.epoch_mjd_tdb),
                    onset_epoch: Epoch::from_mjd_tdb(w.onset_epoch_mjd_tdb),
                    body: crate::warnings::ffi_origin(w.body, "warning body")?,
                    destruction_probability: w.destruction_probability,
                    destruction_probability_upper: w.destruction_probability_upper,
                    rung: rung()?,
                    products: products()?,
                    message,
                }
            }
            sys::EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED => {
                Self::ProductsDestructionProbabilityNotMeasured {
                    encounter_epoch: Epoch::from_mjd_tdb(w.epoch_mjd_tdb),
                    body: crate::warnings::ffi_origin(w.body, "warning body")?,
                    rung: rung()?,
                    products: products()?,
                    message,
                }
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown planning warning code: {other}"
                )));
            }
        })
    }
}

impl PlanPossibleDestruction {
    pub(crate) fn from_ffi(e: &sys::EmpyreanPlanPossibleDestruction) -> Result<Self> {
        Ok(Self {
            body: crate::warnings::ffi_origin(e.body, "encounter body")?,
            epoch: Epoch::from_mjd_tdb(e.encounter_epoch_mjd_tdb),
            onset_epoch: Epoch::from_mjd_tdb(e.onset_epoch_mjd_tdb),
            leg: PlanLeg::from_ffi(e.leg)?,
            destruction_probability: e.destruction_probability,
            destruction_probability_upper: e.destruction_probability_upper,
            rung: CovarianceKind::from_u8(e.rung)?,
        })
    }
}

/// The plan's destruction-probability statements, decoded from a result of the C ABI.
pub(crate) struct PlanDestructionFields {
    pub survival: Option<PlanSurvival>,
    pub escalation_triggers: Vec<EscalationTrigger>,
    pub conditioned_through: Option<SurvivalWindow>,
    pub posterior_support_census: Option<SurvivalCensus>,
    pub branch_gains: Vec<PlanBranchGain>,
    pub detection_information: DetectionInformation,
    pub resolved_report_method: CovarianceKind,
    pub planning_warnings: Vec<PlanningWarning>,
    pub warnings: Vec<crate::PropagationWarning>,
}

fn slice_of<'a, T>(ptr: *const T, n: usize) -> &'a [T] {
    if ptr.is_null() || n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }
}

impl PlanDestructionFields {
    pub(crate) fn from_ffi(r: &sys::EmpyreanPlanResult) -> Result<Self> {
        let survival = if r.has_survival == 0 {
            None
        } else {
            Some(PlanSurvival {
                encounters: slice_of(r.survival_encounters, r.num_survival_encounters)
                    .iter()
                    .map(PlanPossibleDestruction::from_ffi)
                    .collect::<Result<Vec<_>>>()?,
                destruction_probability: r.survival_destruction_probability,
                destruction_probability_upper: r.survival_destruction_probability_upper,
                conditioned: r.survival_conditioned != 0,
                census: SurvivalCensus::from_ffi(&r.survival_census)?,
            })
        };
        let conditioned_through = (r.has_conditioned_through != 0).then(|| SurvivalWindow {
            forward: (r.has_conditioned_forward != 0)
                .then(|| Epoch::from_mjd_tdb(r.conditioned_forward_mjd_tdb)),
            backward: (r.has_conditioned_backward != 0)
                .then(|| Epoch::from_mjd_tdb(r.conditioned_backward_mjd_tdb)),
        });
        Ok(Self {
            survival,
            escalation_triggers: slice_of(r.triggers, r.num_triggers)
                .iter()
                .map(EscalationTrigger::from_ffi)
                .collect::<Result<Vec<_>>>()?,
            conditioned_through,
            posterior_support_census: SurvivalCensus::from_ffi(&r.support_census)?,
            branch_gains: slice_of(r.branch_gains, r.num_branch_gains)
                .iter()
                .map(PlanBranchGain::from_ffi)
                .collect(),
            detection_information: DetectionInformation::NotModelled {
                bound_nats: r.detection_bound_nats,
            },
            resolved_report_method: CovarianceKind::from_u8(r.resolved_report_method)?,
            planning_warnings: slice_of(r.planning_warnings, r.num_planning_warnings)
                .iter()
                .map(PlanningWarning::from_ffi)
                .collect::<Result<Vec<_>>>()?,
            warnings: crate::warnings::read_warnings(
                r.warnings,
                r.num_warnings,
                crate::TimeScale::TDB,
            )?,
        })
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;

    fn absent_census() -> sys::EmpyreanSurvivalCensus {
        sys::EmpyreanSurvivalCensus {
            present: 0,
            drawn: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            destroyed: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
            survived: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
        }
    }

    /// A result of the C ABI that states nothing about destruction probability.
    fn clean() -> sys::EmpyreanPlanResult {
        let mut r = sys::EmpyreanPlanResult::default();
        r.has_survival = 0;
        r.survival_destruction_probability = f64::NAN;
        r.survival_destruction_probability_upper = f64::NAN;
        r.survival_census = absent_census();
        r.support_census = absent_census();
        r.conditioned_forward_mjd_tdb = f64::NAN;
        r.conditioned_backward_mjd_tdb = f64::NAN;
        r.resolved_report_method = sys::EMPYREAN_COVARIANCE_KIND_LINEAR as u8;
        r.detection_bound_nats = 0.0;
        r
    }

    fn leak<T>(v: Vec<T>) -> (*mut T, usize) {
        let n = v.len();
        (Box::leak(v.into_boxed_slice()).as_mut_ptr(), n)
    }

    #[test]
    fn a_clean_result_states_no_survival_and_no_zero() {
        let fields = PlanDestructionFields::from_ffi(&clean()).unwrap();
        assert!(fields.survival.is_none());
        assert!(fields.escalation_triggers.is_empty());
        assert!(fields.conditioned_through.is_none());
        assert!(fields.posterior_support_census.is_none());
        assert!(fields.branch_gains.is_empty());
        assert!(fields.planning_warnings.is_empty());
        assert_eq!(fields.resolved_report_method, CovarianceKind::Linear);
    }

    /// The engine's propagation warnings on a plan decode to the typed kinds
    /// with their numbers. Mutations that must fail it: leave the list out of
    /// the decode, read the count into the wrong field.
    #[test]
    fn the_plans_propagation_warnings_decode_with_their_numbers() {
        let own = |t: &str| std::ffi::CString::new(t).unwrap().into_raw();
        let mut w = sys::EmpyreanPropagationWarning::default();
        w.code = sys::EMPYREAN_PROPAGATION_WARNING_MONTE_CARLO_MEMBERS_FROM_EIGEN_FACTOR as i32;
        w.body = sys::EMPYREAN_NAIF_ID_NOT_APPLICABLE;
        w.frame = sys::EMPYREAN_WARNING_NOT_APPLICABLE;
        w.to_frame = sys::EMPYREAN_WARNING_NOT_APPLICABLE;
        w.event = sys::EMPYREAN_WARNING_NOT_APPLICABLE;
        w.kind = sys::EMPYREAN_WARNING_NOT_APPLICABLE;
        w.flag = sys::EMPYREAN_WARNING_NOT_APPLICABLE;
        w.orbit_id = own("flat");
        w.message = own("the members were drawn through the eigen factor");
        w.count = 6;
        w.other_count = 1;
        w.value = -2.5e-17;
        let (p, n) = leak(vec![w]);
        let mut r = clean();
        r.warnings = p;
        r.num_warnings = n;
        let fields = PlanDestructionFields::from_ffi(&r).unwrap();
        assert_eq!(fields.warnings.len(), 1);
        assert_eq!(
            fields.warnings[0].kind,
            crate::PropagationWarningKind::MonteCarloMembersFromEigenFactor {
                orbit_id: "flat".into(),
                estimated_axes: 6,
                min_correlation_eigenvalue: -2.5e-17,
                clamped_count: 1,
            }
        );
        // A result with none carries none.
        assert!(
            PlanDestructionFields::from_ffi(&clean())
                .unwrap()
                .warnings
                .is_empty()
        );
    }

    #[test]
    fn a_full_result_decodes_every_statement() {
        let mut r = clean();
        r.has_survival = 1;
        r.survival_destruction_probability = 0.25;
        r.survival_destruction_probability_upper = 0.5;
        r.survival_conditioned = 1;
        r.survival_census = sys::EmpyreanSurvivalCensus {
            present: 1,
            drawn: 100,
            destroyed: 25,
            survived: 75,
        };
        let (p, n) = leak(vec![sys::EmpyreanPlanPossibleDestruction {
            body: 399,
            leg: sys::EMPYREAN_PLAN_LEG_BACKWARD as u8,
            rung: sys::EMPYREAN_COVARIANCE_KIND_SIGMA_POINT as u8,
            encounter_epoch_mjd_tdb: 60010.5,
            onset_epoch_mjd_tdb: 60009.5,
            destruction_probability: 0.125,
            destruction_probability_upper: 0.5,
        }]);
        r.survival_encounters = p;
        r.num_survival_encounters = n;
        r.has_conditioned_through = 1;
        r.has_conditioned_forward = 1;
        r.conditioned_forward_mjd_tdb = 60020.0;
        r.support_census = sys::EmpyreanSurvivalCensus {
            present: 1,
            drawn: 90,
            destroyed: 0,
            survived: 90,
        };
        let mut t = sys::EmpyreanEscalationTrigger::default();
        t.kind = sys::EMPYREAN_ESCALATION_TRIGGER_DESTRUCTION_PROBABILITY as i32;
        t.climb = -1;
        t.body = 399;
        t.epoch_mjd_tdb = 60010.5;
        t.destruction_probability = 0.25;
        t.destruction_probability_upper = 0.5;
        t.node = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        t.kappa_probe = f64::NAN;
        t.kappa_2 = f64::NAN;
        t.kappa_3 = f64::NAN;
        let mut t2 = t;
        t2.kind = sys::EMPYREAN_ESCALATION_TRIGGER_ENGINE_CERTIFICATION as i32;
        t2.climb = sys::EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED as i32;
        t2.destruction_probability = f64::NAN;
        t2.destruction_probability_upper = f64::NAN;
        t2.climb_component = sys::EMPYREAN_COUNT_NOT_APPLICABLE;
        let (p, n) = leak(vec![t, t2]);
        r.triggers = p;
        r.num_triggers = n;
        let (p, n) = leak(vec![
            sys::EmpyreanPlanBranchGain {
                through: sys::EMPYREAN_COUNT_NOT_APPLICABLE,
                weight: 0.25,
                gain_nats: 0.0,
            },
            sys::EmpyreanPlanBranchGain {
                through: 1,
                weight: 0.75,
                gain_nats: -1.5,
            },
        ]);
        r.branch_gains = p;
        r.num_branch_gains = n;
        r.detection_bound_nats = 0.5623;
        r.resolved_report_method = sys::EMPYREAN_COVARIANCE_KIND_MONTE_CARLO as u8;

        let fields = PlanDestructionFields::from_ffi(&r).unwrap();
        let s = fields.survival.expect("a survival statement");
        assert_eq!(
            (s.destruction_probability, s.destruction_probability_upper),
            (0.25, 0.5)
        );
        assert!(s.conditioned);
        assert_eq!(
            s.census,
            Some(SurvivalCensus {
                drawn: 100,
                destroyed: 25,
                survived: 75
            })
        );
        assert_eq!(s.encounters[0].leg, PlanLeg::Backward);
        assert_eq!(s.encounters[0].rung, CovarianceKind::SigmaPoint);
        assert_eq!(s.encounters[0].body, Origin::EARTH);
        assert_eq!(s.encounters[0].destruction_probability_upper, 0.5);
        assert_eq!(s.encounters[0].onset_epoch.mjd_tdb().unwrap(), 60009.5);
        let w = fields.conditioned_through.expect("a window");
        assert_eq!(w.forward.unwrap().mjd_tdb().unwrap(), 60020.0);
        assert!(w.backward.is_none());
        assert_eq!(fields.posterior_support_census.unwrap().drawn, 90);
        assert!(matches!(
            fields.escalation_triggers[0],
            EscalationTrigger::DestructionProbability {
                destruction_probability: 0.25,
                destruction_probability_upper: 0.5,
                ..
            }
        ));
        match &fields.escalation_triggers[1] {
            EscalationTrigger::EngineCertification(
                AutoClimbTrigger::DestructionProbabilityNotMeasured { body, .. },
            ) => assert_eq!(*body, Origin::EARTH),
            other => panic!("expected a not-measured certification, got {other:?}"),
        }
        assert_eq!(fields.branch_gains[0].through, None);
        assert_eq!(fields.branch_gains[1].through, Some(1));
        assert_eq!(fields.branch_gains[1].gain_nats, -1.5);
        assert_eq!(
            fields.detection_information,
            DetectionInformation::NotModelled { bound_nats: 0.5623 }
        );
        assert_eq!(fields.resolved_report_method, CovarianceKind::MonteCarlo);
    }

    #[test]
    fn a_products_warning_decodes_the_onset_the_estimate_and_the_bound() {
        let mut w = sys::EmpyreanPlanningWarning::default();
        w.code = sys::EMPYREAN_PLANNING_WARNING_PRODUCTS_PAST_POSSIBLE_DESTRUCTION as i32;
        w.body = 399;
        w.rung = sys::EMPYREAN_COVARIANCE_KIND_SIGMA_POINT as i32;
        w.epoch_mjd_tdb = 60010.5;
        w.onset_epoch_mjd_tdb = 60011.25;
        w.destruction_probability = 0.125;
        w.destruction_probability_upper = 0.5;
        match PlanningWarning::from_ffi(&w).unwrap() {
            PlanningWarning::ProductsPastPossibleDestruction {
                encounter_epoch,
                onset_epoch,
                destruction_probability,
                destruction_probability_upper,
                rung,
                ..
            } => {
                assert_eq!(encounter_epoch.mjd_tdb().unwrap(), 60010.5);
                assert_eq!(onset_epoch.mjd_tdb().unwrap(), 60011.25);
                assert_eq!(
                    (destruction_probability, destruction_probability_upper),
                    (0.125, 0.5)
                );
                assert_eq!(rung, CovarianceKind::SigmaPoint);
            }
            other => panic!("expected products-past-destruction-probability, got {other:?}"),
        }
        w.code =
            sys::EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED as i32;
        w.destruction_probability = f64::NAN;
        w.destruction_probability_upper = f64::NAN;
        assert!(matches!(
            PlanningWarning::from_ffi(&w).unwrap(),
            PlanningWarning::ProductsDestructionProbabilityNotMeasured { .. }
        ));
    }

    #[test]
    fn an_unknown_code_is_refused_not_relabelled() {
        let mut r = clean();
        let mut t = sys::EmpyreanEscalationTrigger::default();
        t.kind = 99;
        let (p, n) = leak(vec![t]);
        r.triggers = p;
        r.num_triggers = n;
        assert!(PlanDestructionFields::from_ffi(&r).is_err());

        let mut r = clean();
        r.has_survival = 1;
        let (p, n) = leak(vec![sys::EmpyreanPlanPossibleDestruction {
            body: 399,
            leg: 7,
            rung: 0,
            encounter_epoch_mjd_tdb: 0.0,
            onset_epoch_mjd_tdb: 0.0,
            destruction_probability: 0.0,
            destruction_probability_upper: 0.0,
        }]);
        r.survival_encounters = p;
        r.num_survival_encounters = n;
        assert!(PlanDestructionFields::from_ffi(&r).is_err());

        // A census flagged present with a count not applicable is a contract
        // violation, never a zero.
        let mut r = clean();
        r.support_census.present = 1;
        assert!(PlanDestructionFields::from_ffi(&r).is_err());
    }

    #[test]
    fn a_planning_warning_that_was_not_measured_carries_no_probability() {
        let mut w = sys::EmpyreanPlanningWarning::default();
        w.code =
            sys::EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED as i32;
        w.body = 399;
        w.rung = sys::EMPYREAN_COVARIANCE_KIND_SIGMA_POINT as i32;
        w.epoch_mjd_tdb = 60010.0;
        w.destruction_probability = f64::NAN;
        w.destruction_probability_upper = f64::NAN;
        let (p, n) = leak(vec![sys::EmpyreanPlanProduct {
            kind: sys::EMPYREAN_PLAN_PRODUCT_CANDIDATE as u8,
            candidate_index: 2,
        }]);
        w.products = p;
        w.num_products = n;
        match PlanningWarning::from_ffi(&w).unwrap() {
            PlanningWarning::ProductsDestructionProbabilityNotMeasured {
                body,
                rung,
                products,
                ..
            } => {
                assert_eq!(body, Origin::EARTH);
                assert_eq!(rung, CovarianceKind::SigmaPoint);
                assert_eq!(products, vec![PlanProduct::Candidate(2)]);
            }
            other => panic!("expected ProductsDestructionProbabilityNotMeasured, got {other:?}"),
        }
        w.code = 77;
        assert!(PlanningWarning::from_ffi(&w).is_err());
    }
}
