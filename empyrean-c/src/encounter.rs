//! Close-approach records as the C ABI states them: the plane an encounter
//! delivers, the reasons it withholds one, and the nominal-encounter event.
//!
//! The engine publishes one record per close approach of an orbit: the
//! assessed record of an orbit that declares a covariance, the nominal record
//! of one that declares none. Both are read by one rule, so a plane is the
//! nominal plane with, where the orbit has one, its uncertainty; where the
//! uncertainty is absent the engine names why, and that reason crosses here as
//! a code ([`EMPYREAN_PLANE_REFUSAL_NONE`] when there is none) and the
//! engine's own text. Every match below is exhaustive over the engine's
//! enum: a variant a newer engine adds fails to compile here until it has a
//! code, and is never read as a code that already exists.

use empyrean_core::impact::{
    DeliveredPlaneRefusal, DiscRefusal, ImpactRegion, NominalEncounterData,
    TargetPlaneEvaluationPoint,
};

/// A plane's uncertainty is delivered: no refusal.
pub const EMPYREAN_PLANE_REFUSAL_NONE: i32 = 0;
/// `DeliveredPlaneRefusal::PlaneUnavailable`: the record formed no target
/// plane; `plane_disc_refusal` names the disc refusal.
pub const EMPYREAN_PLANE_REFUSAL_PLANE_UNAVAILABLE: i32 = 1;
/// `DeliveredPlaneRefusal::NominalThroughBodyCentre`.
pub const EMPYREAN_PLANE_REFUSAL_NOMINAL_THROUGH_BODY_CENTRE: i32 = 2;
/// `DeliveredPlaneRefusal::LinearUnformed`.
pub const EMPYREAN_PLANE_REFUSAL_LINEAR_UNFORMED: i32 = 3;
/// `DeliveredPlaneRefusal::SecondOrderRefused`; `plane_disc_refusal` names it.
pub const EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_REFUSED: i32 = 4;
/// `DeliveredPlaneRefusal::SecondOrderUnformed`.
pub const EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_UNFORMED: i32 = 5;
/// `DeliveredPlaneRefusal::RungNotRun`.
pub const EMPYREAN_PLANE_REFUSAL_RUNG_NOT_RUN: i32 = 6;
/// `DeliveredPlaneRefusal::Mixture`: the mixture's plane or split was withheld
/// (the engine's reason is in `plane_refusal_message`).
pub const EMPYREAN_PLANE_REFUSAL_MIXTURE: i32 = 7;
/// `DeliveredPlaneRefusal::SigmaPoint`.
pub const EMPYREAN_PLANE_REFUSAL_SIGMA_POINT: i32 = 8;
/// `DeliveredPlaneRefusal::MonteCarlo`.
pub const EMPYREAN_PLANE_REFUSAL_MONTE_CARLO: i32 = 9;
/// `DeliveredPlaneRefusal::BodyNotInTable`.
pub const EMPYREAN_PLANE_REFUSAL_BODY_NOT_IN_TABLE: i32 = 10;
/// `DeliveredPlaneRefusal::NominalPlane`; `plane_disc_refusal` names it.
pub const EMPYREAN_PLANE_REFUSAL_NOMINAL_PLANE: i32 = 11;
/// `DeliveredPlaneRefusal::DiscRadiusUnavailable`.
pub const EMPYREAN_PLANE_REFUSAL_DISC_RADIUS_UNAVAILABLE: i32 = 12;
/// `DeliveredPlaneRefusal::NoCovarianceDeclared`: the orbit declares no
/// covariance, so the plane is the nominal plane alone.
pub const EMPYREAN_PLANE_REFUSAL_NO_COVARIANCE_DECLARED: i32 = 13;

/// Not applicable: the refusal names no disc refusal.
pub const EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE: i32 = -1;
/// `DiscRefusal::NearParabolicEncounter`.
pub const EMPYREAN_DISC_REFUSAL_NEAR_PARABOLIC_ENCOUNTER: i32 = 0;
/// `DiscRefusal::SphereOfInfluenceUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_SPHERE_OF_INFLUENCE_UNAVAILABLE: i32 = 1;
/// `DiscRefusal::BodyRadiusUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_BODY_RADIUS_UNAVAILABLE: i32 = 2;
/// `DiscRefusal::InvalidRadiusOverride`.
pub const EMPYREAN_DISC_REFUSAL_INVALID_RADIUS_OVERRIDE: i32 = 3;
/// `DiscRefusal::CrossingCurvatureUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_CROSSING_CURVATURE_UNAVAILABLE: i32 = 4;
/// `DiscRefusal::EvaluationEventAccelerationUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_ACCELERATION_UNAVAILABLE: i32 = 5;
/// `DiscRefusal::EvaluationEventJerkUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_JERK_UNAVAILABLE: i32 = 6;
/// `DiscRefusal::EventVarianceNotPositive`.
pub const EMPYREAN_DISC_REFUSAL_EVENT_VARIANCE_NOT_POSITIVE: i32 = 7;
/// `DiscRefusal::EvaluationStateOffEvent`.
pub const EMPYREAN_DISC_REFUSAL_EVALUATION_STATE_OFF_EVENT: i32 = 8;
/// `DiscRefusal::SolvedWidthUnsupported`.
pub const EMPYREAN_DISC_REFUSAL_SOLVED_WIDTH_UNSUPPORTED: i32 = 9;
/// `DiscRefusal::OpposedPlaneNormals`.
pub const EMPYREAN_DISC_REFUSAL_OPPOSED_PLANE_NORMALS: i32 = 10;
/// `DiscRefusal::DegenerateMissGeometry`.
pub const EMPYREAN_DISC_REFUSAL_DEGENERATE_MISS_GEOMETRY: i32 = 11;
/// `DiscRefusal::DegenerateTargetPlaneCovariance`.
pub const EMPYREAN_DISC_REFUSAL_DEGENERATE_TARGET_PLANE_COVARIANCE: i32 = 12;
/// `DiscRefusal::NonFiniteTargetPlaneStatistics`.
pub const EMPYREAN_DISC_REFUSAL_NON_FINITE_TARGET_PLANE_STATISTICS: i32 = 13;
/// `DiscRefusal::SecondOrderBracketTooWide`.
pub const EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_TOO_WIDE: i32 = 14;
/// `DiscRefusal::BPlaneReferenceUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_BPLANE_REFERENCE_UNAVAILABLE: i32 = 15;
/// `DiscRefusal::SecondOrderBracketUnavailable`.
pub const EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_UNAVAILABLE: i32 = 16;
/// `DiscRefusal::QuadratureNotConverged`.
pub const EMPYREAN_DISC_REFUSAL_QUADRATURE_NOT_CONVERGED: i32 = 17;
/// `DiscRefusal::OutsideRigorousBounds`.
pub const EMPYREAN_DISC_REFUSAL_OUTSIDE_RIGOROUS_BOUNDS: i32 = 18;
/// `DiscRefusal::PlaneFrameUnsupported`: the target plane was asked for in a
/// frame whose pole the engine does not hold fixed (only ICRF and
/// EclipticJ2000 are served).
pub const EMPYREAN_DISC_REFUSAL_PLANE_FRAME_UNSUPPORTED: i32 = 19;

/// `EmpyreanEvent::plane_region`: the asymptotic b-plane.
pub const EMPYREAN_PLANE_REGION_BPLANE_DISC: i32 = 0;
/// `EmpyreanEvent::plane_region`: the periapsis plane of a bound approach.
pub const EMPYREAN_PLANE_REGION_PERIAPSIS_PLANE_DISC: i32 = 1;
/// `EmpyreanEvent::plane_region`: the nominal passes through the body centre.
pub const EMPYREAN_PLANE_REGION_CERTAIN_IMPACT: i32 = 2;
/// `EmpyreanEvent::plane_region`: a sampled periapsis.
pub const EMPYREAN_PLANE_REGION_SAMPLED_PERIAPSIS: i32 = 3;
/// `EmpyreanEvent::plane_region`: no plane was formed;
/// `plane_disc_refusal` names why.
pub const EMPYREAN_PLANE_REGION_UNRESOLVED: i32 = 4;

/// `EmpyreanEvent::plane_state_point`: the state is the periapsis.
pub const EMPYREAN_PLANE_STATE_PERIAPSIS: i32 = 0;
/// `EmpyreanEvent::plane_state_point`: the state is the inbound crossing of
/// the body's b-plane reference radius.
pub const EMPYREAN_PLANE_STATE_INBOUND_REFERENCE_CROSSING: i32 = 1;

/// The code of one disc refusal. Exhaustive.
pub(crate) fn disc_refusal_code(r: &DiscRefusal) -> i32 {
    match r {
        DiscRefusal::NearParabolicEncounter { .. } => {
            EMPYREAN_DISC_REFUSAL_NEAR_PARABOLIC_ENCOUNTER
        }
        DiscRefusal::SphereOfInfluenceUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_SPHERE_OF_INFLUENCE_UNAVAILABLE
        }
        DiscRefusal::BodyRadiusUnavailable { .. } => EMPYREAN_DISC_REFUSAL_BODY_RADIUS_UNAVAILABLE,
        DiscRefusal::InvalidRadiusOverride { .. } => EMPYREAN_DISC_REFUSAL_INVALID_RADIUS_OVERRIDE,
        DiscRefusal::CrossingCurvatureUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_CROSSING_CURVATURE_UNAVAILABLE
        }
        DiscRefusal::EvaluationEventAccelerationUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_ACCELERATION_UNAVAILABLE
        }
        DiscRefusal::EvaluationEventJerkUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_JERK_UNAVAILABLE
        }
        DiscRefusal::EventVarianceNotPositive { .. } => {
            EMPYREAN_DISC_REFUSAL_EVENT_VARIANCE_NOT_POSITIVE
        }
        DiscRefusal::EvaluationStateOffEvent { .. } => {
            EMPYREAN_DISC_REFUSAL_EVALUATION_STATE_OFF_EVENT
        }
        DiscRefusal::SolvedWidthUnsupported { .. } => {
            EMPYREAN_DISC_REFUSAL_SOLVED_WIDTH_UNSUPPORTED
        }
        DiscRefusal::OpposedPlaneNormals { .. } => EMPYREAN_DISC_REFUSAL_OPPOSED_PLANE_NORMALS,
        DiscRefusal::DegenerateMissGeometry => EMPYREAN_DISC_REFUSAL_DEGENERATE_MISS_GEOMETRY,
        DiscRefusal::DegenerateTargetPlaneCovariance { .. } => {
            EMPYREAN_DISC_REFUSAL_DEGENERATE_TARGET_PLANE_COVARIANCE
        }
        DiscRefusal::NonFiniteTargetPlaneStatistics => {
            EMPYREAN_DISC_REFUSAL_NON_FINITE_TARGET_PLANE_STATISTICS
        }
        DiscRefusal::SecondOrderBracketTooWide { .. } => {
            EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_TOO_WIDE
        }
        DiscRefusal::BPlaneReferenceUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_BPLANE_REFERENCE_UNAVAILABLE
        }
        DiscRefusal::SecondOrderBracketUnavailable { .. } => {
            EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_UNAVAILABLE
        }
        DiscRefusal::QuadratureNotConverged { .. } => {
            EMPYREAN_DISC_REFUSAL_QUADRATURE_NOT_CONVERGED
        }
        DiscRefusal::OutsideRigorousBounds { .. } => EMPYREAN_DISC_REFUSAL_OUTSIDE_RIGOROUS_BOUNDS,
        DiscRefusal::PlaneFrameUnsupported { .. } => EMPYREAN_DISC_REFUSAL_PLANE_FRAME_UNSUPPORTED,
    }
}

/// The code of a delivered plane's refusal and the disc refusal it nests
/// (`EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE` when it nests none). Exhaustive.
pub(crate) fn plane_refusal_codes(r: &DeliveredPlaneRefusal) -> (i32, i32) {
    let na = EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE;
    match r {
        DeliveredPlaneRefusal::PlaneUnavailable(d) => (
            EMPYREAN_PLANE_REFUSAL_PLANE_UNAVAILABLE,
            disc_refusal_code(d),
        ),
        DeliveredPlaneRefusal::NominalThroughBodyCentre => {
            (EMPYREAN_PLANE_REFUSAL_NOMINAL_THROUGH_BODY_CENTRE, na)
        }
        DeliveredPlaneRefusal::LinearUnformed => (EMPYREAN_PLANE_REFUSAL_LINEAR_UNFORMED, na),
        DeliveredPlaneRefusal::SecondOrderRefused(d) => (
            EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_REFUSED,
            disc_refusal_code(d),
        ),
        DeliveredPlaneRefusal::SecondOrderUnformed => {
            (EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_UNFORMED, na)
        }
        DeliveredPlaneRefusal::RungNotRun { .. } => (EMPYREAN_PLANE_REFUSAL_RUNG_NOT_RUN, na),
        DeliveredPlaneRefusal::Mixture(_) => (EMPYREAN_PLANE_REFUSAL_MIXTURE, na),
        DeliveredPlaneRefusal::SigmaPoint(_) => (EMPYREAN_PLANE_REFUSAL_SIGMA_POINT, na),
        DeliveredPlaneRefusal::MonteCarlo(_) => (EMPYREAN_PLANE_REFUSAL_MONTE_CARLO, na),
        DeliveredPlaneRefusal::BodyNotInTable { .. } => {
            (EMPYREAN_PLANE_REFUSAL_BODY_NOT_IN_TABLE, na)
        }
        DeliveredPlaneRefusal::NominalPlane(d) => {
            (EMPYREAN_PLANE_REFUSAL_NOMINAL_PLANE, disc_refusal_code(d))
        }
        DeliveredPlaneRefusal::DiscRadiusUnavailable => {
            (EMPYREAN_PLANE_REFUSAL_DISC_RADIUS_UNAVAILABLE, na)
        }
        DeliveredPlaneRefusal::NoCovarianceDeclared => {
            (EMPYREAN_PLANE_REFUSAL_NO_COVARIANCE_DECLARED, na)
        }
    }
}

/// The nominal-encounter fields of an event row, every one at its
/// not-applicable sentinel until [`nominal_fields`] fills it.
#[derive(Clone, Debug)]
pub(crate) struct NominalFields {
    pub periapsis_below_surface: i32,
    pub plane_region: i32,
    pub plane_disc_refusal: i32,
    pub plane_center_1_km: f64,
    pub plane_center_2_km: f64,
    pub plane_radius_km: f64,
    pub plane_axis_1: [f64; 3],
    pub plane_axis_2: [f64; 3],
    pub plane_state_point: i32,
    pub plane_state_crossing_radius_au: f64,
    pub plane_state_epoch_mjd_tdb: f64,
    pub plane_state_position_au: [f64; 3],
    pub plane_state_velocity_au_day: [f64; 3],
    /// The engine's text of the disc refusal when the region is unresolved.
    pub refusal_text: Option<String>,
}

impl NominalFields {
    /// Every field not applicable: what a row of any other event carries.
    pub(crate) fn absent() -> Self {
        Self {
            periapsis_below_surface: -1,
            plane_region: -1,
            plane_disc_refusal: EMPYREAN_DISC_REFUSAL_NOT_APPLICABLE,
            plane_center_1_km: f64::NAN,
            plane_center_2_km: f64::NAN,
            plane_radius_km: f64::NAN,
            plane_axis_1: [f64::NAN; 3],
            plane_axis_2: [f64::NAN; 3],
            plane_state_point: -1,
            plane_state_crossing_radius_au: f64::NAN,
            plane_state_epoch_mjd_tdb: f64::NAN,
            plane_state_position_au: [f64::NAN; 3],
            plane_state_velocity_au_day: [f64::NAN; 3],
            refusal_text: None,
        }
    }
}

/// The fields of a nominal-encounter record. A part the engine did not form
/// stays at its sentinel (NaN, `-1`), never zero.
pub(crate) fn nominal_fields(d: &NominalEncounterData) -> NominalFields {
    let mut f = NominalFields::absent();
    f.periapsis_below_surface = i32::from(d.periapsis_below_surface);
    match &d.impact_region {
        ImpactRegion::BPlaneDisc => f.plane_region = EMPYREAN_PLANE_REGION_BPLANE_DISC,
        ImpactRegion::PeriapsisPlaneDisc => {
            f.plane_region = EMPYREAN_PLANE_REGION_PERIAPSIS_PLANE_DISC;
        }
        ImpactRegion::CertainImpact => f.plane_region = EMPYREAN_PLANE_REGION_CERTAIN_IMPACT,
        ImpactRegion::SampledPeriapsis => f.plane_region = EMPYREAN_PLANE_REGION_SAMPLED_PERIAPSIS,
        ImpactRegion::Unresolved(r) => {
            f.plane_region = EMPYREAN_PLANE_REGION_UNRESOLVED;
            f.plane_disc_refusal = disc_refusal_code(r);
            f.refusal_text = Some(r.to_string());
        }
    }
    if let Some([a, b]) = d.target_plane_center_km {
        f.plane_center_1_km = a;
        f.plane_center_2_km = b;
    }
    if let Some(r) = d.target_plane_radius_km {
        f.plane_radius_km = r;
    }
    if let Some(basis) = &d.target_plane_basis {
        f.plane_axis_1 = basis.axis_1;
        f.plane_axis_2 = basis.axis_2;
    }
    if let Some(s) = &d.target_plane_state {
        f.plane_state_epoch_mjd_tdb = s.epoch.mjd_tdb();
        f.plane_state_position_au = s.relative_position_au;
        f.plane_state_velocity_au_day = s.relative_velocity_au_day;
        match s.point {
            TargetPlaneEvaluationPoint::Periapsis => {
                f.plane_state_point = EMPYREAN_PLANE_STATE_PERIAPSIS;
            }
            TargetPlaneEvaluationPoint::InboundReferenceCrossing { radius_au } => {
                f.plane_state_point = EMPYREAN_PLANE_STATE_INBOUND_REFERENCE_CROSSING;
                f.plane_state_crossing_radius_au = radius_au;
            }
        }
    }
    f
}
