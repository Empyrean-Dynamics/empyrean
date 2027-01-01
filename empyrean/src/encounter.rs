//! Close-approach records as the wrapper states them: why a plane carries no
//! uncertainty, how a nominal encounter's plane was formed, and why a state
//! row carries no covariance.
//!
//! Every value here reads a C code of the encounter family: a code this
//! release has no name for is an error naming it, never a known value.

use crate::coordinate::Origin;
use crate::error::{Error, Result};
use crate::warnings::coded_enum;

coded_enum! {
    /// Why a delivered plane carries no uncertainty (the engine's
    /// `DeliveredPlaneRefusal`).
    PlaneRefusalKind, "plane refusal" {
        /// The record formed no target plane.
        PlaneUnavailable = EMPYREAN_PLANE_REFUSAL_PLANE_UNAVAILABLE => "plane_unavailable",
        /// The nominal passes through the body centre.
        NominalThroughBodyCentre = EMPYREAN_PLANE_REFUSAL_NOMINAL_THROUGH_BODY_CENTRE => "nominal_through_body_centre",
        /// The linear target-plane covariance is degenerate.
        LinearUnformed = EMPYREAN_PLANE_REFUSAL_LINEAR_UNFORMED => "linear_unformed",
        /// The second-order rung refused.
        SecondOrderRefused = EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_REFUSED => "second_order_refused",
        /// The second-order target-plane covariance is degenerate.
        SecondOrderUnformed = EMPYREAN_PLANE_REFUSAL_SECOND_ORDER_UNFORMED => "second_order_unformed",
        /// The record carries no rung for the method.
        RungNotRun = EMPYREAN_PLANE_REFUSAL_RUNG_NOT_RUN => "rung_not_run",
        /// The mixture's plane or split was withheld.
        Mixture = EMPYREAN_PLANE_REFUSAL_MIXTURE => "mixture",
        /// The sigma-point moment was withheld.
        SigmaPoint = EMPYREAN_PLANE_REFUSAL_SIGMA_POINT => "sigma_point",
        /// The Monte Carlo plane was withheld.
        MonteCarlo = EMPYREAN_PLANE_REFUSAL_MONTE_CARLO => "monte_carlo",
        /// The body is not in the engine's body table.
        BodyNotInTable = EMPYREAN_PLANE_REFUSAL_BODY_NOT_IN_TABLE => "body_not_in_table",
        /// The record's nominal plane refused.
        NominalPlane = EMPYREAN_PLANE_REFUSAL_NOMINAL_PLANE => "nominal_plane",
        /// The record carries no disc radius for its plane.
        DiscRadiusUnavailable = EMPYREAN_PLANE_REFUSAL_DISC_RADIUS_UNAVAILABLE => "disc_radius_unavailable",
        /// The orbit declares no covariance, so the plane is the nominal plane alone.
        NoCovarianceDeclared = EMPYREAN_PLANE_REFUSAL_NO_COVARIANCE_DECLARED => "no_covariance_declared",
    }
}

coded_enum! {
    /// Why a target plane could not be formed (the engine's `DiscRefusal`).
    DiscRefusalKind, "disc refusal" {
        /// The engine's `NearParabolicEncounter` disc refusal.
        NearParabolicEncounter = EMPYREAN_DISC_REFUSAL_NEAR_PARABOLIC_ENCOUNTER => "near_parabolic_encounter",
        /// The engine's `SphereOfInfluenceUnavailable` disc refusal.
        SphereOfInfluenceUnavailable = EMPYREAN_DISC_REFUSAL_SPHERE_OF_INFLUENCE_UNAVAILABLE => "sphere_of_influence_unavailable",
        /// The engine's `BodyRadiusUnavailable` disc refusal.
        BodyRadiusUnavailable = EMPYREAN_DISC_REFUSAL_BODY_RADIUS_UNAVAILABLE => "body_radius_unavailable",
        /// The engine's `InvalidRadiusOverride` disc refusal.
        InvalidRadiusOverride = EMPYREAN_DISC_REFUSAL_INVALID_RADIUS_OVERRIDE => "invalid_radius_override",
        /// The engine's `CrossingCurvatureUnavailable` disc refusal.
        CrossingCurvatureUnavailable = EMPYREAN_DISC_REFUSAL_CROSSING_CURVATURE_UNAVAILABLE => "crossing_curvature_unavailable",
        /// The engine's `EvaluationEventAccelerationUnavailable` disc refusal.
        EvaluationEventAccelerationUnavailable = EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_ACCELERATION_UNAVAILABLE => "evaluation_event_acceleration_unavailable",
        /// The engine's `EvaluationEventJerkUnavailable` disc refusal.
        EvaluationEventJerkUnavailable = EMPYREAN_DISC_REFUSAL_EVALUATION_EVENT_JERK_UNAVAILABLE => "evaluation_event_jerk_unavailable",
        /// The engine's `EventVarianceNotPositive` disc refusal.
        EventVarianceNotPositive = EMPYREAN_DISC_REFUSAL_EVENT_VARIANCE_NOT_POSITIVE => "event_variance_not_positive",
        /// The engine's `EvaluationStateOffEvent` disc refusal.
        EvaluationStateOffEvent = EMPYREAN_DISC_REFUSAL_EVALUATION_STATE_OFF_EVENT => "evaluation_state_off_event",
        /// The engine's `SolvedWidthUnsupported` disc refusal.
        SolvedWidthUnsupported = EMPYREAN_DISC_REFUSAL_SOLVED_WIDTH_UNSUPPORTED => "solved_width_unsupported",
        /// The engine's `OpposedPlaneNormals` disc refusal.
        OpposedPlaneNormals = EMPYREAN_DISC_REFUSAL_OPPOSED_PLANE_NORMALS => "opposed_plane_normals",
        /// The engine's `DegenerateMissGeometry` disc refusal.
        DegenerateMissGeometry = EMPYREAN_DISC_REFUSAL_DEGENERATE_MISS_GEOMETRY => "degenerate_miss_geometry",
        /// The engine's `DegenerateTargetPlaneCovariance` disc refusal.
        DegenerateTargetPlaneCovariance = EMPYREAN_DISC_REFUSAL_DEGENERATE_TARGET_PLANE_COVARIANCE => "degenerate_target_plane_covariance",
        /// The engine's `NonFiniteTargetPlaneStatistics` disc refusal.
        NonFiniteTargetPlaneStatistics = EMPYREAN_DISC_REFUSAL_NON_FINITE_TARGET_PLANE_STATISTICS => "non_finite_target_plane_statistics",
        /// The engine's `SecondOrderBracketTooWide` disc refusal.
        SecondOrderBracketTooWide = EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_TOO_WIDE => "second_order_bracket_too_wide",
        /// The engine's `BplaneReferenceUnavailable` disc refusal.
        BplaneReferenceUnavailable = EMPYREAN_DISC_REFUSAL_BPLANE_REFERENCE_UNAVAILABLE => "bplane_reference_unavailable",
        /// The engine's `SecondOrderBracketUnavailable` disc refusal.
        SecondOrderBracketUnavailable = EMPYREAN_DISC_REFUSAL_SECOND_ORDER_BRACKET_UNAVAILABLE => "second_order_bracket_unavailable",
        /// The engine's `QuadratureNotConverged` disc refusal.
        QuadratureNotConverged = EMPYREAN_DISC_REFUSAL_QUADRATURE_NOT_CONVERGED => "quadrature_not_converged",
        /// The engine's `OutsideRigorousBounds` disc refusal.
        OutsideRigorousBounds = EMPYREAN_DISC_REFUSAL_OUTSIDE_RIGOROUS_BOUNDS => "outside_rigorous_bounds",
        /// The engine's `PlaneFrameUnsupported` disc refusal.
        PlaneFrameUnsupported = EMPYREAN_DISC_REFUSAL_PLANE_FRAME_UNSUPPORTED => "plane_frame_unsupported",
    }
}

/// Why a plane carries no uncertainty: the refusal's kind, the disc refusal it
/// nests where it nests one, and the engine's own text.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneRefusal {
    /// The refusal's kind.
    pub kind: PlaneRefusalKind,
    /// The disc refusal a plane-unavailable, second-order-refused or
    /// nominal-plane refusal names.
    pub disc: Option<DiscRefusalKind>,
    /// The engine's text, carrying the numbers the kind does not.
    pub message: String,
}

impl DiscRefusalKind {
    /// Decode the C code; `-1` is "not applicable" and decodes to `None`.
    pub fn from_wire(code: i32) -> Result<Option<Self>> {
        if code == -1 {
            Ok(None)
        } else {
            Self::from_code(code).map(Some)
        }
    }
}

impl PlaneRefusal {
    /// Read the C fields: code 0 is no refusal; the disc code is `-1` where
    /// the refusal nests none.
    pub(crate) fn from_ffi(
        code: i32,
        disc: i32,
        message: *const std::ffi::c_char,
    ) -> Result<Option<Self>> {
        if code == 0 {
            if disc != -1 || !message.is_null() {
                return Err(Error::invalid_input(
                    "C ABI returned a plane refusal field with no refusal code",
                ));
            }
            return Ok(None);
        }
        let kind = PlaneRefusalKind::from_code(code)?;
        let disc = if disc == -1 {
            None
        } else {
            Some(DiscRefusalKind::from_code(disc)?)
        };
        let message = if message.is_null() {
            return Err(Error::invalid_input(
                "C ABI returned a plane refusal without its message",
            ));
        } else {
            unsafe { std::ffi::CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Some(Self {
            kind,
            disc,
            message,
        }))
    }
}

/// Which plane a nominal encounter's record formed (the engine's
/// `ImpactRegion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlaneRegion {
    /// The asymptotic b-plane.
    BPlaneDisc,
    /// The periapsis plane of a bound approach.
    PeriapsisPlaneDisc,
    /// The nominal passes through the body centre.
    CertainImpact,
    /// A sampled periapsis.
    SampledPeriapsis,
    /// No plane was formed; [`Event::plane_disc_refusal`](crate::Event::plane_disc_refusal)
    /// names why.
    Unresolved,
}

impl PlaneRegion {
    /// Decode the C code; `-1` is "not applicable" and decodes to `None`.
    pub fn from_code(code: i32) -> Result<Option<Self>> {
        Ok(Some(match code {
            -1 => return Ok(None),
            c if c == empyrean_sys::EMPYREAN_PLANE_REGION_BPLANE_DISC as i32 => Self::BPlaneDisc,
            c if c == empyrean_sys::EMPYREAN_PLANE_REGION_PERIAPSIS_PLANE_DISC as i32 => {
                Self::PeriapsisPlaneDisc
            }
            c if c == empyrean_sys::EMPYREAN_PLANE_REGION_CERTAIN_IMPACT as i32 => {
                Self::CertainImpact
            }
            c if c == empyrean_sys::EMPYREAN_PLANE_REGION_SAMPLED_PERIAPSIS as i32 => {
                Self::SampledPeriapsis
            }
            c if c == empyrean_sys::EMPYREAN_PLANE_REGION_UNRESOLVED as i32 => Self::Unresolved,
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown plane region code: {other}"
                )));
            }
        }))
    }

    /// The region's C code.
    pub const fn code(self) -> i32 {
        match self {
            Self::BPlaneDisc => empyrean_sys::EMPYREAN_PLANE_REGION_BPLANE_DISC as i32,
            Self::PeriapsisPlaneDisc => {
                empyrean_sys::EMPYREAN_PLANE_REGION_PERIAPSIS_PLANE_DISC as i32
            }
            Self::CertainImpact => empyrean_sys::EMPYREAN_PLANE_REGION_CERTAIN_IMPACT as i32,
            Self::SampledPeriapsis => empyrean_sys::EMPYREAN_PLANE_REGION_SAMPLED_PERIAPSIS as i32,
            Self::Unresolved => empyrean_sys::EMPYREAN_PLANE_REGION_UNRESOLVED as i32,
        }
    }

    /// The region's stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BPlaneDisc => "b_plane_disc",
            Self::PeriapsisPlaneDisc => "periapsis_plane_disc",
            Self::CertainImpact => "certain_impact",
            Self::SampledPeriapsis => "sampled_periapsis",
            Self::Unresolved => "unresolved",
        }
    }
}

/// The state a nominal encounter's plane is read at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlaneStatePoint {
    /// The periapsis.
    Periapsis,
    /// The inbound crossing of the body's b-plane reference radius.
    InboundReferenceCrossing,
}

impl PlaneStatePoint {
    /// Decode the C code; `-1` is "not applicable" and decodes to `None`.
    pub fn from_code(code: i32) -> Result<Option<Self>> {
        Ok(Some(match code {
            -1 => return Ok(None),
            c if c == empyrean_sys::EMPYREAN_PLANE_STATE_PERIAPSIS as i32 => Self::Periapsis,
            c if c == empyrean_sys::EMPYREAN_PLANE_STATE_INBOUND_REFERENCE_CROSSING as i32 => {
                Self::InboundReferenceCrossing
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown plane state point code: {other}"
                )));
            }
        }))
    }

    /// The point's C code.
    pub const fn code(self) -> i32 {
        match self {
            Self::Periapsis => empyrean_sys::EMPYREAN_PLANE_STATE_PERIAPSIS as i32,
            Self::InboundReferenceCrossing => {
                empyrean_sys::EMPYREAN_PLANE_STATE_INBOUND_REFERENCE_CROSSING as i32
            }
        }
    }

    /// The point's stable snake_case name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Periapsis => "periapsis",
            Self::InboundReferenceCrossing => "inbound_reference_crossing",
        }
    }
}

/// Why a state row carries no covariance although the engine delivered the
/// row: the engine refused the covariance there. The row's state is
/// delivered where the engine delivers one; nothing stands in for the
/// covariance.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RowRefusal {
    /// The row lies past the nominal's own surface impact: the object is on
    /// the struck body's surface and no covariance describes it.
    PastNominalImpact {
        /// The nominal's impact epoch (TDB).
        impact_epoch: crate::Epoch,
        /// The body struck.
        body: Origin,
    },
    /// The row lies before the nominal's own backward-leg surface egress.
    BeforeNominalEgress {
        /// The nominal's egress epoch (TDB).
        egress_epoch: crate::Epoch,
        /// The body left.
        body: Origin,
    },
    /// The row lies past a mixture split one of whose captured components
    /// struck the body: the mixture cannot represent the probability it
    /// carried.
    PastStruckComponent {
        /// The epoch of the split whose component struck (TDB).
        split_epoch: crate::Epoch,
        /// The body struck.
        body: Origin,
        /// The struck component's position in the split.
        component: usize,
        /// The struck component's periapsis altitude above the solid surface
        /// (km, negative below it).
        periapsis_altitude_km: f64,
    },
    /// `Auto` found that the row's covariance could not be trusted and could
    /// fly no Monte Carlo run to replace it, so the row is withheld rather
    /// than delivered at the rung it was condemned at. The engine's reason
    /// (for example a build without Monte Carlo sampling) is on the result's
    /// warnings.
    AutoMonteCarloUnavailable {
        /// The withheld row's own epoch (TDB).
        epoch: crate::Epoch,
    },
}

impl RowRefusal {
    pub(crate) fn from_ffi(
        r: &empyrean_sys::EmpyreanRowRefusal,
        request: crate::TimeScale,
    ) -> Result<Option<Self>> {
        let body = || crate::warnings::ffi_origin(r.body, "row refusal body");
        let epoch = || crate::Epoch::from_mjd_tdb(r.epoch_mjd_tdb).to_scale(request);
        Ok(Some(match r.code {
            c if c == empyrean_sys::EMPYREAN_ROW_REFUSAL_NONE as i32 => return Ok(None),
            c if c == empyrean_sys::EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT as i32 => {
                Self::PastNominalImpact {
                    impact_epoch: epoch()?,
                    body: body()?,
                }
            }
            c if c == empyrean_sys::EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS as i32 => {
                Self::BeforeNominalEgress {
                    egress_epoch: epoch()?,
                    body: body()?,
                }
            }
            c if c == empyrean_sys::EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT as i32 => {
                Self::PastStruckComponent {
                    split_epoch: epoch()?,
                    body: body()?,
                    component: usize::try_from(r.component).map_err(|_| {
                        Error::invalid_input("C ABI returned a negative struck component index")
                    })?,
                    periapsis_altitude_km: r.periapsis_altitude_km,
                }
            }
            c if c == empyrean_sys::EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE as i32 => {
                Self::AutoMonteCarloUnavailable { epoch: epoch()? }
            }
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned unknown row refusal code: {other}"
                )));
            }
        }))
    }

    /// The refusal's stable snake_case name.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::PastNominalImpact { .. } => "past_nominal_impact",
            Self::BeforeNominalEgress { .. } => "before_nominal_egress",
            Self::PastStruckComponent { .. } => "past_struck_component",
            Self::AutoMonteCarloUnavailable { .. } => "auto_monte_carlo_unavailable",
        }
    }
}

#[cfg(test)]
mod row_refusal_tests {
    use super::*;

    /// A row `Auto` withheld reads back as its own refusal with the row's epoch, and
    /// names itself; a code this build does not know is an error, not a guess.
    #[test]
    fn a_row_auto_withheld_reads_back_with_its_name_and_epoch() {
        let c = empyrean_sys::EmpyreanRowRefusal {
            code: empyrean_sys::EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE as i32,
            body: -1,
            epoch_mjd_tdb: 60123.5,
            component: -1,
            periapsis_altitude_km: f64::NAN,
        };
        let got = RowRefusal::from_ffi(&c, crate::TimeScale::TDB)
            .expect("a known code reads")
            .expect("a refusal");
        assert_eq!(got.name(), "auto_monte_carlo_unavailable");
        match got {
            RowRefusal::AutoMonteCarloUnavailable { epoch } => {
                assert_eq!(epoch.mjd_tdb().unwrap(), 60123.5);
            }
            other => panic!("expected the Auto refusal, got {other:?}"),
        }
        let unknown = empyrean_sys::EmpyreanRowRefusal { code: 99, ..c };
        assert!(RowRefusal::from_ffi(&unknown, crate::TimeScale::TDB).is_err());
    }
}
