"""Observation planning: rank candidate follow-up observations by information gain.

:func:`evaluate_plan` takes one covariance-bearing orbit, in any representation,
frame and origin, plus a list of :class:`PlannedObservation` candidates and reports
what each would buy. Its Notes section records what the engine offers
that this package does not expose: batch evaluation and the encounter
B-plane. An orbit with fitted parameters (non-gravitational, DT, AMRAT, thrust
burns) goes through the same entry and is planned over its state and every
parameter it carries. The visibility survey is
:func:`compute_visibility`.
"""

from empyrean.planning.plan import compute_visibility, evaluate_plan
from empyrean.planning.result import (
    STAGE_POSTERIOR,
    STAGE_PRIOR,
    LogDetWithheld,
    Nights,
    ObservatoryConfig,
    ObservatorySummary,
    PlanCandidates,
    PlanEphemeris,
    PlanMetrics,
    PlannedObservation,
    PlannedObservationKind,
    PlanningConfig,
    PlanResult,
    RadarMode,
    RadarStation,
    VisibilityAnchors,
    VisibilityPoints,
    VisibilityResult,
    VisibilityWindows,
)

__all__ = [
    "STAGE_POSTERIOR",
    "STAGE_PRIOR",
    "LogDetWithheld",
    "Nights",
    "ObservatoryConfig",
    "ObservatorySummary",
    "PlanCandidates",
    "PlanEphemeris",
    "PlanMetrics",
    "PlanResult",
    "PlannedObservation",
    "PlannedObservationKind",
    "PlanningConfig",
    "RadarMode",
    "RadarStation",
    "VisibilityAnchors",
    "VisibilityPoints",
    "VisibilityResult",
    "VisibilityWindows",
    "compute_visibility",
    "evaluate_plan",
]
