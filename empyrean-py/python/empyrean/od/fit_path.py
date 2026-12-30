"""The path a fit took: the engine's record of the law it fitted, the
restarts it needed and the arc it gave up.

These ride on every :class:`~empyrean.od.result.DetermineResult`
(:func:`~empyrean.determine`, :func:`~empyrean.refine` and a session fit,
single or batch): where the delivered non-gravitational law came from
(:attr:`~empyrean.od.result.DetermineResult.non_grav_model_source`), the
two-law comparison an ``Auto`` fit ran
(:attr:`~empyrean.od.result.DetermineResult.non_grav_model_comparison`), the
undamped Gauss-Newton restarts the fit took
(:attr:`~empyrean.od.result.DetermineResult.gn_rescues`), the merges the
outward ladder made before its first fit
(:attr:`~empyrean.od.result.DetermineResult.ladder_merges`), what the
arc-truncation policy read, tried and delivered
(:attr:`~empyrean.od.result.DetermineResult.truncation_escalation`) and the
other law's converged fit
(:attr:`~empyrean.od.result.DetermineResult.alternate_law_fit`).

A value the engine did not give is ``None``, never zero; the enumerated values
carry the same snake_case names on every channel.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class NonGravModelSource(str, Enum):
    """Where the delivered non-gravitational law of a fit came from.

    ``None`` on the result when the delivered fit carries no
    :math:`A_1, A_2, A_3`."""

    EXPLICIT = "explicit"
    """The caller named the law."""
    STARTING_ORBIT = "starting_orbit"
    """``Auto`` took the law the starting orbit declared."""
    FIT_COMPARISON = "fit_comparison"
    """``Auto`` chose the law by comparing the two presets on the astrometry
    and the scored verdict picked one (or kept inverse-square when the
    comparison was not decisive)."""
    DEFAULT = "default"
    """``Auto`` fell back to the inverse-square default: no law was declared
    and none was chosen, or the two-law comparison was refused or failed."""


class ObservationFamily(str, Enum):
    """An observation family a comparison scored."""

    OPTICAL = "optical"
    """Optical astrometry."""
    RADAR = "radar"
    """Radar delay and Doppler."""


class NonGravModelVerdict(str, Enum):
    """What a two-law comparison decided, and the law it delivers."""

    WATER_ICE_DECISIVE = "water_ice_decisive"
    """Water-ice decisively fits better and is delivered."""
    INVERSE_SQUARE_DECISIVE = "inverse_square_decisive"
    """Inverse-square decisively fits better and is delivered."""
    NOT_DECISIVE = "not_decisive"
    """Neither law is decisive: inverse-square is delivered and the water-ice
    fit is kept as :attr:`~empyrean.od.result.DetermineResult.alternate_law_fit`."""
    REFUSED = "refused"
    """The comparison was refused before a verdict; inverse-square is kept.
    :attr:`NonGravModelComparison.reason` says why."""
    FAILED = "failed"
    """The second fit failed; inverse-square is kept.
    :attr:`NonGravModelComparison.reason` says why."""


@dataclass
class NonGravModelFamilyScore:
    """One observation family's scores in the two-law comparison."""

    family: ObservationFamily
    """The family these numbers describe."""
    inverse_square_chi2: float
    r"""The inverse-square fit's :math:`\chi^2` over the scored rows
    (dimensionless)."""
    water_ice_chi2: float
    r"""The water-ice fit's :math:`\chi^2` over the scored rows
    (dimensionless)."""
    row_count: int
    """Rows scored: the union of the two fits' accepted rows."""
    inverse_square_accepted: int
    """Rows of the scored set the inverse-square fit accepted."""
    water_ice_accepted: int
    """Rows of the scored set the water-ice fit accepted."""
    c_hat: float
    r"""The inflation :math:`\hat c = \max(1, \chi^2_{better} / \mathrm{dof})`
    of this family (dimensionless, at least 1)."""
    scaled_difference: float
    r""":math:`(\chi^2_{inv} - \chi^2_{wi}) / \hat c`, positive when water-ice
    fits this family better (dimensionless)."""


@dataclass
class NonGravModelComparison:
    r"""The two-law :math:`g(r)` comparison an ``Auto`` fit ran: per-family
    scores, the summed scaled difference, the threshold and the verdict."""

    families: list[NonGravModelFamilyScore]
    """Per-family scores; empty when the comparison was refused or failed
    before scoring."""
    summed_scaled_difference: float | None
    """The scaled differences summed over the families, positive favouring
    water-ice (dimensionless). ``None`` when the comparison was refused or
    failed: nothing was scored, which is not a sum of zero."""
    threshold: float
    """The decisive threshold the sum was read against (dimensionless)."""
    verdict: NonGravModelVerdict
    """The verdict, and the delivered law it implies."""
    reason: str | None
    """Why a refused or failed comparison was; ``None`` on a scored verdict."""
    not_delivered: str | None
    """For a scored verdict whose escalated fit a later delivery guard
    reverted: the guard, so the delivered orbit is the narrower fit the
    comparison did not pick. ``None`` when the compared fit was delivered."""


class LadderMergeKind(str, Enum):
    """What kind of group the outward ladder merged into an undetermined
    first set."""

    SEED_WINDOW_ROWS = "seed_window_rows"
    """The rows inside the seed window's span that the seed did not use."""
    OUTWARD_CHUNK = "outward_chunk"
    """A 30-day chunk of rows before or after the seed window."""
    UNRECOGNIZED = "unrecognized"
    """A kind a newer engine reports that this release has no name for."""


@dataclass
class LadderMerge:
    """One merge of the outward ladder's first set: the set held
    ``undetermined_rows`` rows and its solve was refused as rank deficient, so
    the ladder merged the next group and solved the union. Every quantity is in
    correlation units, as on the refusal."""

    merged_group: int
    """The caller's index of the group merged into the first set."""
    kind: LadderMergeKind
    """What kind of group it is."""
    undetermined_rows: int
    """The rows of the undetermined set before the merge."""
    width: int
    """The solved axes of the refused solve."""
    rank: int
    """The eigenvalues of its unit-diagonal form above the cut."""
    smallest_eigenvalue: float
    """The smallest eigenvalue of its unit-diagonal form."""
    cut: float
    """The cut: the determinacy margin times its rounding level."""
    null_direction: list[float]
    """Its weakest direction over the solved axes, unit, largest entry
    positive."""
    after_rejection_pass: int | None
    """``None`` for the merge before the first fit; ``p`` when the removal of
    rejection pass ``p`` (counted from 0 within its run) left the first set
    undetermined."""


class ArcTruncationOutcome(str, Enum):
    """What came of the arc-truncation escalation."""

    NOT_TRIGGERED = "not_triggered"
    """The trigger declined; no extra fit ran."""
    DELIVERED = "delivered"
    """The wider fit was a significant improvement and was delivered."""
    REFUSED = "refused"
    """The wider fit came back but was refused; the gravity-only fit was
    delivered unchanged. :attr:`ArcTruncationEscalation.message` says why."""
    FAILED = "failed"
    """The wider fit errored; the gravity-only fit was delivered unchanged.
    :attr:`ArcTruncationEscalation.message` is the error."""


@dataclass
class ArcTruncationEscalation:
    """What the arc-truncation policy read, tried and delivered. Present on a
    result whenever the policy was evaluated, a declining trigger included;
    ``None`` on the result means the policy never looked, which is not "the fit
    abandoned nothing"."""

    structural_rows: int
    """Rows of the gravity-only fit the trigger read as removed."""
    n_obs: int
    """Fittable rows the fraction was taken over."""
    structural_fraction: float
    """``structural_rows / n_obs``, the number the trigger was tested against
    (dimensionless, 0 to 1)."""
    structural_fraction_threshold: float
    """The bar it was tested against (dimensionless, 0 to 1)."""
    min_structural_rows: int
    """The independent row-count floor."""
    fit_acceptable_before: bool
    """Whether the gravity-only fit the trigger read was acceptable: the
    counterfactual verdict."""
    triggered: bool
    """Whether the trigger fired and the wider ladder was run."""
    outcome: ArcTruncationOutcome
    """What came of it."""
    structural_fraction_after: float | None
    """The wider fit's own removed fraction (0 to 1) when a wider fit was
    produced (delivered or refused); ``None`` otherwise."""
    message: str | None
    """For a refused outcome the reason, for a failed one the error text;
    ``None`` otherwise."""


def _build_non_grav_model_comparison(d: dict[str, Any] | None) -> NonGravModelComparison | None:
    """Decode the comparison dict of a Rust result; ``None`` when none ran."""
    if d is None:
        return None
    return NonGravModelComparison(
        families=[
            NonGravModelFamilyScore(**{**f, "family": ObservationFamily(f["family"])})
            for f in d["families"]
        ],
        summed_scaled_difference=d["summed_scaled_difference"],
        threshold=float(d["threshold"]),
        verdict=NonGravModelVerdict(d["verdict"]),
        reason=d["reason"],
        not_delivered=d["not_delivered"],
    )


def _build_ladder_merges(ds: list[dict[str, Any]]) -> list[LadderMerge]:
    """Decode the ladder merges of a Rust result, in order."""
    return [LadderMerge(**{**m, "kind": LadderMergeKind(m["kind"])}) for m in ds]


def _build_truncation_escalation(d: dict[str, Any] | None) -> ArcTruncationEscalation | None:
    """Decode the arc-truncation record; ``None`` when the policy never looked."""
    if d is None:
        return None
    return ArcTruncationEscalation(**{**d, "outcome": ArcTruncationOutcome(d["outcome"])})
