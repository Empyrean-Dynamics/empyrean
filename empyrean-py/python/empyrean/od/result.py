"""Orbit determination result types and configuration.

This module mirrors the Rust wrapper's ``empyrean::ODConfig`` and
``empyrean::DetermineResult`` field-for-field, with the same nested
structure (no flattening). ``ODConfig()`` defaults are identical to
``ODConfig::default()`` on the Rust side so no surprises round-
tripping through the C ABI.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeAlias

import numpy as np

from empyrean.coordinates.enums import Frame, Origin
from empyrean.coordinates.epoch import Epochs
from empyrean.od.disposition import ParamDisposition
from empyrean.od.fit_path import (
    ArcTruncationEscalation,
    LadderMerge,
    NonGravModelComparison,
    NonGravModelSource,
)
from empyrean.od.residuals import (
    AcceptabilityReport,
    FitSummary,
    NuisanceCovarianceRows,
    ObservationResults,
    ResidualSummary,
    StationBiases,
    TTMinusUT1Offsets,
)
from empyrean.orbits.joint import CovarianceKind, ExpansionIndex
from empyrean.orbits.orbits import (
    CartesianOrbits,
    CometaryOrbits,
    KeplerianOrbits,
    SphericalOrbits,
)
from empyrean.orbits.thrust import ThrustParams
from empyrean.propagation.config import (
    UncertaintyMethod,
    UncertaintyMethodLike,
    _uncertainty_method_to_wire,
)

# JSON-like value type for the nested wire dicts marshaled across the
# C ABI boundary (str / numeric / bool / None leaves, plus nested dicts
# and lists of the same).
WireValue: TypeAlias = str | int | float | bool | list["WireValue"] | dict[str, "WireValue"] | None


# ── Enums ────────────────────────────────────────────────────


class ForceModelTier(str, Enum):
    """Force-model tier for OD propagation."""

    APPROXIMATE = "approximate"
    BASIC = "basic"
    STANDARD = "standard"


class SolveForParams(str, Enum):
    """Parameters to solve for in differential correction.

    Mirrors ``scott::od::SolveForParams``.
    """

    STATE_ONLY = "state_only"
    """Solve only for the 6-element state vector."""
    STATE_AND_NONGRAV = "state_and_nongrav"
    """Solve for state + (A1, A2, A3) non-grav coefficients (9 params)."""
    AUTO = "auto"
    """Start with state-only, escalate to 9-param on poor fit. Tuned
    via :class:`AutoEscalationPolicy`."""
    EXPLICIT = "explicit"
    """An explicit per-axis solve requested via ``solve_for_flags``
    (:class:`SolveFor`), e.g. Marsden + DT, or state + AMRAT. Reported
    on :attr:`DetermineResult.solve_for_used` when the fit used the
    explicit flag surface rather than one of the coarse presets above."""


class CovarianceRepresentation(str, Enum):
    """Coordinate basis the OD output covariance is reported in."""

    CARTESIAN = "cartesian"
    KEPLERIAN = "keplerian"
    COMETARY = "cometary"
    SPHERICAL = "spherical"


class PhotometryModel(str, Enum):
    """Photometric model for the post-OD phase-function fit.

    Mirrors ``empyrean::PhotometryModel``. In ``AUTO`` the fit climbs a
    model ladder -- H-only -> HG12 -> HG1G2 -- admitting the richest
    model the arc's phase-angle coverage and magnitude count support,
    and a :class:`PhotometryResult` reports the model it actually fitted
    on ``model_used`` (never ``AUTO``). An explicit value pins a
    specific model. HG12 / HG1G2 follow Muinonen et al. (2010); H-only
    holds the slope fixed.
    """

    AUTO = "auto"
    """Auto-select up the ladder (H-only -> HG12 -> HG1G2) by data richness."""
    HONLY = "honly"
    """Fit only the absolute magnitude H (fixed slope)."""
    HG = "hg"
    """Two-parameter H, G."""
    HG12 = "hg12"
    """Two-parameter H, G12 (Muinonen et al. 2010)."""
    HG1G2 = "hg1g2"
    """Three-parameter H, G1, G2 (Muinonen et al. 2010)."""


# ── Output epoch (tagged-union dataclass) ────────────────────


class OutputEpochMode(str, Enum):
    """How :class:`OutputEpoch` selects the fitted-orbit epoch.

    Mirrors the discriminant on ``scott::od::OutputEpoch``.
    """

    MID_ARC = "mid_arc"
    """Midpoint of the observation arc (default). Resolved against
    the active observation set (not the full input arc) so multi-year
    arcs whose mid-arc target lies in a chaotic interval keep the
    integrator anchor inside the IOD opposition window."""
    LAST_OBSERVATION = "last_observation"
    """Epoch of the last observation, resolved against the active set."""
    IOD_EPOCH = "iod_epoch"
    """Anchor at the IOD-derived epoch; the state stays where the
    initial-orbit determination produced it. Matches OrbFit's
    ``epoch.eq0`` and find_orb's "anchor at most recent good fit"
    pattern."""
    EXPLICIT = "explicit"
    """:attr:`OutputEpoch.epoch` is honored."""


@dataclass
class OutputEpoch:
    """Output epoch for the fitted orbit. Mirrors
    ``scott::od::OutputEpoch``.
    """

    mode: OutputEpochMode = OutputEpochMode.MID_ARC
    epoch: Epochs | None = None
    """Explicit output epoch as a single-row :class:`~empyrean.Epochs`
    (the scale-carrying scalar-time-input shape used by impact's
    ``end_epoch`` and ``compute_visibility``, and the mirror of the Rust
    ``OutputEpoch::Epoch(Epoch)``). Required when
    ``mode == OutputEpochMode.EXPLICIT``; converted to TDB at the FFI, so a
    UTC or TDB value is accepted."""

    def __post_init__(self) -> None:
        if self.mode == OutputEpochMode.EXPLICIT:
            if self.epoch is None:
                raise ValueError(
                    "OutputEpoch(mode=EXPLICIT) requires `epoch`, a single-row Epochs "
                    "(e.g. Epochs.from_mjd(value, scale='tdb'))."
                )
            if len(self.epoch) != 1:
                raise ValueError(
                    f"OutputEpoch.epoch must hold exactly one epoch, got {len(self.epoch)}."
                )


# ── Origin policy (tagged-union dataclass) ───────────────────


class OriginPolicyMode(str, Enum):
    """How :class:`OriginPolicy` selects the central body for IOD + DC.

    Mirrors the discriminant on ``scott::od::OriginPolicy``.
    """

    AUTO = "auto"
    """Selects the central body (heliocentric vs Earth-centric)
    automatically. Default."""
    EXPLICIT = "explicit"
    """Pin IOD + DC to a specific central body: set
    :attr:`OriginPolicy.origin` to the desired :class:`Origin`. Skips
    the cascade."""


@dataclass
class OriginPolicy:
    """Origin-policy selector for the OD pipeline. Mirrors
    ``scott::od::OriginPolicy``.

    Auto handles TCOs / minimoons / geocentric impactors / chaotic-
    capture interiors without per-object regime classification by the
    caller. Explicit is required for cataloged satellites where
    heliocentric Gauss is unphysical, and recommended for pipelines
    that already know the regime.
    """

    mode: OriginPolicyMode = OriginPolicyMode.AUTO
    origin: "Origin | str | None" = None
    """The central body to pin to. Required when
    ``mode == OriginPolicyMode.EXPLICIT``. Pass an :class:`Origin`
    instance or a canonical name string."""


# ── Nested config bundles ────────────────────────────────────


@dataclass
class IODConfig:
    """IOD ranging tuning. Mirrors the IOD section of
    ``scott::od::ODConfig``. Defaults match ``ODConfig::default()``."""

    max_triplet_attempts: int = 10
    max_triplet_span_days: float = 30.0
    opposition_gap_days: float = 90.0
    """Set to a negative value to disable opposition splitting."""
    max_iod_arc_days: float = 30.0
    """Maximum arc length (days) used for IOD."""
    curvature_snr_threshold: float = 3.0
    max_iod_fractional_sigma_a: float = 1.0


@dataclass
class AutoEscalationPolicy:
    """Trigger thresholds for :attr:`SolveForParams.AUTO` escalation.
    Mirrors ``scott::od::AutoEscalationPolicy``."""

    reduced_chi2: float = 10.0
    at_ct_ratio: float = 3.0
    min_arc_days: float = 30.0
    min_n_obs: int = 50


@dataclass
class AcceptabilityThresholds:
    """Thresholds for the post-DC fit-acceptability sub-checks. Mirrors
    ``scott::od::AcceptabilityThresholds``.

    Defaults are tuned for production NEO survey work; tighten for
    Sentry-grade impact-monitoring orbits (e.g. ``fractional_sigma_a =
    1e-4``), loosen for short-arc discovery fits.
    """

    reduced_chi2: float = 3.0
    rms_arcsec: float = 1.0
    at_ct_ratio: float = 3.0
    min_arc_days: float = 7.0
    fractional_sigma_a: float = 0.1
    min_selected_fraction: float = 0.5
    """The smallest fraction of the observations a fit may keep and still be
    acceptable."""
    min_selected_arc_fraction: float = 0.8
    """The smallest fraction of the arc's span the kept observations must
    cover."""
    max_trailing_gap_days: float = 30.0
    """The longest stretch, in days, between the last kept observation and
    the end of the arc that an acceptable fit may leave."""


# ── Weighting (mirrors empyrean::WeightingConfig) ─────────────


class WeightingPreset(str, Enum):
    """Preset selector for :class:`WeightingConfig`.

    Picking a preset seeds the layer chain with scott's curated
    layers; entries in :attr:`WeightingConfig.additional_layers` are
    placed ahead of the preset's rules (sigma resolution is
    first-match-wins, so they override the preset for their stations
    and the preset is the fallback). A nightly layer of the caller's
    takes the place of the preset's own, never beside it.
    """

    NONE = "none"
    """No preset: only ``additional_layers`` apply."""
    EMPYREAN = "empyrean"
    """empyrean: the engine's default weighting. The VFCC2017 rules and
    nightly law with empyrean's stated-sigma rule for the James Webb Space
    Telescope (station 274, floor 0.010 arcsec) ahead of them. The default,
    with no layer added. Every row must state its observation type (ADES
    ``mode``): a row that states none is refused by name."""
    VFCC2017 = "vfcc2017"
    """Vereš, Farnocchia, Chesley & Chamberlin (2017) weighting as the
    paper states it: its rules by observation type, station and catalogue
    at floor-σ policy, ending with its nightly law for CCD-class rows
    (σ unchanged for a night of four rows or fewer, then σ√(N/4)). The
    paper alone: a row of station 274 (the James Webb Space Telescope) is
    weighted at the paper's satellite floor of 1.5 arcsec whatever σ it
    states; ``EMPYREAN`` is the default. Every row must state its
    observation type (ADES ``mode``): a row that states none is refused by
    name."""


class SigmaPolicy(str, Enum):
    """How a weighting layer's σ combines with the per-observation
    reported σ. Mirrors ``scott::weighting::SigmaPolicy``."""

    DEFAULT_ONLY = "default_only"
    """``σ = reported`` if present, else ``σ = rule``. Default."""
    FLOOR = "floor"
    """``σ = max(reported, rule)``. VFCC2017 production policy."""
    REPLACE = "replace"
    """``σ = rule``: the rule's σ replaces a reported one wholesale. Only for
    data whose stated σ values are known to be wrong."""


class SigmaScope(str, Enum):
    """Which matched rows a station rule's σ applies to. Mirrors
    ``scott::weighting::SigmaScope``."""

    EVERY_ROW = "every_row"
    """Every matched row: the rule combines its σ with a stated σ under the
    :class:`SigmaPolicy` and assigns its σ to a row that states none. The
    engine's default."""
    STATED_ONLY = "stated_only"
    """Only rows that state a σ (both ADES ``rmsRA`` and ``rmsDec``). A row
    that states none falls through to the next rule, else to the default σ.
    Scale and error-law resolution are unaffected."""


class NightlyScheme(str, Enum):
    """The law a ``NIGHTLY_DEWEIGHTING`` layer deweights a night by. Mirrors
    ``scott::weighting::NightlyDeweighting``."""

    VFCC2017 = "vfcc2017"
    """The paper's law (Vereš, Farnocchia, Chesley & Chamberlin 2017): σ
    unchanged for a night of four rows or fewer, then σ√(N/4). The default."""
    FULL_BATCH = "full_batch"
    """The older full-batch law: σ√N for a night of N rows."""


class NoiseLaw(str, Enum):
    """The shape of the observation-error law. Mirrors
    ``scott::noise_model::NoiseModel``."""

    GAUSSIAN = "gaussian"
    """The classical Gaussian law. The default; takes no ``nu``."""
    STUDENT_T = "student_t"
    """A Student-t law with ``nu > 2`` degrees of freedom, fitted by
    iteratively reweighted least squares; pair it with
    :attr:`RejectionKind.BLUNDER`."""
    NIGHT_SCALE = "night_scale"
    """A per-station-night latent-scale mixture with ``nu > 2``. Accepted so
    the type is stable; the engine refuses a fit configured with it."""


@dataclass(frozen=True)
class NoiseModel:
    """An observation-error law and its degrees of freedom.

    ``NoiseModel()`` is the Gaussian law. A heavy-tailed law needs ``nu``
    (greater than 2); a ``nu`` on the Gaussian is refused. Mirrors
    ``scott::noise_model::NoiseModel``.
    """

    law: NoiseLaw = NoiseLaw.GAUSSIAN
    nu: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.law, NoiseLaw):
            raise TypeError(f"NoiseModel.law must be a NoiseLaw, got {self.law!r}")
        if self.law == NoiseLaw.GAUSSIAN:
            if self.nu is not None:
                raise ValueError(
                    f"the Gaussian law takes no degrees of freedom, but nu={self.nu!r} was set"
                )
        elif self.nu is None or not math.isfinite(self.nu) or self.nu <= 2.0:
            raise ValueError(
                f"the {self.law.value} law needs finite degrees of freedom nu > 2 "
                f"(a law with nu <= 2 has no finite variance), got {self.nu!r}"
            )

    @classmethod
    def student_t(cls, nu: float) -> "NoiseModel":
        """A Student-t law with ``nu`` degrees of freedom."""
        return cls(NoiseLaw.STUDENT_T, nu)

    @classmethod
    def night_scale(cls, nu: float) -> "NoiseModel":
        """A per-station-night latent-scale law with ``nu`` degrees of freedom."""
        return cls(NoiseLaw.NIGHT_SCALE, nu)

    def to_wire(self) -> dict[str, "WireValue"]:
        return {"tag": self.law.value, "nu": self.nu}


class CovarianceInformation(str, Enum):
    """Which information matrix the fit inverts for the posterior covariance
    under a non-Gaussian law. Mirrors ``scott::noise_model::CovarianceInformation``."""

    OBSERVED = "observed"
    """The observed information (the negative Hessian of the robust
    log-likelihood at the solution). The default."""
    EXPECTED = "expected"
    """The expected (Fisher) information: a scalar multiple of the Gaussian
    normal matrix, always positive definite when that is."""


class WeightingLayerKind(str, Enum):
    """Discriminator for :class:`WeightingLayer` variants."""

    OBSERVATORY_RULE = "observatory_rule"
    NIGHTLY_DEWEIGHTING = "nightly_deweighting"


class NightlyScope(str, Enum):
    """Which rows a ``NIGHTLY_DEWEIGHTING`` layer batches and deweights.
    Mirrors ``scott::weighting::NightlyScope``."""

    EVERY_ROW = "every_row"
    """Every optical row. The engine's default."""
    CCD_ROWS = "ccd_rows"
    """Only the CCD-class rows (ADES ``mode`` ``CCD``, ``TDI`` or
    ``CMO``), whatever the station, as the paper states its law and as the
    VFCC2017 preset installs it. A row of any other type, or of none, is
    neither counted in a batch nor deweighted."""


@dataclass
class WeightingLayer:
    """One element of the weighting pipeline. Tagged-union shape:
    the active fields depend on :attr:`kind`, and fields belonging to
    the *other* kind must be left at their defaults: a
    ``NIGHTLY_DEWEIGHTING`` layer reads only :attr:`max_gap_days` and
    :attr:`nightly_scope` (nightly de-weighting cannot be scoped by station
    or time range), and an ``OBSERVATORY_RULE`` layer never reads either.
    Setting an inapplicable field raises ``ValueError`` at construction
    rather than being silently ignored.

    A ``NIGHTLY_DEWEIGHTING`` layer **takes the place of** the VFCC2017
    preset's own nightly layer, in gap and in scope; the two never both
    apply.

    Mirrors ``scott::weighting::WeightingLayer``.
    """

    kind: WeightingLayerKind = WeightingLayerKind.OBSERVATORY_RULE

    # ── ObservatoryRule fields ─────────────────────────────────
    obs_code: str = ""
    """MPC observatory code (e.g. ``"F51"``). Matched exactly and
    case-sensitively."""
    sigma: tuple[float, float] | None = (1.0, 1.0)
    """1σ (RA·cos(δ), Dec) in arcseconds, or ``None`` for a rule that carries
    no σ of its own (a scale-only or law-only rule): it leaves the row's σ to
    the earlier rules, the preset or its stated value."""
    sigma_scope: SigmaScope = SigmaScope.EVERY_ROW
    """Which matched rows the rule's σ applies to (OBSERVATORY_RULE only).
    :attr:`SigmaScope.STATED_ONLY` needs a σ."""
    noise_model: NoiseModel | None = None
    """This station's error law (OBSERVATORY_RULE only), or ``None`` to
    inherit :attr:`WeightingConfig.noise_model`."""
    start_epoch: Epochs | None = None
    """Start of the applicable time range, a single-row scale-carrying
    :class:`~empyrean.Epochs` (converted to TDB at the FFI). ``None`` =
    unbounded. (Named ``start_epoch`` rather than ``scale``-prefixed
    because :attr:`scale` below is the weight factor, not a time scale.)"""
    end_epoch: Epochs | None = None
    """End of the applicable time range, a single-row :class:`~empyrean.Epochs`.
    ``None`` = unbounded."""
    scale: float = 1.0
    """Scale factor on the final weight."""

    # ── NightlyDeweighting fields ──────────────────────────────
    max_gap_days: float = 0.5
    """Max gap (days) between observations to count as the same
    night (NightlyDeweighting only). The preset's is 0.5."""
    nightly_scope: NightlyScope = NightlyScope.EVERY_ROW
    """Which rows the layer batches and deweights (NightlyDeweighting
    only). Defaults to every optical row, the engine's default; the preset's
    own nightly layer is :attr:`NightlyScope.CCD_ROWS`."""
    nightly_scheme: NightlyScheme = NightlyScheme.VFCC2017
    """The law the layer deweights a night by (NightlyDeweighting only).
    Defaults to the paper's, σ√(N/4)."""

    def __post_init__(self) -> None:
        if self.kind == WeightingLayerKind.NIGHTLY_DEWEIGHTING:
            # NightlyDeweighting reads only max_gap_days; a scoping
            # field here would be silently inert engine-side.
            inert = []
            if self.obs_code != "":
                inert.append(f"obs_code={self.obs_code!r}")
            if self.sigma is not None and tuple(self.sigma) != (1.0, 1.0):
                inert.append(f"sigma={tuple(self.sigma)!r}")
            if self.sigma_scope != SigmaScope.EVERY_ROW:
                inert.append(f"sigma_scope={self.sigma_scope!r}")
            if self.noise_model is not None:
                inert.append(f"noise_model={self.noise_model!r}")
            if self.start_epoch is not None:
                inert.append(f"start_epoch={self.start_epoch!r}")
            if self.end_epoch is not None:
                inert.append(f"end_epoch={self.end_epoch!r}")
            if self.scale != 1.0:
                inert.append(f"scale={self.scale!r}")
            if inert:
                raise ValueError(
                    f"NIGHTLY_DEWEIGHTING layer reads only max_gap_days and "
                    f"nightly_scope, but "
                    f"{', '.join(inert)} was set. Nightly de-weighting groups "
                    f"per station internally and always applies to every "
                    f"station; use an OBSERVATORY_RULE layer for per-station "
                    f"sigmas."
                )
            if self.nightly_scope not in tuple(NightlyScope):
                raise ValueError(
                    f"NIGHTLY_DEWEIGHTING layer: nightly_scope must be a "
                    f"NightlyScope, got {self.nightly_scope!r}."
                )
            if self.nightly_scheme not in tuple(NightlyScheme):
                raise ValueError(
                    f"NIGHTLY_DEWEIGHTING layer: nightly_scheme must be a "
                    f"NightlyScheme, got {self.nightly_scheme!r}."
                )
            if not math.isfinite(self.max_gap_days) or self.max_gap_days <= 0.0:
                raise ValueError(
                    f"NIGHTLY_DEWEIGHTING layer: max_gap_days must be finite "
                    f"and > 0 (days), got {self.max_gap_days!r}; the "
                    f"production default is 0.5."
                )
        elif self.kind == WeightingLayerKind.OBSERVATORY_RULE:
            if self.max_gap_days != 0.5:
                raise ValueError(
                    f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}) does "
                    f"not read max_gap_days (got {self.max_gap_days!r}); use a "
                    f"NIGHTLY_DEWEIGHTING layer instead."
                )
            if self.nightly_scope != NightlyScope.EVERY_ROW:
                raise ValueError(
                    f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}) does "
                    f"not read nightly_scope (got {self.nightly_scope!r}); use a "
                    f"NIGHTLY_DEWEIGHTING layer instead."
                )
            if self.nightly_scheme != NightlyScheme.VFCC2017:
                raise ValueError(
                    f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}) does "
                    f"not read nightly_scheme (got {self.nightly_scheme!r}); use a "
                    f"NIGHTLY_DEWEIGHTING layer instead."
                )
            # obs_code must survive the 4-byte C-ABI field byte-exactly:
            # matching is exact and case-sensitive engine-side, so a
            # truncated / trimmed / repaired code would match the wrong
            # station, or none.
            if self.obs_code == "":
                raise ValueError("OBSERVATORY_RULE layer: obs_code must be a non-empty MPC code.")
            if len(self.obs_code.encode("utf-8", errors="surrogatepass")) > 4:
                raise ValueError(
                    f"OBSERVATORY_RULE layer: obs_code {self.obs_code!r} is "
                    f"longer than the 4-byte MPC station field; matching is "
                    f"exact; a truncated code would match the wrong station."
                )
            if not all(
                ch.isascii() and ch.isprintable() and not ch.isspace() for ch in self.obs_code
            ):
                raise ValueError(
                    f"OBSERVATORY_RULE layer: obs_code {self.obs_code!r} must "
                    f"be printable ASCII with no whitespace; MPC station "
                    f"matching is exact and case-sensitive."
                )
            # Defense-in-depth value checks (the engine-side layer-sigma
            # validation ships separately): a non-finite or non-positive
            # sigma / scale produces NaN or infinite weights downstream.
            if self.sigma is None:
                if self.sigma_scope != SigmaScope.EVERY_ROW:
                    raise ValueError(
                        f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}): "
                        f"sigma_scope={self.sigma_scope!r} scopes a rule's σ, but this "
                        f"rule carries none (sigma=None)."
                    )
            else:
                sigma = tuple(self.sigma)
                if len(sigma) != 2:
                    raise ValueError(
                        f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}): "
                        f"sigma must be a (ra, dec) pair, got {sigma!r}."
                    )
                if not all(math.isfinite(s) and s > 0.0 for s in sigma):
                    raise ValueError(
                        f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}): "
                        f"sigma must be finite and > 0 arcsec, got {sigma!r}."
                    )
            if not math.isfinite(self.scale) or self.scale <= 0.0:
                raise ValueError(
                    f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}): "
                    f"scale must be finite and > 0, got {self.scale!r}; use "
                    f"1.0 for no scaling."
                )
            for name, value in (
                ("start_epoch", self.start_epoch),
                ("end_epoch", self.end_epoch),
            ):
                if value is not None and len(value) != 1:
                    raise ValueError(
                        f"OBSERVATORY_RULE layer (obs_code={self.obs_code!r}): "
                        f"{name} must be a single-row Epochs or None for "
                        f"unbounded, got {len(value)} rows."
                    )


def _default_weighting_layers() -> list["WeightingLayer"]:
    # The production default is the empyrean preset and nothing added: the
    # preset already ends with the paper's nightly law for CCD-class rows, so
    # a nightly layer here would apply it twice (the engine refuses a chain
    # that does).
    return []


@dataclass
class WeightingConfig:
    """Observation weighting pipeline. Mirrors
    ``empyrean::WeightingConfig``.

    Default = enabled with the EMPYREAN preset and no additional layer: the
    preset is the production hot path and already ends with the paper's
    nightly law for CCD-class rows (matches ``scott::od::ODConfig::default()``).
    Set ``enabled=False`` for one sigma on every row (``default_sigma_arcsec``,
    1″ when unset; a stated sigma is replaced); pick a different
    preset or add layers for custom pipelines. Every row must state its
    observation type (ADES ``mode``) under either preset: a row that
    states none is refused by name, with its row index, observation id,
    station and mode.

    ``additional_layers`` go ahead of the preset's rules, so a station
    rule overrides the preset for its station and the preset stays the
    fallback; a station rule alone leaves the preset's nightly law in place.
    A ``NIGHTLY_DEWEIGHTING`` layer **takes the place of** the preset's own
    nightly layer, in gap (``max_gap_days``) and scope (``nightly_scope``),
    and never applies beside it::

        WeightingConfig(
            additional_layers=[
                WeightingLayer(
                    kind=WeightingLayerKind.OBSERVATORY_RULE,
                    obs_code="F51",
                    sigma=(0.1, 0.1),
                ),
                WeightingLayer(
                    kind=WeightingLayerKind.NIGHTLY_DEWEIGHTING,
                    max_gap_days=0.3,
                    nightly_scope=NightlyScope.CCD_ROWS,
                ),
            ],
        )

    At most one NIGHTLY_DEWEIGHTING layer is accepted (two would compound the
    nightly law and are rejected).
    """

    enabled: bool = True
    preset: WeightingPreset = WeightingPreset.EMPYREAN
    default_sigma_arcsec: float = 1.0
    """Default 1σ when no rule applies (arcsec). Used only when
    ``preset = NONE``."""
    sigma_policy: SigmaPolicy | None = None
    """Sigma combination policy override. ``None`` = use the
    preset's policy."""
    additional_layers: list[WeightingLayer] = field(default_factory=_default_weighting_layers)
    """Layers placed ahead of the preset's chain, first-match-wins,
    so they override preset rules for their stations; the preset is
    the fallback."""
    preset_nightly: bool = True
    """``True`` keeps the preset's own nightly layer; ``False`` removes it, so
    no night is deweighted unless ``additional_layers`` adds a nightly layer
    (which ``False`` refuses: the two contradict). Refused with the ``NONE``
    preset, which has no nightly layer to remove."""
    noise_model: NoiseModel = field(default_factory=NoiseModel)
    """The observation-error law for every row a station rule does not
    override. Default Gaussian."""
    covariance_information: CovarianceInformation = CovarianceInformation.OBSERVED
    """Which information matrix the fit inverts under a non-Gaussian law."""


# ── Debiasing (mirrors empyrean::DebiasingConfig) ─────────────


class DebiasingResolution(str, Enum):
    """Healpix resolution of a debiasing table."""

    STANDARD = "standard"
    """NSIDE = 64, ~35 MB. Production default."""
    HIRES = "hires"
    """NSIDE = 256, ~567 MB."""


@dataclass
class DebiasingConfig:
    """Catalog-bias-correction configuration. Mirrors scott's
    ``Option<Arc<DebiasingTable>>`` field on ``ODConfig``.

    Default = enabled at standard resolution with no explicit path
    (uses the DataManager default lookup at
    ``~/.empyrean/data/bias.dat``). Set ``enabled=False`` to disable
    catalog debiasing entirely.
    """

    enabled: bool = True
    resolution: DebiasingResolution = DebiasingResolution.STANDARD
    bias_dat_path: str | None = None


class RejectionKind(str, Enum):
    """Outlier-rejection strategy selector.

    Pick the variant that matches the reference pipeline you're
    interoperating with; `ADAPTIVE` is the production default
    (information-loss-weighted, Layer 3); `CMC2003` matches the
    OrbFit χ²-with-hysteresis scheme of Carpino, Milani
    & Chesley (2003).
    """

    ADAPTIVE = "adaptive"
    CMC2003 = "cmc2003"
    BLUNDER = "blunder"
    """The CMC2003 mechanics at blunder scale (χ² 100 / 81), carrying no
    thresholds: it removes data errors and leaves every statistical outlier in
    the fit. The rejection half of the robust recipe Student-t plus blunder."""


class RejectionSchedule(str, Enum):
    """The order in which a rejection run removes the rows over their gate."""

    WORST_FIRST = "worst_first"
    """One row per pass, the worst first."""
    SIMULTANEOUS = "simultaneous"
    """Every row over its gate at once."""


@dataclass
class RejectionConfig:
    """Outlier-rejection configuration. The active fields are
    determined by :attr:`kind`.

    Mirrors ``scott::rejection::RejectionStrategy`` plus the upstream
    ``max_rejection_passes`` knob. Set ``enabled=False`` to disable
    the rejection pass entirely.
    """

    enabled: bool | None = None
    """``True`` runs :attr:`kind`, declared; ``False`` runs no rejection;
    ``None`` (the default, the engine's) leaves the choice to the engine,
    which runs :attr:`kind` and refuses the unstated choice beside a
    heavy-tailed error law rather than choose."""
    kind: RejectionKind = RejectionKind.ADAPTIVE
    """Strategy selector. Default :attr:`RejectionKind.ADAPTIVE`."""
    schedule: RejectionSchedule | None = None
    """The removal schedule; ``None`` is the engine's own choice (worst row
    first, with a fall-back by its swamping test). Refused with
    ``enabled=False``."""
    max_rejected_rows: int | None = None
    """The most rows one rejection run may remove; ``None`` is no cap. A cap
    that stops removal while rows are still over their gate delivers the fit
    with a ``RejectionCapReached`` warning. Refused with ``enabled=False``."""

    # ── Adaptive (kind = ADAPTIVE) ──────────────────────────
    chi2_base: float = 9.21
    """χ²(2 dof, p = 0.01), Carpino, Milani & Chesley 2003.
    Adaptive rejection only."""
    lambda_: float = 1.0
    """Adaptation strength. ``0`` reduces to standard χ² rejection;
    higher values protect informative observations more.
    Adaptive rejection only."""
    max_threshold: float = 100.0
    """Effective-threshold cap for adaptive rejection."""

    # ── CMC2003 (kind = CMC2003) ────────────────────────────
    chi2_rej: float = 8.0
    """χ²-with-hysteresis upper threshold: reject when χ² > chi2_rej.
    CMC2003 only. Default 8.0 (≈ 98.2% confidence at 2 DOF)."""
    chi2_rec: float = 7.0
    """χ²-with-hysteresis lower threshold: recover a previously-
    rejected observation when χ² < chi2_rec. CMC2003 only. Must
    satisfy ``chi2_rec < chi2_rej`` for hysteresis to break cycles.
    Default 7.0 (≈ 96.9% confidence at 2 DOF)."""


@dataclass
class StationRADecConfig:
    """Per-station RA/Dec bias-fit configuration.

    Schur-eliminated nuisance parameters that absorb per-station
    pointing offsets, fit alongside the orbit. Default thresholds
    target modern survey arcs.

    Attributes
    ----------
    sigma_prior_arcsec : float
        1-σ Gaussian prior on the per-station offset, in arcseconds.
        Default 0.3.
    min_obs_per_station : int
        Minimum observations per station required to allocate a
        bias parameter for that station. Default 5.
    """

    sigma_prior_arcsec: float = 0.3
    min_obs_per_station: int = 5


# ── Wide solve-for + photometry request (mirrors empyrean::SolveFor /
#    empyrean::PhotometryConfig) ─────────────────────────────────


MAX_THRUST_SEGMENTS = 3
"""Largest number of thrust Δv segments one fit can declare."""


@dataclass
class SolveFor:
    """What the fit does with each parameter axis. Mirrors ``empyrean::SolveFor``.

    Set on :attr:`ODConfig.solve_for_flags` to request an explicit
    multi-axis fit that the coarse :class:`SolveForParams` variants
    can't name. Each axis carries a
    :class:`~empyrean.od.disposition.ParamDisposition` rather than a
    flag, subject to its own precondition (a declared prior on the
    orbit) enforced by the engine.

    Why not booleans
    ----------------

    "Not solved" is two different answers. A **fixed** axis is
    marginalized out and contributes nothing; a **considered** axis is
    not estimated but its prior uncertainty still reaches the posterior
    through its measurement partials, so the reported σ accounts for an
    error source the fit did not absorb. Both produce well-formed
    covariances, and ``False`` cannot say which was meant, so the axes
    take tags, and a bool is refused rather than coerced.
    """

    marsden: list[ParamDisposition] = field(default_factory=lambda: [ParamDisposition.FIXED] * 3)
    """Disposition of each Marsden coefficient, in the order A1, A2, A3
    (requires a non-grav covariance). A single disposition is accepted
    and applies to all three."""
    dt: ParamDisposition = ParamDisposition.FIXED
    """Disposition of the non-grav time delay DT (requires ``marsden`` solved + a DT prior)."""
    amrat: ParamDisposition = ParamDisposition.FIXED
    """Disposition of the SRP AMRAT (requires an SRP AMRAT prior)."""
    thrust: list[ParamDisposition] = field(default_factory=list)
    """Disposition of each **declared** thrust Δv segment, positional with
    the orbit's ``dv_corrections`` (the burn prior rides the packed joint).

    Positional rather than a count: a considered or fixed burn sits
    between solved ones as readily as after them, and a count cannot say
    which burn is which.
    """

    def __post_init__(self) -> None:
        # Parse and validate eagerly, so a bad tag fails where it was
        # written rather than deep in the marshal.
        if isinstance(self.marsden, (str, ParamDisposition, bool)):
            # One disposition for the whole block (a bool is refused by
            # ``parse``, as for every other axis).
            self.marsden = [ParamDisposition.parse(self.marsden)] * 3
        else:
            marsden = [ParamDisposition.parse(d) for d in self.marsden]
            if len(marsden) != 3:
                raise ValueError(
                    f"marsden has {len(marsden)} entries; it must name the disposition "
                    "of each of A1, A2 and A3 (three entries), or be one disposition "
                    "for all three"
                )
            self.marsden = marsden
        self.dt = ParamDisposition.parse(self.dt)
        self.amrat = ParamDisposition.parse(self.amrat)
        if len(self.thrust) > MAX_THRUST_SEGMENTS:
            raise ValueError(
                f"thrust has {len(self.thrust)} entries but the engine's maximum is "
                f"{MAX_THRUST_SEGMENTS}; the 17-column wide budget is shared across "
                "the state, Marsden, DT, AMRAT and thrust axes"
            )
        self.thrust = [ParamDisposition.parse(d) for d in self.thrust]


@dataclass
class PhotometryConfig:
    """Post-OD photometric-fit configuration. Mirrors
    ``empyrean::PhotometryConfig``.

    Attach via :attr:`ODConfig.photometry`. The fit runs after the
    orbit is solved and never touches the state. Sentinel rule:
    ``0`` / ``0.0`` on a tuning field requests the engine default.
    """

    model: PhotometryModel = PhotometryModel.AUTO
    """Model to fit. Default :attr:`PhotometryModel.AUTO`."""
    sigma_lightcurve: float = 0.0
    """1σ lightcurve scatter floor (mag). ``0.0`` → engine default (0.2)."""
    include_rejected: bool = False
    """Include astrometrically-rejected observations' magnitudes."""
    max_irls_iterations: int = 0
    """Max Huber-IRLS iterations. ``0`` → engine default (30)."""
    huber_k: float = 0.0
    """Huber tuning constant. ``0.0`` → engine default (1.5)."""
    band_conversions: dict[str, tuple[float, float]] | None = None
    """Band→V conversions layered onto the built-in MPC Magnitude Bands
    table, as ``{code: (offset_to_v, sigma)}``, e.g.
    ``{"Lu": (-1.41, 0.30)}``. ``None`` (default) runs the fit on the MPC
    table unchanged. A supplied entry replaces a code the table carries or
    adds one it does not: the LSST ``Lu Lg Lr Li Lz Ly`` carry no MPC
    default and are refused by name until supplied (their magnitudes are
    then excluded from the fit with a report; the astrometry is
    unaffected), and the comet magnitude flags ``T`` / ``N`` are refused
    regardless. Each converted band's offset is reported back on the
    result's per-band ``offset_applied``, so a fit is auditable against the
    table it ran with."""


# ── Top-level config ─────────────────────────────────────────


@dataclass
class ODConfig:
    """Unified orbit-determination configuration.

    Sensible production defaults out of the box:

      - empyrean weighting (VFCC2017 rules and nightly law)
        (:attr:`WeightingConfig.preset`)
      - EFCC2020 catalog debiasing enabled
        (:attr:`DebiasingConfig.enabled`)
      - :attr:`SolveForParams.AUTO` (escalates 6→9 parameters on poor fit)
      - Adaptive outlier rejection, left to the engine to run
        (:attr:`RejectionConfig.enabled` is ``None``)
      - the engine's convergence tolerance, ``1e-10`` on the undamped step
        (:attr:`convergence_tol`), so that fits begun from different orbits
        end at the same one

    Every default is the engine's, on every channel; the one exception is the
    integration tolerance :attr:`epsilon`, ``1e-7`` here and ``1e-9`` in the
    engine.
    """

    # ── Shared (all OD entry points) ────────────────────────
    force_model: ForceModelTier = ForceModelTier.STANDARD
    epsilon: float = 1e-7
    """Adaptive GR15 truncation-error tolerance (relative b₆). Default ``1e-7``."""
    num_threads: int = 0
    """``0`` = use all available cores."""
    frame: Frame = Frame.ICRF
    weighting: "WeightingConfig" = field(default_factory=lambda: WeightingConfig())
    """Observation weighting pipeline. Default = enabled + EMPYREAN
    preset. See :class:`WeightingConfig` for full layered control."""
    debiasing: "DebiasingConfig" = field(default_factory=lambda: DebiasingConfig())
    """Catalog-bias-correction configuration. Default = EFCC2020
    standard resolution loaded from the engine's default data location.
    See :class:`DebiasingConfig`."""
    excluded_perturbers: list[Origin | str] = field(default_factory=list)
    """Bodies to omit from the perturber set. Pass :class:`Origin`
    instances (or canonical names). Useful when fitting an asteroid
    that the force model would otherwise include as a perturber,
    e.g. fitting Eros while excluding ``Origin.asteroid(433)``."""
    origin: OriginPolicy = field(default_factory=OriginPolicy)
    """Origin-policy selector. Default :attr:`OriginPolicyMode.AUTO`
    (heliocentric → geocentric Earth cascade). Set
    ``origin=OriginPolicy(mode=OriginPolicyMode.EXPLICIT, origin=Origin.EARTH)``
    to pin the pipeline to a specific central body for catalog
    satellites or regime-classified workflows."""

    # ── IOD (determine only) ────────────────────────────────
    iod: IODConfig = field(default_factory=IODConfig)

    # ── Differential correction ─────────────────────────────
    output_epoch: OutputEpoch = field(default_factory=OutputEpoch)
    max_iterations: int = 100
    convergence_tol: float = 1e-10
    """DC convergence tolerance, tested on the **undamped** Gauss-Newton
    step's quadratic form, the number published back as
    :attr:`DetermineResult.gn_step_qnorm`, NOT the μ-damped
    :attr:`DetermineResult.update_norm`, which this tolerance does not
    bound. The default is the engine's, ``1e-10``: the statistical ``1e-5``
    of the fit's own σ polished to the noise floor, so that where a fit ends
    does not depend on where it started."""
    allow_arc_truncation: bool = True
    """Allow the outward-expansion pipeline to truncate a sub-arc it
    cannot fit as one piece.

    Setting ``False`` makes an arc spanning a dynamical discontinuity
    FAIL loudly instead of delivering a fit of the reconcilable sub-arc
    with the rest tagged ``outside_arc``. Per-observation rejection is
    orthogonal and still runs, and under an ``AUTO`` origin policy the
    refusal feeds the origin cascade rather than surfacing; pin the
    origin to get a pure loud failure."""
    coorbital_enabled: bool = True
    """Master switch for the co-orbital IOD lane. Enabling it does not
    route ordinary objects through the lane; it still fires only when
    every co-orbitality gate passes."""
    solve_for: SolveForParams = SolveForParams.AUTO
    auto_escalation: AutoEscalationPolicy = field(default_factory=AutoEscalationPolicy)
    acceptability: AcceptabilityThresholds = field(default_factory=AcceptabilityThresholds)
    fit_station_biases: bool = False
    """Enable Schur-eliminated per-station RA/Dec bias fitting."""
    station_radec: StationRADecConfig = field(default_factory=StationRADecConfig)
    use_span_grouping: bool = False
    """Retired: span-grouped Jacobian reuse no longer exists. Must be
    ``False`` (the default); ``True`` is refused."""

    # ── Rejection ──────────────────────────────────────────
    rejection: RejectionConfig = field(default_factory=RejectionConfig)
    auto_force_model: bool = False
    """Auto-select force-model tier from IOD orbital elements."""
    output_representation: CovarianceRepresentation = CovarianceRepresentation.CARTESIAN
    solve_for_flags: SolveFor | None = None
    """Explicit per-axis wide solve request. When set, overrides the
    coarse :attr:`solve_for` and asks the engine for an ``Explicit``
    fit over the requested axes (Marsden / DT / AMRAT / thrust).
    ``None`` = use :attr:`solve_for`."""
    allow_unbracketed_maneuvers: bool = False
    """Permit solving a thrust Δv segment whose burn window is not
    bracketed by observations (the state absorbs it otherwise). Default
    ``False``, refuse loudly."""
    photometry: PhotometryConfig | None = None
    """Post-OD photometric fit. ``None`` (default) disables it; the fit
    runs after the orbit is solved and never touches the state."""
    uncertainty_method: UncertaintyMethodLike = UncertaintyMethod.FIRST_ORDER
    """Uncertainty method for the fitted covariance (same vocabulary as
    :func:`empyrean.propagate`). The OD fit is first-order by
    construction, so :attr:`UncertaintyMethod.FIRST_ORDER` (the default)
    is delivered and :attr:`UncertaintyMethod.AUTO` resolves to it,
    reported on :attr:`DetermineResult.resolved_method` and, for ``AUTO``,
    on :attr:`DetermineResult.warnings`. ``SECOND_ORDER`` / ``SIGMA_POINT``
    / ``MONTE_CARLO`` / ``GAUSSIAN_MIXTURE`` are refused by name (a
    :class:`ValueError` naming the method and ``determine``) rather than
    silently downgraded."""
    assess_expansion_validity: bool = field(default=False, kw_only=True)
    """Keyword-only. Form the expansion index of the row a fit delivers at a
    date outside its data hull. Default ``False``: only ``AUTO`` forms it, so a
    default fit does not pay for a second-order run. The index says whether the
    delivered first-order covariance still describes the distribution at that
    date; ``True`` costs one extra second-order propagation of the orbit, and
    with ``False`` the row's index reads ``no_curvature_propagated``. A date
    inside the hull is solved there and flies nothing, so the switch does
    nothing there. It never changes a delivered value."""
    seed_prior: str = field(default="starting_point", kw_only=True)
    """Keyword-only. What the variances a seed orbit declares mean to a
    determination: ``"starting_point"`` (default) reads nothing the seed declares
    as a prior; ``"parameters"`` reads every variance the seed's joint declares on a
    solved or considered non-state axis as that axis's prior (the fit is
    :math:`P = (H^\\top W H + \\Lambda)^{-1}`, the prior zero on the state, so the
    rows are counted once). A determination setting: ``"parameters"`` with no seed,
    with no solved or considered axis declaring a variance, or on
    :func:`~empyrean.refine` (whose prior is the whole joint) is refused by name.
    Any other value is a :class:`ValueError`."""

    def _to_wire_dict(self) -> dict[str, WireValue]:
        """Serialize to the nested dict shape the binding consumes.

        Internal, called by :func:`empyrean.determine` /
        :func:`empyrean.evaluate` / :func:`empyrean.refine` to marshal
        the config across the FFI boundary. For user-facing
        serialization (saving config to JSON, displaying it in a
        notebook, etc.), use :func:`dataclasses.asdict`.
        """
        if self.solve_for is SolveForParams.EXPLICIT:
            raise ValueError(
                "ODConfig.solve_for = SolveForParams.EXPLICIT is a result value, not a "
                "setting: DetermineResult.solve_for_used reports it when a fit solved an "
                "explicit set of axes. To ask for an explicit set, pass "
                "solve_for_flags=SolveFor(...) and leave solve_for at its default."
            )
        if self.use_span_grouping:
            raise ValueError(
                "ODConfig.use_span_grouping is retired: span-grouped Jacobian reuse no "
                "longer exists; leave it False"
            )
        if self.max_iterations < 1:
            raise ValueError(
                f"ODConfig.max_iterations = {self.max_iterations} is refused: a fit takes "
                "at least one iteration. Leave the field at its default (100) to use the "
                "default."
            )
        wire: dict[str, WireValue] = {
            "force_model": _enum_value(self.force_model),
            "epsilon": self.epsilon,
            "num_threads": self.num_threads,
            "frame": _enum_value(self.frame),
            "weighting": _weighting_to_dict(self.weighting),
            "debiasing": _debiasing_to_dict(self.debiasing),
            "excluded_perturbers_naif": [_origin_to_naif(o) for o in self.excluded_perturbers],
            "origin": {
                "mode": _enum_value(self.origin.mode),
                "naif_id": (
                    _origin_to_naif(self.origin.origin) if self.origin.origin is not None else None
                ),
            },
            "iod": {
                "max_triplet_attempts": self.iod.max_triplet_attempts,
                "max_triplet_span_days": self.iod.max_triplet_span_days,
                "opposition_gap_days": self.iod.opposition_gap_days,
                "max_iod_arc_days": self.iod.max_iod_arc_days,
                "curvature_snr_threshold": self.iod.curvature_snr_threshold,
                "max_iod_fractional_sigma_a": self.iod.max_iod_fractional_sigma_a,
            },
            "output_epoch": {
                "mode": self.output_epoch.mode,
                # The wire carries MJD TDB (the engine scale); the explicit
                # epoch is converted to TDB here, at the FFI boundary.
                "mjd_tdb": (
                    float(self.output_epoch.epoch.mjd_tdb()[0])
                    if self.output_epoch.epoch is not None
                    else None
                ),
            },
            "max_iterations": self.max_iterations,
            "convergence_tol": self.convergence_tol,
            "allow_arc_truncation": self.allow_arc_truncation,
            "coorbital_enabled": self.coorbital_enabled,
            "solve_for": _enum_value(self.solve_for),
            "auto_escalation": {
                "reduced_chi2": self.auto_escalation.reduced_chi2,
                "at_ct_ratio": self.auto_escalation.at_ct_ratio,
                "min_arc_days": self.auto_escalation.min_arc_days,
                "min_n_obs": self.auto_escalation.min_n_obs,
            },
            "acceptability": {
                "reduced_chi2": self.acceptability.reduced_chi2,
                "rms_arcsec": self.acceptability.rms_arcsec,
                "at_ct_ratio": self.acceptability.at_ct_ratio,
                "min_arc_days": self.acceptability.min_arc_days,
                "fractional_sigma_a": self.acceptability.fractional_sigma_a,
                "min_selected_fraction": self.acceptability.min_selected_fraction,
                "min_selected_arc_fraction": self.acceptability.min_selected_arc_fraction,
                "max_trailing_gap_days": self.acceptability.max_trailing_gap_days,
            },
            "fit_station_biases": self.fit_station_biases,
            "station_radec": {
                "sigma_prior_arcsec": self.station_radec.sigma_prior_arcsec,
                "min_obs_per_station": self.station_radec.min_obs_per_station,
            },
            "use_span_grouping": self.use_span_grouping,
            "rejection": {
                "enabled": self.rejection.enabled,
                "kind": _enum_value(self.rejection.kind),
                "chi2_base": self.rejection.chi2_base,
                # Python alias `lambda_` keeps the keyword from
                # collising with the language; wire format uses bare
                # `lambda` so it round-trips through Rust unchanged.
                "lambda": self.rejection.lambda_,
                "max_threshold": self.rejection.max_threshold,
                "chi2_rej": self.rejection.chi2_rej,
                "chi2_rec": self.rejection.chi2_rec,
                "schedule": (
                    _enum_value(self.rejection.schedule)
                    if self.rejection.schedule is not None
                    else None
                ),
                "max_rejected_rows": self.rejection.max_rejected_rows,
            },
            "auto_force_model": self.auto_force_model,
            "output_representation": _enum_value(self.output_representation),
            "allow_unbracketed_maneuvers": self.allow_unbracketed_maneuvers,
            # Flat tag + per-variant slots, lowered through the one shared
            # helper the propagate path uses, so a method selects the same
            # engine variant on either seam.
            "uncertainty_method": _uncertainty_method_to_wire(self.uncertainty_method),
            "assess_expansion_validity": bool(self.assess_expansion_validity),
            "seed_prior": _seed_prior_name(self.seed_prior),
        }
        # Explicit per-axis solve request and photometry config are only
        # emitted when set; the Rust parser reads these keys only when
        # present, so their absence leaves the coarse `solve_for` /
        # photometry-off defaults untouched.
        if self.solve_for_flags is not None:
            wire["solve_for_flags"] = {
                "marsden": [d.value for d in self.solve_for_flags.marsden],
                "dt": self.solve_for_flags.dt.value,
                "amrat": self.solve_for_flags.amrat.value,
                "thrust": [d.value for d in self.solve_for_flags.thrust],
            }
        if self.photometry is not None:
            photometry: dict[str, WireValue] = {
                "model": _enum_value(self.photometry.model),
                "sigma_lightcurve": self.photometry.sigma_lightcurve,
                "include_rejected": self.photometry.include_rejected,
                "max_irls_iterations": self.photometry.max_irls_iterations,
                "huber_k": self.photometry.huber_k,
            }
            # Emitted only when supplied, so the Rust parser leaves the fit
            # on the MPC Magnitude Bands table otherwise. Each entry is an
            # ``[offset_to_v, sigma]`` pair the PyO3 bridge reads back.
            if self.photometry.band_conversions is not None:
                bands: dict[str, WireValue] = {}
                for code, pair in self.photometry.band_conversions.items():
                    offset, sigma = pair
                    bands[code] = [float(offset), float(sigma)]
                photometry["band_conversions"] = bands
            wire["photometry"] = photometry
        return wire


def _seed_prior_name(value: object) -> str:
    """The wire name of a seed-prior setting; anything else is refused by name."""
    if value in ("starting_point", "parameters"):
        return str(value)
    raise ValueError(f"ODConfig.seed_prior must be 'starting_point' or 'parameters', got {value!r}")


def _weighting_to_dict(w: WeightingConfig) -> dict[str, WireValue]:
    """Serialize a :class:`WeightingConfig` to the wire dict the
    PyO3 bridge expects."""
    nightly_indices = [
        i
        for i, layer in enumerate(w.additional_layers)
        if layer.kind == WeightingLayerKind.NIGHTLY_DEWEIGHTING
    ]
    if len(nightly_indices) > 1:
        raise ValueError(
            f"WeightingConfig.additional_layers contains "
            f"{len(nightly_indices)} NIGHTLY_DEWEIGHTING layers (at indices "
            f"{nightly_indices}); each additional pass compounds the "
            f"per-night 1/sqrt(N) de-weighting multiplicatively; include "
            f"exactly one."
        )
    return {
        "enabled": w.enabled,
        "preset": _enum_value(w.preset),
        "default_sigma_arcsec": w.default_sigma_arcsec,
        "sigma_policy": _enum_value(w.sigma_policy) if w.sigma_policy is not None else None,
        "additional_layers": [_weighting_layer_to_dict(layer) for layer in w.additional_layers],
        "preset_nightly": w.preset_nightly,
        "noise_model": w.noise_model.to_wire(),
        "covariance_information": _enum_value(w.covariance_information),
    }


def _weighting_layer_to_dict(layer: WeightingLayer) -> dict[str, WireValue]:
    # Emit only the fields the layer's kind reads: the binding rejects
    # inapplicable fields loudly (strict per-kind validation), and a
    # nightly layer must not smuggle inert ObservatoryRule scoping
    # across the wire.
    if layer.kind == WeightingLayerKind.NIGHTLY_DEWEIGHTING:
        return {
            "kind": _enum_value(layer.kind),
            "max_gap_days": layer.max_gap_days,
            "nightly_scope": _enum_value(layer.nightly_scope),
            "nightly_scheme": _enum_value(layer.nightly_scheme),
        }
    return {
        "kind": _enum_value(layer.kind),
        "obs_code": layer.obs_code,
        "sigma": list(layer.sigma) if layer.sigma is not None else None,
        "sigma_scope": _enum_value(layer.sigma_scope),
        "noise_model": layer.noise_model.to_wire() if layer.noise_model is not None else None,
        # The wire carries the time range as MJD TDB (the engine scale);
        # convert the scale-carrying endpoints here, at the FFI boundary.
        "start_epoch_mjd_tdb": (
            float(layer.start_epoch.mjd_tdb()[0]) if layer.start_epoch is not None else None
        ),
        "end_epoch_mjd_tdb": (
            float(layer.end_epoch.mjd_tdb()[0]) if layer.end_epoch is not None else None
        ),
        "scale": layer.scale,
    }


def _debiasing_to_dict(d: DebiasingConfig) -> dict[str, WireValue]:
    return {
        "enabled": d.enabled,
        "resolution": _enum_value(d.resolution),
        "bias_dat_path": d.bias_dat_path,
    }


def _enum_value(v: Enum | str) -> str:
    """Accept either an Enum or a bare string; return a string."""
    return str(v.value) if isinstance(v, Enum) else str(v)


def _origin_to_naif(o: Origin | str) -> int:
    """Internal, resolve an :class:`Origin` (or canonical name) to the
    integer body code the binding wire format uses."""
    from empyrean._convert import origin_to_naif

    return origin_to_naif(o)


# ── Result types ─────────────────────────────────────────────

# Re-export StationBiases at the result module so callers can import
# it alongside the other OD types.
__all__ = []

# Any of the four orbit flavors that can come back from a determine /
# refine, depending on `ODConfig.output_representation`.
OrbitsTable = CartesianOrbits | KeplerianOrbits | CometaryOrbits | SphericalOrbits


@dataclass
class EvaluateResult:
    """Result of orbit evaluation (residuals only, no fitting)."""

    observations: ObservationResults
    summary: ResidualSummary
    od_warnings: "list[ODWarning]" = field(default_factory=list)
    """What the evaluation warns about, typed: the entry conversion of the
    orbit and the check of its thrust record. Empty when none."""
    not_debiased: dict[str, int] = field(default_factory=dict)
    """How many fitted optical rows were not debiased, by reason name. Empty
    when every fitted optical row was debiased."""


@dataclass
class SolvedCovariance:
    """Full tagged solved-parameter covariance from a wide OD fit.
    Mirrors ``empyrean::SolvedCovariance``.

    :attr:`matrix` is the real solved covariance, sized
    ``width × width``; parameters are located by the slot fields, never
    by width (width 9 is Marsden-only OR one thrust segment). Canonical
    order is ``[state 6 | Marsden 3 | DT 1 | AMRAT 1 | thrust 3×k]``. The
    Δv axes are integration-frame components (see
    :attr:`DetermineResult.dv_frame`).
    """

    matrix: np.ndarray
    """The solved covariance, shaped ``(width, width)``."""
    width: int
    """Solved width (6..=17 under the current engine)."""
    marsden_slots: list[int | None]
    """Column of each Marsden coefficient (A1, A2, A3); ``None`` for a
    coefficient the fit did not solve."""
    dt_slot: int | None
    """Column of the DT scalar, when DT was solved."""
    amrat_slot: int | None
    """Column of the AMRAT scalar, when AMRAT was solved."""
    thrust_slots: list[tuple[int, int, int]]
    """Column triples of each fitted thrust Δv segment (one
    ``(i, i+1, i+2)`` per solved segment). Empty when no thrust was
    solved."""


@dataclass
class BandStat:
    """Per-band photometric fit statistics. Mirrors ``empyrean::BandStat``."""

    band: str
    """Photometric band tag."""
    n: int
    """Number of observations in this band."""
    offset_applied: float
    """Band→V offset applied (mag)."""
    mean_residual: float
    """Mean residual in V (mag)."""
    rms: float
    """RMS residual in V (mag)."""


@dataclass
class GateRecord:
    """One model-ladder gate decision from the photometric fit. Mirrors
    ``empyrean::GateRecord``."""

    model: PhotometryModel
    """Model the gate evaluated."""
    passed: bool
    """Whether the model was admitted."""
    reason: str
    """Human-readable gate reason."""


@dataclass
class PhotometryResult:
    """Post-OD photometric solution: an H/G fit over the arc's
    magnitudes, run after the orbit is solved. Mirrors
    ``empyrean::PhotometryResult``.

    Photometry has no astrometric partials, so it never touches the
    state. H carries honest σ via :attr:`covariance`.
    """

    h: float
    """Fitted absolute magnitude H (mag)."""
    slope1: float
    """First slope parameter (G / G12 / G1 by model)."""
    slope2: float
    """Second slope parameter (G2 for HG1G2; unused otherwise)."""
    covariance: np.ndarray | None
    """Parameter covariance over (H, slope1, slope2), shaped ``(3, 3)``
    when available. ``None`` otherwise."""
    model_used: PhotometryModel
    """Model actually fitted (never :attr:`PhotometryModel.AUTO`)."""
    reduced_chi2: float
    """Reduced χ² of the photometric fit over its used magnitudes."""
    constraint_active: bool
    """Whether a simplex constraint was active on the fitted slopes."""
    n_mags_used: int
    """Magnitudes used in the fit."""
    n_mags_rejected_photometric: int
    """Magnitudes rejected by the photometric outlier pass."""
    n_obs_without_mags: int
    """Observations carrying no magnitude."""
    n_mags_from_astrometric_selected: int
    """Magnitudes drawn from astrometrically-selected observations."""
    n_mags_from_astrometric_rejected: int
    """Magnitudes drawn from astrometrically-rejected observations."""
    alpha_min_deg: float
    """Minimum phase angle of the fitted magnitudes (deg)."""
    alpha_max_deg: float
    """Maximum phase angle of the fitted magnitudes (deg)."""
    alpha_span_deg: float
    """Phase-angle span of the fitted magnitudes (deg)."""
    per_band: list[BandStat]
    """Per-band statistics."""
    gates: list[GateRecord]
    """Model-ladder gate records."""
    n_mags_dropped_unconvertible: int
    """Magnitudes excluded from the fit because their photometric band
    has no adopted V-band conversion (unknown/unspecified band codes,
    comet total/nuclear magnitudes). Never silent: each exclusion is
    counted here and the distinct offending band codes are listed in
    :attr:`dropped_bands`. The observations' astrometry is
    unaffected."""
    dropped_bands: list[str]
    """Distinct band codes that were dropped, sorted."""


@dataclass
class TrustGateEvent:
    """The intervening event named by an ``encounter_intervenes``
    covariance-trust verdict."""

    kind: str
    """``"close_approach"`` or ``"high_nonlinearity"``."""
    epoch: Epochs
    """Epoch of the event as a single-row :class:`~empyrean.Epochs`, in the
    OD result's scale (UTC, following the observations), an engine-found
    instant carrying its scale as data."""
    body: str | None = None
    """Name of the approached body (close-approach events only)."""
    distance_au: float | None = None
    """Approach distance at the signal (au; close-approach only)."""
    nonlinearity: float | None = None
    """Nonlinearity ratio at the crossing (high-nonlinearity only)."""
    threshold: float | None = None
    """Threshold the nonlinearity exceeded (high-nonlinearity only)."""


@dataclass
class CovarianceTrust:
    """Event-aware trust verdict on the delivered covariance, evaluated
    over its validity window on the converged orbit.

    ``trusted``: no intervening close approach and a 6-state solve; the
    linear covariance may be used as delivered. ``encounter_intervenes``:
    a close approach (or high-nonlinearity crossing) lies inside the
    window; do not extrapolate the linear covariance across it;
    escalate to nonlinear uncertainty propagation (second-order when
    :attr:`second_order_recoverable`, otherwise sampling).
    ``weakly_determined_high_n``: the fit solved more than the 6-state,
    so the delivered 6×6 is a marginal of a wider fit (conservative
    flag). A ``DetermineResult.covariance_trust`` of ``None`` means the
    call path ran no gate; absence of a verdict is not trust."""

    verdict: str
    """``"trusted"`` / ``"encounter_intervenes"`` /
    ``"weakly_determined_high_n"``."""
    solved_width: int | None = None
    """Solved-for width of the fit the verdict refers to (absent for
    ``trusted``)."""
    second_order_recoverable: bool | None = None
    """Whether a second-order state-only correction can recover the
    encounter (``encounter_intervenes`` only)."""
    event: TrustGateEvent | None = None
    """The earliest intervening event (``encounter_intervenes``
    only)."""


@dataclass
class StallDelivery:
    """The numbers behind a fit delivered by the stable-stall acceptance:
    one whose final solve latched no convergence criterion but was
    stationary to a small fraction of its own formal σ, with χ² clearing
    the fit-quality bars.

    Present as :attr:`DetermineResult.stall_delivery` exactly when
    :attr:`DetermineResult.termination` is ``"stalled_delivered"``.
    ``None`` is the ordinary case; a consumer that wants the strict
    convergence contract checks for it."""

    underlying_stop: str
    """What the SOLVER reported before the acceptance overrode the
    verdict, always ``"damping_exhausted"`` or
    ``"inner_trials_exhausted"``, the only two stops the acceptance
    considers. Kept beside :attr:`DetermineResult.termination` so the
    delivery's verdict and the solver's own are both readable and
    neither is inferred from the other."""
    gn_qnorm: float
    """q of the undamped Gauss-Newton step at the delivered iterate, the
    quantity ``convergence_tol`` bounds and did not bound here. ``√q`` is
    the remaining step in the fit's own formal σ."""
    convergence_tol: float
    """The **resolved** tolerance the stall was judged against.

    Delivered because :attr:`ODConfig.convergence_tol` carries a "use the
    engine default" sentinel, so the value actually enforced is not
    recoverable from the config that was passed in."""
    optical_reduced_chi2: float
    """Reduced χ² of the OPTICAL family alone at the delivered iterate.

    The full objective's reduced χ² and the bar both were held to are
    already on :attr:`DetermineResult.acceptability`, and the delivery's
    μ and iteration count are already
    :attr:`DetermineResult.mu_final` and
    :attr:`DetermineResult.final_solve_iterations`, a stall-delivered
    fit's final solve IS the stalled solve."""

    @property
    def step_sigmas(self) -> float:
        """The remaining undamped Gauss-Newton step in units of the fit's
        own formal 1σ, ``√q``, the number to quote when saying how far
        from stationary the delivered iterate is."""
        return float(np.sqrt(self.gn_qnorm))


@dataclass
class ODWarning:
    """One non-fatal condition a fit reports about itself, typed.

    ``kind`` is a stable snake_case name and selects the fields that are set;
    every field that does not apply to the kind is ``None``, never zero.

    ``masked_slot_cross_dropped``
        ``orbit_id``, ``slot``, ``n_terms``
    ``auto_uncertainty_resolved_to_first_order``
        (none)
    ``engine_warning``
        ``stage``, ``name``, ``detail``, and ``orbit_id`` when it names one
    ``photometric_fit_failed``
        ``reason``, ``detail``
    ``prior_dropped_as_inconsistent``
        ``orbit_id``, ``group_index``, ``detail``
    ``rejection_cap_reached``
        ``removed``, ``still_over_gate``
    ``earth_capture_undetermined``
        ``orbit_id``, ``detail``
    ``stated_sigma_rule_skipped``
        ``obs_code``, ``n_rows``
    ``multiple_solutions``
        ``count``
    ``seed_gate_softened``
        ``threshold``, ``window_rows``, ``arc_rows``, and ``quantity`` and
        ``fractional_sigma`` when the gate read one
    ``arc_block_discarded``
        ``from_mjd_tdb``, ``to_mjd_tdb``, ``rows``, ``nights``, ``reasons``
    ``capture_check_failed``
        ``name`` (the failure's variant), ``detail``
    ``output_epoch_auto_resolved_as_mid_arc``
        ``orbit_id``, ``detail`` (why the rule could not read the arc; the
        output epoch is the middle of the arc, still inside the data)
    ``covariance_trust_not_judged``
        ``orbit_id``, ``detail`` (why the trust gate could not run; the
        covariance is neither trusted nor flagged, which is not a statement
        that it is good)
    ``radar_row_untestable``
        ``row``, ``leverage``, ``minimal_detectable_bias`` (infinite when the
        row leaves no redundancy to read a residual from)
    ``radar_misfit_not_removed``
        ``row_ids``, ``worst_q``, ``strikes``, ``tracks``
    ``radar_rows_inseparable``
        ``row_ids`` (the worst first), ``rho`` (aligned with ``row_ids``),
        ``tracks``
    ``every_radar_row_removed``
        ``row_ids``
    ``radar_blunders_ambiguous``
        ``row_ids`` (removed), ``other_row_ids`` (the rows the data may as well
        take out instead), ``tracks``
    ``radar_removals_could_be_missing_force``
        ``row_ids``, ``tracks``, ``chi2_every_row_in``, ``bar_every_row_in``,
        ``refine`` (``True`` when a refine raised it: a refine never escalates
        to a wider model)
    ``prior_used_untested``
        ``orbit_id``, ``group_index``, ``axes_without_prior``: a determination
        was solved with the supplied prior and the data could not test it
    ``unrecognized``
        (none; the message states it)
    """

    kind: str
    """The warning's kind."""
    message: str
    """The engine's message for the whole warning."""
    variant: str | None = None
    """The engine's own name for the warning variant, set on every warning
    including one this release has no ``kind`` for."""
    orbit_id: str | None = None
    slot: int | None = None
    n_terms: int | None = None
    stage: str | None = None
    name: str | None = None
    """For ``engine_warning``: the relayed propagation warning's variant name."""
    reason: str | None = None
    """For ``photometric_fit_failed``: the failure's variant name."""
    detail: str | None = None
    group_index: int | None = None
    removed: int | None = None
    still_over_gate: int | None = None
    obs_code: str | None = None
    n_rows: int | None = None
    count: int | None = None
    quantity: str | None = None
    """For ``seed_gate_softened``: ``"semi_major_axis"`` or
    ``"perihelion_distance"``; ``None`` when the gate read none."""
    fractional_sigma: float | None = None
    threshold: float | None = None
    window_rows: int | None = None
    arc_rows: int | None = None
    from_mjd_tdb: float | None = None
    """For ``arc_block_discarded``: where the discarded stretch begins (MJD TDB)."""
    to_mjd_tdb: float | None = None
    """For ``arc_block_discarded``: where it ends (MJD TDB)."""
    rows: int | None = None
    """For ``arc_block_discarded``: the removed rows inside it."""
    nights: int | None = None
    """For ``arc_block_discarded``: the nights they fall on."""
    reasons: list[dict[str, Any]] | None = None
    """For ``arc_block_discarded``: each rejection reason (``reason``, a name,
    ``None`` for a removed row with no rejection decision) with its ``rows``,
    most rows first."""
    row: str | None = None
    """For ``radar_row_untestable``: the row's observation id."""
    leverage: float | None = None
    minimal_detectable_bias: float | None = None
    """For ``radar_row_untestable``: seconds for a delay, hertz for a Doppler shift."""
    row_ids: list[str] | None = None
    """The radar rows' observation ids the warning names."""
    other_row_ids: list[str] | None = None
    """For ``radar_blunders_ambiguous``: the rows that explain the data as well."""
    rho: list[float] | None = None
    """For ``radar_rows_inseparable``: each row's correlation with the worst row's."""
    worst_q: float | None = None
    strikes: int | None = None
    tracks: int | None = None
    chi2_every_row_in: float | None = None
    bar_every_row_in: float | None = None
    refine: bool | None = None
    """For ``radar_removals_could_be_missing_force``: ``True`` when a refine
    raised it (a refine never escalates to a wider model)."""
    axes_without_prior: list[str] | None = None
    """For ``prior_used_untested``: the axes the supplied prior leaves without
    a prior, by name."""

    def __str__(self) -> str:
        return self.message


class NonGravSignificanceTest(str, Enum):
    """Which test judged a wider (non-gravitational) fit."""

    CAPPED_LIKELIHOOD_RATIO = "capped_likelihood_ratio"
    """The capped likelihood ratio of the gravity-only and the wider fit on one row set."""
    WALD = "wald"
    """The Wald test of the solved coefficients against zero."""
    UNRECOGNIZED = "unrecognized"
    """A test a newer engine reports that this release has no name for."""


class PriorOutcome(str, Enum):
    """What the fit did with the prior it was handed."""

    UNUSED = "unused"
    """No prior was given."""
    APPLIED = "applied"
    """The prior constrained the fit."""
    DROPPED_AS_INCONSISTENT = "dropped_as_inconsistent"
    """The prior disagreed with the data and was dropped."""


class NuisanceColumnKind(str, Enum):
    """What a nuisance column is."""

    TT_MINUS_UT1_WINDOW = "tt_minus_ut1_window"
    STATION_RA = "station_ra"
    STATION_DEC = "station_dec"
    STATION_TIMING = "station_timing"


class NuisanceUnit(str, Enum):
    """The unit of a nuisance column."""

    SECONDS = "s"
    ARCSEC = "arcsec"


class OffsetConditioning(str, Enum):
    """How the orbit fit treated a TT minus UT1 offset."""

    MARGINALIZED = "marginalized"
    FIXED = "fixed"


@dataclass
class NonGravSignificance:
    """The fit's judgement of whether a wider (non-gravitational) fit was
    warranted. Every value the engine did not form is ``None``, never zero."""

    test: NonGravSignificanceTest
    statistic: float | None
    """The test statistic; ``None`` when the test could not be formed."""
    critical: float | None
    level: float
    """Significance level of the critical value."""
    coefficients: int
    """Coefficients the wider fit solved."""
    scale: float | None
    radar_scale: float | None
    """Radar variance scale; ``None`` when there were no radar rows."""
    cap: float | None
    narrow_score: float | None
    wide_score: float | None
    rows: int
    coefficient_snr: list[float | None]
    """Signal-to-noise of the three coefficients (A1, A2, A3), ``None`` where unsolved."""
    unscored: str | None
    """The stable tag of why the test could not be formed (``"row_count"``,
    ``"covariance"``, ...); ``None`` when it was formed."""
    unscored_message: str | None
    delivered: bool
    """Whether the wider fit was the one delivered."""


@dataclass
class CaptureCheck:
    """Whether the fitted orbit is bound to a planet. ``kind`` is ``"bound"``
    (``body_naif_id``, ``epoch_mjd_tdb`` and ``found`` -- ``"fit_epoch"``,
    ``"capture_event"`` or ``"arc_end"`` -- are set), ``"not_bound"`` or
    ``"failed"`` (``failure`` names the variant, ``detail`` is its text; the
    gravity-only fit is delivered)."""

    kind: str
    body_naif_id: int | None = None
    epoch_mjd_tdb: float | None = None
    found: str | None = None
    failure: str | None = None
    detail: str | None = None


@dataclass
class MagnitudeCheck:
    """The brightness check that bounds A1."""

    h: float
    sigma_h: float
    min_diameter_m: float
    max_a1: float
    cr_area_to_mass: float


@dataclass
class CandidateModel:
    """A model the selection fitted: ``kind`` is ``"gravity_only"`` or
    ``"radial"`` (the Marsden-Sekanina law ``alpha``, ``r0``, ``m``, ``n``,
    ``k`` are set)."""

    kind: str
    alpha: float | None = None
    r0: float | None = None
    m: float | None = None
    n: float | None = None
    k: float | None = None


@dataclass
class NonGravCandidate:
    """A candidate beyond gravity and what came of it. ``outcome`` is
    ``"kept"``, ``"not_significant"``, ``"refused"`` (``refusal`` names why:
    ``"statistics_disagree"`` with ``likelihood_ratio`` and ``wald``,
    ``"implausible_magnitude"`` with ``magnitude``, ``"brightness_unknown"``
    with ``reason`` and ``detail``, ``"unscored"`` with ``detail``, or
    ``"correlation_scale_unavailable"``) or ``"did_not_converge"``
    (``non_convergence`` is ``"fit"`` with ``reason`` and ``detail``, or
    ``"not_settled"`` with ``refits``)."""

    model: CandidateModel
    outcome: str
    fits: int
    refusal: str | None = None
    non_convergence: str | None = None
    likelihood_ratio: float | None = None
    wald: float | None = None
    magnitude: MagnitudeCheck | None = None
    reason: str | None = None
    detail: str | None = None
    refits: int | None = None


@dataclass
class RadialTest:
    """The test that decided whether the radial candidate stays. Every value
    the engine did not form is ``None``, never zero."""

    likelihood_ratio: float
    one_sided: float
    c_hat_night: float
    c_hat_month: float
    c_hat: float
    statistic: float
    wald: float
    critical: float
    level: float
    a1: float
    sigma_a1: float
    scale: float
    radar_scale: float | None
    cap: float | None
    rows: int
    gravity_only_score: float
    radial_score: float
    magnitude: MagnitudeCheck | None


@dataclass
class NonGravSelection:
    """The record of the captured-object model: the capture check, every
    candidate beyond gravity, the radial test and the model delivered."""

    capture: CaptureCheck
    candidates: list[NonGravCandidate]
    gravity_only_fits: int
    gravity_only_refit_improved: bool
    solves: int
    delivered: CandidateModel
    test: RadialTest | None = None


@dataclass
class NightlyUsed:
    """The nightly layer a fit was weighted with."""

    scheme: NightlyScheme
    """The law the nights were deweighted by."""
    scope: NightlyScope
    """The rows the layer batched and deweighted."""
    max_gap_days: float
    """The gap (days) that separated two nights."""


@dataclass
class WeightingUsed:
    """What weighting a delivered fit used: the engine's record of the chain
    it weighted by, read back from the fit and not from the request."""

    table: str
    """The published table the station rules came from: ``"custom"``,
    ``"vfcc2017"`` or ``"empyrean"``."""
    table_revision: int | None
    """The revision of the empyrean station rules; ``None`` for any other table."""
    sigma_policy: SigmaPolicy
    """How a rule's σ combined with a stated one."""
    nightly: NightlyUsed | None
    """The nightly layer, or ``None`` when the chain had none."""


@dataclass(frozen=True)
class AutoRowBasis:
    """Why an ``Auto`` row carries the rung it does: its base rung, the
    close-approach window it lies in and what climbed it to Monte Carlo.

    ``base`` is ``"gate_closed"``, ``"outside_every_window"``,
    ``"inside_window"``, ``"after_split"`` or ``"seam_without_ladder"``;
    ``climb`` is ``"row_verdict"``, ``"component_verdict"``,
    ``"rows_past_possible_destruction"`` or
    ``"destruction_probability_not_measured"`` (a perigee of a captured object
    at which the moment rung has no disc, so the destruction probability there
    was not measured), or ``None`` when the row was certified.
    ``climb_destruction_probability`` is the best estimate and
    ``climb_destruction_probability_upper`` the bound the climb was decided on,
    equal to it unless the object is captured, or an encounter's target-plane
    covariance is stretched so far that its determinant is rounding error, when
    the bound also covers the minor axis the rounding hides. A value the engine
    did not form is ``None``, never zero.
    """

    base: str
    window_index: int | None = None
    climb: str | None = None
    climb_component: int | None = None
    climb_index: ExpansionIndex | None = None
    climb_encounter_epoch_mjd_tdb: float | None = None
    climb_body: str | None = None
    climb_destruction_probability: float | None = None
    climb_destruction_probability_upper: float | None = None

    @classmethod
    def _from_wire(cls, d: dict[str, Any]) -> "AutoRowBasis":
        index = None
        if d.get("climb_index_verdict") is not None:
            index = ExpansionIndex(
                verdict=str(d["climb_index_verdict"]),
                kind=d.get("climb_index_kind"),
                first=d.get("climb_index_first"),
                second=d.get("climb_index_second"),
            )
        return cls(
            base=str(d["base"]),
            window_index=d.get("window_index"),
            climb=d.get("climb"),
            climb_component=d.get("climb_component"),
            climb_index=index,
            climb_encounter_epoch_mjd_tdb=d.get("climb_encounter_epoch_mjd_tdb"),
            climb_body=d.get("climb_body"),
            climb_destruction_probability=d.get("climb_destruction_probability"),
            climb_destruction_probability_upper=d.get("climb_destruction_probability_upper"),
        )


@dataclass(frozen=True)
class PossibleDestruction:
    """The destruction probability of a posterior at one encounter on the way
    to a transported delivery: the probability that the object has already hit
    a body, or entered that body's modelled atmosphere, before the date, as the
    engine published it.

    ``destruction_probability`` is the best estimate of the probability that
    the object was destroyed at this encounter on its leg,
    :math:`1 - \\prod_j (1 - p_j)`, in :math:`[0, 1]`; NaN where it was not
    measured, which is not zero. ``destruction_probability_upper`` is a bound
    on it, equal to ``destruction_probability`` unless the object is captured,
    or an encounter's target-plane covariance is stretched so far that its
    determinant is rounding error, when the bound also covers the minor axis
    the rounding hides, and is what a decision reads.
    """

    body: str
    encounter_epoch_mjd_tdb: float
    destruction_probability: float
    destruction_probability_upper: float


@dataclass(frozen=True)
class Delivery:
    """How :attr:`DetermineResult.orbit` was delivered.

    A fit asked for a date outside its data is not solved there: it is solved
    at the epoch it resolves to when no date is asked
    (:attr:`DetermineResult.fit_epoch_mjd_tdb`) and the engine flies that
    posterior to the date. ``transported`` is ``False`` when the orbit was
    solved at the date. A transported delivery names the covariance ``kind``
    the row carries, why ``Auto`` chose it (``auto_basis``; ``None`` under an
    explicit method) and the destruction probability at each encounter on the
    way (``possible_destructions``; empty when the engine published none).
    """

    transported: bool
    kind: CovarianceKind | None = None
    auto_basis: AutoRowBasis | None = None
    possible_destructions: tuple[PossibleDestruction, ...] = ()

    @property
    def name(self) -> str:
        """``"solved"`` or ``"transported"``."""
        return "transported" if self.transported else "solved"


@dataclass
class CrAreaToMass:
    """The radiation-pressure coefficient times area over mass the delivered A1
    implies (m^2/kg), with its one-sigma uncertainty."""

    value: float
    sigma: float


@dataclass
class GeodesicDecline:
    """One reason the geodesic-acceleration correction was declined. ``kind``
    is the snake_case name; only the fields that kind carries are set."""

    kind: str
    stall_trials: int | None = None
    threshold: int | None = None
    width: int | None = None
    epoch_mjd_tdb: float | None = None
    impact_epoch_mjd_tdb: float | None = None
    egress_epoch_mjd_tdb: float | None = None
    body_naif_id: int | None = None
    bpc_loaded: bool | None = None


@dataclass
class GeodesicDeclines:
    """How often the geodesic-acceleration correction was declined, and why last."""

    count: int
    last: GeodesicDecline | None
    """The most recent reason; ``None`` exactly when :attr:`count` is 0."""


@dataclass
class RejectionScheduleRun:
    """Which removal schedule the fit's rejection ran."""

    kind: str
    """``"not_run"``, ``"worst_first"`` or ``"simultaneous"``."""
    from_pass: int | None = None
    violators_before: int | None = None
    """Simultaneous only: rows over the gate before the removal that set the
    schedule; ``None`` when the caller set it."""
    violators_after: int | None = None


@dataclass
class NuisanceColumn:
    """One nuisance parameter of a fit."""

    kind: NuisanceColumnKind
    window_index: int | None
    obs_code: str | None
    unit: NuisanceUnit


@dataclass
class NuisanceCovariance:
    """The joint covariance of a fit's nuisance parameters."""

    columns: list[NuisanceColumn]
    packed: np.ndarray
    """Lower triangle of the symmetric matrix, row-major."""
    solved_cross: np.ndarray
    """Row-major ``(n_columns, solved_width)`` covariance with the solved orbit parameters."""
    solved_width: int

    def matrix(self) -> np.ndarray:
        """The full symmetric ``(n_columns, n_columns)`` covariance."""
        n = len(self.columns)
        out = np.zeros((n, n))
        k = 0
        for i in range(n):
            for j in range(i + 1):
                out[i, j] = out[j, i] = self.packed[k]
                k += 1
        return out

    def cross(self) -> np.ndarray:
        """The ``(n_columns, solved_width)`` cross covariance."""
        return np.asarray(self.solved_cross).reshape(len(self.columns), self.solved_width)


@dataclass
class TTMinusUT1Offset:
    """The TT minus UT1 offset a fit solved for one window."""

    window_index: int
    window_start_mjd_ut: float
    window_end_mjd_ut: float
    offset_s: float
    sigma_s: float
    prior_sigma_s: float
    model_sigma_s: float
    common_fraction: float
    correlation_series: str
    correlation_resolution_days: float
    n_rows: int
    n_rows_fit: int
    significance: float | None
    method: str
    orbit_conditioning: OffsetConditioning
    nuisance_column: int


@dataclass
class AlternateSolution:
    """One other solution the initial orbit's window held, flown through the
    whole arc."""

    candidate: int
    """The candidate's index in the initial orbit's candidate list."""
    outcome: str
    """``"delivered"`` (a distinct solution; :attr:`fit` and
    :attr:`delta_chi2` are set), ``"same_solution"`` (the same orbit as one
    flown before it; :attr:`distance2` is set), ``"refused"`` (:attr:`message`
    is set) or ``"unrecognized"`` (an outcome a newer engine reports)."""
    delta_chi2: float | None = None
    """Delivered only: this fit's chi-square minus the delivered fit's; may be
    infinite."""
    distance2: float | None = None
    """Same-solution only: squared distance to the matched fit in weighted
    observation space."""
    fit: "DetermineResult | None" = None
    """Delivered only: the candidate's own fit of the whole arc."""
    message: str | None = None
    """Refused only: the refusal's message."""
    error: str | None = None
    """Refused only: the engine's error class, when it is an engine error."""


@dataclass
class DetermineResult:
    """Result of orbit determination: returned by both
    :func:`~empyrean.od.determine.determine` (full IOD + DC pipeline)
    and :func:`~empyrean.od.determine.refine` (Bayesian-prior fit
    against an existing orbit + covariance).

    Mirrors the Rust wrapper's ``empyrean::DetermineResult``.
    """

    orbit: OrbitsTable
    """Fitted orbit. Coordinate flavor matches
    :attr:`ODConfig.output_representation`. It is the DELIVERED row: solved at
    the date asked, or, for a date outside the data, the engine's flight of
    :attr:`posterior` to it (see :attr:`delivery`)."""
    posterior: OrbitsTable
    """The fit itself, at :attr:`fit_epoch_mjd_tdb`: the orbit a refit,
    :func:`~empyrean.od.determine.refine` or a plan takes as its prior. It is
    :attr:`orbit` bit for bit when :attr:`delivery` is solved. A transported
    :attr:`orbit` can be a sampled row (a survivors' moment with its mean
    offset), which a fit, a refine and a plan refuse as a prior."""
    fit_epoch_mjd_tdb: float
    """The epoch the fit was solved at (MJD TDB), the epoch of
    :attr:`posterior`. Everything the solve produced (residuals, summary,
    acceptability, station biases, nuisance covariance, offsets, photometry,
    the captured-object selection) is stated here."""
    delivery: Delivery
    """Whether :attr:`orbit` was solved at the date asked or flown from the
    posterior to it, by which method, why ``Auto`` chose it and the
    destruction probability at each encounter."""
    covariance_mean_offset: np.ndarray | None
    """The mean of the delivered distribution minus the nominal state of
    :attr:`orbit` (position au, velocity au/day) when the delivered row carries
    a first moment beside its covariance; the covariance is then central about
    the nominal plus this offset. ``None`` on a solved delivery and on a
    first-order transport."""
    observations: ObservationResults
    """Per-observation residuals + rejection / influence diagnostics."""
    summary: ResidualSummary
    iterations: int
    update_norm: float
    """**NOT the quantity :attr:`ODConfig.convergence_tol` bounds.** The
    μ-DAMPED last ACCEPTED step's q-norm, the size of the step the
    solver actually took, after Levenberg-Marquardt damping.

    The tolerance is tested on the *undamped* Gauss-Newton step, reported
    as :attr:`gn_step_qnorm`. The two are incomparable in BOTH
    directions: a converged fit routinely reports an ``update_norm``
    orders of magnitude ABOVE ``convergence_tol`` (damping is light near
    the optimum, so the step taken is large), while a solve thrashing to
    ``"damping_exhausted"`` reports one orders of magnitude BELOW it (μ
    has crushed every step to nothing). Read :attr:`termination` and
    :attr:`gn_step_qnorm` for convergence, or :attr:`acceptability` for
    the fit-quality verdict.

    A fit with nuisance parameters (per-station biases) runs the same
    solver on the Schur-reduced normal equations, and this is the same
    quantity for that solve.

    Exactly ``0.0`` with :attr:`accepted_steps` ``== 0`` means the solver
    latched a criterion at its STARTING point and never accepted a step:
    the incoming iterate was already stationary. It does not mean "a step
    of size zero was taken"."""
    converged: bool
    covariance: np.ndarray
    """Fitted 6×6 state covariance, in :attr:`covariance_representation`."""
    covariance_representation: CovarianceRepresentation
    covariance_9x9: np.ndarray | None
    """Full 9×9 covariance over (state, A1, A2, A3) when solving for non-grav."""
    non_grav_delta: np.ndarray | None
    """Cumulative non-grav corrections (ΔA1, ΔA2, ΔA3) when present."""
    rejection_passes: int
    num_oppositions_fit: int
    force_model_used: ForceModelTier
    solve_for_used: SolveForParams
    acceptability: AcceptabilityReport
    station_biases: StationBiases
    """Per-station fitted nuisance biases when
    :attr:`ODConfig.fit_station_biases` was active. Empty quivr table
    otherwise."""
    solved_covariance: SolvedCovariance | None
    """Full tagged solved-parameter covariance when the fit solved any
    wide axis (Marsden / DT / AMRAT / thrust). ``None`` for a state-only
    fit; read it, not the width, to locate solved parameters."""
    dt_delta: float | None
    """Cumulative non-grav time-delay correction ΔDT (days), when DT was
    solved. ``None`` otherwise."""
    amrat_delta: float | None
    """Cumulative SRP AMRAT correction (m²/kg), when AMRAT was solved.
    ``None`` otherwise."""
    thrust_delta_m_per_s: np.ndarray | None
    """Per-segment fitted thrust Δv (m/s), shaped ``(k, 3)`` and
    expressed in :attr:`dv_frame`, one row per declared segment (a segment the
    fit did not solve is a row of NaN). ``None`` when no thrust was solved."""
    dv_frame: str | None
    """The frame the thrust Δv components (and the returned orbit's burn
    corrections) are stated in: ``"icrf"`` or ``"ecliptic_j2000"``, the frame
    the caller's thrust record named. ``None`` when no thrust was solved."""
    orbit_dv_corrections: list[tuple[float, float, float]]
    """The Δv corrections (au/day) on the thrust record of the returned orbit,
    one per declared segment, stated in :attr:`dv_frame`: a solved segment
    holds the solved correction, any other the correction as given. Empty when
    the fit carried no thrust record."""
    photometry: PhotometryResult | None
    """Post-OD photometric solution when photometry was requested and
    ran. ``None`` otherwise."""
    covariance_trust: CovarianceTrust | None
    """Event-aware trust verdict on the delivered covariance. ``None``
    when the call path ran no trust gate; absence of a verdict is not
    trust."""
    dispositions: SolveFor
    """What the fit actually did with each parameter axis.

    The partition the engine ran, not the one that was requested: an
    axis can be requested and then not opened. Read this rather than
    :attr:`solve_for_used` to learn whether an axis was *considered* (
    not estimated, but contributing its prior uncertainty to the
    posterior through its measurement partials), because a solved
    covariance's slot tags record only what occupied a column, and a
    considered axis occupies none.

    It is also what tells you whether re-attaching a prior to an axis
    would double-count it."""
    warnings: list[str]
    """Covariance the fit was given and deliberately did not use.

    Delivered as payload rather than written to a log, because a dropped
    prior cross term changes how the σ for that slot should be read.
    Empty when the fit used everything it was given."""
    termination: str | None
    """Which criterion ended the solve that produced the published state,
    as a stable lowercase tag: ``"gradient_tolerance"``,
    ``"step_tolerance"``, ``"cost_tolerance"``, ``"noise_floor"``,
    ``"stalled_delivered"`` (the fit is delivered as converged),
    ``"max_iterations"``, ``"damping_exhausted"``,
    ``"inner_trials_exhausted"`` (it is not), or ``"unrecognized"`` for
    a stop this build cannot name. ``"noise_floor"`` is a fit standing at
    its floor above ``convergence_tol``: its step decrement is within the
    statistical tolerance of \\(10^{-5}\\) and no longer contracts.

    ``None`` only on a result that did not come from a solver run; every
    fit this package delivers names its stop. An unrecognized stop is
    ``"unrecognized"`` rather than ``None``: a stop that fired but cannot
    be named is not the same as no stop at all."""
    gn_step_qnorm: float | None
    """Quadratic form of the **undamped** Gauss-Newton step, the only
    number here comparable to :attr:`ODConfig.convergence_tol`, and the
    one the solver's step test is decided on. ``√q`` is the remaining
    step measured in the fit's own formal σ.

    ``q <= convergence_tol`` is guaranteed only under
    ``"step_tolerance"``. Under ``"noise_floor"`` it is at or under the
    statistical tolerance of \\(10^{-5}\\); under the gradient, cost and
    stall verdicts the fit is delivered as converged with ``q``
    legitimately above the tolerance.

    It is the remaining step at the delivered point, from solving the
    system there undamped; on a fit with nuisance parameters that system
    is the Schur-reduced one.

    ``None`` when the undamped system was singular at the returned point,
    or on a result that did not come from a solver run."""
    mu_final: float | None
    """Levenberg-Marquardt damping at termination. Large μ beside a small
    :attr:`update_norm` is the signature of a stalled solve rather than a
    converged one.

    Every solver run reports it, whatever the fit solves for; ``None``
    only on a result that did not come from a solver run."""
    accepted_steps: int
    """Steps the solve actually ACCEPTED: trials that passed the
    gain-ratio test and moved the iterate.

    ``0`` says the solver latched a criterion at its starting point and
    never moved: the incoming orbit was already stationary for this
    observation set. That is what disambiguates :attr:`update_norm`'s
    ``0.0`` sentinel. Counted per SOLVE, so it describes the same solve
    as :attr:`final_solve_iterations`, never a total across the
    rejection-refit passes."""
    final_solve_iterations: int | None
    """Iterations spent by the solve that produced the published state,
    the one :attr:`update_norm`, :attr:`termination`,
    :attr:`gn_step_qnorm` and :attr:`accepted_steps` all describe.

    Additive disambiguator for :attr:`iterations`, whose composition
    varies by entry point; this one never does. ``None`` on a result that
    did not come from a solver run."""
    stall_delivery: StallDelivery | None
    """Set when this fit was delivered by the stable-stall acceptance
    rather than by a convergence criterion; see :class:`StallDelivery`.

    ``None`` is the ordinary case. A consumer that wants the strict
    convergence contract checks ``stall_delivery is None``."""
    od_warnings: list[ODWarning]
    """The conditions on :attr:`warnings`, typed: same order, same length,
    each with its kind, the numbers it carries and the engine's message."""
    alternate_solutions: list[AlternateSolution] | None
    """The other solutions the initial orbit's window held, flown through the
    whole arc. A list (empty when the window held one solution) on a batch
    :func:`~empyrean.determine`; ``None`` on a path that does not look for
    them (:func:`~empyrean.refine`, a session fit), so an empty list always
    means "looked and found none"."""
    non_grav_significance: NonGravSignificance | None
    """The judgement of a wider (non-gravitational) fit, or ``None`` when no
    such fit was judged."""
    geodesic_declines: GeodesicDeclines
    """How often the geodesic-acceleration correction was declined, and the last reason."""
    rejection_schedule: RejectionScheduleRun
    """The removal schedule the fit's rejection ran."""
    prior_outcome: PriorOutcome
    """What the fit did with the prior it was handed."""
    nuisance_covariance: NuisanceCovariance | None
    """The joint covariance of the nuisance parameters; ``None`` when none were solved."""
    tt_minus_ut1_offsets: list[TTMinusUT1Offset]
    """The TT minus UT1 window offsets solved (empty when none)."""
    non_grav_model_source: NonGravModelSource | None
    """Where the delivered non-gravitational law came from; ``None`` when the
    delivered fit carries no :math:`A_1, A_2, A_3`. This field and the five that
    follow are returned by :func:`~empyrean.determine`, :func:`~empyrean.refine`
    and every :class:`~empyrean.Session` fit, single or batch, and are written
    to the ``fit_summary`` file. :func:`~empyrean.evaluate` returns residuals
    only: it fits nothing, so it has no value for any of them."""
    non_grav_model_comparison: NonGravModelComparison | None
    """The two-law comparison an ``Auto`` fit ran: per-family scores, the summed
    scaled difference, the threshold and the verdict. ``None`` when none ran."""
    gn_rescues: int
    """Undamped Gauss-Newton restarts the delivered fit took across its solves
    to step out of damping-exhausted stops. ``0`` is a real zero: the rescue
    never fired."""
    ladder_merges: list[LadderMerge]
    """The merges the outward ladder made before its first fit, in order. Empty
    when the first set stood alone and on every path that is not the outward
    ladder."""
    truncation_escalation: ArcTruncationEscalation | None
    """What the arc-truncation policy read, tried and delivered. ``None`` when
    the policy never looked (:func:`~empyrean.refine`, a session fit, a fit that
    fixed its width), which is not "the fit abandoned nothing"."""
    alternate_law_fit: "DetermineResult | None"
    """The other law's converged fit, a whole result, retained when the two-law
    comparison ran and both laws converged. ``None`` when no comparison ran,
    when it was refused, and when the second fit failed."""
    non_grav_selection: NonGravSelection | None = None
    """The model of a captured object under ``Auto``: the capture check, every
    candidate tried beyond gravity and what came of it, the radial test and
    the model delivered. ``None`` when the fit ran no selection."""
    cr_area_to_mass: CrAreaToMass | None = None
    """The radiation-pressure coefficient times area over mass the delivered
    A1 implies (m^2/kg), with its sigma; ``None`` when the fit has none."""
    not_debiased: dict[str, int] = field(default_factory=dict)
    """How many fitted optical rows were not debiased, by reason name (for
    example ``"no_catalogue"``). Empty when every fitted optical row was
    debiased."""
    weighting_used: "WeightingUsed | None" = None
    """The weighting the fit used (table, σ policy, nightly layer), as the
    engine recorded it. Set on every fit the engine delivers."""
    rejection_enabled: bool = True
    """Whether outlier rejection ran this fit."""
    rejection_kind: RejectionKind | None = None
    """The outlier-rejection gate the fit was configured with, named whether
    or not it ran (read it beside :attr:`rejection_enabled`)."""
    resolved_method: CovarianceKind = CovarianceKind.LINEAR
    """The kind of covariance this fit delivered. Always
    :attr:`CovarianceKind.LINEAR`: the fit is first-order by construction,
    and an :attr:`UncertaintyMethod.AUTO` request on the config resolves to
    it (also named on :attr:`warnings`). Every richer method is refused by
    name before a fit is produced. The OD analogue of
    :attr:`~empyrean.planning.result.PlanResult.resolved_method`: one
    vocabulary, the covariance-kind vocabulary, for what kind of
    covariance a result carries, while the requested method stays visible on
    the config's :attr:`~empyrean.od.result.ODConfig.uncertainty_method`
    knob."""
    thrust: ThrustParams | None = None
    """The burn record of the delivered orbit: the arcs the fit was given, the
    corrections it returns (au/day; a solved segment's solved value, any other
    as given) and the frame they are stated in, :attr:`dv_frame`. ``None``
    when the fit carried no burn record (no ``thrust_arcs=``). Fly the
    delivered orbit with it, ``propagate(fit.orbit, epochs,
    thrust_arcs=[fit.thrust])``: the orbit's joint carries the solved burns'
    covariance, and an orbit propagated without the record is a ballistic
    one."""


@dataclass
class DetermineFailure:
    """Why one object in a batch produced no orbit."""

    object_id: str
    """ADES object identifier whose fit failed."""
    message: str
    """The engine's message."""
    kind: str
    """Classified cause, as a stable snake_case name: ``"iod"``,
    ``"od"``, ``"radar_only"``, ``"observer_construction"``,
    ``"unknown_observatory_code"``, ``"earth_orientation_coverage"``,
    ``"observation_conversion"``, ``"unsupported_coordinate_system"``,
    ``"duplicate_obs_ids"``, ``"non_grav_not_recovered"``,
    ``"thread_budget"``, ``"missing_object_identifier"``, ``"influence"``, or
    ``"unknown_<code>"`` for a cause this build of the bindings does not
    name. Branch on this rather than on :attr:`message`.

    ``"unknown_observatory_code"`` is a hard refusal, never a deselect: an
    observation naming a site in no loaded registry and matching no station
    table fails the object by name (the code and its observation index are
    in :attr:`message`), rather than being silently skipped or placed at a
    fallback geometry."""
    iod_error: dict[str, Any] | None = None
    """The typed initial-orbit cause when :attr:`kind` is ``"iod"``, else
    ``None``: ``{"variant": name, "fields": {...}}`` with the same stable
    snake_case names as the Rust wrapper and the CLI, for example
    ``{"variant": "insufficient_observations", "fields": {"n_obs": 2}}``.
    A cause newer than this build is ``{"variant": "unrecognised", "fields":
    {"message": ...}}``. A field the cause holds none of is ``None``."""
    od_detail: dict[str, Any] | None = None
    """The typed fields of the failure beyond its message, for the failures
    that carry fields of their own, else ``None``: ``{"variant": name,
    "fields": {...}}`` with the same stable snake_case names as the Rust
    wrapper and the CLI. A row the VFCC2017 weighting refuses by name is
    ``{"variant": "no_observation_type", "fields": {"row": 3, "obs_id":
    "x", "obs_code": "F51", "mode": None}}`` (or ``"type_not_in_paper"``).
    The engine's refusal of a flight row is ``"row_past_nominal_impact"``
    (``orbit_id``, ``stage``, ``epoch_mjd_tdb``, ``impact_epoch_mjd_tdb``,
    ``body_origin``), ``"row_before_nominal_egress"`` (the same, with
    ``egress_epoch_mjd_tdb``), ``"row_past_struck_component"`` (``orbit_id``,
    ``stage``, ``epoch_mjd_tdb``, ``split_epoch_mjd_tdb``, ``body_origin``,
    ``component``, ``periapsis_altitude_km``) or ``"flight_row_unrecognised"``
    (``orbit_id``, ``stage``, ``epoch_mjd_tdb``, ``message``). A detail newer
    than this build is ``{"variant": "unrecognised", "fields": {"message":
    ...}}``."""
    category: dict[str, Any] | None = None
    """The failure's category as the engine reports it for every failed
    object: ``{"name": ..., "code": ..., "message": ...}`` with ``name`` one
    of ``"invalid_argument"`` (-1), ``"missing_data"`` (-2), ``"transform"``
    (-3), ``"convergence"`` (-4), ``"io"`` (-5) or ``"unrecognised"`` (-6, the
    failure this build has no category for, carrying its message). ``None``
    for a failure raised on the distribution side, which has no engine
    cause."""


class DetermineFailedError(ValueError):
    """Raised when a failed object's orbit is asked for.

    A :class:`ValueError`, so existing handlers still catch it; the cause
    rides as attributes: :attr:`object_id`, :attr:`kind`,
    :attr:`iod_error`, :attr:`od_detail` and :attr:`category` (see
    :class:`DetermineFailure`)."""

    def __init__(self, failure: DetermineFailure) -> None:
        self.object_id = failure.object_id
        self.kind = failure.kind
        self.iod_error = failure.iod_error
        self.od_detail = failure.od_detail
        self.category = failure.category
        self.failure = failure
        super().__init__(f"orbit determination failed for {failure.object_id}: {failure.message}")


@dataclass
class DetermineResults:
    """The result of a batch orbit determination: every object the
    observations grouped into, delivered or not.

    :func:`~empyrean.od.determine.determine` fits **every** object in the
    input. Three tables describe the run:

    - :attr:`orbits`: one row per object that produced an orbit.
    - :attr:`summary`: one row per **input** object, so an object that
      failed is a row saying so rather than an absence.
    - :attr:`residuals`: every delivered fit's per-observation rows,
      each tagged with the ``object_id`` it belongs to.

    Index by object identifier for the full single-object view::

        fits = determine(observations)
        print(len(fits), "object(s);", len(fits.delivered), "delivered")
        yr4 = fits["2024 YR4"]  # DetermineResult
        print(yr4.acceptability.extrapolation_acceptable)

    Fitting one object is the one-entry case, not a separate call:
    :meth:`single` unwraps it and refuses (loudly) if the batch turned
    out to hold more than one.
    """

    orbits: OrbitsTable
    """Fitted orbits: one row per **delivered** object, carrying
    ``object_id``, covariance, and the fitted non-grav / SRP slots. Feed
    straight back into propagation or ephemeris generation."""
    summary: FitSummary
    """One row per **input** object, delivered or failed."""
    residuals: ObservationResults
    """Per-observation residuals of every delivered fit, each row tagged
    with its ``object_id``."""
    failures: dict[str, DetermineFailure]
    """Objects that produced no orbit, keyed by identifier."""
    unmatched_orbit_ids: list[str]
    """Seed orbits that matched no observation group and therefore
    constrained nothing. Reported rather than dropped."""
    _results: dict[str, DetermineResult] = field(default_factory=dict, repr=False)
    """Per-object single-fit views, keyed by identifier. Read through
    :meth:`__getitem__`."""

    def __len__(self) -> int:
        """Number of objects the observations grouped into: delivered
        and failed alike."""
        return len(self.summary)

    def __iter__(self) -> Iterator[str]:
        """Iterate the object identifiers, in table order."""
        return iter(self.object_ids)

    def __contains__(self, object_id: str) -> bool:
        return object_id in self._results or object_id in self.failures

    def __getitem__(self, object_id: str) -> DetermineResult:
        """The single-object view of one delivered fit.

        Raises ``KeyError`` for an object the batch never saw, and
        ``ValueError``, naming the reason, for one that failed. A
        failed object never returns an empty result.
        """
        if object_id in self._results:
            return self._results[object_id]
        failure = self.failures.get(object_id)
        if failure is not None:
            raise DetermineFailedError(failure)
        raise KeyError(f"no object {object_id!r} in this batch; it holds {self.object_ids}")

    @property
    def nuisance_covariance(self) -> NuisanceCovarianceRows:
        """The nuisance covariance of every delivered fit that solved
        nuisance parameters, one row per nuisance column."""
        rows: dict[str, Any] = {
            k: []
            for k in (
                "orbit_id",
                "column",
                "kind",
                "window_index",
                "obs_code",
                "unit",
                "cov_row",
                "cov_solved",
            )
        }
        for oid, r in self._results.items():
            c = r.nuisance_covariance
            if c is None:
                continue
            full = c.matrix()
            cross = c.cross()
            for i, col in enumerate(c.columns):
                rows["orbit_id"].append(oid)
                rows["column"].append(i)
                rows["kind"].append(col.kind.value)
                rows["window_index"].append(col.window_index)
                rows["obs_code"].append(col.obs_code)
                rows["unit"].append(col.unit.value)
                rows["cov_row"].append(full[i].tolist())
                rows["cov_solved"].append(cross[i].tolist())
        if not rows["orbit_id"]:
            return NuisanceCovarianceRows.empty()
        return NuisanceCovarianceRows.from_kwargs(**rows)

    @property
    def tt_minus_ut1_offsets(self) -> TTMinusUT1Offsets:
        """The TT minus UT1 window offsets of every delivered fit, one row per window."""
        rows: list[dict[str, Any]] = []
        for oid, r in self._results.items():
            for o in r.tt_minus_ut1_offsets:
                d = dict(vars(o))
                d["orbit_conditioning"] = o.orbit_conditioning.value
                d["orbit_id"] = oid
                rows.append(d)
        if not rows:
            return TTMinusUT1Offsets.empty()
        columns: dict[str, Any] = {k: [r[k] for r in rows] for k in rows[0]}
        return TTMinusUT1Offsets.from_kwargs(**columns)

    @property
    def object_ids(self) -> list[str]:
        """Every object identifier, in table order."""
        ids: list[str] = self.summary.object_id.to_pylist()
        return ids

    @property
    def delivered(self) -> list[str]:
        """Identifiers of the objects that produced an orbit."""
        return list(self._results)

    @property
    def all_failed(self) -> bool:
        """True when the batch ran but no object produced an orbit. The
        per-object :attr:`failures` are the diagnosis."""
        return len(self.summary) > 0 and not self._results

    def single(self) -> DetermineResult:
        """The one fit, for the common single-object call.

        Raises, loudly, when the batch holds anything other than
        exactly one delivered object: zero objects, more than one (naming
        them, so the caller can index instead), or one whose fit failed.
        It never chooses among several fits on the caller's behalf.
        """
        ids = self.object_ids
        if len(ids) == 1:
            return self[ids[0]]
        if not ids:
            raise ValueError(
                "orbit determination produced no objects: the observations carried no rows to group"
            )
        raise ValueError(
            f"orbit determination fitted {len(ids)} objects "
            f"({', '.join(ids)}); single() refuses to choose one: "
            f"iterate the batch or index it by object_id"
        )
