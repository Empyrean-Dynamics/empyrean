"""Residual types for orbit determination."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import quivr as qv

from empyrean.coordinates.epoch import Epochs

# pyarrow's compute functions are generated at runtime into the
# ``pyarrow.compute`` module namespace (see ``_make_global_functions``),
# so the bundled type stubs do not declare them and mypy cannot resolve
# ``pc.invert`` / ``pc.is_in`` / ... as attributes. Bind the ones we use
# to precisely-typed module-level aliases via the module ``__dict__``
# (the alias is the exact same function object; runtime behavior is
# unchanged) so every call site gets a real signature.
_invert: Callable[[pa.Array], pa.BooleanArray] = pc.__dict__["invert"]
_is_in: Callable[..., pa.BooleanArray] = pc.__dict__["is_in"]
_and_kleene: Callable[[pa.Array, pa.Array], pa.BooleanArray] = pc.__dict__["and_kleene"]
_is_finite: Callable[[pa.Array], pa.BooleanArray] = pc.__dict__["is_finite"]
_greater_equal: Callable[[pa.Array, pa.Scalar], pa.BooleanArray] = pc.__dict__["greater_equal"]


class ObservationResults(qv.Table):
    """Per-observation OD results: full upstream surface.

    Mirrors ``scott::results::ObservationResult`` field-for-field.
    Use :attr:`obs_id` to cross-match a row back to its source ADES
    observation. Null values mark stats that weren't computed for the
    call type (e.g. evaluate doesn't run rejection or influence
    diagnostics, so those fields come back null /
    ``rejection_reason="not_evaluated"``).

    All angular quantities are in **arcseconds**;
    :attr:`track_position_angle_deg` is in **degrees** (East of North).
    """

    # ── Identification (cross-match) ─────────────────────
    obs_id = qv.LargeStringColumn()
    """ADES `obsID` (or scott auto-assigned): cross-match key."""
    object_id = qv.LargeStringColumn(nullable=True)
    """ADES object identifier of the fit this row belongs to.

    Populated by :func:`~empyrean.od.determine.determine`, which fits per
    object, so the residuals of a whole batch live in one table and stay
    attributable. Null for :func:`~empyrean.od.determine.evaluate` /
    :func:`~empyrean.od.determine.refine`, where the caller supplied the
    one orbit and there is no grouping key."""
    obs_code = qv.LargeStringColumn()
    """MPC observatory code."""
    ast_cat = qv.LargeStringColumn(nullable=True)
    """Star catalog used for astrometric reduction (ADES `astCat`)."""
    epochs = Epochs.as_column()
    """Observation epochs as an :class:`~empyrean.Epochs` sub-table, in TDB.
    ``time_scale`` and ``obs_time_mjd`` hold the time as the record stated
    it."""

    # ── Core residuals ────────────────────────────────────
    ra_residual = qv.Float64Column()
    """RA·cos(Dec) residual O−C (arcsec)."""
    dec_residual = qv.Float64Column()
    """Dec residual O−C (arcsec)."""
    chi2 = qv.Float64Column()
    """Mahalanobis χ². NaN if the effective measurement covariance unavailable."""
    dof = qv.Int32Column()
    """Degrees of freedom (number of non-NaN residual dimensions)."""
    probability = qv.Float64Column()
    """χ² survival probability."""
    selected = qv.BooleanColumn()
    """True = used in fit."""

    # ── Residual covariance ───────────────────────────────
    residual_cov_ra = qv.Float64Column(nullable=True)
    """Effective measurement covariance Σ = W⁻¹ for RA·cos(Dec) (arcsec²), the
    Σ for which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact."""
    residual_cov_dec = qv.Float64Column(nullable=True)
    """Effective measurement covariance Σ = W⁻¹ for Dec (arcsec²), the Σ for
    which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact."""
    residual_cov_corr = qv.Float64Column(nullable=True)
    """Correlation coefficient of the effective measurement covariance Σ = W⁻¹
    (dimensionless, [-1, 1])."""

    # ── Rejection ─────────────────────────────────────────
    rejection_reason = qv.LargeStringColumn()
    """One of: ``accepted`` / ``chi_squared`` / ``sigma_clip`` /
    ``adaptive`` / ``unsupported_observatory`` /
    ``cmc2003`` / ``radar_observations_unsupported`` /
    ``occultation_observations_unsupported`` / ``outside_arc`` /
    ``non_finite_chi2`` / ``missing_jacobian`` / ``blunder`` /
    ``deprecated_observation`` (the MPC's deprecation mark: never fitted) /
    ``spacecraft_kernel_missing`` (the row's spacecraft has no kernel loaded) /
    ``observer_construction_failed`` / ``never_absorbed`` (the row reached no
    iteration of the fit) / ``per_observation_site_required`` (the station
    carries its position with each observation and the row states none) /
    ``not_evaluated`` (no rejection pass ran for the row) /
    ``unknown_<code>`` (a code this build does not name, with its number).
    Mirrors ``scott::rejection::RejectionReason`` snake-cased."""
    rejection_criterion = qv.Float64Column(nullable=True)
    """The criterion value (χ², Cook's D, ...) tested against the threshold."""
    rejection_threshold = qv.Float64Column(nullable=True)
    """Static threshold the criterion was compared against."""
    rejection_effective_threshold = qv.Float64Column(nullable=True)
    """Effective threshold for adaptive rejection (Layer 3)."""
    rejection_information_loss = qv.Float64Column(nullable=True)
    """D-optimality information loss from removing this observation."""

    # ── Influence diagnostics ─────────────────────────────
    cooks_distance = qv.Float64Column(nullable=True)
    """Cook's distance."""
    leverage = qv.Float64Column(nullable=True)
    """Scalar leverage h_ii ∈ [0, 2]."""
    fractional_information = qv.Float64Column(nullable=True)
    """Fractional Fisher-information contribution f_i = tr(N⁻¹ I_i)."""
    influence_information_loss = qv.Float64Column(nullable=True)
    """D-optimality information loss from removing this observation:
    Δ_i = logdet(N) − logdet(N − I_i). Large values mean removal
    significantly degrades solution precision. +∞ when the observation
    is indispensable (N − I_i singular). Null when no influence pass
    was run (e.g. evaluate)."""

    # ── Along/cross-track decomposition ───────────────────
    along_track = qv.Float64Column(nullable=True)
    """Along-track residual (arcsec). Null if no sky-motion rates."""
    cross_track = qv.Float64Column(nullable=True)
    """Cross-track residual (arcsec). Null if no sky-motion rates."""
    along_track_error = qv.Float64Column(nullable=True)
    """Along-track 1-σ uncertainty (arcsec)."""
    cross_track_error = qv.Float64Column(nullable=True)
    """Cross-track 1-σ uncertainty (arcsec)."""
    track_position_angle_deg = qv.Float64Column(nullable=True)
    """Position angle of sky motion (deg, East of North)."""
    along_cross_covariance_arcsec2 = qv.Float64Column(nullable=True)
    """Off-diagonal element of the 2×2 along/cross-track residual
    covariance (arcsec²). Together with the AT/CT 1σ fields this
    reconstructs the full symmetric 2×2. Null when no sky-motion-rate
    decomposition was available."""

    # ── Radar residual block (null on optical rows) ───────
    radar_kind = qv.LargeStringColumn(nullable=True)
    """``"delay"`` or ``"doppler"`` for radar observations; null for
    optical rows."""
    radar_residual = qv.Float64Column(nullable=True)
    """Radar residual, observed − predicted: round-trip delay in
    seconds (``radar_kind = "delay"``) or two-way Doppler in hertz
    (``radar_kind = "doppler"``). The optical RA/Dec residual columns
    are null on radar rows."""
    radar_chi2 = qv.Float64Column(nullable=True)
    """χ² of the radar residual."""
    radar_dof = qv.Int32Column(nullable=True)
    """Degrees of freedom of the radar residual (1 for radar)."""
    radar_probability = qv.Float64Column(nullable=True)
    """χ² survival probability of the radar residual."""
    radar_variance = qv.Float64Column(nullable=True)
    """Combined observed+predicted radar residual variance (s² for
    delay, Hz² for Doppler)."""

    # ── The weight each row was fitted with ───────────────
    noise_model = qv.LargeStringColumn(nullable=True)
    """The error law the row was fitted under: ``"gaussian"``,
    ``"student_t"`` or ``"night_scale"`` (the global law or the per-station
    override a rule set for it)."""
    noise_model_nu = qv.Float64Column(nullable=True)
    """Degrees of freedom of :attr:`noise_model`; null for the Gaussian law."""
    robust_weight = qv.Float64Column(nullable=True)
    """The law's per-row robust weight in (0, 1]; exactly 1 under the
    Gaussian law."""
    sigma_ra_used_arcsec = qv.Float64Column(nullable=True)
    """The RA·cos(Dec) 1σ the fit weighted this row with (arcsec), every
    weighting layer folded in. Null on skipped stubs and radar rows."""
    sigma_dec_used_arcsec = qv.Float64Column(nullable=True)
    """The Dec 1σ the fit weighted this row with (arcsec)."""
    sigma_eff_ra_arcsec = qv.Float64Column(nullable=True)
    """The RA·cos(Dec) effective 1σ, the used σ inflated by the law's
    down-weighting (arcsec)."""
    sigma_eff_dec_arcsec = qv.Float64Column(nullable=True)
    """The Dec effective 1σ (arcsec)."""
    sigma_source = qv.LargeStringColumn(nullable=True)
    """Which branch of the weighting pipeline supplied the row's base σ:
    ``"reported"``, ``"preset"``, ``"layer"``, ``"default"`` or
    ``"not_weighted"``."""
    sigma_scale_applied = qv.Float64Column(nullable=True)
    """The single factor by which the row's base σ was multiplied to reach the
    used σ: the product of the observatory rule's factor and the
    nightly-batch factor. A rule's ``scale`` multiplies the row's weight, so
    its σ factor is :math:`1/\\sqrt{\\mathrm{scale}}` (a rule ``scale`` of 4
    reads 0.5). 1 when no layer scaled the row."""

    # ── Observation type (beside the row's weight) ────────
    type_reading = qv.LargeStringColumn(nullable=True)
    """The reading the row's observation type rests on: ``"unk_as_photographic"``
    when the row states ADES ``mode`` ``UNK`` and the VFCC2017 weighting read
    it as photographic, the paper's rule by epoch. Null when the row states
    its own type or no VFCC2017 rule weighted it."""

    # ── Radar redundancy and debiasing (beside the row's weight) ──
    radar_minimal_detectable_bias = qv.Float64Column(nullable=True)
    """A radar row's minimal detectable bias: the bias the 1% gate catches with
    80% power, :math:`3.42\\,\\sigma/\\sqrt{1-h}`, in seconds for a delay and
    hertz for a Doppler shift. Infinite when the row is untestable. Null on an
    optical row."""
    radar_set_statistic = qv.Float64Column(nullable=True)
    """A removed radar row's set statistic: Baarda's :math:`T_S` of the set the
    row left with. Null in the fit, for a kept row and on an optical row."""
    not_debiased = qv.LargeStringColumn(nullable=True)
    """Why this fitted optical row was not debiased: ``"debiasing_off"``,
    ``"no_catalogue"``, ``"catalogue_unknown"``,
    ``"catalogue_not_debiased_by_jpl"``, ``"reference_catalogue"``,
    ``"catalogue_not_in_table"`` or ``"no_value_for_sky_cell"``. Null when
    the row was debiased, and on a radar row."""

    # ── The time's part of the weight ─────────────────────
    rms_time_s = qv.Float64Column(nullable=True)
    """The reported random error of the row's time (ADES ``rmsTime``),
    seconds, as the weight read it. Null when the row states none, and on a
    radar row."""
    stamp_resolution_s = qv.Float64Column(nullable=True)
    """The resolution :math:`\\Delta` of the row's stamp, seconds: the
    stated ADES ``precTime`` in seconds, or else the stamp's own digits. The
    weight carries :math:`\\Delta^2/12`. Null on a radar row."""
    sigma_ra_pre_timing_arcsec = qv.Float64Column(nullable=True)
    """The RA·cosδ 1σ of the layered weight before the timing terms (floor,
    scale, nightly batch), arcseconds. Equal to ``sigma_ra_used_arcsec`` on a
    row with no timing term. Null on radar rows and skipped stubs."""
    sigma_dec_pre_timing_arcsec = qv.Float64Column(nullable=True)
    """The Dec 1σ before the timing terms, arcseconds."""
    sigma_radar_pre_timing = qv.Float64Column(nullable=True)
    """A radar row's sigma before the Earth-orientation terms: the record's
    reported sigma, seconds for a delay and hertz for a Doppler shift. Null
    on an optical row."""

    # ── The time as stated ────────────────────────────────
    time_scale = qv.LargeStringColumn(nullable=True)
    """The scale the record states the time in: ``"utc"`` from 1960-01-01,
    ``"ut"`` (Universal Time) before it, where UTC is undefined. Null only on
    a row built without it."""
    obs_time_mjd = qv.Float64Column(nullable=True)
    """The observation time as the record stated it, an MJD in
    ``time_scale``. ``epochs`` is the TDB instant it defines."""

    # ── Selection helpers ─────────────────────────────────

    def selected_only(self) -> "ObservationResults":
        """Rows with ``selected == True`` (used in the fit)."""
        return self.apply_mask(self.column("selected"))

    def rejected_only(self) -> "ObservationResults":
        """Rows with ``selected == False`` (rejected, see
        :attr:`rejection_reason` for which layer dropped them)."""
        return self.apply_mask(_invert(self.column("selected")))

    def select_station(self, obs_codes: str | list[str]) -> "ObservationResults":
        """Rows from one or more MPC observatory codes."""
        codes = [obs_codes] if isinstance(obs_codes, str) else list(obs_codes)
        mask = _is_in(self.column("obs_code"), value_set=pa.array(codes))
        return self.apply_mask(mask)

    def worst_chi2(self, n: int = 10) -> "ObservationResults":
        """Top-``n`` rows by :attr:`chi2`, descending. NaN χ² rows
        sort last (they're left-overs of the not-evaluated path)."""
        chi2 = self.chi2.to_numpy(zero_copy_only=False)
        # argsort puts NaNs at the end with stable=True
        order = np.argsort(-np.nan_to_num(chi2, nan=-np.inf), kind="stable")
        keep = order[:n]
        mask = _is_in(
            pa.array(np.arange(len(self), dtype=np.int64)),
            value_set=pa.array(keep.astype(np.int64)),
        )
        return self.apply_mask(mask)

    @property
    def rms_combined_arcsec(self) -> float:
        """:math:`\\sqrt{\\mathrm{rms}_\\text{ra}^2 + \\mathrm{rms}_\\text{dec}^2}`
        over every row of the table, a convenience for callers that want a
        single per-table RMS figure rather than the RA / Dec split. It is
        larger by :math:`\\sqrt{2}` than
        :attr:`ResidualSummary.rms_combined_arcsec`, which divides the
        sum of squares by two. The RMS acceptability gate reads neither: it
        reads the larger of the RA and Dec RMS."""
        ra = self.ra_residual.to_numpy(zero_copy_only=False)
        dec = self.dec_residual.to_numpy(zero_copy_only=False)
        if len(ra) == 0:
            return float("nan")
        return float(np.sqrt(np.nanmean(ra**2 + dec**2)))


@dataclass
class ResidualSummary:
    """Aggregate residual statistics over a set of observations.

    Mirrors ``scott::results::ObservationResidualSummary``. AT/CT RMS
    fields are NaN when no along/cross-track decomposition was
    computed (no sky-motion rates available).

    All angular quantities in **arcseconds**, except the ``weighted_rms_*``
    fields, which are **dimensionless** (each residual normalized by its own
    σ before the RMS).
    """

    num_obs: int
    num_selected: int
    num_rejected: int
    chi2: float
    dof: int
    reduced_chi2: float
    rms_ra_arcsec: float
    rms_dec_arcsec: float
    rms_combined_arcsec: float
    """Combined RA·cos(δ) + Dec residual RMS over the selected rows:
    :math:`\\sqrt{(\\mathrm{rms}_\\text{ra}^2 + \\mathrm{rms}_\\text{dec}^2)/2}`,
    the per-axis mean square. It is smaller by :math:`\\sqrt{2}` than
    :attr:`ObservationResults.rms_combined_arcsec`, which is
    :math:`\\sqrt{\\mathrm{rms}_\\text{ra}^2 + \\mathrm{rms}_\\text{dec}^2}`.
    The RMS acceptability gate reads the larger of ``rms_ra_arcsec`` and
    ``rms_dec_arcsec``, not this field."""
    weighted_rms_ra: float
    weighted_rms_dec: float
    weighted_rms_combined: float
    """Combined RA·cos(δ) + Dec σ-normalized residual RMS (dimensionless)."""
    mean_ra_arcsec: float
    mean_dec_arcsec: float
    std_ra_arcsec: float
    std_dec_arcsec: float
    rms_along_track_arcsec: float
    rms_cross_track_arcsec: float
    optical_chi2: float = float("nan")
    """:math:`\\chi^2` over the selected optical rows. ``chi2`` is the joint value
    when a radar row was selected."""
    optical_dof: int = 0
    """Degrees of freedom of the selected optical rows."""
    optical_effective_dof: float = float("nan")
    optical_reduced_chi2: float = float("nan")
    optical_noise_dof: float = float("nan")
    optical_noise_reduced_chi2: float = float("nan")
    radar_chi2: float = 0.0
    """:math:`\\chi^2` over the selected radar rows (0 when none was selected)."""
    num_radar_selected: int = 0
    """Radar rows the fit kept."""
    num_radar_rejected: int = 0
    """Radar rows the rejection removed."""
    radar_effective_dof: float = float("nan")
    """The redundancy of the kept radar rows, :math:`\\sum (1-h)`. NaN when none."""


class StationBiases(qv.Table):
    """Per-station fitted nuisance biases.

    Mirrors a vector of ``scott::results::StationBias``. Returned in
    :attr:`DetermineResult.station_biases` when
    :attr:`ODConfig.fit_station_biases` is enabled. Stations whose
    ``min_obs_per_station`` threshold wasn't met are absent from the table.

    Marginalized over the orbit fit, so the σ values include orbit
    uncertainty inherited through the Schur coupling
    \\(N_{ob}\\,(N_{bb}+P_b)^{-1}\\).
    """

    obs_code = qv.LargeStringColumn()
    """MPC observatory code."""
    n_obs = qv.UInt64Column()
    """Pre-rejection observation count from this station."""
    bias_ra_arcsec = qv.Float64Column()
    """Fitted RA·cos(δ) offset (arcsec)."""
    sigma_ra_arcsec = qv.Float64Column()
    """1-σ uncertainty on the RA bias (arcsec)."""
    bias_dec_arcsec = qv.Float64Column()
    """Fitted Dec offset (arcsec)."""
    sigma_dec_arcsec = qv.Float64Column()
    """1-σ uncertainty on the Dec bias (arcsec)."""
    bias_timing_sec = qv.Float64Column(nullable=True)
    """Fitted timing offset (seconds), populated only when a
    ``BiasKind::StationTiming`` nuisance was active."""
    sigma_timing_sec = qv.Float64Column(nullable=True)
    """1-σ on the timing bias, matching ``bias_timing_sec``."""
    significance = qv.Float64Column()
    """Scalar significance: max of :math:`|b_i| / \\sigma_i` across
    populated components. :math:`\\geq 3` indicates a real systematic
    worth keeping fitted; NaN when no component has a usable
    :math:`\\sigma`."""

    def significant(self, n_sigma: float = 3.0) -> "StationBiases":
        """Rows whose :attr:`significance` clears ``n_sigma``.

        Default of 3σ matches the conventional "real systematic worth
        flagging" threshold used by the OD pipeline's bias-fitting
        diagnostics. Rows with NaN significance are excluded.
        """
        sig = self.column("significance")
        mask = _and_kleene(
            _is_finite(sig),
            _greater_equal(sig, pa.scalar(n_sigma, type=pa.float64())),
        )
        return self.apply_mask(mask)


@dataclass
class AcceptabilityReport:
    """Structured fit-quality verdict: mirrors
    ``scott::od::AcceptabilityReport``.

    Each ``*_ok`` flag is the verdict; ``*_value`` is the measured
    statistic; ``*_threshold`` is the bound it was compared against.
    Override the thresholds via :class:`AcceptabilityThresholds` on
    :class:`ODConfig` (e.g. tighten ``fractional_sigma_a``
    for Sentry-grade impact monitoring).
    """

    fit_acceptable: bool
    """Top-level pass: converged AND positive-definite covariance AND
    reduced :math:`\\chi^2` AND RMS AND residual-isotropy thresholds
    all met. Trustworthy state vector at the arc epoch."""
    extrapolation_acceptable: bool
    """:attr:`fit_acceptable` AND arc-coverage AND
    :math:`\\sigma_a / |a|` thresholds met. Gate that VA sampling /
    close-approach prediction / follow-up scheduling should check
    before relying on extrapolated state."""

    converged_ok: bool
    """DC iteration reached the configured update-norm tolerance
    within the iteration budget."""

    reduced_chi2_ok: bool
    """Reduced :math:`\\chi^2` at or below
    :attr:`AcceptabilityThresholds.reduced_chi2`."""
    reduced_chi2_value: float
    """Measured reduced :math:`\\chi^2` of the post-DC fit."""
    reduced_chi2_threshold: float
    """Threshold the value was compared against."""

    rms_ok: bool
    """Combined astrometric RMS at or below
    :attr:`AcceptabilityThresholds.rms_arcsec`."""
    rms_value_arcsec: float
    """Combined RA·cos(δ) and Dec residual RMS (arcsec)."""
    rms_threshold_arcsec: float
    """Threshold the value was compared against."""

    residual_isotropy_ok: bool
    """Residual cloud is roughly isotropic in the sky plane:
    :math:`\\max(AT/CT,\\; CT/AT)` at or below
    :attr:`AcceptabilityThresholds.at_ct_ratio`. NaN when no
    along/cross-track decomposition was computed (no sky-motion rates
    available)."""
    at_ct_ratio_value: float
    """Measured :math:`\\max(AT/CT,\\; CT/AT)` ratio."""
    at_ct_ratio_threshold: float
    """Threshold the value was compared against."""

    covariance_ok: bool
    """Final 6×6 state covariance is finite and positive-definite."""

    arc_coverage_ok: bool
    """Observation-arc length at or above
    :attr:`AcceptabilityThresholds.min_arc_days`."""
    arc_days_value: float
    """Length of the observation arc actually used in the fit (days)."""
    arc_days_threshold: float
    """Threshold the value was compared against."""

    fractional_sigma_a_ok: bool
    """Fractional uncertainty :math:`\\sigma_a / \\max(|a|, 1\\,\\mathrm{au})` at or below
    :attr:`AcceptabilityThresholds.fractional_sigma_a`. The default
    is a loose general-purpose gate; tighten it for
    Sentry-grade impact monitoring."""
    fractional_sigma_a_value: float
    """Measured :math:`\\sigma_a / \\max(|a|, 1\\,\\mathrm{au})` of the
    barycentric osculating orbit at the fit's output epoch (so it changes
    with the output epoch)."""
    fractional_sigma_a_threshold: float
    """Threshold the value was compared against."""

    selection_fraction_ok: bool
    """Did the fit retain enough of its input? ``False`` means the
    residual bars above describe a heavily pruned subset. Gates
    :attr:`extrapolation_acceptable`; deliberately not part of
    :attr:`fit_acceptable`.

    Reproduce the fraction from :attr:`selection_fraction_value`, not
    from :class:`ResidualSummary`, the summary counts merged radar /
    occultation stub rows that were never candidates for outlier
    pruning, so its ratio is a different (smaller) number."""
    selection_fraction_value: float
    """Fraction of the **submitted** optical observations retained. The
    denominator is the optical rows the caller submitted (after the mode
    partition), so a row dropped at observer construction, an unresolvable
    site, an unsupported mode, counts as not selected, just like an
    outlier the fit pruned."""
    selection_fraction_threshold: float
    """Minimum retained fraction the gate required."""

    selected_arc_coverage_ok: bool
    """Do the **selected** observations still span enough of the arc to
    extrapolate across it? This is the coverage axis
    :attr:`extrapolation_acceptable` gates on, a strict tightening of
    the full-span :attr:`arc_coverage_ok`, which keeps its original
    meaning for callers that want it."""
    selected_arc_days_value: float
    """Arc span (days) over the selected observations only. NaN when
    nothing was selected."""
    selected_arc_fraction_value: float
    """Selected-span / full-span ratio."""
    selected_arc_fraction_threshold: float
    """Minimum span ratio the gate required."""

    trailing_gap_ok: bool
    """Were the most-recent observations kept? The absolute, asymmetric
    backstop the span ratio cannot provide: it catches a short recent
    tail rejected off a long arc, where the ratio still passes but the
    discarded rows are the ones nearest a forward extrapolation
    target."""
    trailing_gap_days_value: float
    """Days between the last selected and the last full-arc observation.
    ``0.0`` when the last kept observation is the last observation; NaN
    when nothing was selected."""
    trailing_gap_threshold: float
    """Largest trailing gap the gate allowed (days)."""

    radar_fit_ok: bool | None
    """Radar astrometry joint-fit acceptability. ``None`` when no radar
    contributed to the fit, which is never the same as ``False``."""

    residuals_acceptable: bool
    """The residual gates alone (convergence, covariance, reduced chi2, RMS,
    isotropy) passed. A fit with good residuals is not acceptable when it
    kept too little of its arc: :attr:`fit_acceptable` is this AND
    :attr:`kept_coverage_ok`."""
    kept_coverage_ok: bool
    """The rows the fit kept cover enough of the submitted arc."""
    kept_coverage_value: float
    """The coverage the fit kept (0 to 1). NaN when not computable."""
    kept_coverage_threshold: float
    """The least coverage the gate required. NaN when not computable."""

    def why_not_acceptable(self) -> str | None:
        """Why the fit is not acceptable, in words; ``None`` when it is. A
        fit with good residuals that kept too little of its arc says so."""
        if self.fit_acceptable:
            return None
        if self.residuals_acceptable and not self.kept_coverage_ok:
            return (
                "the residuals are acceptable, but the fit kept "
                f"{self.kept_coverage_value:.3f} of its arc and the gate requires "
                f"{self.kept_coverage_threshold:.3f}"
            )
        if not self.residuals_acceptable and self.kept_coverage_ok:
            return "the residual gates did not pass"
        return (
            "the residual gates did not pass and the fit kept "
            f"{self.kept_coverage_value:.3f} of its arc (the gate requires "
            f"{self.kept_coverage_threshold:.3f})"
        )


class NuisanceCovarianceRows(qv.Table):
    """The joint covariance of the nuisance parameters of a fit, one row per
    nuisance column: the station biases and the TT minus UT1 window offsets.

    Returned by :attr:`DetermineResults.nuisance_covariance` for every
    delivered fit that solved nuisance parameters, and written by the CLI
    as ``nuisance_covariance.parquet``. Row ``column`` of the full
    symmetric matrix is :attr:`cov_row`; :attr:`cov_solved` is that
    column's covariance with each solved orbit parameter, in the order of
    the fit's solved-parameter set.
    """

    orbit_id = qv.LargeStringColumn()
    """The fitted object the matrix belongs to."""
    column = qv.UInt32Column()
    """Index of this nuisance column in the matrix."""
    kind = qv.LargeStringColumn()
    """``"tt_minus_ut1_window"``, ``"station_ra"``, ``"station_dec"`` or
    ``"station_timing"``."""
    window_index = qv.UInt32Column(nullable=True)
    """The window of a ``"tt_minus_ut1_window"`` column; null otherwise."""
    obs_code = qv.LargeStringColumn(nullable=True)
    """The station of a station column; null for a window column."""
    unit = qv.LargeStringColumn()
    """``"s"`` or ``"arcsec"``."""
    cov_row = qv.LargeListColumn(qv.Float64Column())
    """Row of the symmetric nuisance covariance, in the unit squared of the
    columns' units."""
    cov_solved = qv.LargeListColumn(qv.Float64Column())
    """Covariance of this column with each solved orbit parameter."""


class TTMinusUT1Offsets(qv.Table):
    """The TT minus UT1 window offsets a fit solved, one row per window.

    Read when the observations fall below the Earth-orientation floor, where
    UT1 comes from a model rather than a kernel. Returned by
    :attr:`DetermineResults.tt_minus_ut1_offsets`.
    """

    orbit_id = qv.LargeStringColumn()
    """The fitted object."""
    window_index = qv.UInt32Column()
    """Index of the correlation window."""
    window_start_mjd_ut = qv.Float64Column()
    """Window start, MJD UT."""
    window_end_mjd_ut = qv.Float64Column()
    """Window end, MJD UT."""
    offset_s = qv.Float64Column()
    """The fitted offset (s)."""
    sigma_s = qv.Float64Column()
    """Marginal 1-sigma of the offset (s)."""
    prior_sigma_s = qv.Float64Column()
    """1-sigma of the prior on the offset (s)."""
    model_sigma_s = qv.Float64Column()
    """1-sigma of the TT minus UT1 model the offset corrects (s)."""
    common_fraction = qv.Float64Column()
    """Fraction of the prior variance common to every row of the window."""
    correlation_series = qv.LargeStringColumn()
    """The series the correlation was read from."""
    correlation_resolution_days = qv.Float64Column()
    """Resolution of the correlation series (days)."""
    n_rows = qv.Int64Column()
    """Rows in the window."""
    n_rows_fit = qv.Int64Column()
    """Rows of the window the fit kept."""
    significance = qv.Float64Column(nullable=True)
    """The offset's significance; null when the engine formed none."""
    method = qv.LargeStringColumn()
    """The model the offsets were computed with."""
    orbit_conditioning = qv.LargeStringColumn()
    """``"marginalized"`` or ``"fixed"``."""
    nuisance_column = qv.UInt32Column()
    """The offset's column in `NuisanceCovarianceRows`."""


class FitSummary(qv.Table):
    """One row per **input** object of a batch orbit determination:
    delivered or not.

    :func:`~empyrean.od.determine.determine` fits every object in the
    observations. ``.orbits`` holds the objects that produced an orbit;
    this table holds *all* of them, so a partially successful batch is
    readable rather than silently shorter than its input. A failed
    object's measurement columns are NaN (never ``0.0``, which would read
    as a value at the floor) and :attr:`error` says why.

    The column names match the ``fit_summary`` files the CLI writes, so
    a table read back from ``fit_summary.parquet`` and this one describe
    a fit identically.
    """

    object_id = qv.LargeStringColumn()
    """ADES object identifier (permID / provID / trkSub)."""
    status = qv.LargeStringColumn()
    """``"delivered"`` or ``"failed"``."""

    converged = qv.BooleanColumn()
    """Did the differential correction reach its stopping criterion?"""
    iterations = qv.Int32Column()
    """DC iterations used. ``0`` on a failed object."""
    n_obs = qv.Int32Column()
    """Observations this object contributed."""
    n_selected = qv.Int32Column()
    """Observations the fit retained."""

    rms_ra_arcsec = qv.Float64Column(nullable=True)
    """RA·cos(Dec) residual RMS (arcsec)."""
    rms_dec_arcsec = qv.Float64Column(nullable=True)
    """Dec residual RMS (arcsec)."""
    reduced_chi2 = qv.Float64Column(nullable=True)
    r"""Reduced :math:`\chi^2` of the fit."""

    fit_acceptable = qv.BooleanColumn()
    """Aggregate fit-quality verdict."""
    extrapolation_acceptable = qv.BooleanColumn()
    """Aggregate verdict on forward extrapolation: :attr:`fit_acceptable`
    AND the four selection / coverage axes below."""

    selection_fraction_ok = qv.BooleanColumn()
    """Did the fit retain enough of its input?"""
    selection_fraction = qv.Float64Column(nullable=True)
    """Fraction of observations retained."""
    selection_fraction_threshold = qv.Float64Column(nullable=True)
    """Minimum retained fraction the gate required."""

    selected_arc_coverage_ok = qv.BooleanColumn()
    """Do the selected observations still span enough of the arc?"""
    selected_arc_days = qv.Float64Column(nullable=True)
    """Arc span over the selected observations only (days)."""
    selected_arc_fraction = qv.Float64Column(nullable=True)
    """Selected-span / full-span ratio."""
    selected_arc_fraction_threshold = qv.Float64Column(nullable=True)
    """Minimum span ratio the gate required."""

    trailing_gap_ok = qv.BooleanColumn()
    """Were the most-recent observations kept?"""
    trailing_gap_days = qv.Float64Column(nullable=True)
    """Days between the last selected and the last full-arc
    observation."""
    trailing_gap_threshold_days = qv.Float64Column(nullable=True)
    """Largest trailing gap the gate allowed (days)."""

    fractional_sigma_a_ok = qv.BooleanColumn()
    r"""Did :math:`\sigma_a / |a|` pass its threshold?"""
    fractional_sigma_a = qv.Float64Column(nullable=True)
    r"""Measured :math:`\sigma_a / \max(|a|, 1\,\mathrm{au})` of the barycentric
    osculating orbit at the fit's output epoch."""
    fractional_sigma_a_threshold = qv.Float64Column(nullable=True)
    r"""Threshold for :math:`\sigma_a / |a|`."""

    solve_for_width = qv.Int32Column()
    """Width of the solved-parameter set (6 for a state-only fit). ``0``
    on a failed object."""
    error = qv.LargeStringColumn(nullable=True)
    """Failure message. Null on a delivered object."""
    n_warnings = qv.Int64Column(nullable=True)
    """Warnings the fit raised: a count on a delivered object (``0`` means
    none), null on a failed one, which has no fit to warn about."""
    warnings = qv.LargeStringColumn(nullable=True)
    """The fit's warning messages joined with ``"; "``; null on a failed
    object or one that raised none."""
    n_alternate_solutions = qv.Int64Column(nullable=True)
    """Other solutions the initial orbit's window held, flown through the
    whole arc: a count on a delivered object whose path looked for them
    (``0`` means none found), null otherwise."""
    non_grav_significance_test = qv.LargeStringColumn(nullable=True)
    """Which test judged a wider (non-gravitational) fit: ``"capped_likelihood_ratio"``
    or ``"wald"``. Null when no wider fit was judged, and on a failed object."""
    non_grav_significance_statistic = qv.Float64Column(nullable=True)
    """The test statistic. Null when the test was not formed (the cause is
    on :attr:`DetermineResult.non_grav_significance`) or none was run."""
    non_grav_significance_critical = qv.Float64Column(nullable=True)
    """The critical value the statistic was held against; null as above."""
    prior_outcome = qv.LargeStringColumn(nullable=True)
    """``"unused"``, ``"applied"`` or ``"dropped_as_inconsistent"``; null on a
    failed object."""
    rejection_schedule = qv.LargeStringColumn(nullable=True)
    """``"not_run"``, ``"worst_first"`` or ``"simultaneous"``; null on a failed
    object."""
    n_geodesic_declines = qv.Int64Column(nullable=True)
    """Trials that declined the geodesic-acceleration correction; null on a
    failed object."""
    n_nuisance_columns = qv.Int64Column(nullable=True)
    """Nuisance parameters solved (``0`` means none); null on a failed object."""
    n_tt_minus_ut1_offsets = qv.Int64Column(nullable=True)
    """TT minus UT1 window offsets solved (``0`` means none); null on a failed
    object."""
    residuals_acceptable = qv.BooleanColumn()
    """The residual gates alone passed; ``fit_acceptable`` is this AND
    ``kept_coverage_ok``."""
    kept_coverage_ok = qv.BooleanColumn()
    """The rows the fit kept cover enough of the submitted arc."""
    kept_coverage = qv.Float64Column(nullable=True)
    """The coverage the fit kept (0 to 1)."""
    kept_coverage_threshold = qv.Float64Column(nullable=True)
    """The least coverage the gate required."""
    non_grav_capture = qv.LargeStringColumn(nullable=True)
    """The capture check of the captured-object model: ``"bound"``,
    ``"not_bound"`` or ``"failed"``. Null when the fit ran no selection and
    on a failed object."""
    non_grav_delivered_model = qv.LargeStringColumn(nullable=True)
    """The model the selection delivered: ``"gravity_only"`` or ``"radial"``.
    Null as above."""
    cr_area_to_mass = qv.Float64Column(nullable=True)
    """Radiation-pressure coefficient times area over mass the delivered A1
    implies (m^2/kg); null when the fit has none."""
    cr_area_to_mass_sigma = qv.Float64Column(nullable=True)
    """Its one-sigma uncertainty; null when the fit has none."""
    weighting_table = qv.LargeStringColumn(nullable=True)
    """The published table the station rules came from: ``"custom"``,
    ``"vfcc2017"`` or ``"empyrean"``; null on a failed object."""
    sigma_policy = qv.LargeStringColumn(nullable=True)
    """How a rule's sigma combined with a stated one: ``"default_only"``,
    ``"floor"`` or ``"replace"``; null on a failed object."""
    nightly_scheme = qv.LargeStringColumn(nullable=True)
    """The law the nights were deweighted by: ``"vfcc2017"`` or
    ``"full_batch"``; null when the chain had no nightly layer and on a
    failed object."""
    nightly_scope = qv.LargeStringColumn(nullable=True)
    """The rows the nightly law covered: ``"every_row"`` or ``"ccd_rows"``;
    null as above."""
    nightly_gap_days = qv.Float64Column(nullable=True)
    """The gap (days) that separated two nights; null as above."""
    rejection = qv.LargeStringColumn(nullable=True)
    """The outlier rejection that ran: ``"adaptive"``, ``"cmc2003"``,
    ``"blunder"``, or ``"off"`` when none ran; null on a failed object."""
    non_grav_model_source = qv.LargeStringColumn(nullable=True)
    """Where the delivered non-gravitational law came from: ``"explicit"``,
    ``"starting_orbit"``, ``"fit_comparison"`` or ``"default"``. Null when the
    delivered fit carries no A1, A2, A3, and on a failed object."""
    non_grav_model_comparison = qv.LargeStringColumn(nullable=True)
    """The verdict of the two-law comparison an ``Auto`` fit ran:
    ``"water_ice_decisive"``, ``"inverse_square_decisive"``, ``"not_decisive"``,
    ``"refused"`` or ``"failed"``. Null when none ran, and on a failed object."""
    non_grav_model_comparison_detail = qv.LargeStringColumn(nullable=True)
    """The comparison's record as a JSON object: ``verdict``,
    ``summed_scaled_difference`` (``null`` when refused or failed),
    ``threshold``, ``reason`` and ``not_delivered`` (``null`` where none) and
    the per-family ``families`` scores. Null as above."""
    gn_rescues = qv.Int64Column(nullable=True)
    """Undamped Gauss-Newton restarts the delivered fit took (``0`` means it
    never needed one); null on a failed object."""
    n_ladder_merges = qv.Int64Column(nullable=True)
    """Merges the outward ladder made before its first fit (``0`` means the
    first set stood alone); null on a failed object."""
    ladder_merges = qv.LargeStringColumn(nullable=True)
    """The merges as a JSON array of objects (``[]`` when none); null on a
    failed object."""
    truncation_escalation = qv.LargeStringColumn(nullable=True)
    """What came of the arc-truncation escalation: ``"not_triggered"``,
    ``"delivered"``, ``"refused"`` or ``"failed"``. Null when the policy never
    looked (which is not "the fit abandoned nothing"), and on a failed object."""
    truncation_escalation_detail = qv.LargeStringColumn(nullable=True)
    """The escalation's record as a JSON object: ``structural_rows``,
    ``n_obs``, ``structural_fraction``, ``structural_fraction_threshold``,
    ``min_structural_rows``, ``fit_acceptable_before``, ``triggered``,
    ``outcome``, ``structural_fraction_after`` and ``message``. Null as above."""
    alternate_law_fit = qv.LargeStringColumn(nullable=True)
    """The other law's converged fit as a JSON object (``converged``,
    ``iterations``, ``n_obs``, ``n_selected``, ``reduced_chi2``,
    ``rms_ra_arcsec``, ``rms_dec_arcsec``, ``fit_acceptable``). Null when the
    fit has none, and on a failed object."""
