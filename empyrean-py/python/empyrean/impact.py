"""Multi-method impact-probability and B-plane computation.

Two functions live here, both wrapping
:func:`empyrean_core::impact::compute_impact_probabilities` and
:func:`empyrean_core::impact::compute_b_planes` (via the C ABI). Each
runs one full propagation per supplied :class:`UncertaintyMethod`
variant and returns a typed quivr table tagged with the method that
produced each row, exactly what you want when comparing linear,
second-order, and Monte-Carlo IP / B-plane breakdowns on the same
encounter.

The companion quivr classes :class:`ImpactProbabilities` and
:class:`BPlanes` carry a ``method`` string column (rather than an
opaque int tag) so consumers can group / filter without consulting a
mapping table, `ips.where(pc.field("method") == "second_order")`
(with `import pyarrow.compute as pc`) reads
exactly like the kind of query you actually want to write.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import quivr as qv

from empyrean._convert import (
    AnyOrbits,
    coordinates_to_arrays,
    extract_joint_wire,
    extract_non_grav,
    extract_srp,
)
from empyrean.coordinates.enums import Origin
from empyrean.coordinates.epoch import Epochs, _require_single_epoch
from empyrean.propagation.auto import AutoDecisions, AutoRowBases, AutoWindows, build_auto
from empyrean.propagation.config import (
    _DATACLASS_TO_INT,
    _UNCERTAINTY_METHOD_TO_INT,
    Auto,
    GaussianMixture,
    MonteCarlo,
    SigmaPoint,
    UncertaintyMethod,
    _uncertainty_method_params,
)
from empyrean.propagation.warnings import PropagationWarnings, build_propagation_warnings

FloatArray = np.ndarray[Any, np.dtype[np.float64]]

# Value type for the flat-array orbit-field dict assembled by
# `_common_orbit_args`. The fields are heterogeneous numpy arrays,
# float64 element/covariance/non-grav arrays, a bool `has_covariance`
# mask, int32 representation/frame/origin tag arrays, plus an
# optional float64 `non_grav_dts` (None when no row carries a DT).
_OrbitArg = (
    FloatArray | npt.NDArray[np.bool_] | npt.NDArray[np.int32] | npt.NDArray[np.uint8] | None
)

# ── Method-name canonical strings ────────────────────────────
#
# Stable text labels that show up in the `method` column of the
# tables below. They line up with the `UncertaintyMethod` Python
# enum's lowercase names, so a user who already has a method enum
# can do `ips.where(pc.field("method") == method.value)` (or the analogous
# ``str(method)``) without an extra mapping step.

METHOD_FIRST_ORDER = "first_order"
METHOD_SECOND_ORDER = "second_order"
METHOD_SIGMA_POINT = "sigma_point"
METHOD_MONTE_CARLO = "monte_carlo"
METHOD_AUTO = "auto"
METHOD_GAUSSIAN_MIXTURE = "gaussian_mixture"

# Internal: maps the Rust-side integer tag returned by
# `_compute_impact_probabilities` / `_compute_b_planes` to the
# canonical Python label. The Rust side uses 0=First, 1=Second,
# 2=SigmaPoint, 3=MonteCarlo, 4=Auto (matches the EMPYREAN_UNCERTAINTY_*
# constants in empyrean-c/src/propagate.rs). A missing tag-4 entry silently
# mislabelled Auto IP/B-plane rows.
_TAG_TO_METHOD = {
    0: METHOD_FIRST_ORDER,
    1: METHOD_SECOND_ORDER,
    2: METHOD_SIGMA_POINT,
    3: METHOD_MONTE_CARLO,
    4: METHOD_AUTO,
    5: METHOD_GAUSSIAN_MIXTURE,
}


# ── Quivr tables ──────────────────────────────────────────────


class ImpactProbabilities(qv.Table):
    """Probabilistic impact assessments tagged by uncertainty method.

    One row per (method × orbit × body) close-approach encounter.
    Mirrors :class:`empyrean.propagation.events.PossibleImpacts` plus
    a ``method`` column and the Monte-Carlo bookkeeping (sample
    count, impact count) that's nullable on the per-encounter table
    but populated when MC is among the requested methods.

    The closest-approach time is carried as an :class:`Epochs`
    sub-table in the request scale (the ``end_epoch`` argument's scale)
    rather than a raw MJD float, so the scale travels with the value and
    ``ips.epochs.to_utc()`` / ``.to_tdb()`` convert without re-stating it.
    """

    method = qv.LargeStringColumn()
    """Uncertainty method that produced this row. One of
    ``"first_order"`` / ``"second_order"`` / ``"sigma_point"`` /
    ``"monte_carlo"`` / ``"auto"`` / ``"gaussian_mixture"``."""
    orbit_id = qv.LargeStringColumn()
    """Orbit primary key; matches the input ``Orbits.orbit_id``."""
    object_id = qv.LargeStringColumn(nullable=True)
    """Object metadata label, if carried on the input orbit."""
    body = qv.LargeStringColumn()
    """Body name as the canonical :class:`Origin` string
    (``"Earth"`` / ``"Moon"`` / ``"asteroid_99942"``). Use
    :meth:`Origin.from_string` to lift the column value into a typed
    :class:`Origin`."""
    epochs = Epochs.as_column()
    """Closest-approach epoch as an :class:`Epochs` sub-table, in the
    request scale (the ``end_epoch`` argument's scale)."""
    miss_distance_au = qv.Float64Column()
    """Closest-approach geocentric (or body-centric) distance at the
    nominal trajectory, in au."""
    miss_distance_km = qv.Float64Column()
    """Closest-approach distance in km (convenience copy)."""
    effective_radius_au = qv.Float64Column()
    """The body's physical radius (au), not the gravitationally focused
    radius. The impact probability is computed against the focused radius
    :math:`R_\\mathrm{eff}^2 = R^2(1 + (v_\\mathrm{esc}/v_\\infty)^2)`, which
    :func:`compute_b_planes` reports as ``effective_radius_km``."""
    effective_radius_km = qv.Float64Column()
    """The body's physical radius in km; see :attr:`effective_radius_au`."""
    sigma_distance_au = qv.Float64Column()
    """1σ uncertainty along the miss-distance direction (au);
    linearised even for Monte-Carlo rows."""
    sigma_distance_km = qv.Float64Column()
    """1σ miss-distance uncertainty in km."""
    ip_linear = qv.Float64Column()
    """Linear (Φ Σ Φᵀ-mapped) impact probability. NaN on
    ``"monte_carlo"`` rows (no linear map is carried there); populated on
    every other method. On a ``"sigma_point"`` row it is still the linear
    probability, not that method's own: read :attr:`ip_sigma_point`."""
    relative_velocity_au_day = qv.Float64Column()
    """Hyperbolic-excess velocity magnitude at the close approach
    (au/day). Independent of method."""
    ip_second_order = qv.Float64Column(nullable=True)
    """Park-Scheeres second-order Gaussian impact probability.
    Populated when the propagation carried STTs (i.e. ``method`` is
    ``"second_order"`` or higher)."""
    nonlinearity = qv.Float64Column(nullable=True)
    """Local nonlinearity diagnostic at the close-approach epoch,
    a scalar measure of how much the second-order STT contribution
    would shift the propagated mean relative to the linear map.
    Populated when STTs are available. Treat qualitatively: large
    values indicate :attr:`ip_linear` may disagree with sample-based
    estimates."""
    ip_agm = qv.Float64Column(nullable=True)
    """Adaptive Gaussian-mixture impact probability. Populated when the
    requested method enables the AGM refinement (``"auto"``, or an
    explicit Gaussian-mixture request) AND the encounter's nonlinearity
    exceeded the mixture threshold; null otherwise.

    Coalescing contract: use :attr:`ip_agm` when finite, otherwise
    :attr:`ip_linear`. A null here is **not** a failure; it means the AGM
    splitter did not fire (the encounter's nonlinearity was below
    threshold), so no mixture correction was warranted and the linear
    estimate on the same row stands. Never back-fill this column with the
    linear IP: a null is what lets a consumer tell "AGM ran" from "AGM was
    a no-op"."""
    ip_mc = qv.Float64Column(nullable=True)
    """Monte-Carlo impact probability,
    :attr:`mc_n_impacts` / :attr:`mc_n_samples`. Populated only when
    ``method = "monte_carlo"``."""
    mc_n_samples = qv.UInt64Column(nullable=True)
    """Number of virtual-asteroid samples (``"monte_carlo"`` draws, or the
    ``"sigma_point"`` points); null on rows of the other methods."""
    mc_n_impacts = qv.UInt64Column(nullable=True)
    """Sample count that intersected the focused-radius sphere. Null when
    the row drew no samples; ``0`` when it drew samples and none
    intersected."""
    impact_latitude_deg = qv.Float64Column(nullable=True)
    """Geodetic latitude of the closest-approach surface point on the
    body's reference ellipsoid (degrees, north positive). Null when no
    surface projection was available for this encounter (no
    body-orientation coverage, unmatched close approach, or the body
    has no registered ellipsoid)."""
    impact_longitude_deg = qv.Float64Column(nullable=True)
    """Geodetic longitude of the closest-approach surface point
    (degrees, east positive, [-180, 180]). Null when unavailable."""
    impact_altitude_km = qv.Float64Column(nullable=True)
    """Altitude of the closest-approach point above the reference
    ellipsoid (km). Null when unavailable."""
    mc_interval_lo = qv.Float64Column(nullable=True)
    """Lower bound of the engine's two-sided 95% confidence interval on
    the probability of impact given a resolved draw, the quantity
    :attr:`ip_mc` estimates. It covers sampling error only and is not
    symmetric about ``ip_mc``: it is exactly ``0`` when no draw impacted.
    Null on non-MC rows."""
    mc_interval_hi = qv.Float64Column(nullable=True)
    """Upper bound of the interval whose lower bound is
    :attr:`mc_interval_lo`: exactly ``1`` when every resolved draw
    impacted. Null on non-MC rows."""
    mean_distance_second_order_au = qv.Float64Column(nullable=True)
    """Second-order corrected mean miss distance (au). On Monte-Carlo
    rows carries the sample-mean miss distance instead. Null when the
    producing method computed neither."""
    sigma_distance_second_order_au = qv.Float64Column(nullable=True)
    """Second-order corrected 1σ miss-distance uncertainty (au). Null
    when the producing method carried no second-order derivatives."""
    skewness = qv.Float64Column(nullable=True)
    """Skewness γ₁ of the miss-distance distribution under the
    second-order expansion (dimensionless). Null when not computed."""
    gradient = qv.LargeListColumn(qv.Float64Column())
    """Gradient ∂d/∂x₀ of the closest-approach distance with respect to
    the initial Cartesian state: a length-6 list per row (position
    components dimensionless, velocity components in days). All-zero on
    Monte-Carlo rows and on degenerate zero-miss encounters."""
    distance_hessian = qv.LargeListColumn(qv.Float64Column(), nullable=True)
    """Second derivatives ∂²d/∂x₀ᵢ∂x₀ⱼ of the closest-approach distance,
    a length-36 row-major flattened 6×6 symmetric matrix per row (same
    initial-state units as :attr:`gradient`). Null when the producing
    method carried no second-order derivatives."""
    agm_components = qv.UInt64Column(nullable=True)
    """Number of mixture components used by the adaptive
    Gaussian-mixture IP refinement. Null when the refinement did not
    run (matches :attr:`ip_agm` null)."""
    ip_sigma_point = qv.Float64Column(nullable=True)
    """The ``"sigma_point"`` method's own impact probability: the bivariate
    normal over the focused disc under the sigma-point moment on the
    b-plane. Null on every row of another method, and on a sigma-point row
    the engine refused one for. :attr:`ip_linear` is always the linear probability
    of the row, never this one."""


class BPlanes(qv.Table):
    """B-plane geometry breakdowns tagged by uncertainty method.

    One row per (method × orbit × body) close-approach encounter.
    Mirrors :class:`empyrean_core.impact.BPlaneData` (= villeneuve's
    upstream type) flattened to columns: :math:`B \\cdot R`,
    :math:`B \\cdot T`, miss distance, hyperbolic excess velocity,
    the projected covariance, and the 3σ uncertainty ellipse
    (semi-major / semi-minor / rotation angle).

    The plane follows Kizner's :math:`(B \\cdot T, B \\cdot R)`
    convention with the handedness JPL documents for Horizons:
    :math:`\\hat T` lies in the ecliptic J2000 plane, toward decreasing
    celestial longitude; :math:`\\hat R` points toward decreasing
    celestial latitude (south); :math:`\\hat S` runs along the incoming
    asymptote; and :math:`\\mathbf{B}` is where the asymptote pierces the
    plane. It is not the :math:`(\\xi, \\zeta)` target-plane frame of
    Öpik's encounter theory, whose axes are set by the planet's
    heliocentric velocity.

    Closest-approach time carried as an :class:`Epochs` sub-table,
    same convention as :class:`ImpactProbabilities`.
    """

    orbit_id = qv.LargeStringColumn()
    """Identifier of the orbit this row belongs to, as passed in with the
    input orbits (``Orbits.orbit_id``)."""
    uncertainty_status = qv.LargeStringColumn()
    """Whether the row's uncertainty is delivered: ``"delivered"`` (the
    covariance and ellipse columns are populated), ``"withheld"`` (the
    orbit carries a covariance but the engine delivered no plane
    uncertainty for this row; those columns are null), or
    ``"no_covariance_declared"`` (the orbit declared no covariance, so
    the row carries the nominal plane only: every covariance, ellipse and
    probability column is null, never zero)."""
    method = qv.LargeStringColumn()
    """Uncertainty method that produced this row. One of
    ``"first_order"`` / ``"second_order"`` / ``"sigma_point"`` /
    ``"monte_carlo"`` / ``"auto"`` / ``"gaussian_mixture"``, same tag
    space as :class:`ImpactProbabilities`."""
    body = qv.LargeStringColumn()
    """Body name; B-plane is defined relative to this body's
    hyperbolic-excess-velocity asymptote at closest approach."""
    epochs = Epochs.as_column()
    """Closest-approach epoch as an :class:`Epochs` sub-table, in the
    request scale (the ``end_epoch`` argument's scale)."""
    b_dot_t_km = qv.Float64Column()
    """:math:`B \\cdot T` in km: the component of the B vector along
    :math:`\\hat T`, which lies in the ecliptic J2000 plane toward
    decreasing celestial longitude."""
    b_dot_r_km = qv.Float64Column()
    """:math:`B \\cdot R` in km: the component of the B vector along
    :math:`\\hat R`, which points toward decreasing celestial latitude
    (south)."""
    b_mag_km = qv.Float64Column()
    """Magnitude :math:`|B| = \\sqrt{(B \\cdot T)^2 + (B \\cdot R)^2}`
    in km. Impact requires :math:`|B| < R_\\mathrm{eff}`."""
    v_inf_km_s = qv.Float64Column()
    """Hyperbolic excess velocity :math:`v_\\infty` at the close
    approach (km/s)."""
    effective_radius_km = qv.Float64Column()
    """The radius :math:`|B|` is compared against, in km. On the
    asymptotic plane it is the effective radius, the body radius inflated
    for gravitational focusing,
    :math:`R_\\mathrm{eff}^2 = R^2 (1 + (v_\\mathrm{esc} / v_\\infty)^2)`;
    on a periapsis plane it is the physical radius."""
    body_radius_km = qv.Float64Column()
    """Body radius (km), pre-inflation."""
    cov_tt_km2 = qv.Float64Column(nullable=True)
    """B-plane projected covariance, T-T component (km²)."""
    cov_tr_km2 = qv.Float64Column(nullable=True)
    """B-plane projected covariance, T-R off-diagonal (km²)."""
    cov_rr_km2 = qv.Float64Column(nullable=True)
    """B-plane projected covariance, R-R component (km²)."""
    semi_major_3sig_km = qv.Float64Column(nullable=True)
    """Semi-major axis of the 3σ uncertainty ellipse on the B-plane
    (km), eigenvector of the projected covariance."""
    semi_minor_3sig_km = qv.Float64Column(nullable=True)
    """Semi-minor axis of the 3σ uncertainty ellipse on the B-plane
    (km)."""
    ellipse_angle_rad = qv.Float64Column(nullable=True)
    """Rotation angle of the uncertainty ellipse from the +T axis
    (radians)."""
    ip_linear = qv.Float64Column(nullable=True)
    """Linear impact probability evaluated against the projected
    B-plane covariance: convenience copy of the IP that matches
    this B-plane row."""
    plane_refusal = qv.LargeStringColumn(nullable=True)
    """Why the row's plane uncertainty is withheld, as the engine's typed
    refusal name (for example ``"no_covariance_declared"``); null when the
    uncertainty is delivered. Nested detail (a mixture, sigma-point or Monte
    Carlo refusal's own numbers) rides in :attr:`plane_refusal_message`."""
    plane_disc_refusal = qv.LargeStringColumn(nullable=True)
    """When the refusal is that no target plane could be formed, why; null
    otherwise."""
    plane_refusal_message = qv.LargeStringColumn(nullable=True)
    """The engine's own text for the refusal; null when none."""


# ── Helpers ───────────────────────────────────────────────────

UncertaintyMethodLike = (
    UncertaintyMethod | SigmaPoint | MonteCarlo | GaussianMixture | Auto | str | int
)


@dataclass
class ImpactProbabilityResult:
    """The result of :func:`compute_impact_probabilities`: the rows beside the
    typed warnings the runs raised.

    Attributes
    ----------
    probabilities : ImpactProbabilities
        One row per (method x orbit x body) encounter.
    warnings : PropagationWarnings
        The typed warnings every method's run raised, in the engine's order,
        the same table :func:`empyrean.propagate` returns. ``raised_by_method``
        names the method whose run raised each. Zero rows is a run that
        raised none.
    auto_decisions : AutoDecisions
        What ``Auto`` decided, one row per orbit for each method that was
        ``"auto"`` (``method`` names it; rows run in input-orbit order), the
        table :func:`empyrean.propagate` returns. Where ``Auto`` states the
        destruction probability, it is in ``auto_row_bases``, not in
        ``warnings``. Empty under any other method.
    auto_windows : AutoWindows
        The close-approach windows of those decisions.
    auto_row_bases : AutoRowBases
        Why the row of each orbit carries the rung it does, one row per orbit
        for each ``"auto"`` method, in the order of ``auto_decisions``
        (``orbit_index`` and ``method`` attribute each row; ``row_index`` is
        null, since there is no ``states`` table).
    """

    probabilities: ImpactProbabilities
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)
    auto_decisions: AutoDecisions = field(default_factory=AutoDecisions.empty)
    auto_windows: AutoWindows = field(default_factory=AutoWindows.empty)
    auto_row_bases: AutoRowBases = field(default_factory=AutoRowBases.empty)


@dataclass
class BPlaneResult:
    """The result of :func:`compute_b_planes`: the rows beside the typed
    warnings the runs raised.

    Attributes
    ----------
    b_planes : BPlanes
        One row per (method x orbit x body) encounter.
    warnings : PropagationWarnings
        As :attr:`ImpactProbabilityResult.warnings`.
    auto_decisions : AutoDecisions
        As :attr:`ImpactProbabilityResult.auto_decisions`.
    auto_windows : AutoWindows
        As :attr:`ImpactProbabilityResult.auto_windows`.
    auto_row_bases : AutoRowBases
        As :attr:`ImpactProbabilityResult.auto_row_bases`.
    """

    b_planes: BPlanes
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)
    auto_decisions: AutoDecisions = field(default_factory=AutoDecisions.empty)
    auto_windows: AutoWindows = field(default_factory=AutoWindows.empty)
    auto_row_bases: AutoRowBases = field(default_factory=AutoRowBases.empty)


def _method_warnings(
    raw: list[dict[str, Any]], user_orbit_ids: Sequence[str]
) -> PropagationWarnings:
    """The typed warnings of an impact or B-plane run, with the raising method
    named and an orbit named by position mapped to the caller's own id."""
    rows: list[dict[str, Any]] = []
    for w in raw:
        row = dict(w)
        tag = row.pop("raised_by_method_tag")
        row["raised_by_method"] = _TAG_TO_METHOD.get(int(tag), f"unknown_{int(tag)}")
        oid = row.get("orbit_id")
        if oid is not None:
            fixed, _ = _recover_user_ids([oid], user_orbit_ids, None)
            row["orbit_id"] = fixed[0]
        rows.append(row)
    return build_propagation_warnings(rows)


def _method_auto(
    raw: dict[str, list[dict[str, Any]]], user_orbit_ids: Sequence[str]
) -> tuple[AutoDecisions, AutoWindows, AutoRowBases]:
    """What ``Auto`` decided in an impact or B-plane run: the extension's
    records with the method named and the caller's own orbit id on each."""
    named: dict[str, list[dict[str, Any]]] = {}
    for key, records in raw.items():
        rows = []
        for r in records:
            row = dict(r)
            tag = row.pop("method_tag")
            row["method"] = _TAG_TO_METHOD.get(int(tag), f"unknown_{int(tag)}")
            row["orbit_id"] = user_orbit_ids[row["orbit_index"]]
            rows.append(row)
        named[key] = rows
    return build_auto(named)


def _method_to_tag(m: UncertaintyMethodLike) -> int:
    """Map a Python-level method spec to the int tag the Rust side expects."""
    if isinstance(m, (SigmaPoint, MonteCarlo, GaussianMixture, Auto)):
        return _DATACLASS_TO_INT[type(m)]
    if isinstance(m, str):
        tag = _UNCERTAINTY_METHOD_TO_INT.get(m.lower())
        if tag is None:
            raise ValueError(f"unknown uncertainty method: {m}")
        return tag
    if isinstance(m, UncertaintyMethod):
        return _UNCERTAINTY_METHOD_TO_INT[m]
    if isinstance(m, int):
        return m
    raise TypeError(
        f"unsupported method spec: {type(m).__name__}; pass an UncertaintyMethod "
        f"enum member, a wire string (e.g. 'first_order'), or a SigmaPoint / "
        f"MonteCarlo / GaussianMixture / Auto dataclass"
    )


def _flatten_method_specs(
    methods: Sequence[UncertaintyMethodLike],
) -> tuple[list[int], dict[str, list[Any]]]:
    """Lower a sequence of method specs to the flat columns the binding takes.

    Returns the integer tag column plus twelve positionally-aligned parameter
    columns: one entry per requested method, in the order given. A
    :class:`SigmaPoint` / :class:`MonteCarlo` / :class:`GaussianMixture` /
    :class:`Auto` dataclass contributes its own parameters at its own index;
    every other spec form (enum, wire string, legacy int) contributes the
    engine defaults, so a default-constructed dataclass and its enum
    shorthand lower to identical columns.

    Collapsing a spec to its bare tag here would discard the parameters, which
    is how ``MonteCarlo(n_samples=100_000)`` /
    ``GaussianMixture(threshold=0.5)`` previously reached the engine as
    default-parameter methods.
    """
    tags: list[int] = []
    mc_n_samples: list[int] = []
    mc_seed: list[int | None] = []
    gm_threshold: list[float] = []
    gm_max_depth: list[int] = []
    gm_components_per_split: list[int] = []
    for m in methods:
        # Tag first: it owns spec-type validation and raises for an
        # unsupported spec before any parameter is read.
        tags.append(_method_to_tag(m))
        params = _uncertainty_method_params(m)
        mc_n_samples.append(params.mc_n_samples)
        mc_seed.append(params.mc_seed)
        gm_threshold.append(params.gm_threshold)
        gm_max_depth.append(params.gm_max_depth)
        gm_components_per_split.append(params.gm_components_per_split)
    return tags, {
        "method_mc_n_samples": mc_n_samples,
        "method_mc_seed": mc_seed,
        "method_gm_threshold": gm_threshold,
        "method_gm_max_depth": gm_max_depth,
        "method_gm_components_per_split": gm_components_per_split,
    }


def _tags_to_method_strings(tags: npt.NDArray[np.integer[Any]]) -> list[str]:
    """Convert the Rust-side integer tag column to the canonical
    string labels exposed on the quivr tables. Unknown tags (which
    shouldn't occur; every value comes from a Rust match arm) fall
    back to a stable ``"unknown_<n>"`` string rather than raising,
    so a downstream consumer doesn't lose the rest of the table to
    one corrupt entry."""
    return [_TAG_TO_METHOD.get(int(t), f"unknown_{int(t)}") for t in tags]


def _common_orbit_args(orbits: AnyOrbits) -> dict[str, Any]:
    """Pull the flat-array orbit fields the Rust side needs.

    Mirrors what :func:`empyrean.propagate` extracts before it
    dispatches to ``_propagate``: same orbit shape, same fields,
    same units.
    """
    (
        epochs_arr,
        elements_arr,
        covariances_arr,
        has_cov_arr,
        reps_arr,
        frames_arr,
        origins_arr,
    ) = coordinates_to_arrays(orbits.coordinates)

    # The Marsden force slot: coefficients, g(r) law and time delay.
    ng = extract_non_grav(orbits)
    # The orbit's packed joint: the single covariance home. Passed through
    # only when a row carries one, so a StateAndNonGrav-fitted orbit re-fed
    # into the IP / B-plane input path keeps its full joint; an impact
    # probability computed against a block-diagonal covariance would
    # understate the tails, asserting the state and parameters were
    # independent when one fit produced both.
    joint_wire = extract_joint_wire(orbits)
    # SRP force slot; passed through only when a row carries one, so a
    # State+AMRAT-fitted (or SRP-primed) orbit re-fed into the IP / B-plane
    # input path keeps its slot. Gated like the other optional arrays so the
    # common no-SRP case skips the FFI marshal.
    srp_has, srp_amrat_arr, srp_cr_arr = extract_srp(orbits)
    srp_present = bool(srp_has.any())
    has_srp: npt.NDArray[np.uint8] | None = srp_has if srp_present else None
    srp_amrat: FloatArray | None = srp_amrat_arr if srp_present else None
    srp_cr: FloatArray | None = srp_cr_arr if srp_present else None
    return {
        "epochs": epochs_arr,
        "elements": elements_arr,
        "covariances": covariances_arr,
        "has_covariance": has_cov_arr,
        "representations": reps_arr,
        "frames": frames_arr,
        "origins": origins_arr,
        "a1s": ng.a1,
        "a2s": ng.a2,
        "a3s": ng.a3,
        **ng.optional_arguments(),
        "has_srp": has_srp,
        "srp_amrat": srp_amrat,
        "srp_cr": srp_cr,
        "covariance": joint_wire,
    }


def _nan_to_null(arr: FloatArray) -> pa.Array:
    """Convert a float64 numpy array with NaN sentinels to a nullable
    pyarrow array: quivr nullable columns expect arrow nulls, not
    NaN, for downstream consumers (pandas, polars, joins, …)."""
    mask = np.isnan(arr)
    return pa.array(arr, mask=mask)


def _zero_to_null(arr: npt.NDArray[np.uint64]) -> pa.Array:
    """Convert a uint64 numpy array with 0 sentinels to a nullable
    pyarrow array, used for the MC sample / impact counts which
    return 0 when the row's method wasn't Monte-Carlo."""
    mask = arr == 0
    return pa.array(arr, mask=mask)


def _count_null_without_sample(
    counts: npt.NDArray[np.uint64], n_samples: npt.NDArray[np.uint64]
) -> pa.Array:
    """Convert a uint64 count of a sampled run to a nullable pyarrow array,
    null where the row drew no sample (it was not a sampled run).

    A sampled row that found no impactor has a real count of zero, which is
    information (``ip_mc`` is then 0.0 over that many draws); only a row
    with no draws has no count to report.
    """
    return pa.array(counts, mask=np.asarray(n_samples) == 0)


def _matrix_rows_to_null(arr: FloatArray) -> pa.Array:
    """(n, 6, 6) float array -> nullable large_list<float64> of
    length-36 row-major rows; a row is null when every entry is NaN
    (the FFI absent sentinel)."""
    if arr.shape[0] == 0:
        return pa.array([], type=pa.large_list(pa.float64()))
    flat = arr.reshape(arr.shape[0], -1)
    mask = np.isnan(flat).all(axis=1)
    return pa.array(
        [None if m else row.tolist() for m, row in zip(mask, flat, strict=True)],
        type=pa.large_list(pa.float64()),
    )


# ── Public API ────────────────────────────────────────────────


def _recover_user_ids(
    fabricated_orbit_ids: Sequence[str],
    user_orbit_ids: Sequence[str],
    user_object_ids: Sequence[str | None] | None,
) -> tuple[list[str], list[str | None]]:
    """Parse the C ABI's fabricated ``"orbit_{i}"`` strings back to
    indices and return the corresponding user-supplied orbit_id and
    object_id strings. Falls back to the fabricated value for orbit_id
    and ``None`` for object_id when the parse fails (defensive: every
    row should match the pattern in practice).
    """
    out_orbit_ids: list[str] = []
    out_object_ids: list[str | None] = []
    for fab in fabricated_orbit_ids:
        idx: int | None = None
        if isinstance(fab, str) and fab.startswith("orbit_"):
            try:
                idx = int(fab[len("orbit_") :])
            except ValueError:
                idx = None
        if idx is not None and 0 <= idx < len(user_orbit_ids):
            out_orbit_ids.append(user_orbit_ids[idx])
            obj = (
                user_object_ids[idx]
                if user_object_ids is not None and idx < len(user_object_ids)
                else None
            )
            out_object_ids.append(obj if obj else None)
        else:
            out_orbit_ids.append(fab)
            out_object_ids.append(None)
    return out_orbit_ids, out_object_ids


# A positional id the C ABI fabricated for an orbit: ``orbit_<i>`` as a whole
# token, ``i`` without a leading zero.
_POSITIONAL_ORBIT_ID = re.compile(r"(?<![A-Za-z0-9_])orbit_(0|[1-9][0-9]*)(?![A-Za-z0-9_])")


@contextmanager
def _caller_ids_in_refusals(user_orbit_ids: Sequence[str]) -> Iterator[None]:
    """Name the caller's orbits in a refusal of the impact entry points.

    The batch reaches the engine under positional ids (``orbit_0``, ...), so a
    refusal that names a failed orbit names that id. This re-raises the
    refusal with every such whole token replaced by the caller's own
    ``orbit_id`` at that position, and ``orbit_id`` on the exception re-seated
    from its ``orbit_index``; the type and every other attribute are kept.
    """
    try:
        yield
    except RuntimeError as exc:

        def caller(m: re.Match[str]) -> str:
            i = int(m.group(1))
            return str(user_orbit_ids[i]) if i < len(user_orbit_ids) else m.group(0)

        renamed = type(exc)(_POSITIONAL_ORBIT_ID.sub(caller, str(exc)))
        for name in ("orbit_index", "orbit_id", "epoch_mjd_tdb"):
            if hasattr(exc, name):
                setattr(renamed, name, getattr(exc, name))
        index = getattr(exc, "orbit_index", None)
        if index is not None and 0 <= index < len(user_orbit_ids):
            setattr(renamed, "orbit_id", user_orbit_ids[index])  # noqa: B010
        raise renamed from None


def compute_impact_probabilities(
    orbits: AnyOrbits,
    end_epoch: Epochs,
    methods: Sequence[UncertaintyMethodLike],
    body_filter: Sequence[Origin | str] | None = None,
) -> ImpactProbabilityResult:
    """Run impact-probability detection over a propagation window with
    one full propagation per supplied :class:`UncertaintyMethod`.

    Parameters
    ----------
    orbits : CartesianOrbits | CometaryOrbits | KeplerianOrbits | SphericalOrbits
        Input orbits with optional covariance and non-gravitational
        parameters. Same shape :func:`empyrean.propagate` accepts.
    end_epoch : Epochs
        End of the propagation window: a length-1 :class:`Epochs` in any
        time scale, converted to TDB internally. Build one with
        ``Epochs.from_mjd([value], scale="tdb")`` (or ``scale="utc"``); a
        bare float is refused, as it carries no time scale.
    methods : sequence of UncertaintyMethod / str / dataclass
        Which uncertainty methods to run. One full propagation runs
        per method (in order); the result rows are tagged with the
        method via the ``method`` string column.

        Each entry may be a :class:`~empyrean.propagation.config.SigmaPoint`
        / :class:`~empyrean.propagation.config.MonteCarlo` /
        :class:`~empyrean.propagation.config.GaussianMixture` dataclass, and
        that entry's own parameters are carried through to the engine for
        that method, ``MonteCarlo(n_samples=100_000, seed=7)`` draws 100 000
        samples from that seed, and
        ``GaussianMixture(threshold=0.5, max_depth=4, components_per_split=5)``
        configures the mixture splitter. Parameters are per entry: methods in
        the same call do not share them.

        The :class:`~empyrean.propagation.config.UncertaintyMethod` enum, its
        wire string, and a raw integer tag select the same method with engine
        defaults.

        ``SigmaPoint()`` and ``Auto()`` carry no parameter: the canonical
        2N+1 unscented set is parameter-free, and Auto judges each row from
        the data.
    body_filter : sequence of Origin | str, optional
        Restrict event monitoring to specific bodies. Pass
        :class:`Origin` instances (e.g. ``[Origin.EARTH, Origin.MOON]``)
        or canonical names. Default monitors every body in the
        ephemeris.

    Returns
    -------
    ImpactProbabilityResult
        ``probabilities`` is the quivr table: one row per
        (method × orbit × body) encounter, with the full column list of
        :class:`ImpactProbabilities`; ``warnings`` is the typed warnings the
        runs raised; ``auto_decisions``, ``auto_windows`` and ``auto_row_bases``
        say what ``"auto"`` decided, as :func:`empyrean.propagate` does, one row
        per orbit for each ``"auto"`` method with the method on each row (empty
        under any other method). ``method`` takes
        ``"first_order"`` / ``"second_order"`` / ``"sigma_point"`` /
        ``"monte_carlo"`` / ``"auto"`` / ``"gaussian_mixture"``.

    Raises
    ------
    RuntimeError
        When any orbit of a method's run failed. An orbit the engine refuses
        or cannot fly has no events, so its missing rows would read as "no
        impact risk": every run is read before any row, and the call returns
        none. The message names every failed orbit by its ``orbit_id`` with
        the engine's reason; ``orbit_index`` and ``orbit_id`` on the exception
        place the first of them. An orbit that propagated and met no
        encounter is not a failure: it has no row, and that absence means no
        qualifying close approach.

        Also when any orbit declares no covariance: an impact probability is
        the share of an orbit's uncertainty that meets the body, so such an
        orbit has none, and the other orbits' rows beside its absence would
        read as "no impact risk" for it. The batch is refused before anything
        flies, under every method; the message names every such orbit by its
        ``orbit_id`` and ``orbit_index`` and ``orbit_id`` on the exception
        place the first. :func:`compute_b_planes` gives such an orbit its
        nominal close approach.

        Also when a close approach or an impact of any orbit has no record:
        it would read as "no close approach", so no row is returned and the
        message names every such encounter by its ``orbit_id``, body, epoch
        and event. Under ``"monte_carlo"`` an orbit whose declared covariance
        the engine refuses as the source of its draws (a coordinate declared
        exactly known, say) has no member and no record: the call refuses it
        first, naming every such orbit with the engine's reason, even when it
        meets no body. Under ``"first_order"`` the same orbit answers. Also
        for a failure of the call itself (an empty request, data the context does not carry). Every
        refusal is a ``RuntimeError``; the message carries the engine's
        category, ``(code -1)`` for a refused input, ``-2`` for data the
        context does not carry, ``-4`` for a flight that did not converge.

    Notes
    -----
    The call takes no integrator settings: it flies the engine's own
    tolerance, ``1e-9``, not the ``1e-7`` an unset ``epsilon`` means in
    :func:`empyrean.propagate`.

    Each method's result is computed with a separate propagation run;
    different uncertainty backings (linear, second-order, sample cloud)
    don't yet share an integration step. The cost scales linearly with
    ``len(methods)``.

    Row counts are not comparable across methods. The analytic methods emit
    one row per detected close approach, while Monte-Carlo emits at most one
    row per body.
    """
    from empyrean._convert import origin_to_naif
    from empyrean._empyrean_rs import _compute_impact_probabilities

    end_mjd = _require_single_epoch(end_epoch, "compute_impact_probabilities() end_epoch")
    args = _common_orbit_args(orbits)
    method_tags, method_params = _flatten_method_specs(methods)
    filter_arg = [origin_to_naif(o) for o in body_filter] if body_filter else None
    user_orbit_ids = orbits.orbit_id.to_pylist()

    with _caller_ids_in_refusals(user_orbit_ids):
        out = _compute_impact_probabilities(
            epochs=args["epochs"],
            elements=args["elements"],
            covariances=args["covariances"],
            has_covariance=args["has_covariance"],
            representations=args["representations"],
            frames=args["frames"],
            origins=args["origins"],
            end_mjd_tdb=end_mjd,
            a1s=args["a1s"],
            a2s=args["a2s"],
            a3s=args["a3s"],
            method_tags=method_tags,
            **method_params,
            body_filter_naif=filter_arg,
            non_grav_dts=args["non_grav_dts"],
            has_srp=args["has_srp"],
            srp_amrat=args["srp_amrat"],
            srp_cr=args["srp_cr"],
            # The orbit's packed joint. An impact probability computed against a
            # block-diagonal covariance understates the tails: it asserts the
            # state and the parameters were independent when one fit produced
            # both. No key when no orbit carries one.
            covariance=args["covariance"],
            ng_alphas=args["ng_alphas"],
            ng_r0s=args["ng_r0s"],
            ng_ms=args["ng_ms"],
            ng_ns=args["ng_ns"],
            ng_ks=args["ng_ks"],
        )

    # The C ABI fabricates each row's orbit_id as `"orbit_{i}"` and
    # leaves object_id empty. Recover the user-supplied IDs by parsing
    # the index out of the fabricated
    # string and looking up the orbits batch.
    user_object_ids = orbits.object_id.to_pylist() if orbits.object_id is not None else None
    fixed_orbit_ids, fixed_object_ids = _recover_user_ids(
        out["orbit_id"], user_orbit_ids, user_object_ids
    )

    table = ImpactProbabilities.from_kwargs(
        method=_tags_to_method_strings(out["method_tag"]),
        orbit_id=fixed_orbit_ids,
        object_id=fixed_object_ids,
        body=out["body"],
        epochs=Epochs.from_kwargs(mjd=out["epoch_mjd_tdb"], scale="tdb").to_scale(end_epoch.scale),
        miss_distance_au=out["miss_distance_au"],
        miss_distance_km=out["miss_distance_km"],
        effective_radius_au=out["effective_radius_au"],
        effective_radius_km=out["effective_radius_km"],
        sigma_distance_au=out["sigma_distance_au"],
        sigma_distance_km=out["sigma_distance_km"],
        ip_linear=out["ip_linear"],
        relative_velocity_au_day=out["relative_velocity_au_day"],
        ip_second_order=_nan_to_null(out["ip_second_order"]),
        nonlinearity=_nan_to_null(out["nonlinearity"]),
        ip_agm=_nan_to_null(out["ip_agm"]),
        ip_mc=_nan_to_null(out["ip_mc"]),
        mc_n_samples=_zero_to_null(out["mc_n_samples"]),
        mc_n_impacts=_count_null_without_sample(out["mc_n_impacts"], out["mc_n_samples"]),
        impact_latitude_deg=_nan_to_null(out["impact_latitude_deg"]),
        impact_longitude_deg=_nan_to_null(out["impact_longitude_deg"]),
        impact_altitude_km=_nan_to_null(out["impact_altitude_km"]),
        mc_interval_lo=_nan_to_null(out["mc_interval_lo"]),
        mc_interval_hi=_nan_to_null(out["mc_interval_hi"]),
        mean_distance_second_order_au=_nan_to_null(out["mean_distance_second_order_au"]),
        sigma_distance_second_order_au=_nan_to_null(out["sigma_distance_second_order_au"]),
        skewness=_nan_to_null(out["skewness"]),
        gradient=np.asarray(out["gradient"]).tolist(),
        distance_hessian=_matrix_rows_to_null(np.asarray(out["distance_hessian"])),
        agm_components=_zero_to_null(out["agm_components"]),
        ip_sigma_point=_nan_to_null(out["ip_sigma_point"]),
    )
    decisions, windows, row_bases = _method_auto(out["auto"], user_orbit_ids)
    return ImpactProbabilityResult(
        probabilities=table,
        warnings=_method_warnings(out["warnings"], user_orbit_ids),
        auto_decisions=decisions,
        auto_windows=windows,
        auto_row_bases=row_bases,
    )


def compute_b_planes(
    orbits: AnyOrbits,
    end_epoch: Epochs,
    methods: Sequence[UncertaintyMethodLike],
    body_filter: Sequence[Origin | str] | None = None,
) -> BPlaneResult:
    """Run B-plane breakdown extraction over a propagation window with
    one full propagation per supplied :class:`UncertaintyMethod`.

    Same call shape as :func:`compute_impact_probabilities`, but the
    output table carries the B-plane geometry (B·R, B·T, miss
    distance, 3σ ellipse, projected covariance) for every detected
    close approach instead of the IP record.

    ``methods`` follows the same contract: a
    :class:`~empyrean.propagation.config.SigmaPoint` /
    :class:`~empyrean.propagation.config.MonteCarlo` /
    :class:`~empyrean.propagation.config.GaussianMixture` dataclass carries
    its own parameters through to the engine for that method, while the
    :class:`~empyrean.propagation.config.UncertaintyMethod` enum, its wire
    string, and a raw integer tag select the method with engine defaults.
    ``SigmaPoint()`` and ``Auto()`` carry no parameter.

    Returns
    -------
    BPlaneResult
        ``b_planes`` is the quivr table: one row per (method × orbit × body)
        close approach, with the full column list of :class:`BPlanes`. An
        orbit that declares no covariance delivers its nominal plane with every
        uncertainty column null (``uncertainty_status`` is
        ``"no_covariance_declared"``); it is not refused. ``warnings`` is the
        typed warnings the runs raised; ``auto_decisions``, ``auto_windows`` and
        ``auto_row_bases`` are as in :func:`compute_impact_probabilities`.
        ``method`` takes
        ``"first_order"`` / ``"second_order"`` / ``"sigma_point"`` /
        ``"monte_carlo"`` / ``"auto"`` / ``"gaussian_mixture"``.

    Raises
    ------
    RuntimeError
        When any orbit of a method's run failed, exactly as
        :func:`compute_impact_probabilities`: no row is returned and the
        message names every failed orbit by its ``orbit_id`` with the
        engine's reason. An orbit that propagated and met no close approach
        is not a failure: it has no row, and that absence means no close
        approach. A close approach whose record withholds its plane raises
        too, rather than returning a row without a plane, and so does a
        periapsis or an impact the run formed no record for (the message names
        every such encounter by its ``orbit_id``, body, epoch and event). Every refusal is a
        ``RuntimeError`` whose message carries the engine's category,
        ``(code -1)`` for a refused input, ``-2`` for data the context does
        not carry, ``-4`` for a flight that did not converge.

    Notes
    -----
    The call takes no integrator settings: it flies the engine's own
    tolerance, ``1e-9``, not the ``1e-7`` an unset ``epsilon`` means in
    :func:`empyrean.propagate`.
    """
    from empyrean._convert import origin_to_naif
    from empyrean._empyrean_rs import _compute_b_planes

    end_mjd = _require_single_epoch(end_epoch, "compute_b_planes() end_epoch")
    args = _common_orbit_args(orbits)
    method_tags, method_params = _flatten_method_specs(methods)
    filter_arg = [origin_to_naif(o) for o in body_filter] if body_filter else None
    user_orbit_ids = orbits.orbit_id.to_pylist()

    with _caller_ids_in_refusals(user_orbit_ids):
        out = _compute_b_planes(
            epochs=args["epochs"],
            elements=args["elements"],
            covariances=args["covariances"],
            has_covariance=args["has_covariance"],
            representations=args["representations"],
            frames=args["frames"],
            origins=args["origins"],
            end_mjd_tdb=end_mjd,
            a1s=args["a1s"],
            a2s=args["a2s"],
            a3s=args["a3s"],
            method_tags=method_tags,
            **method_params,
            body_filter_naif=filter_arg,
            non_grav_dts=args["non_grav_dts"],
            has_srp=args["has_srp"],
            srp_amrat=args["srp_amrat"],
            srp_cr=args["srp_cr"],
            # The orbit's packed joint. An impact probability computed against a
            # block-diagonal covariance understates the tails: it asserts the
            # state and the parameters were independent when one fit produced
            # both. No key when no orbit carries one.
            covariance=args["covariance"],
            ng_alphas=args["ng_alphas"],
            ng_r0s=args["ng_r0s"],
            ng_ms=args["ng_ms"],
            ng_ns=args["ng_ns"],
            ng_ks=args["ng_ks"],
        )

    # The C ABI names a row's orbit by its position when no identifier travels
    # with the batch; recover the caller's own identifiers by that position.
    fixed_orbit_ids, _ = _recover_user_ids(out["orbit_id"], user_orbit_ids, None)

    table = BPlanes.from_kwargs(
        orbit_id=fixed_orbit_ids,
        uncertainty_status=out["uncertainty_status"],
        method=_tags_to_method_strings(out["method_tag"]),
        body=out["body"],
        epochs=Epochs.from_kwargs(mjd=out["epoch_mjd_tdb"], scale="tdb").to_scale(end_epoch.scale),
        b_dot_t_km=out["b_dot_t_km"],
        b_dot_r_km=out["b_dot_r_km"],
        b_mag_km=out["b_mag_km"],
        v_inf_km_s=out["v_inf_km_s"],
        effective_radius_km=out["effective_radius_km"],
        body_radius_km=out["body_radius_km"],
        cov_tt_km2=_nan_to_null(out["cov_tt_km2"]),
        cov_tr_km2=_nan_to_null(out["cov_tr_km2"]),
        cov_rr_km2=_nan_to_null(out["cov_rr_km2"]),
        semi_major_3sig_km=_nan_to_null(out["semi_major_3sig_km"]),
        semi_minor_3sig_km=_nan_to_null(out["semi_minor_3sig_km"]),
        ellipse_angle_rad=_nan_to_null(out["ellipse_angle_rad"]),
        ip_linear=_nan_to_null(out["ip_linear"]),
        plane_refusal=out["plane_refusal"],
        plane_disc_refusal=out["plane_disc_refusal"],
        plane_refusal_message=out["plane_refusal_message"],
    )
    decisions, windows, row_bases = _method_auto(out["auto"], user_orbit_ids)
    return BPlaneResult(
        b_planes=table,
        warnings=_method_warnings(out["warnings"], user_orbit_ids),
        auto_decisions=decisions,
        auto_windows=windows,
        auto_row_bases=row_bases,
    )
