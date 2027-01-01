"""Event types from orbit propagation.

Each event type is a quivr Table with ``orbit_id`` (primary key) and
``object_id`` (optional metadata) columns. Tables are grouped inside
the :class:`Events` dataclass returned by propagation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, TypeVar

import pyarrow as pa
import pyarrow.compute as pc
import quivr as qv

from empyrean.coordinates.enums import Origin
from empyrean.coordinates.epoch import Epochs

if TYPE_CHECKING:
    from typing import Protocol

    class _IsIn(Protocol):
        """Static signature for ``pyarrow.compute.is_in``.

        pyarrow ships ``py.typed`` but generates every ``pyarrow.compute``
        function dynamically at import, so it declares no static signature for
        ``is_in``. Bind it to this precisely-typed callable so the call site
        type-checks without resorting to ``Any`` or ``# type: ignore``.
        """

        def __call__(
            self, values: pa.ChunkedArray, /, *, value_set: pa.Array
        ) -> pa.BooleanArray: ...

    _is_in: _IsIn
else:
    _is_in = pc.is_in

_T = TypeVar("_T", bound=qv.Table)


def _select_event_table_by_orbit(table: _T, orbit_ids: list[str]) -> _T:
    """Filter a per-event-type quivr Table to rows matching the given orbit_ids."""
    if len(table) == 0:
        return table
    mask = _is_in(table.column("orbit_id"), value_set=pa.array(orbit_ids))
    return table.apply_mask(mask)


# ── Summary ──────────────────────────────────────────────────


class EventSummary(qv.Table):
    """One-row-per-event summary across all event types."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    event_type = qv.LargeStringColumn()
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()


# ── Close approaches ────────────────────────────────────────


class CloseApproachStarts(qv.Table):
    """Close approach zone entry events."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()


class CloseApproachEnds(qv.Table):
    """Close approach zone exit events."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()


# ── Periapses ────────────────────────────────────────────────


class Periapses(qv.Table):
    """Periapsis (closest approach) events within a CA zone."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    relative_velocity_au_day = qv.Float64Column()
    relative_x = qv.Float64Column()
    relative_y = qv.Float64Column()
    relative_z = qv.Float64Column()
    relative_vx = qv.Float64Column()
    relative_vy = qv.Float64Column()
    relative_vz = qv.Float64Column()


# ── Impacts ──────────────────────────────────────────────────


class Impacts(qv.Table):
    """Nominal impact events (body surface intersection).

    ``relative_velocity_au_day`` is the body-relative impact speed carried
    through the flat C-ABI event surface (mirroring
    :class:`AtmosphericEntries`); it is null on any impact row the engine
    did not resolve a relative velocity for, never a defaulted zero.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    latitude_deg = qv.Float64Column(nullable=True)
    longitude_deg = qv.Float64Column(nullable=True)
    altitude_km = qv.Float64Column(nullable=True)
    relative_velocity_au_day = qv.Float64Column(nullable=True)


# ── Possible impacts ────────────────────────────────────────


class PossibleImpacts(qv.Table):
    """Probabilistic impact assessments from covariance analysis."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    miss_distance_au = qv.Float64Column()
    miss_distance_km = qv.Float64Column()
    effective_radius_au = qv.Float64Column()
    """The body's physical radius (au), not the gravitationally focused
    radius. The impact probability is computed against the focused radius,
    which ``compute_b_planes`` reports as ``effective_radius_km``."""
    effective_radius_km = qv.Float64Column()
    """The body's physical radius (km); see :attr:`effective_radius_au`."""
    sigma_distance_au = qv.Float64Column()
    ip_linear = qv.Float64Column()
    relative_velocity_au_day = qv.Float64Column()
    ip_second_order = qv.Float64Column(nullable=True)
    nonlinearity = qv.Float64Column(nullable=True)
    ip_agm = qv.Float64Column(nullable=True)
    ip_mc = qv.Float64Column(nullable=True)


# ── Atmospheric ──────────────────────────────────────────────


class AtmosphericEntries(qv.Table):
    """Atmospheric entry events (Karman line inbound crossing).

    ``distance_au`` is the body-CENTER crossing distance (the Karman
    radius). ``altitude_km`` is the true altitude above the reference
    ellipsoid from the planetodetic ground track, and
    ``latitude_deg`` / ``longitude_deg`` the sub-point: all three null
    when the ground track is unresolved (they are NOT
    ``distance_au`` relabelled). ``relative_velocity_au_day`` is the
    body-relative speed at entry.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    altitude_km = qv.Float64Column(nullable=True)
    relative_velocity_au_day = qv.Float64Column(nullable=True)
    latitude_deg = qv.Float64Column(nullable=True)
    longitude_deg = qv.Float64Column(nullable=True)


class AtmosphericExits(qv.Table):
    """Atmospheric exit events."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()


# ── Capture ──────────────────────────────────────────────────


class CaptureStarts(qv.Table):
    """Temporary gravitational capture start events."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    relative_velocity_au_day = qv.Float64Column()
    two_body_energy = qv.Float64Column()
    jacobi_constant = qv.Float64Column(nullable=True)
    jacobi_constant_sigma = qv.Float64Column(nullable=True)
    jacobi_constant_l1 = qv.Float64Column(nullable=True)
    jacobi_constant_l2 = qv.Float64Column(nullable=True)


class CaptureEnds(qv.Table):
    """Temporary gravitational capture end (escape) events."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    relative_velocity_au_day = qv.Float64Column()
    two_body_energy = qv.Float64Column()
    jacobi_constant = qv.Float64Column(nullable=True)
    jacobi_constant_sigma = qv.Float64Column(nullable=True)
    jacobi_constant_l1 = qv.Float64Column(nullable=True)
    jacobi_constant_l2 = qv.Float64Column(nullable=True)
    n_periapses = qv.Int32Column()


# ── Surface egress ───────────────────────────────────────────


class SurfaceExits(qv.Table):
    """Surface egress events: the trajectory crosses the body's surface outbound.

    The time-reversal partner of :class:`Impacts` for a body with no
    atmosphere. ``latitude_deg`` / ``longitude_deg`` / ``altitude_km`` are
    the planetodetic sub-point and ``relative_velocity_au_day`` the
    body-relative speed; each is null when the engine did not resolve it.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    latitude_deg = qv.Float64Column(nullable=True)
    longitude_deg = qv.Float64Column(nullable=True)
    altitude_km = qv.Float64Column(nullable=True)
    relative_velocity_au_day = qv.Float64Column(nullable=True)


# ── Sampled contact outside every encounter ──────────────────


class SampledContactsOutsideEncounters(qv.Table):
    """A sampled member's contact with a body that lies in no encounter's tally.

    Every sampled contact is delivered exactly once: inside one
    encounter's possible-impact tally, or here with the ``reason`` it was
    not attributed. ``contact_kind`` is ``"surface"`` or
    ``"atmospheric_entry"``; ``sample_method`` is ``"sigma_point"`` or
    ``"monte_carlo"``; ``reason`` is ``"no_nominal_close_approach"``,
    ``"inside_nominal_capture"`` or ``"encounter_withheld"``.
    ``reason_start_mjd_tdb`` / ``reason_end_mjd_tdb`` are, for
    ``inside_nominal_capture``, the capture's start and end (null where the
    capture is open), and for ``encounter_withheld`` the withheld
    encounter's periapsis epoch in ``reason_start_mjd_tdb``. The relative
    state is the bisected contact state in the run's integration frame.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    relative_velocity_au_day = qv.Float64Column()
    relative_x = qv.Float64Column()
    relative_y = qv.Float64Column()
    relative_z = qv.Float64Column()
    relative_vx = qv.Float64Column()
    relative_vy = qv.Float64Column()
    relative_vz = qv.Float64Column()
    contact_kind = qv.LargeStringColumn()
    sample_method = qv.LargeStringColumn()
    member_index = qv.Int64Column()
    drawn = qv.Int64Column()
    reason = qv.LargeStringColumn()
    reason_start_mjd_tdb = qv.Float64Column(nullable=True)
    reason_end_mjd_tdb = qv.Float64Column(nullable=True)


# ── Capture at the start of the arc, and capture episodes ────


class CapturedAtEpochs(qv.Table):
    """An arc that starts captured: the capture criterion holds at the epoch.

    One per (orbit, body), at the propagation epoch. The capture began
    before the propagated arc, so there is no
    :class:`CaptureStarts` row for it. ``criterion`` is
    ``"population"``, ``"individual"`` or ``"energy_only"``.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    two_body_energy = qv.Float64Column()
    criterion = qv.LargeStringColumn()


class CaptureEpisodes(qv.Table):
    """One row per capture episode, with the one probability it delivers.

    ``epochs`` is the capture's start (the arc's first instant when
    ``starts_captured``); ``end_mjd_tdb`` is its end, null while the
    capture is still open at the run's edge. ``method`` is the covariance
    kind the nested per-periapsis probabilities are under (a
    :class:`~empyrean.propagation.tagged_covariance.CovarianceKind` value).
    ``probability_status`` is ``"monte_carlo"`` (``probability`` and its
    exact 95 percent interval ``interval_lo`` / ``interval_hi`` are
    delivered, with the draw tally), ``"withheld_not_an_estimator"`` (the
    method has no estimator of the episode probability) or
    ``"withheld_no_resolved_draw"`` (no draw resolved; the tally says how
    they ended). The tally counts, ``tally_*`` and ``drawn``, are null when
    there is no tally. The periapsis records are the
    :class:`CapturePeriapses` rows with the same ``orbit_id``, ``body`` and
    ``episode_start_mjd_tdb``.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    end_mjd_tdb = qv.Float64Column(nullable=True)
    starts_captured = qv.BooleanColumn()
    method = qv.LargeStringColumn()
    n_periapses = qv.Int32Column()
    probability_status = qv.LargeStringColumn()
    probability = qv.Float64Column(nullable=True)
    interval_lo = qv.Float64Column(nullable=True)
    interval_hi = qv.Float64Column(nullable=True)
    contact_surface = qv.LargeStringColumn(nullable=True)
    sample_method = qv.LargeStringColumn(nullable=True)
    tally_impactors = qv.Int64Column(nullable=True)
    tally_atmospheric_entries = qv.Int64Column(nullable=True)
    tally_periapsis_misses = qv.Int64Column(nullable=True)
    tally_wide_misses = qv.Int64Column(nullable=True)
    tally_absorbed = qv.Int64Column(nullable=True)
    tally_unresolved = qv.Int64Column(nullable=True)
    tally_failed = qv.Int64Column(nullable=True)
    tally_bound_to_body = qv.Int64Column(nullable=True)
    tally_near_parabolic = qv.Int64Column(nullable=True)
    drawn = qv.Int64Column(nullable=True)


class CapturePeriapses(qv.Table):
    """One capture-phase periapsis about the capturing body, nested under its episode.

    ``impact_probability`` is the passage's probability under the
    episode's method, a non-additive diagnostic that must never be summed
    into an episode number; it is null where the method forms none or the
    rung refused. ``validity`` is the expansion-validity verdict of the
    propagated state at this periapsis (``"assessed"``,
    ``"no_curvature_propagated"``, ``"curvature_not_retained"``,
    ``"assessment_failed"``, ``"position_block_not_positive_definite"``,
    ``"velocity_block_not_positive_definite"`` or
    ``"both_blocks_not_positive_definite"``); ``validity_index`` and
    ``validity_bound`` are set for ``"assessed"`` only.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    episode_start_mjd_tdb = qv.Float64Column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()
    impact_probability = qv.Float64Column(nullable=True)
    validity = qv.LargeStringColumn()
    validity_index = qv.Float64Column(nullable=True)
    validity_bound = qv.Float64Column(nullable=True)


# ── Per-trajectory diagnostics ───────────────────────────────


class HighSensitivities(qv.Table):
    """The state-transition sensitivity exceeded ``sensitivity_threshold``."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    epochs = Epochs.as_column()
    sensitivity = qv.Float64Column()
    threshold = qv.Float64Column()


class ChaoticRegions(qv.Table):
    """The finite-time Lyapunov exponent exceeded ``lyapunov_threshold``."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    epochs = Epochs.as_column()
    lyapunov_exponent = qv.Float64Column()
    threshold = qv.Float64Column()


class HighNonlinearities(qv.Table):
    """The nonlinearity index exceeded ``nonlinearity_threshold``."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    epochs = Epochs.as_column()
    index = qv.Float64Column()
    threshold = qv.Float64Column()


class Keyholes(qv.Table):
    """A keyhole at a close approach: the metric and the keyhole's width."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    keyhole_metric = qv.Float64Column()
    keyhole_width_km = qv.Float64Column()


class Bifurcations(qv.Table):
    """A bifurcation at a close approach.

    ``detail`` is the bifurcation type, then the second-order refusal's own
    message that explains why no Hessian metric accompanies it.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    detail = qv.LargeStringColumn()


class NominalEncounters(qv.Table):
    """The nominal's encounter with a body: one row per encounter, whether or
    not the orbit declares a covariance.

    The row is the nominal's own geometry and carries no uncertainty. It
    says where the nominal lands on the target plane the engine formed
    (``plane_region``), the plane's disc radius and axes, and the state the
    plane is read at. A value the engine did not form is null: when no plane
    was formed ``plane_region`` is ``"unresolved"``, ``plane_disc_refusal``
    names why and every plane number is null.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    """The nominal's miss distance (au)."""
    distance_km = qv.Float64Column()
    periapsis_below_surface = qv.BooleanColumn()
    """Whether the periapsis lies below the body's surface, so the plane is
    read at the inbound crossing of the reference radius."""
    plane_region = qv.LargeStringColumn()
    """``"b_plane_disc"``, ``"periapsis_plane_disc"``, ``"certain_impact"``,
    ``"sampled_periapsis"`` or ``"unresolved"``."""
    plane_disc_refusal = qv.LargeStringColumn(nullable=True)
    """Why no plane was formed; null when one was."""
    plane_center_1_km = qv.Float64Column(nullable=True)
    plane_center_2_km = qv.Float64Column(nullable=True)
    plane_radius_km = qv.Float64Column(nullable=True)
    plane_axis_1_x = qv.Float64Column(nullable=True)
    plane_axis_1_y = qv.Float64Column(nullable=True)
    plane_axis_1_z = qv.Float64Column(nullable=True)
    plane_axis_2_x = qv.Float64Column(nullable=True)
    plane_axis_2_y = qv.Float64Column(nullable=True)
    plane_axis_2_z = qv.Float64Column(nullable=True)
    plane_state_point = qv.LargeStringColumn(nullable=True)
    """``"periapsis"`` or ``"inbound_reference_crossing"``; null when no
    state was obtained."""
    plane_state_crossing_radius_au = qv.Float64Column(nullable=True)
    plane_state_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    plane_state_x = qv.Float64Column(nullable=True)
    plane_state_y = qv.Float64Column(nullable=True)
    plane_state_z = qv.Float64Column(nullable=True)
    plane_state_vx = qv.Float64Column(nullable=True)
    plane_state_vy = qv.Float64Column(nullable=True)
    plane_state_vz = qv.Float64Column(nullable=True)
    detail = qv.LargeStringColumn()
    """The disc refusal's own message when no plane was formed; empty else."""


# ── Shadow ───────────────────────────────────────────────────


class ShadowEntries(qv.Table):
    """Shadow zone entry events (Sun occluded by a body)."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    shadow_fraction = qv.Float64Column()
    illumination = qv.Float64Column()


class ShadowExits(qv.Table):
    """Shadow zone exit events (Sun no longer occluded)."""

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    shadow_fraction = qv.Float64Column()
    illumination = qv.Float64Column()


# ── Covariance regime change ─────────────────────────────────


class CovarianceRegimeChanges(qv.Table):
    """Covariance-regime transitions from ``UncertaintyMethod.AUTO``.

    Each row records a close-approach-window boundary where the resolved
    covariance kind changed (e.g. ``linear`` -> ``second_order``) because
    the local nonlinearity ``kappa`` crossed a band edge. This is the
    audit trail behind Auto's per-window covariance-kind decisions; the
    ``previous_kind`` / ``resolved_kind`` strings are
    :class:`~empyrean.propagation.tagged_covariance.CovarianceKind` values.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn(nullable=True)
    epochs = Epochs.as_column()
    previous_kind = qv.LargeStringColumn(nullable=True)
    resolved_kind = qv.LargeStringColumn(nullable=True)
    kappa = qv.Float64Column(nullable=True)
    threshold_below = qv.Float64Column(nullable=True)
    threshold_above = qv.Float64Column(nullable=True)


# ── Container ────────────────────────────────────────────────


# ── Events with no payload beyond a distance ─────────────────


class CentralPeriapses(qv.Table):
    """Periapsis about the integration origin.

    Defined relative to whichever central body the integrator used, so it
    names no ``body``; the distance is to that origin.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    epochs = Epochs.as_column()
    distance_au = qv.Float64Column()
    distance_km = qv.Float64Column()


class EphemerisOverlaps(qv.Table):
    """The orbit's initial state landed on a body's own ephemeris.

    ``position_delta_au`` and ``velocity_delta_au_day`` are the difference
    between the orbit's state and the body's, at the overlap epoch.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    position_delta_au = qv.Float64Column()
    position_delta_km = qv.Float64Column()
    velocity_delta_au_day = qv.Float64Column()


@dataclass
class Events:
    """All events detected during propagation, grouped by type."""

    summary: EventSummary
    close_approach_starts: CloseApproachStarts
    close_approach_ends: CloseApproachEnds
    periapses: Periapses
    impacts: Impacts
    possible_impacts: PossibleImpacts
    atmospheric_entries: AtmosphericEntries
    atmospheric_exits: AtmosphericExits
    capture_starts: CaptureStarts
    capture_ends: CaptureEnds
    shadow_entries: ShadowEntries
    shadow_exits: ShadowExits
    covariance_regime_changes: CovarianceRegimeChanges
    surface_exits: SurfaceExits
    sampled_contacts_outside_encounters: SampledContactsOutsideEncounters
    captured_at_epochs: CapturedAtEpochs
    capture_episodes: CaptureEpisodes
    capture_periapses: CapturePeriapses
    high_sensitivities: HighSensitivities
    chaotic_regions: ChaoticRegions
    high_nonlinearities: HighNonlinearities
    keyholes: Keyholes
    bifurcations: Bifurcations
    central_periapses: CentralPeriapses
    ephemeris_overlaps: EphemerisOverlaps
    nominal_encounters: NominalEncounters

    def count_by_type(self) -> dict[str, int]:
        """Per-event-type row count, including ``summary``.

        Useful as a quick triage view: `events.count_by_type()` answers
        "did the propagation produce any close approaches / impacts /
        captures?" without a multi-line group-by.
        """
        return {f.name: len(getattr(self, f.name)) for f in fields(self)}

    def select_orbit(self, orbit_ids: str | Iterable[str]) -> Events:
        """Return a new :class:`Events` containing only rows whose
        ``orbit_id`` matches one of the requested IDs.

        Filters every per-event-type table at once, including the
        ``summary``, so callers don't have to remember which tables
        to thread the filter through.
        """
        if isinstance(orbit_ids, str):
            ids: list[str] = [orbit_ids]
        else:
            ids = list(orbit_ids)
        return Events(
            **{
                f.name: _select_event_table_by_orbit(getattr(self, f.name), ids)
                for f in fields(self)
            }
        )


# ── Configuration ────────────────────────────────────────────


@dataclass
class EventConfig:
    """Configuration for event detection during propagation.

    Parameters
    ----------
    close_approaches : bool
        Detect close approach periapses. Default True.
    impacts : bool
        Detect nominal impacts. Default True.
    atmospheric : bool
        Detect atmospheric entry/exit. Default True.
    possible_impacts : bool
        Compute impact probabilities. Default True.
    shadow_events : bool
        Detect shadow entry/exit. Default True.
    body_filter : list[Origin | str], optional
        Restrict monitoring to specific bodies. Pass a list of
        :class:`Origin` (e.g. ``[Origin.EARTH, Origin.MOON]``) or the
        canonical names (e.g. ``["Earth", "Moon"]``). ``None`` means
        all bodies.
    dense_output : bool
        Insert dense-state points around close approaches via the
        integrator's per-step interpolant. Auto-enables
        :attr:`AdvancedIntegratorConfig.cache_integrator_steps`.
        Default False.
    dense_output_cadence_days : float
        Cadence (days) of dense output points around close approaches.
        Default 5 minutes (= ``5.0 / 1440.0``).
    detection_enabled : bool
        Master switch for per-substep event detection. Default True.

        The only performance field here. The five flags above filter what
        is *emitted*; the detectors still run on every accepted
        integrator substep and still cost what they cost. Setting this
        False installs no observational detector and skips the
        per-substep dispatch entirely -- measured at 1.5x faster on a
        64-orbit, covariance-free, two-epoch Standard-tier batch.

        State accuracy is unchanged: the states, their covariance and
        the STM come back bit-for-bit identical either way, because
        detection is observation and not dynamics. What is gone is
        everything the detectors produce -- no events, no close
        approaches, and therefore no impact probabilities -- so the
        events table comes back empty and the five flags and
        ``body_filter`` are moot.

        ``"auto"`` and ``"gaussian_mixture"`` resolve themselves from
        that output (Auto picks its refinement windows from detected
        close approaches and gates its second pass on their impact
        probabilities; the mixture splits at those same close
        approaches), so pairing either with ``detection_enabled=False``
        raises rather than returning a silently linear answer.
    dense_origin : {"bodycentric", "barycentric"}
        Reference origin for dense encounter-trajectory output; read only
        when ``dense_output`` is set. Default ``"bodycentric"``. A pure
        translation by the (deterministic) body ephemeris, so the
        per-point covariance is the same either way.
    capture_criterion : {"population", "individual", "energy_only"}
        Which published definition of temporary capture the capture
        detector applies. Default ``"population"`` (Granvik+ 2012 /
        Fedorets+ 2018, energy-bound within 3 Hill radii).
        ``"individual"`` is the Fedorets+ 2020 per-object criterion
        (~1 lunar distance for Earth); ``"energy_only"`` drops the
        distance gate entirely. Not a tolerance to tune -- the three come
        from different papers and disagree about which encounters count.
    """

    close_approaches: bool = True
    impacts: bool = True
    atmospheric: bool = True
    possible_impacts: bool = True
    shadow_events: bool = True
    body_filter: list[Origin | str] | None = None
    dense_output: bool = False
    dense_output_cadence_days: float = 5.0 / 1440.0
    detection_enabled: bool = True
    dense_origin: str = "bodycentric"
    capture_criterion: str = "population"
