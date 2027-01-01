"""Propagation result type.

:class:`PropagationResult` bundles the propagated states, dynamical
events, and (when available) per-orbit sensitivity chains. The
:meth:`PropagationResult.to_dir` / :meth:`PropagationResult.from_dir`
helpers persist the whole result as a directory of Parquet files +
a ``sensitivity/`` subdir.
"""

import os
from dataclasses import dataclass, field
from typing import Any, TypeVar

import quivr as qv

from empyrean.ephemeris.sensitivity import StateSensitivities
from empyrean.io._writes import WriteSet
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.propagation.auto import AutoDecisions, AutoRowBases, AutoWindows
from empyrean.propagation.encounters import EncounterPoints, read_encounter_points
from empyrean.propagation.events import (
    AtmosphericEntries,
    AtmosphericExits,
    Bifurcations,
    CapturedAtEpochs,
    CaptureEnds,
    CaptureEpisodes,
    CapturePeriapses,
    CaptureStarts,
    CentralPeriapses,
    ChaoticRegions,
    CloseApproachEnds,
    CloseApproachStarts,
    CovarianceRegimeChanges,
    EphemerisOverlaps,
    Events,
    EventSummary,
    HighNonlinearities,
    HighSensitivities,
    Impacts,
    Keyholes,
    NominalEncounters,
    Periapses,
    PossibleImpacts,
    SampledContactsOutsideEncounters,
    ShadowEntries,
    ShadowExits,
    SurfaceExits,
)
from empyrean.propagation.mixtures import MixtureChains, MixtureComponent
from empyrean.propagation.row_refusals import RowRefusals
from empyrean.propagation.status import OrbitOutcome, OrbitStatuses
from empyrean.propagation.tagged_covariance import (
    TaggedCovariance,
    TaggedCovariances,
)
from empyrean.propagation.warnings import PropagationWarnings

# Table name → quivr class. Used by from_dir to map directory entries
# back into typed event tables.
_EVENT_TABLE_MAP = {
    "summary": EventSummary,
    "close_approach_starts": CloseApproachStarts,
    "close_approach_ends": CloseApproachEnds,
    "periapses": Periapses,
    "impacts": Impacts,
    "possible_impacts": PossibleImpacts,
    "atmospheric_entries": AtmosphericEntries,
    "atmospheric_exits": AtmosphericExits,
    "capture_starts": CaptureStarts,
    "capture_ends": CaptureEnds,
    "shadow_entries": ShadowEntries,
    "shadow_exits": ShadowExits,
    "covariance_regime_changes": CovarianceRegimeChanges,
    "surface_exits": SurfaceExits,
    "sampled_contacts_outside_encounters": SampledContactsOutsideEncounters,
    "captured_at_epochs": CapturedAtEpochs,
    "capture_episodes": CaptureEpisodes,
    "capture_periapses": CapturePeriapses,
    "high_sensitivities": HighSensitivities,
    "chaotic_regions": ChaoticRegions,
    "high_nonlinearities": HighNonlinearities,
    "keyholes": Keyholes,
    "bifurcations": Bifurcations,
    "central_periapses": CentralPeriapses,
    "ephemeris_overlaps": EphemerisOverlaps,
    "nominal_encounters": NominalEncounters,
}

_T = TypeVar("_T", bound=qv.Table)


def _load_event_table(table_cls: type[_T], path: str, name: str) -> _T:
    """Load one event table from ``{path}/{name}.parquet``, or empty.

    Preserves the precise table type of ``table_cls`` so callers receive
    a value typed as the concrete event-table subclass rather than the
    erased :class:`quivr.Table` base.
    """
    fpath = os.path.join(path, f"{name}.parquet")
    if os.path.exists(fpath):
        return table_cls.from_parquet(fpath)
    return table_cls.empty()


@dataclass
class PropagationResult:
    """Result of orbit propagation.

    Attributes
    ----------
    states : CartesianOrbits
        Propagated Cartesian states with optional covariance.
    events : Events
        All detected dynamical events, grouped by type.
    sensitivity : StateSensitivities, optional
        Flat per-``(orbit, epoch)`` sensitivity table, STMs and
        optional STTs. ``None`` when the propagation method did not
        produce sensitivities (Monte Carlo / SigmaPoint).
    tagged_covariance : TaggedCovariances, optional
        Flat per-``(orbit, epoch)`` provenance-tagged, resolved-kind
        covariance readback, the honest covariance that distinguishes
        a second-order close-approach ellipsoid from the bare linear
        ``Φ Σ₀ Φᵀ`` mapping on ``states``. ``None`` unless
        :func:`~empyrean.propagate` was called with
        ``tagged_covariance=True``. Use
        :meth:`tagged_covariance_series` for the per-epoch view of one
        orbit.
    mixtures : MixtureChains
        Flat per-``(orbit, CA epoch, component)`` readback of the AGM
        mixture components the engine retained, the mixture itself, not
        its moment collapse. Empty (zero rows) when nothing split, which
        is every ``FIRST_ORDER`` run. Always populated; no opt-in flag,
        because the components ride along with the result at no extra
        engine cost. See
        :mod:`~empyrean.propagation.mixtures` for the four limits on what
        is retained.
    status : OrbitStatuses
        Per-input-orbit delivery table, one row per input orbit, in input
        order, whether or not it delivered. A per-orbit failure no longer
        ends the batch: the failing orbit is carried here as a ``FAILED``
        row with its classified ``error_code`` and the engine's
        ``error_message``, while every other orbit still delivers its
        states. Read delivery from this table, never from ``len(states)``.
        Use :attr:`all_delivered` for the batch verdict and
        :meth:`rows_for` to select one orbit's states.
    warnings : PropagationWarnings
        The typed warnings the run raised, one row per warning in the
        engine's order: ``kind``, ``message``, the ``orbit_id`` it names
        and the kind's own numbers (null where a kind does not carry a
        column). A withheld or conditioned covariance, a Monte Carlo run
        below its ensemble floor and an Earth-orientation fallback are
        reported here and nowhere else. Empty (zero rows) is a run that
        raised none.
    auto_decisions : AutoDecisions
        What ``Auto`` decided, one row per input orbit that ran it: the
        close-approach gate, how the second pass ran, the rows the
        certification condemned and the Monte Carlo run they climbed to.
        Empty (zero rows) for a run that did not use ``Auto``.
    auto_windows : AutoWindows
        The close-approach windows ``Auto`` escalated, one row per window
        per orbit, with the rung each resolved to and delivered.
    auto_row_bases : AutoRowBases
        Why each delivered row of an ``Auto`` orbit carries its rung: the
        base, the window it lies in and what, if anything, climbed it to
        Monte Carlo. ``row_index`` is the row's position in ``states``.
    encounters : EncounterPoints
        The dense points of every encounter, one row per point: orbit id,
        object id, body, encounter index, the state (epoch, position and
        velocity, frame and origin, covariance when the orbit has one) and the
        distance to the body in km. Empty unless
        ``EventConfig.dense_output`` was set.
    row_refusals : RowRefusals
        The state rows whose covariance the engine refused (past the
        nominal's impact, before its egress, or past a struck mixture
        component). The row is delivered; its covariance is null and this
        table says why. ``row_index`` is the row's position in ``states``.
        Empty when no row was refused.
    """

    states: CartesianOrbits
    events: Events
    sensitivity: StateSensitivities | None = None
    tagged_covariance: TaggedCovariances | None = None
    mixtures: MixtureChains = field(default_factory=MixtureChains.empty)
    status: OrbitStatuses = field(default_factory=OrbitStatuses.empty)
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)
    auto_decisions: AutoDecisions = field(default_factory=AutoDecisions.empty)
    auto_windows: AutoWindows = field(default_factory=AutoWindows.empty)
    auto_row_bases: AutoRowBases = field(default_factory=AutoRowBases.empty)
    row_refusals: RowRefusals = field(default_factory=RowRefusals.empty)
    encounters: EncounterPoints = field(default_factory=EncounterPoints.empty)

    @property
    def all_delivered(self) -> bool:
        """Whether every input orbit delivered (no ``FAILED`` status row)."""
        return self.status.all_delivered

    def rows_for(self, orbit_index: int) -> CartesianOrbits | None:
        """The delivered states of input orbit ``orbit_index``.

        Returns the orbit's ``[first_row, first_row + num_rows)`` block of
        :attr:`states`, ``None`` if the orbit failed (it delivered no
        states), or ``None`` if ``orbit_index`` is out of range. A delivered
        orbit with zero rows returns an empty table, not ``None``: delivery
        is the outcome, never the row count.
        """
        if orbit_index < 0 or orbit_index >= len(self.status):
            return None
        if self.status.outcome[orbit_index].as_py() != OrbitOutcome.DELIVERED.value:
            return None
        first = self.status.first_row[orbit_index].as_py()
        num = self.status.num_rows[orbit_index].as_py()
        return self.states[first : first + num]

    def mixture_chains(self, orbit_index: int) -> list[list[MixtureComponent]]:
        """One orbit's retained mixture components, grouped by CA epoch.

        Thin accessor over
        :meth:`~empyrean.propagation.mixtures.MixtureChains.to_chains`,
        mirroring :meth:`tagged_covariance_series`'s shape. Returns an
        empty list for an orbit that retained nothing, a real answer,
        not an error.

        Parameters
        ----------
        orbit_index : int
            Zero-based index into the input orbits (orbit-major output
            order).
        """
        return self.mixtures.to_chains(orbit_index)

    def tagged_covariance_series(self, orbit_index: int) -> list[TaggedCovariance]:
        """Per-epoch tagged covariance for one orbit, as dataclasses.

        Yields one :class:`~empyrean.propagation.tagged_covariance.TaggedCovariance`
        per output epoch of the orbit at ``orbit_index`` (orbit-major,
        matching the input order), with each matrix re-materialized as a
        contiguous ``(6, 6)`` array and the provenance enums decoded.

        Parameters
        ----------
        orbit_index : int
            Zero-based index into the input orbits (orbit-major output
            order).

        Returns
        -------
        list[TaggedCovariance]
            The orbit's tagged covariance at every output epoch.

        Raises
        ------
        ValueError
            If the result carries no tagged covariance (propagate was
            not called with ``tagged_covariance=True``), or
            ``orbit_index`` is out of range.
        """
        if self.tagged_covariance is None:
            raise ValueError(
                "this result has no tagged covariance; call "
                "propagate(..., tagged_covariance=True) to populate it"
            )
        oids = self.tagged_covariance.orbit_ids_unique()
        if orbit_index < 0 or orbit_index >= len(oids):
            raise ValueError(
                f"orbit_index {orbit_index} out of range (result holds {len(oids)} orbits)"
            )
        chain = self.tagged_covariance.select("orbit_id", oids[orbit_index])
        # A joint-less orbit (no input covariance) carries aligned,
        # zero-filled placeholder rows whose ``has_tagged`` is False and that
        # hold no joint. Its series is refused by name rather than returned as
        # an empty list: an empty series reads as "this orbit has no output
        # epochs", a different and misleading claim. A tagged series is never
        # fabricated from a joint-less orbit.
        if len(chain) > 0 and not any(chain.has_tagged.to_pylist()):
            raise ValueError(
                f"orbit {orbit_index} ({oids[orbit_index]!r}) carried no input "
                "covariance, so it has no tagged covariance series; propagate an "
                "orbit carrying a covariance joint to populate it"
            )
        return chain.to_series()

    def to_dir(self, path: str) -> None:
        """Write a propagation result to a directory of Parquet files.

        The per-orbit delivery :attr:`status` table rides this Parquet
        bundle (``status.parquet``) and is read back by :meth:`from_dir`. A
        flat, state-only export, the CSV form of ``states`` alone, does
        not carry it; persist through this directory (or JSON) to keep the
        accounting of which orbits failed.
        """
        os.makedirs(path, exist_ok=True)
        # Every file that can be written is written: one that fails (a path
        # that is a directory, a full disk) must not take the others with it.
        # The failures are named together, once, after the last write.
        writes = WriteSet()

        def put(name: str, table: Any) -> None:
            writes.attempt(name, lambda: table.to_parquet(os.path.join(path, name)))

        put("states.parquet", self.states)
        put("status.parquet", self.status)
        # Always written, empty included: the file is the record that the
        # run's warnings were captured, and a reused directory never keeps a
        # stale one.
        put("warnings.parquet", self.warnings)
        # Always written, empty included, for the same reason: a reused
        # directory never keeps the decision of an earlier run.
        put("auto_decisions.parquet", self.auto_decisions)
        put("auto_windows.parquet", self.auto_windows)
        put("auto_row_bases.parquet", self.auto_row_bases)
        # Always written, empty included, like the warnings.
        put("row_refusals.parquet", self.row_refusals)
        # Always written, empty included, like the other run records.
        put("encounters.parquet", self.encounters)

        for name, table in [
            ("summary", self.events.summary),
            ("close_approach_starts", self.events.close_approach_starts),
            ("close_approach_ends", self.events.close_approach_ends),
            ("periapses", self.events.periapses),
            ("impacts", self.events.impacts),
            ("possible_impacts", self.events.possible_impacts),
            ("atmospheric_entries", self.events.atmospheric_entries),
            ("atmospheric_exits", self.events.atmospheric_exits),
            ("capture_starts", self.events.capture_starts),
            ("capture_ends", self.events.capture_ends),
            ("shadow_entries", self.events.shadow_entries),
            ("shadow_exits", self.events.shadow_exits),
            ("covariance_regime_changes", self.events.covariance_regime_changes),
            ("surface_exits", self.events.surface_exits),
            (
                "sampled_contacts_outside_encounters",
                self.events.sampled_contacts_outside_encounters,
            ),
            ("captured_at_epochs", self.events.captured_at_epochs),
            ("capture_episodes", self.events.capture_episodes),
            ("capture_periapses", self.events.capture_periapses),
            ("high_sensitivities", self.events.high_sensitivities),
            ("chaotic_regions", self.events.chaotic_regions),
            ("high_nonlinearities", self.events.high_nonlinearities),
            ("keyholes", self.events.keyholes),
            ("bifurcations", self.events.bifurcations),
            ("central_periapses", self.events.central_periapses),
            ("ephemeris_overlaps", self.events.ephemeris_overlaps),
            ("nominal_encounters", self.events.nominal_encounters),
        ]:
            if len(table) > 0:
                put(f"{name}.parquet", table)

        if self.sensitivity is not None and len(self.sensitivity) > 0:
            put("sensitivity.parquet", self.sensitivity)

        if self.tagged_covariance is not None and len(self.tagged_covariance) > 0:
            put("tagged_covariance.parquet", self.tagged_covariance)

        # Written only when non-empty, matching every other optional
        # table here: an absent file reads back as the empty table, which
        # is the same claim as "nothing split".
        if len(self.mixtures) > 0:
            writes.attempt("mixtures.parquet", lambda: self.mixtures.to_dir(path))

        writes.finish()

    @classmethod
    def from_dir(cls, path: str) -> "PropagationResult":
        """Load a propagation result written by :meth:`to_dir`."""
        states_path = os.path.join(path, "states.parquet")
        states = CartesianOrbits.from_parquet(states_path)

        events = Events(
            summary=_load_event_table(EventSummary, path, "summary"),
            close_approach_starts=_load_event_table(
                CloseApproachStarts, path, "close_approach_starts"
            ),
            close_approach_ends=_load_event_table(CloseApproachEnds, path, "close_approach_ends"),
            periapses=_load_event_table(Periapses, path, "periapses"),
            impacts=_load_event_table(Impacts, path, "impacts"),
            possible_impacts=_load_event_table(PossibleImpacts, path, "possible_impacts"),
            atmospheric_entries=_load_event_table(AtmosphericEntries, path, "atmospheric_entries"),
            atmospheric_exits=_load_event_table(AtmosphericExits, path, "atmospheric_exits"),
            capture_starts=_load_event_table(CaptureStarts, path, "capture_starts"),
            capture_ends=_load_event_table(CaptureEnds, path, "capture_ends"),
            shadow_entries=_load_event_table(ShadowEntries, path, "shadow_entries"),
            shadow_exits=_load_event_table(ShadowExits, path, "shadow_exits"),
            covariance_regime_changes=_load_event_table(
                CovarianceRegimeChanges, path, "covariance_regime_changes"
            ),
            surface_exits=_load_event_table(SurfaceExits, path, "surface_exits"),
            sampled_contacts_outside_encounters=_load_event_table(
                SampledContactsOutsideEncounters, path, "sampled_contacts_outside_encounters"
            ),
            captured_at_epochs=_load_event_table(CapturedAtEpochs, path, "captured_at_epochs"),
            capture_episodes=_load_event_table(CaptureEpisodes, path, "capture_episodes"),
            capture_periapses=_load_event_table(CapturePeriapses, path, "capture_periapses"),
            high_sensitivities=_load_event_table(HighSensitivities, path, "high_sensitivities"),
            chaotic_regions=_load_event_table(ChaoticRegions, path, "chaotic_regions"),
            high_nonlinearities=_load_event_table(HighNonlinearities, path, "high_nonlinearities"),
            keyholes=_load_event_table(Keyholes, path, "keyholes"),
            bifurcations=_load_event_table(Bifurcations, path, "bifurcations"),
            central_periapses=_load_event_table(CentralPeriapses, path, "central_periapses"),
            ephemeris_overlaps=_load_event_table(EphemerisOverlaps, path, "ephemeris_overlaps"),
            nominal_encounters=_load_event_table(NominalEncounters, path, "nominal_encounters"),
        )

        sens_path = os.path.join(path, "sensitivity.parquet")
        sensitivity = (
            StateSensitivities.from_parquet(sens_path) if os.path.exists(sens_path) else None
        )

        tagged_path = os.path.join(path, "tagged_covariance.parquet")
        tagged_covariance = (
            TaggedCovariances.from_parquet(tagged_path) if os.path.exists(tagged_path) else None
        )

        status_path = os.path.join(path, "status.parquet")
        status = (
            OrbitStatuses.from_parquet(status_path)
            if os.path.exists(status_path)
            else OrbitStatuses.empty()
        )

        warnings_path = os.path.join(path, "warnings.parquet")
        warnings = (
            PropagationWarnings.from_parquet(warnings_path)
            if os.path.exists(warnings_path)
            else PropagationWarnings.empty()
        )

        def _read(table_cls: Any, name: str) -> Any:
            f = os.path.join(path, name)
            return table_cls.from_parquet(f) if os.path.exists(f) else table_cls.empty()

        return cls(
            states=states,
            events=events,
            sensitivity=sensitivity,
            tagged_covariance=tagged_covariance,
            mixtures=MixtureChains.from_dir(path),
            status=status,
            warnings=warnings,
            auto_decisions=_read(AutoDecisions, "auto_decisions.parquet"),
            auto_windows=_read(AutoWindows, "auto_windows.parquet"),
            auto_row_bases=_read(AutoRowBases, "auto_row_bases.parquet"),
            row_refusals=_read(RowRefusals, "row_refusals.parquet"),
            encounters=read_encounter_points(path),
        )
