"""Ephemeris quivr table, configuration, and result container.

Mirrors the shape of :class:`empyrean.propagation.result.PropagationResult`:
the observable table plus a per-``(orbit, observer)`` sensitivity container.
"""

from __future__ import annotations

import enum
import os
from dataclasses import dataclass, field
from typing import Any

import quivr as qv

from empyrean.coordinates.coordinates import (
    CartesianCoordinates,
    SphericalCoordinates,
)
from empyrean.ephemeris.sensitivity import ObservationSensitivities
from empyrean.io._writes import WriteSet
from empyrean.orbits.joint import PackedJoints
from empyrean.propagation.config import PropagationConfig
from empyrean.propagation.status import OrbitOutcome, OrbitStatuses
from empyrean.propagation.warnings import PropagationWarnings

# ── Ephemeris quivr table ────────────────────────────────────


class Ephemeris(qv.Table):
    """Predicted astrometric ephemeris for observed objects.

    Each row is one (orbit, observer, epoch) combination with topocentric
    spherical coordinates (with covariance), aberrated Cartesian state,
    and ancillary data. All angles are in degrees.
    """

    # Identity
    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    obs_code = qv.LargeStringColumn()

    # Topocentric astrometry (covariance lives inside coordinates)
    coordinates = SphericalCoordinates.as_column()

    # Derivation kind of the row's sky covariance, a
    # :class:`~empyrean.orbits.joint.CovarianceKind` value, the same
    # vocabulary the propagation result uses. ``"linear"`` when the row
    # carried no covariance (read delivery from ``joint`` /
    # ``coordinates.covariance``, not this tag).
    cov_kind = qv.LargeStringColumn()
    # The row's sky covariance as the one packed joint, the same
    # :class:`~empyrean.orbits.joint.PackedJoints` column the propagation rows
    # carry, with ``functional == JointFunctional.SKY``. Its leading 6x6
    # state block is the sky covariance on ``coordinates``. Null for a row
    # with no covariance.
    joint = PackedJoints.as_column(nullable=True)

    # Aberrated state at light-time corrected epoch
    aberrated_state = CartesianCoordinates.as_column(nullable=True)

    # Light time & geometry
    light_time = qv.Float64Column(nullable=True)  # one-way (days)
    phase_angle = qv.Float64Column(nullable=True)  # Sun-Object-Observer (deg)
    elongation = qv.Float64Column(nullable=True)  # Sun-Observer-Object (deg)
    heliocentric_distance = qv.Float64Column(nullable=True)  # au

    # Photometry
    mag = qv.Float64Column(nullable=True)
    # 1-sigma magnitude uncertainty. Populated only when photometry is
    # enabled AND the input orbit carried at least one of a state
    # covariance or a photometric covariance
    # (PhotometricParams.covariance) AND what it carried contracts to a
    # strictly positive variance; null otherwise. A carried covariance is
    # not sufficient on its own: an all-zero 3x3, or a non-PSD one that
    # contracts to <= 0, still reports null.
    #
    # Both contributions are summed in quadrature:
    # sigma_V = sqrt(sigma_photo^2 + sigma_state^2), where sigma_photo
    # contracts the photometric 3x3 against the FULL magnitude Jacobian
    # sigma_photo^2 = J Sigma_p J^T, J = [dV/dH, dV/dslope1, dV/dslope2].
    #
    # V = H + 5*log10(r*Delta) + phi(alpha) gives dV/dH == 1, so an orbit
    # with NO state covariance and a photometric covariance of the H-only
    # shape diag(sigma_H^2, 0, 0) reports sigma_V = sigma_H exactly. The
    # slope terms do not drop out of any other shape: slope variances and
    # H-slope covariances contract against dV/dslope, which vanishes only
    # at zero phase angle, so any covariance carrying them reports
    # sigma_V > sigma_H. An SBDB-queried orbit is the common case; its
    # published diag(sigma_H^2, sigma_G^2, 0) makes sigma_V strictly
    # larger than sigma_H.
    #
    # The two terms are combined as independent. They are not strictly
    # independent: a fitted sigma_H is conditional on the fitted state,
    # because the photometric fit holds the geometry (r, Delta, alpha)
    # exact, and no joint state<->photometry covariance is computed
    # anywhere in the stack, so there is no cross term to add. The
    # resulting sigma_V is therefore mildly conservative, which is the
    # safe direction.
    mag_sigma = qv.Float64Column(nullable=True)

    # Local horizon
    zenith_angle = qv.Float64Column(nullable=True)
    azimuth = qv.Float64Column(nullable=True)
    hour_angle = qv.Float64Column(nullable=True)

    # Lunar geometry
    lunar_elongation = qv.Float64Column(nullable=True)

    # Sky motion
    position_angle = qv.Float64Column(nullable=True)
    sky_rate = qv.Float64Column(nullable=True)

    # The engine's pre-retention Gaussian-mixture accounting for this row's sky
    # covariance, the six tallies that ride WITH a mixture covariance. Column
    # names match the propagation states table and the validation schema so a
    # channel row maps 1:1. ``None`` on every non-mixture row, and ``None``
    # (not 0) on a count the engine did not carry.
    mix_n_components_total = qv.Int64Column(nullable=True)
    mix_weight_delivered = qv.Float64Column(nullable=True)
    mix_n_failed = qv.Int64Column(nullable=True)
    mix_n_unresolved = qv.Int64Column(nullable=True)
    mix_n_curvature_refused = qv.Int64Column(nullable=True)
    mix_n_sky_linearization_refused = qv.Int64Column(nullable=True)


# ── Configuration ────────────────────────────────────────────


class EphemerisFailure(enum.IntEnum):
    """Why one orbit of an ephemeris batch failed.

    The members name the engine's ``EMPYREAN_EPHEMERIS_FAILURE_*`` codes.
    The value is the ``error_code`` of the failed row of
    :attr:`EphemerisResult.status`; read it through
    :meth:`EphemerisResult.failure`. A propagation batch's failures are a
    different family and are not named here.
    """

    PROPAGATION = 1
    """The underlying propagation to an observer epoch failed."""
    SPK = 2
    """An SPK evaluation failed."""
    ABERRATION = 3
    """Stellar-aberration correction failed."""
    OBSERVATION_MOMENT = 4
    """An observation-moment computation failed."""
    LIGHT_TIME = 5
    """Light-time iteration failed for an observation."""
    SAMPLED_MEMBER = 6
    """A sampled sky or radar member was non-finite."""
    ENSEMBLE_MEMBER = 7
    """An ensemble member sub-generation failed."""
    COVARIANCE_UNAVAILABLE = 8
    """A sky or aberrated covariance could not be delivered at emission."""
    UNSUPPORTED_METHOD = 9
    """The requested uncertainty method or solved set has no sky delivery."""
    NO_FINITE_LIGHT_TIME_PAD = 10
    """No finite backward light-time pad exists for the orbit's state: refused
    before any propagation or light-time solve runs; the message names the
    reason."""
    OTHER = 99
    """A failure this build has no name for; the message carries the cause."""


@dataclass
class EphemerisConfig:
    """Configuration for :func:`empyrean.generate_ephemeris`.

    Embeds a :class:`PropagationConfig`. The knobs the integrator
    consults while bringing each orbit to its observation epoch all
    apply: ``force_model``, ``excluded_perturbers``,
    ``uncertainty_method``, ``compute_stm``, ``frame``, ``num_threads``,
    ``ephemeris_overlap_policy``, ``assess_expansion_validity`` (keyword-only,
    default ``False``: only ``Auto`` forms the sky rows' expansion index), and
    the whole ``advanced`` block. Ephemeris-specific fields (light-time iteration limits, diagnostic
    computation) live on this struct directly.

    Two sub-configs do **not** apply: ``propagation.events`` and
    ``propagation.diagnostics``. Ephemeris generation runs with event
    detection and timeseries diagnostics off, and
    :class:`EphemerisResult` carries neither, so modifying either one
    raises a :class:`ValueError` naming the offending fields rather than
    being silently dropped. Leave them at their defaults and use
    :func:`empyrean.propagate` when you need them.

    Generating an ephemeris for an SB441-N16 body (1 Ceres, 2 Pallas,
    4 Vesta, …) at Standard tier needs one of the two escapes from the
    self-perturbation case: ``propagation.ephemeris_overlap_policy =
    EphemerisOverlapPolicy.EXCLUDE_AND_INTEGRATE``, or naming the body
    in ``propagation.excluded_perturbers``. Without either, the engine
    substitutes the body's own SPK states, produces no dense trajectory,
    and the call fails.

    Parameters
    ----------
    propagation : PropagationConfig
        Inner propagation configuration. Default:
        :class:`PropagationConfig()` (Standard, FirstOrder, etc.).
        ``events`` and ``diagnostics`` must be left at their defaults.
    compute_diagnostics : bool
        Compute phase angle, elongation, heliocentric distance, and
        apparent magnitude. Skip during DC iterations for speed.
        Default True.
    """

    propagation: PropagationConfig = field(default_factory=PropagationConfig)
    compute_diagnostics: bool = True

    def _to_wire_dict(self) -> dict[str, Any]:
        """Serialize to the nested dict shape the binding consumes.

        Internal, called by :func:`empyrean.generate_ephemeris` to
        marshal the config across the FFI boundary. For user-facing
        serialization, use :func:`dataclasses.asdict`.
        """
        return {
            "propagation": self.propagation._to_wire_dict(),
            "compute_diagnostics": self.compute_diagnostics,
        }


# ── Result container ─────────────────────────────────────────


@dataclass
class EphemerisResult:
    """Result of :func:`empyrean.generate_ephemeris`.

    Attributes
    ----------
    ephemeris : Ephemeris
        Predicted astrometry table (one row per orbit × observer ×
        epoch) with topocentric coordinates and observation covariance.
    sensitivity : ObservationSensitivities, optional
        Flat per-``(orbit_id, obs_code, epoch)`` sensitivity table,
        observation Jacobians + optional Hessians. Populated whenever
        the propagation traced the state-transition matrix: either the
        input orbit carried a covariance, or
        ``config.propagation.compute_stm=True`` requested the trace
        outright (which works with **no** input covariance; the flag
        reaches the engine on this path). ``None`` when neither
        happened.
    warnings : PropagationWarnings
        Typed non-fatal generation warnings, one row per warning in engine
        emission order: ``kind``, the engine's ``message``, the orbit /
        observer / epoch it names and the kind's own numbers (null where a
        kind does not carry a column). Zero rows when the run had nothing to
        report (e.g. Earth-orientation kernel coverage gaps handled by an
        analytic fallback, a covariance withheld from a row, or rows whose
        sensitivity chain was skipped).
    status : OrbitStatuses
        Per-input-orbit delivery table: one row per input orbit, in input
        order, whether or not it delivered. A per-orbit failure no longer
        ends the batch: the failing orbit is carried here as a ``FAILED``
        row with its classified ``error_code`` and the engine's
        ``error_message``, while every other orbit still delivers its
        ephemeris. Read delivery from this table, never from
        ``len(ephemeris)``. Use :attr:`all_delivered` for the batch verdict
        and :meth:`rows_for` to select one orbit's ephemeris rows.
    """

    ephemeris: Ephemeris
    sensitivity: ObservationSensitivities | None = None
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)
    status: OrbitStatuses = field(default_factory=OrbitStatuses.empty)

    @property
    def all_delivered(self) -> bool:
        """Whether every input orbit delivered (no ``FAILED`` status row)."""
        return self.status.all_delivered

    def failure(self, orbit_index: int) -> EphemerisFailure | int | None:
        """Why input orbit ``orbit_index`` failed, named.

        Returns the :class:`EphemerisFailure` its ``error_code`` classifies
        (an unrecognized code from a newer engine is returned as the plain
        ``int``), or ``None`` if the orbit was delivered or ``orbit_index`` is
        out of range.
        """
        if orbit_index < 0 or orbit_index >= len(self.status):
            return None
        code = self.status.error_code[orbit_index].as_py()
        if code is None:
            return None
        try:
            return EphemerisFailure(code)
        except ValueError:
            return int(code)

    def rows_for(self, orbit_index: int) -> Ephemeris | None:
        """The delivered ephemeris rows of input orbit ``orbit_index``.

        Returns the orbit's ``[first_row, first_row + num_rows)`` block of
        :attr:`ephemeris`, ``None`` if the orbit failed (it delivered no
        rows), or ``None`` if ``orbit_index`` is out of range. A delivered
        orbit with zero rows returns an empty table, not ``None``.
        """
        if orbit_index < 0 or orbit_index >= len(self.status):
            return None
        if self.status.outcome[orbit_index].as_py() != OrbitOutcome.DELIVERED.value:
            return None
        first = self.status.first_row[orbit_index].as_py()
        num = self.status.num_rows[orbit_index].as_py()
        return self.ephemeris[first : first + num]

    def to_dir(self, path: str) -> None:
        """Persist to ``<path>/ephemeris.parquet`` +
        ``<path>/sensitivity.parquet`` + ``<path>/status.parquet`` (+
        ``<path>/warnings.parquet``).

        The per-orbit delivery :attr:`status` table rides this Parquet
        bundle and is read back by :meth:`from_dir`; a flat, state-only
        export of ``ephemeris`` alone does not carry it."""
        os.makedirs(path, exist_ok=True)
        # Every file that can be written is written; the failures are named
        # together, once, after the last write.
        writes = WriteSet()

        def put(name: str, table: Any) -> None:
            writes.attempt(name, lambda: table.to_parquet(os.path.join(path, name)))

        put("ephemeris.parquet", self.ephemeris)
        put("status.parquet", self.status)
        if self.sensitivity is not None and len(self.sensitivity) > 0:
            put("sensitivity.parquet", self.sensitivity)
        # Always written, empty included, so a reused directory never keeps
        # a stale warnings file attributed to the new data.
        put("warnings.parquet", self.warnings)
        writes.finish()

    @classmethod
    def from_dir(cls, path: str) -> EphemerisResult:
        ephemeris = Ephemeris.from_parquet(os.path.join(path, "ephemeris.parquet"))
        sens_path = os.path.join(path, "sensitivity.parquet")
        sensitivity = (
            ObservationSensitivities.from_parquet(sens_path) if os.path.exists(sens_path) else None
        )
        warn_path = os.path.join(path, "warnings.parquet")
        warnings = (
            PropagationWarnings.from_parquet(warn_path)
            if os.path.exists(warn_path)
            else PropagationWarnings.empty()
        )
        status_path = os.path.join(path, "status.parquet")
        status = (
            OrbitStatuses.from_parquet(status_path)
            if os.path.exists(status_path)
            else OrbitStatuses.empty()
        )
        return cls(
            ephemeris=ephemeris,
            sensitivity=sensitivity,
            warnings=warnings,
            status=status,
        )
